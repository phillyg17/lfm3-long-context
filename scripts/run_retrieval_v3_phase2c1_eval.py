#!/usr/bin/env python3
"""
Phase 2C-1 Reduced-Scope Runner (`phase2c_plan.md`):
  - Stage 1: 32 read-only 6-global-layer prefills (`[2, 6, 10, 14, 18, 22]`, all 16 heads +
    historical 6 L14 heads + `gate_proj`) on `mid_0`, `mid_560`, `mid_1118`, `mid_structured`.
  - Stage 2: 40 contemporaneous paired generations (`max_new_tokens=4096`) + 40 two-candidate
    prefix-gap evaluations across 5 cells per `(table, query)`:
      1. `(mid_1118, baseline_unhooked)`
      2. `(mid_1118, mask_all_1118)`
      3. `(mid_1118, mask_558_keep_560)`
      4. `(mid_structured, baseline_unhooked)`
      5. `(mid_structured, mask_all_1118)`
  - Strict controls: frozen protocol SHA256 binding, 9/9 data hash check, identical `q1`/`q2`
    `mask_sha256` check before inference, score-blind operational logs, exclusive writes,
    verified `--resume`, and pre-table 25%-contingency live GraphQL budget gate (`$0.90` ceiling).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lfm3_lc.mechanistic import chunked_prefill_with_cache  # noqa: E402
from lfm3_lc.phase1b import score_candidates_from_preserved_cache  # noqa: E402
from lfm3_lc.phase2b import compute_candidate_prefix_gaps, load_phase2b_dataset  # noqa: E402
from lfm3_lc.phase2b1 import (  # noqa: E402
    build_phase2b1_all_record_layout,
    check_phase2b1_budget_gate,
)
from lfm3_lc.phase2c import (  # noqa: E402
    PHASE2C1_STAGE2_CELLS,
    build_phase2c1_schedule,
    build_phase2c_line_mask_spec,
    load_phase2b1_saved_output_lengths,
    phase2c_query_kv_mask_context,
    phase2c_six_layer_probe_context,
    project_phase2c1_budget,
    summarize_phase2c_layer_heads,
)
from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    execution_identity,
    sha256_file,
    sha256_json,
    write_new_json,
)
from lfm3_lc.runner import GLOBAL_LAYERS, Lfm3LocalRunner  # noqa: E402
from run_retrieval_v3_phase2a_eval import query_live_pod_uptime_seconds  # noqa: E402
from run_retrieval_v3_phase2b1_pilot import verify_phase2b1_data_hashes  # noqa: E402

EXPECTED_FP = "877972c76376710f377f06b5"


class _null_ctx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def _clear_dev(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def verify_phase2c1_probe_rows(
    *,
    probe_rows: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
    expected_schedule_ids: list[str],
    expected_binding_sha: str,
    expected_device: str,
) -> None:
    expected_ids = set(expected_schedule_ids)
    seen: set[str] = set()
    for r in probe_rows:
        iid = r["item_id"]
        if iid in seen:
            raise ValueError(f"Duplicate Stage-1 probe row: {iid}")
        if iid not in items_by_id:
            raise ValueError(f"Unknown Stage-1 probe item_id: {iid}")
        seen.add(iid)
        it = items_by_id[iid]
        if r.get("provenance_binding_sha256") != expected_binding_sha:
            raise ValueError(f"Stale probe binding on {iid}")
        if r.get("device") != expected_device:
            raise ValueError(f"Mixed backend on probe {iid}: {r.get('device')} != {expected_device}")
        if r.get("prompt_sha256") != it["prompt_sha256"]:
            raise ValueError(f"Probe prompt hash mismatch on {iid}")
        layers = r.get("by_layer_summary") or {}
        if sorted(int(k) for k in layers.keys()) != list(GLOBAL_LAYERS):
            raise ValueError(f"Missing global layer summary on probe {iid}: {list(layers.keys())}")
    if seen != expected_ids:
        raise ValueError(f"Incomplete Stage-1 probe rows: missing={len(expected_ids - seen)}")
    if [r["item_id"] for r in probe_rows] != expected_schedule_ids:
        raise ValueError("Stage-1 probe execution order diverged from manifest schedule")


def verify_phase2c1_eval_rows(
    *,
    gen_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    cells_by_id: dict[str, dict[str, Any]],
    expected_cell_ids: list[str],
    expected_mask_sha_by_cell: dict[str, str | None],
    expected_binding_sha: str,
    expected_device: str,
    expected_cap: int = 4096,
) -> None:
    expected_ids = set(expected_cell_ids)
    seen_g: set[str] = set()
    for r in gen_rows:
        cid = r["cell_id"]
        if cid in seen_g:
            raise ValueError(f"Duplicate Stage-2 gen row: {cid}")
        if cid not in cells_by_id:
            raise ValueError(f"Unknown Stage-2 gen cell_id: {cid}")
        seen_g.add(cid)
        cell = cells_by_id[cid]
        if r.get("provenance_binding_sha256") != expected_binding_sha:
            raise ValueError(f"Stale binding on gen {cid}")
        if r.get("device") != expected_device:
            raise ValueError(f"Mixed backend on gen {cid}")
        if r.get("prompt_sha256") != cell["prompt_sha256"]:
            raise ValueError(f"Prompt hash mismatch on gen {cid}")
        if int(r.get("max_new_tokens", -1)) != int(expected_cap):
            raise ValueError(f"Cap mismatch on gen {cid}")
        if int(r.get("seed_used", -1)) != int(cell["sampling_seed"]):
            raise ValueError(f"Seed mismatch on gen {cid}")
        if r.get("mask_sha256") != expected_mask_sha_by_cell.get(cid):
            raise ValueError(f"Mask SHA256 mismatch on gen {cid}")
        if cell["arm"] == "baseline_unhooked" and r.get("hook_call_counts"):
            raise ValueError(f"Unexpected hooks on baseline gen {cid}")
        if cell["arm"] != "baseline_unhooked":
            hcc = r.get("hook_call_counts") or {}
            if sorted(int(k) for k in hcc.keys()) != list(GLOBAL_LAYERS) or any(int(v) <= 0 for v in hcc.values()):
                raise ValueError(f"Missing active mask hook counts on {cid}: {hcc}")

    seen_c: set[str] = set()
    for r in cand_rows:
        cid = r["cell_id"]
        if cid in seen_c:
            raise ValueError(f"Duplicate Stage-2 cand row: {cid}")
        if cid not in cells_by_id:
            raise ValueError(f"Unknown Stage-2 cand cell_id: {cid}")
        seen_c.add(cid)
        cell = cells_by_id[cid]
        if r.get("provenance_binding_sha256") != expected_binding_sha:
            raise ValueError(f"Stale binding on cand {cid}")
        if r.get("device") != expected_device:
            raise ValueError(f"Mixed backend on cand {cid}")
        if r.get("prompt_sha256") != cell["prompt_sha256"]:
            raise ValueError(f"Prompt hash mismatch on cand {cid}")
        if list(r.get("candidate_score_order") or []) != list(cell["candidate_score_order"]):
            raise ValueError(f"Candidate score order mismatch on {cid}")
        if r.get("mask_sha256") != expected_mask_sha_by_cell.get(cid):
            raise ValueError(f"Mask SHA256 mismatch on cand {cid}")
        for k_lbl in ("k1", "k2", "k5", "all"):
            if k_lbl not in (r.get("prefix_gaps") or {}):
                raise ValueError(f"Missing prefix gap {k_lbl} on {cid}")

    if seen_g != expected_ids or seen_c != expected_ids:
        raise ValueError(
            f"Incomplete Stage-2 rows: missing_gen={len(expected_ids - seen_g)}, "
            f"missing_cand={len(expected_ids - seen_c)}"
        )
    if [r["cell_id"] for r in gen_rows] != expected_cell_ids:
        raise ValueError("Stage-2 generation execution order diverged from schedule")
    if [r["cell_id"] for r in cand_rows] != expected_cell_ids:
        raise ValueError("Stage-2 candidate execution order diverged from schedule")


def _precompute_and_verify_all_masks(
    *,
    tokenizer: Any,
    items: list[dict[str, Any]],
    prompts: dict[str, str],
    stage2_sched: list[tuple[str, list[dict[str, Any]]]],
) -> dict[str, dict[str, Any]]:
    """Precompute complete-line masks for all 40 cells and assert identical q1/q2 mask_sha256 per table."""
    by_tcq = {(it["table_id"], it["condition"], it["query_tag"]): it for it in items}
    specs_by_cell: dict[str, dict[str, Any]] = {}
    for tid, grp in stage2_sched:
        mid560_prompt = prompts[by_tcq[(tid, "mid_560", "q1")]["item_id"]]
        for cell in grp:
            it = cell["item_meta"]
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompts[it["item_id"]]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            spec = build_phase2c_line_mask_spec(
                tokenizer=tokenizer,
                rendered_prompt=rendered,
                item_meta=it,
                arm=cell["arm"],
                mid560_prompt_text=mid560_prompt if cell["arm"] == "mask_558_keep_560" else None,
            )
            specs_by_cell[cell["cell_id"]] = spec
        # Verify q1/q2 mask_sha256 equality for every (cond, arm) on this table
        for cond, arm in PHASE2C1_STAGE2_CELLS:
            c1 = f"{tid}_{cond}_q1__{arm}"
            c2 = f"{tid}_{cond}_q2__{arm}"
            if specs_by_cell[c1]["mask_sha256"] != specs_by_cell[c2]["mask_sha256"]:
                raise ValueError(f"q1/q2 mask_sha256 mismatch on ({tid}, {cond}, {arm})!")
    return specs_by_cell


def run_phase2c1_eval(
    *,
    data_root: Path,
    model_dir: Path,
    protocol_path: Path,
    out_dir: Path,
    device: str = "cuda",
    dtype_str: str = "bfloat16",
    attn_impl: str = "sdpa",
    max_new_tokens: int = 4096,
    prefill_chunk: int = 4096,
    resume: bool = False,
    authorized_limit_usd: float | None = 0.90,
    rate_per_hr: float = 0.73,
    export_buffer_seconds: float = 180.0,
    shutdown_buffer_seconds: float = 60.0,
    initial_elapsed_pod_seconds: float = 0.0,
    unposted_charges_usd: float = 0.0,
    default_probe_seconds: float = 6.5,
    pilot_report: Path | None = None,
    addendum_path: Path | None = None,
    stage: str = "all",
    table_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    if stage not in ("all", "stage1", "stage2"):
        raise ValueError(f"Unsupported stage: {stage!r}; expected all, stage1, or stage2")
    if table_id is not None and stage != "stage2":
        raise ValueError("--table-id is only valid with --stage stage2")
    if addendum_path is not None and not addendum_path.is_file():
        raise FileNotFoundError(f"Reconciliation addendum not found: {addendum_path}")
    if not dry_run and device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Frozen Phase 2C-1 protocol must exist before scoring: {protocol_path}")

    verified_hashes = verify_phase2b1_data_hashes(data_root)
    dataset_dir = data_root / "dev_64k"
    items, prompts, ds_meta = load_phase2b_dataset(dataset_dir)
    items_by_id = {it["item_id"]: it for it in items}
    stage1_sched, stage2_sched = build_phase2c1_schedule(items)

    s1_flat_ids = [it["item_id"] for _, grp in stage1_sched for it in grp]
    s2_flat_cells = [c for _, grp in stage2_sched for c in grp]
    s2_flat_ids = [c["cell_id"] for c in s2_flat_cells]
    cells_by_id = {c["cell_id"]: c for c in s2_flat_cells}

    ckpt = checkpoint_manifest_hashes(model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_FP:
        raise ValueError(f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']}")

    # Precompute and verify all 40 dev masks (12 dev query-pair masked checks) + 3 timing query-pair checks = 15 pairs!
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    mask_specs = _precompute_and_verify_all_masks(
        tokenizer=tok, items=items, prompts=prompts, stage2_sched=stage2_sched
    )
    # Also verify all 3 timing_64k paired masks (12 dev + 3 timing = 15 total paired mask checks)
    t_items, t_prompts, _ = load_phase2b_dataset(data_root / "timing_64k")
    t_by_cq = {(it["condition"], it["query_tag"]): it for it in t_items}
    t_mid560_p = t_prompts[t_by_cq[("mid_560", "q1")]["item_id"]]
    timing_mask_hashes: dict[str, str] = {}
    for cond, arm in (
        ("mid_1118", "mask_all_1118"),
        ("mid_1118", "mask_558_keep_560"),
        ("mid_structured", "mask_all_1118"),
    ):
        hs = {}
        for q in ("q1", "q2"):
            it_t = t_by_cq[(cond, q)]
            rend_t = tok.apply_chat_template(
                [{"role": "user", "content": t_prompts[it_t["item_id"]]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            sp_t = build_phase2c_line_mask_spec(
                tokenizer=tok, rendered_prompt=rend_t, item_meta=it_t, arm=arm,
                mid560_prompt_text=t_mid560_p if arm == "mask_558_keep_560" else None,
            )
            hs[q] = sp_t["mask_sha256"]
        if hs["q1"] != hs["q2"]:
            raise ValueError(f"Timing q1/q2 mask_sha256 mismatch on ({cond}, {arm})")
        timing_mask_hashes[f"{cond}__{arm}"] = hs["q1"]

    mask_sha_by_cell = {
        cid: (None if cells_by_id[cid]["arm"] == "baseline_unhooked" else mask_specs[cid]["mask_sha256"])
        for cid in s2_flat_ids
    }
    mask_manifest_sha = sha256_json(
        [
            {
                "cell_id": cid,
                "arm": cells_by_id[cid]["arm"],
                "n_masked_lines": mask_specs[cid]["n_masked_lines"],
                "n_masked_tokens": mask_specs[cid]["n_masked_tokens"],
                "mask_sha256": mask_sha_by_cell[cid],
            }
            for cid in s2_flat_ids
        ]
    )

    # Load Phase 2B.1 saved per-item output lengths (47,410 tokens across 40 cells) for full-output budget gate
    p2b1_csv = ROOT / "reports/retrieval_v3/phase2b1/phase2b1_items.csv"
    saved_out_lens = load_phase2b1_saved_output_lengths(p2b1_csv) if p2b1_csv.is_file() else {
        c["item_id"]: (1250 if c["condition"] == "mid_1118" else 1089) for c in s2_flat_cells
    }
    total_proj_out_tokens = sum(saved_out_lens[c["item_id"]] for c in s2_flat_cells)

    exec_id_full = execution_identity(ROOT, entrypoint=Path(__file__), device=device)
    worker_host = exec_id_full.get("host")
    # Exclude ephemeral container hostname from canonical binding hash so sharded Modal workers share one exact binding
    exec_id_binding = {k: v for k, v in exec_id_full.items() if k != "host"}
    binding = {
        "schema_version": "retrieval_v3_phase2c1_eval_v1",
        "protocol_path": protocol_path.name,
        "protocol_sha256": sha256_file(protocol_path),
        "allocation_audit_sha256": verified_hashes["allocation_audit.json"],
        "items_manifest_sha256": ds_meta["items_manifest_sha256"],
        "prompts_gz_sha256": ds_meta["prompts_gz_sha256"],
        "stage1_schedule_sha256": sha256_json(s1_flat_ids),
        "stage2_schedule_sha256": sha256_json(s2_flat_ids),
        "mask_manifest_sha256": mask_manifest_sha,
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "device": device,
        "dtype": dtype_str,
        "attn_implementation": attn_impl,
        "prefill_chunk_size": int(prefill_chunk),
        "enable_thinking": False,
        "temperature": 0.6,
        "top_p": 0.95,
        "max_new_tokens": int(max_new_tokens),
        "global_layers": list(GLOBAL_LAYERS),
        "stage2_cells": [list(x) for x in PHASE2C1_STAGE2_CELLS],
        "execution_identity": exec_id_binding,
    }
    if addendum_path is not None:
        binding["addendum_path"] = addendum_path.name
        binding["addendum_sha256"] = sha256_file(addendum_path)
    binding_sha = sha256_json(binding)

    if dry_run:
        res = {
            "dry_run": True,
            "stage1_prefills": len(s1_flat_ids),
            "stage2_eval_cells": len(s2_flat_ids),
            "tables": [tid for tid, _ in stage1_sched],
            "paired_mask_checks_verified": {"dev_pairs": 12, "timing_pairs": 3, "total_pairs": 15},
            "dev_masked_pair_hashes": {
                f"{tid}_{cond}__{arm}": mask_sha_by_cell[f"{tid}_{cond}_q1__{arm}"]
                for tid, _ in stage2_sched
                for cond, arm in PHASE2C1_STAGE2_CELLS
                if arm != "baseline_unhooked"
            },
            "timing_masked_pair_hashes": timing_mask_hashes,
            "projected_stage2_output_tokens": total_proj_out_tokens,
            "mask_manifest_sha256": mask_manifest_sha,
            "binding_sha256": binding_sha,
            "protocol_sha256": binding["protocol_sha256"],
            "verified_data_hashes_count": len(verified_hashes),
        }
        print(json.dumps(res, indent=2), flush=True)
        return res

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "run_manifest.json"
    summary_p = out_dir / "summary.json"
    probe_p = raw_dir / "six_layer_probe.jsonl"
    resp_p = raw_dir / "responses.jsonl"
    cand_p = raw_dir / "candidate_scores.jsonl"
    if summary_p.exists():
        raise FileExistsError(f"Refusing to overwrite completed Phase 2C-1 summary: {summary_p}")

    done_probe: dict[str, dict[str, Any]] = {}
    done_gen: dict[str, dict[str, Any]] = {}
    done_cand: dict[str, dict[str, Any]] = {}
    if probe_p.exists() or resp_p.exists() or cand_p.exists():
        if not resume:
            raise FileExistsError(f"Refusing to overwrite existing Phase 2C-1 outputs without --resume: {out_dir}")
        prev_man = json.loads(manifest_p.read_text(encoding="utf-8"))
        if prev_man.get("binding_sha256") != binding_sha:
            raise ValueError("Resume binding mismatch")
        if probe_p.exists():
            for ln in probe_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("provenance_binding_sha256") != binding_sha or r["item_id"] in done_probe:
                        raise ValueError(f"Invalid/duplicate probe row on resume: {r.get('item_id')}")
                    done_probe[r["item_id"]] = r
        if resp_p.exists():
            for ln in resp_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("provenance_binding_sha256") != binding_sha or r["cell_id"] in done_gen:
                        raise ValueError(f"Invalid/duplicate gen row on resume: {r.get('cell_id')}")
                    done_gen[r["cell_id"]] = r
        if cand_p.exists():
            for ln in cand_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("provenance_binding_sha256") != binding_sha or r["cell_id"] in done_cand:
                        raise ValueError(f"Invalid/duplicate cand row on resume: {r.get('cell_id')}")
                    done_cand[r["cell_id"]] = r
    else:
        write_new_json(
            manifest_p,
            {
                "schema_version": "retrieval_v3_phase2c1_manifest_v1",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "binding_sha256": binding_sha,
                "binding": binding,
                "worker_host": worker_host,
                "shard_stage": stage,
                "shard_table_id": table_id,
                "suppress_live_scores": True,
                "stage1_items": s1_flat_ids,
                "stage2_cells": s2_flat_ids,
                "mask_summary": {
                    cid: {
                        "arm": cells_by_id[cid]["arm"],
                        "n_masked_lines": mask_specs[cid]["n_masked_lines"],
                        "n_masked_tokens": mask_specs[cid]["n_masked_tokens"],
                        "mask_sha256": mask_sha_by_cell[cid],
                    }
                    for cid in s2_flat_ids
                },
            },
        )

    active_s1_sched = stage1_sched if stage in ("all", "stage1") else []
    if stage in ("all", "stage2"):
        if table_id is not None:
            active_s2_sched = [(t, g) for t, g in stage2_sched if t == table_id]
            if not active_s2_sched:
                raise ValueError(f"Unknown table_id: {table_id!r}")
        else:
            active_s2_sched = stage2_sched
    else:
        active_s2_sched = []

    pending_s1 = [it["item_id"] for _, grp in active_s1_sched for it in grp if it["item_id"] not in done_probe]
    pending_s2 = [c["cell_id"] for _, grp in active_s2_sched for c in grp if c["cell_id"] not in done_gen or c["cell_id"] not in done_cand]
    print(
        f"[phase2c1_eval] stage={stage} table={table_id or 'all'} "
        f"s1_done={len(done_probe)}/32 s2_gen={len(done_gen)}/40 s2_cand={len(done_cand)}/40 "
        f"device={device} cap={max_new_tokens} limit_usd={authorized_limit_usd}",
        flush=True,
    )

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    runner = (
        Lfm3LocalRunner(model_dir, device=device, dtype=dtype_map[dtype_str], attn_implementation=attn_impl)
        if (pending_s1 or pending_s2)
        else None
    )

    pilot_speeds: dict[str, float] = {}
    if pilot_report is not None:
        if not pilot_report.is_file():
            raise FileNotFoundError(f"Pilot report not found: {pilot_report}")
        pilot_speeds = dict((json.loads(pilot_report.read_text(encoding="utf-8"))).get("measured_speed") or {})

    t0_all = time.perf_counter()
    budget_stopped = False
    budget_log: list[dict[str, Any]] = []

    def _check_gate(stage_lbl: str, tid: str) -> bool:
        if authorized_limit_usd is None or authorized_limit_usd <= 0:
            return True
        live_up = query_live_pod_uptime_seconds()
        elapsed_pod = live_up if live_up is not None else (initial_elapsed_pod_seconds + (time.perf_counter() - t0_all))
        rem_p = sum(1 for iid in s1_flat_ids if iid not in done_probe)
        rem_cells = [c for c in s2_flat_cells if c["cell_id"] not in done_gen or c["cell_id"] not in done_cand]
        init_p = float(pilot_speeds.get("mean_six_layer_probe_seconds", default_probe_seconds))
        obs_p = (sum(r["probe_seconds"] for r in done_probe.values()) / len(done_probe)) if done_probe else init_p

        # Derive observed or pilot-measured prefill/decode/cand rates separately for baseline vs masked
        b_done = [done_gen[k] for k in done_gen if cells_by_id[k]["arm"] == "baseline_unhooked" and k in done_cand]
        m_done = [done_gen[k] for k in done_gen if cells_by_id[k]["arm"] != "baseline_unhooked" and k in done_cand]
        b_pre = (sum(r["prefill_seconds"] for r in b_done) / len(b_done)) if b_done else float(pilot_speeds.get("baseline_prefill_seconds", 4.8))
        b_dec = (sum(r["decode_seconds"] for r in b_done) / max(1, sum(r["output_tokens"] for r in b_done))) if b_done else float(pilot_speeds.get("baseline_decode_s_per_tok", 1.0 / 35.0))
        b_cand = (sum(done_cand[r["cell_id"]]["total_cand_seconds"] for r in b_done) / len(b_done)) if b_done else float(pilot_speeds.get("baseline_cand_seconds", 4.9))
        m_pre = (sum(r["prefill_seconds"] for r in m_done) / len(m_done)) if m_done else float(pilot_speeds.get("masked_prefill_seconds", 5.2))
        m_dec = (sum(r["decode_seconds"] for r in m_done) / max(1, sum(r["output_tokens"] for r in m_done))) if m_done else float(pilot_speeds.get("masked_decode_s_per_tok", 1.0 / 33.0))
        m_cand = (sum(done_cand[r["cell_id"]]["total_cand_seconds"] for r in m_done) / len(m_done)) if m_done else float(pilot_speeds.get("masked_cand_seconds", 5.2))

        # Update per-item output proxy if observed average exceeds historical Phase 2B.1 average
        eff_out_lens = dict(saved_out_lens)
        if done_gen:
            obs_mean_out = sum(r["output_tokens"] for r in done_gen.values()) / len(done_gen)
            hist_mean_done = sum(saved_out_lens[cells_by_id[k]["item_id"]] for k in done_gen) / len(done_gen)
            if obs_mean_out > hist_mean_done and hist_mean_done > 0:
                scale = obs_mean_out / hist_mean_done
                eff_out_lens = {k: min(int(max_new_tokens), int(round(v * scale))) for k, v in saved_out_lens.items()}

        gate = project_phase2c1_budget(
            remaining_probe_count=rem_p,
            remaining_cells=rem_cells,
            saved_output_tokens_by_item=eff_out_lens,
            probe_seconds_per_prompt=obs_p,
            baseline_prefill_s=b_pre,
            baseline_decode_s_per_tok=b_dec,
            baseline_cand_s=b_cand,
            masked_prefill_s=m_pre,
            masked_decode_s_per_tok=m_dec,
            masked_cand_s=m_cand,
            elapsed_pod_seconds=elapsed_pod,
            rate_per_hr=rate_per_hr,
            authorized_limit_usd=authorized_limit_usd,
            export_buffer_seconds=export_buffer_seconds,
            shutdown_buffer_seconds=shutdown_buffer_seconds,
            unposted_charges_usd=unposted_charges_usd,
        )
        budget_log.append({"stage": stage_lbl, "table_id": tid, **gate})
        print(
            f"[BUDGET GATE] {stage_lbl} before {tid}: elapsed={gate['elapsed_pod_seconds']:.0f}s "
            f"(${gate['elapsed_usd']:.3f}) rem=({rem_p}p,{len(rem_cells)}c,{gate['projected_output_tokens']}tok) "
            f"proj_25pct=${gate['projected_total_usd']:.3f}/${gate['authorized_limit_usd']:.2f} "
            f"allowed={gate['allowed']}",
            flush=True,
        )
        return bool(gate["allowed"])

    # --- STAGE 1: Read-Only Six-Layer Prefills ---
    if active_s1_sched:
        with probe_p.open("a", encoding="utf-8") as pf:
            for tid, grp in active_s1_sched:
                rem = [it for it in grp if it["item_id"] not in done_probe]
                if not rem:
                    continue
                if not _check_gate("stage1_probe", tid):
                    budget_stopped = True
                    break
                for it in rem:
                    assert runner is not None
                    iid = it["item_id"]
                    rendered, _ = runner.render_prompt(prompts[iid], enable_thinking=False)
                    lay = build_phase2b1_all_record_layout(tokenizer=runner.tokenizer, rendered_prompt=rendered, item_meta=it)
                    p_ids_list = runner.tokenizer.encode(rendered, add_special_tokens=False)
                    if len(p_ids_list) != int(it["spans"]["input_tokens"]):
                        raise RuntimeError(f"Token mismatch on probe {iid}")
                    p_ids = torch.tensor([p_ids_list], device=device, dtype=torch.long)
                    q_pos, e_pos = int(lay["last_question_pos"]), int(lay["last_prompt_pos"])

                    tp0 = time.perf_counter()
                    with phase2c_six_layer_probe_context(
                        runner.model, capture_positions=[q_pos, e_pos], layout=lay, target_layers=GLOBAL_LAYERS
                    ) as st:
                        pkv, _ = chunked_prefill_with_cache(runner.model, p_ids, prefill_chunk_size=int(prefill_chunk))
                    if device == "cuda":
                        torch.cuda.synchronize()
                    probe_s = time.perf_counter() - tp0
                    del pkv, p_ids
                    _clear_dev(device)

                    by_layer_sum: dict[str, Any] = {}
                    by_layer_all_heads: dict[str, Any] = {}
                    for l_idx in GLOBAL_LAYERS:
                        t_lq = st["telemetry"][l_idx][q_pos]
                        t_lp = st["telemetry"][l_idx][e_pos]
                        by_layer_sum[str(l_idx)] = {
                            "last_question": summarize_phase2c_layer_heads(t_lq, include_historical_l14_heads=(l_idx == 14)),
                            "last_prompt": summarize_phase2c_layer_heads(t_lp, include_historical_l14_heads=(l_idx == 14)),
                        }
                        by_layer_all_heads[str(l_idx)] = {"last_question": t_lq, "last_prompt": t_lp}

                    row_p = {
                        "item_id": iid,
                        "table_id": it["table_id"],
                        "table_index": int(it["table_index"]),
                        "condition": it["condition"],
                        "query_tag": it["query_tag"],
                        "device": device,
                        "n_records": lay["n_records"],
                        "n_competitor_records": lay["n_competitor_records"],
                        "last_question_pos": q_pos,
                        "last_prompt_pos": e_pos,
                        "probe_seconds": round(probe_s, 4),
                        "prompt_sha256": it["prompt_sha256"],
                        "provenance_binding_sha256": binding_sha,
                        "by_layer_summary": by_layer_sum,
                        "by_layer_all_heads": by_layer_all_heads,
                    }
                    pf.write(json.dumps(row_p, ensure_ascii=False) + "\n")
                    pf.flush()
                    done_probe[iid] = row_p
                    print(f"[S1 PROBE {len(done_probe):2d}/32] {iid} | recs={lay['n_records']:4d} t={probe_s:.2f}s", flush=True)

    # --- STAGE 2: Contemporaneous Paired Generations + Candidate Pairs ---
    if not budget_stopped and active_s2_sched:
        with resp_p.open("a", encoding="utf-8") as rf, cand_p.open("a", encoding="utf-8") as cf:
            for tid, grp in active_s2_sched:
                rem = [c for c in grp if c["cell_id"] not in done_gen or c["cell_id"] not in done_cand]
                if not rem:
                    continue
                if not _check_gate("stage2_eval", tid):
                    budget_stopped = True
                    break
                for cell in rem:
                    assert runner is not None
                    cid = cell["cell_id"]
                    it = cell["item_meta"]
                    iid = it["item_id"]
                    arm = cell["arm"]
                    spec = mask_specs[cid]
                    q_start = int(spec["question_start"])
                    rendered, _ = runner.render_prompt(prompts[iid], enable_thinking=False)
                    p_ids_list = runner.tokenizer.encode(rendered, add_special_tokens=False)
                    n_in = len(p_ids_list)
                    if n_in != int(it["spans"]["input_tokens"]):
                        raise RuntimeError(f"Token mismatch on {cid}")

                    if cid not in done_gen:
                        _clear_dev(device)
                        if arm == "baseline_unhooked":
                            hook_counts: dict[str, int] = {}
                            out = runner.generate_one(
                                rendered,
                                max_new_tokens=int(max_new_tokens),
                                do_sample=True,
                                temperature=0.6,
                                top_p=0.95,
                                seed=int(cell["sampling_seed"]),
                                prefill_chunk_size=int(prefill_chunk),
                            )
                        else:
                            with phase2c_query_kv_mask_context(
                                runner.model,
                                masked_key_indices=spec["masked_token_indices"],
                                start_query_pos=q_start,
                                target_layers=GLOBAL_LAYERS,
                            ) as st_g:
                                out = runner.generate_one(
                                    rendered,
                                    max_new_tokens=int(max_new_tokens),
                                    do_sample=True,
                                    temperature=0.6,
                                    top_p=0.95,
                                    seed=int(cell["sampling_seed"]),
                                    prefill_chunk_size=int(prefill_chunk),
                                )
                            hook_counts = {str(k): int(v) for k, v in st_g["call_counts"].items()}

                        row_g = {
                            "cell_id": cid,
                            "item_id": iid,
                            "table_id": it["table_id"],
                            "table_index": int(it["table_index"]),
                            "condition": it["condition"],
                            "arm": arm,
                            "query_tag": it["query_tag"],
                            "input_tokens": int(out["input_tokens"]),
                            "question_start": q_start,
                            "n_masked_lines": int(spec["n_masked_lines"]),
                            "n_masked_tokens": int(spec["n_masked_tokens"]),
                            "mask_sha256": mask_sha_by_cell[cid],
                            "max_new_tokens": int(max_new_tokens),
                            "output_tokens": int(out["output_tokens"]),
                            "generated_token_ids": [int(x) for x in out["generated_token_ids"]],
                            "raw_generation": out["raw_generation"],
                            "stop_reason": out["stop_reason"],
                            "hit_cap": bool(out["hit_cap"]),
                            "seed_used": int(cell["sampling_seed"]),
                            "device": device,
                            "prompt_sha256": it["prompt_sha256"],
                            "provenance_binding_sha256": binding_sha,
                            "hook_call_counts": hook_counts,
                            "prefill_seconds": round(float(out["prefill_seconds"]), 4),
                            "ttft_seconds": round(float(out["ttft_seconds"]), 4),
                            "decode_seconds": round(float(out["decode_seconds"]), 4),
                            "decode_tok_per_s": round(float(out["decode_tok_per_s"]), 3),
                            "total_seconds": round(float(out["total_seconds"]), 4),
                            "memory_measurements": out["memory_measurements"],
                        }
                        rf.write(json.dumps(row_g, ensure_ascii=False) + "\n")
                        rf.flush()
                        done_gen[cid] = row_g
                        _clear_dev(device)

                    if cid not in done_cand:
                        _clear_dev(device)
                        p_ids = torch.tensor([p_ids_list], device=device, dtype=torch.long)
                        order = list(cell["candidate_score_order"])
                        seq_map = {
                            "v1": [int(x) for x in it["value1_token_ids"]],
                            "v2": [int(x) for x in it["value2_token_ids"]],
                        }
                        t_c0 = time.perf_counter()
                        ctx_c = (
                            phase2c_query_kv_mask_context(
                                runner.model,
                                masked_key_indices=spec["masked_token_indices"],
                                start_query_pos=q_start,
                                target_layers=GLOBAL_LAYERS,
                            )
                            if arm != "baseline_unhooked"
                            else _null_ctx()
                        )
                        with ctx_c:
                            pkv, last_logits = chunked_prefill_with_cache(
                                runner.model, p_ids, prefill_chunk_size=int(prefill_chunk)
                            )
                            if device == "cuda":
                                torch.cuda.synchronize()
                            pre_c_s = time.perf_counter() - t_c0
                            t_s0 = time.perf_counter()
                            sc = score_candidates_from_preserved_cache(
                                model=runner.model,
                                past_kv=pkv,
                                last_logits=last_logits,
                                prompt_len=n_in,
                                candidate_token_seqs=[(lbl, seq_map[lbl]) for lbl in order],
                                device=device,
                            )
                        if device == "cuda":
                            torch.cuda.synchronize()
                            cand_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                            cand_resv = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
                        else:
                            cand_alloc = cand_resv = None
                        sc_s = time.perf_counter() - t_s0
                        del pkv, last_logits, p_ids
                        _clear_dev(device)

                        pgaps = compute_candidate_prefix_gaps(
                            v1_token_logps=sc["v1"]["token_logps"], v2_token_logps=sc["v2"]["token_logps"]
                        )
                        row_c = {
                            "cell_id": cid,
                            "item_id": iid,
                            "table_id": it["table_id"],
                            "table_index": int(it["table_index"]),
                            "condition": it["condition"],
                            "arm": arm,
                            "query_tag": it["query_tag"],
                            "candidate_score_order": order,
                            "mask_sha256": mask_sha_by_cell[cid],
                            "input_tokens": n_in,
                            "prefill_seconds_cand": round(pre_c_s, 4),
                            "score_seconds_cand": round(sc_s, 4),
                            "total_cand_seconds": round(pre_c_s + sc_s, 4),
                            "cuda_peak_allocated_mb": cand_alloc,
                            "cuda_peak_reserved_mb": cand_resv,
                            "v1": sc["v1"],
                            "v2": sc["v2"],
                            "prefix_gaps": pgaps,
                            "device": device,
                            "prompt_sha256": it["prompt_sha256"],
                            "provenance_binding_sha256": binding_sha,
                        }
                        cf.write(json.dumps(row_c, ensure_ascii=False) + "\n")
                        cf.flush()
                        done_cand[cid] = row_c

                    rg = done_gen[cid]
                    rc = done_cand[cid]
                    # STRICTLY OPERATIONAL LOGGING ONLY (zero scores or D_k printed!)
                    print(
                        f"[S2 {len(done_gen):2d}/40] {cid:52s} | out={rg['output_tokens']:4d} cap={int(rg['hit_cap'])} "
                        f"gen={rg['total_seconds']:5.1f}s cand={rc['total_cand_seconds']:4.1f}s",
                        flush=True,
                    )

    if budget_stopped:
        (out_dir / "incomplete_budget_stop.json").write_text(
            json.dumps(
                {
                    "status": "incomplete_budget_cutoff",
                    "completed_probes": len(done_probe),
                    "completed_gen": len(done_gen),
                    "completed_cand": len(done_cand),
                    "budget_log": budget_log,
                    "stopped_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise SystemExit(2)

    if stage != "all":
        shard_info: dict[str, Any] = {
            "shard_completed": True,
            "stage": stage,
            "table_id": table_id,
            "binding_sha256": binding_sha,
            "worker_host": worker_host,
        }
        if stage == "stage1":
            p_rows = [json.loads(l) for l in probe_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            verify_phase2c1_probe_rows(
                probe_rows=p_rows,
                items_by_id=items_by_id,
                expected_schedule_ids=s1_flat_ids,
                expected_binding_sha=binding_sha,
                expected_device=device,
            )
            shard_info["n_stage1_probes"] = len(p_rows)
            shard_info["six_layer_probe_jsonl_sha256"] = sha256_file(probe_p)
            shard_info["total_probe_seconds"] = round(sum(r["probe_seconds"] for r in p_rows), 2)
        else:
            exp_ids = [c["cell_id"] for _, grp in active_s2_sched for c in grp]
            g_rows = [json.loads(l) for l in resp_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            c_rows = [json.loads(l) for l in cand_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            verify_phase2c1_eval_rows(
                gen_rows=g_rows,
                cand_rows=c_rows,
                cells_by_id=cells_by_id,
                expected_cell_ids=exp_ids,
                expected_mask_sha_by_cell=mask_sha_by_cell,
                expected_binding_sha=binding_sha,
                expected_device=device,
                expected_cap=max_new_tokens,
            )
            shard_info["n_stage2_cells"] = len(g_rows)
            shard_info["responses_jsonl_sha256"] = sha256_file(resp_p)
            shard_info["candidate_scores_jsonl_sha256"] = sha256_file(cand_p)
            shard_info["total_output_tokens"] = sum(int(r["output_tokens"]) for r in g_rows)
            shard_info["total_generation_seconds"] = round(sum(float(r["total_seconds"]) for r in g_rows), 2)
            shard_info["total_candidate_seconds"] = round(sum(float(r["total_cand_seconds"]) for r in c_rows), 2)
        write_new_json(out_dir / "shard_summary.json", shard_info)
        print(json.dumps(shard_info, indent=2), flush=True)
        return shard_info

    probe_rows = [json.loads(l) for l in probe_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    gen_rows = [json.loads(l) for l in resp_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    cand_rows = [json.loads(l) for l in cand_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    verify_phase2c1_probe_rows(
        probe_rows=probe_rows,
        items_by_id=items_by_id,
        expected_schedule_ids=s1_flat_ids,
        expected_binding_sha=binding_sha,
        expected_device=device,
    )
    verify_phase2c1_eval_rows(
        gen_rows=gen_rows,
        cand_rows=cand_rows,
        cells_by_id=cells_by_id,
        expected_cell_ids=s2_flat_ids,
        expected_mask_sha_by_cell=mask_sha_by_cell,
        expected_binding_sha=binding_sha,
        expected_device=device,
        expected_cap=max_new_tokens,
    )

    ops_by_cell: dict[str, Any] = {}
    for cond, arm in PHASE2C1_STAGE2_CELLS:
        lbl = f"{cond}__{arm}"
        sub_g = [r for r in gen_rows if r["condition"] == cond and r["arm"] == arm]
        sub_c = [r for r in cand_rows if r["condition"] == cond and r["arm"] == arm]
        outs = sorted(r["output_tokens"] for r in sub_g)
        allocs = [
            r["memory_measurements"]["cuda_peak_allocated_mb"]
            for r in sub_g
            if (r.get("memory_measurements") or {}).get("cuda_peak_allocated_mb") is not None
        ]
        resvs = [
            r["memory_measurements"]["cuda_peak_reserved_mb"]
            for r in sub_g
            if (r.get("memory_measurements") or {}).get("cuda_peak_reserved_mb") is not None
        ]
        ops_by_cell[lbl] = {
            "n_prompts": len(sub_g),
            "cap_hits": sum(1 for r in sub_g if r["hit_cap"]),
            "mean_output_tokens": round(sum(outs) / len(outs), 1),
            "median_output_tokens": round(0.5 * (outs[len(outs) // 2 - 1] + outs[len(outs) // 2]), 1),
            "mean_gen_seconds": round(sum(r["total_seconds"] for r in sub_g) / len(sub_g), 2),
            "mean_cand_seconds": round(sum(r["total_cand_seconds"] for r in sub_c) / len(sub_c), 2),
            "peak_cuda_allocated_mb": round(max(allocs), 1) if allocs else None,
            "peak_cuda_reserved_mb": round(max(resvs), 1) if resvs else None,
        }

    summary = {
        "schema_version": "retrieval_v3_phase2c1_operational_summary_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "binding_sha256": binding_sha,
        "binding": binding,
        "n_stage1_probes": len(probe_rows),
        "n_stage2_cells": len(gen_rows),
        "six_layer_probe_jsonl_sha256": sha256_file(probe_p),
        "responses_jsonl_sha256": sha256_file(resp_p),
        "candidate_scores_jsonl_sha256": sha256_file(cand_p),
        "operational_by_cell": ops_by_cell,
        "total_probe_seconds": round(sum(r["probe_seconds"] for r in probe_rows), 2),
        "total_generation_seconds": round(sum(r["total_seconds"] for r in gen_rows), 2),
        "total_candidate_seconds": round(sum(r["total_cand_seconds"] for r in cand_rows), 2),
        "budget_log": budget_log,
        "note": "Operational summary only (scores, candidate gaps, and layer telemetry analyzed strictly offline).",
    }
    write_new_json(summary_p, summary)
    print(json.dumps({"completed": True, "n_probes": len(probe_rows), "n_cells": len(gen_rows), "ops_by_cell": ops_by_cell}, indent=2), flush=True)
    return summary


def assemble_and_verify_phase2c1_shards(
    *,
    data_root: Path,
    stage1_shard_dir: Path,
    stage2_table_shard_dirs: list[Path],
    dest_dir: Path,
    expected_protocol_sha256: str,
    expected_addendum_sha256: str | None = None,
    expected_device: str = "cuda",
    expected_cap: int = 4096,
    modal_cost_receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Assemble Stage-1 (`32` probes) and four Stage-2 per-table shards (`4 x 10 = 40` cells) into
    a single verified, immutable Phase 2C-1 run directory (`run_manifest.json`, `summary.json`,
    and `raw/{six_layer_probe,responses,candidate_scores}.jsonl`).
    Supports both single-binding runs and addendum-amended runs where Stage 1 keeps its original
    frozen protocol binding (`stage1_binding_sha256`) and all four Stage-2 shards share one
    addendum-bound binding (`stage2_binding_sha256`, carrying both `protocol_sha256` and `addendum_sha256`).
    """
    if (dest_dir / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite completed assembled summary: {dest_dir / 'summary.json'}")
    items, _, _ = load_phase2b_dataset(data_root / "dev_64k")
    items_by_id = {it["item_id"]: it for it in items}
    stage1_sched, stage2_sched = build_phase2c1_schedule(items)
    s1_ids = [it["item_id"] for _, grp in stage1_sched for it in grp]
    s2_cells = [c for _, grp in stage2_sched for c in grp]
    s2_ids = [c["cell_id"] for c in s2_cells]
    cells_by_id = {c["cell_id"]: c for c in s2_cells}

    s1_man = json.loads((stage1_shard_dir / "run_manifest.json").read_text(encoding="utf-8"))
    s1_binding_sha = s1_man["binding_sha256"]
    s1_binding = s1_man["binding"]
    if s1_binding.get("protocol_sha256") != expected_protocol_sha256:
        raise ValueError(f"Stage-1 protocol_sha256 mismatch: {s1_binding.get('protocol_sha256')} != {expected_protocol_sha256}")
    if s1_binding.get("device") != expected_device:
        raise ValueError(f"Stage-1 device mismatch: {s1_binding.get('device')} != {expected_device}")

    worker_hosts: dict[str, str | None] = {"stage1": s1_man.get("worker_host")}
    probe_rows = [
        json.loads(l)
        for l in (stage1_shard_dir / "raw/six_layer_probe.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    gen_rows: list[dict[str, Any]] = []
    cand_rows: list[dict[str, Any]] = []
    s2_binding_sha: str | None = None
    s2_binding: dict[str, Any] | None = None
    for t_dir in stage2_table_shard_dirs:
        t_man = json.loads((t_dir / "run_manifest.json").read_text(encoding="utf-8"))
        t_bsha = t_man["binding_sha256"]
        t_bind = t_man["binding"]
        if t_bind.get("protocol_sha256") != expected_protocol_sha256:
            raise ValueError(f"Stage-2 protocol_sha256 mismatch on {t_dir.name}")
        if expected_addendum_sha256 is not None:
            if t_bind.get("addendum_sha256") != expected_addendum_sha256:
                raise ValueError(
                    f"Stage-2 addendum_sha256 mismatch on {t_dir.name}: "
                    f"{t_bind.get('addendum_sha256')} != {expected_addendum_sha256}"
                )
        else:
            if t_bsha != s1_binding_sha:
                raise ValueError(f"Shard binding_sha256 mismatch on {t_dir.name}: {t_bsha} != {s1_binding_sha}")
        if s2_binding_sha is None:
            s2_binding_sha = t_bsha
            s2_binding = t_bind
        elif t_bsha != s2_binding_sha:
            raise ValueError(f"Inconsistent Stage-2 binding_sha256 across shards on {t_dir.name}: {t_bsha} != {s2_binding_sha}")
        worker_hosts[t_dir.name] = t_man.get("worker_host")
        gen_rows.extend(
            json.loads(l)
            for l in (t_dir / "raw/responses.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
        cand_rows.extend(
            json.loads(l)
            for l in (t_dir / "raw/candidate_scores.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    assert s2_binding_sha is not None and s2_binding is not None

    mask_sha_by_cell = {cid: s1_man["mask_summary"][cid]["mask_sha256"] for cid in s2_ids}
    verify_phase2c1_probe_rows(
        probe_rows=probe_rows,
        items_by_id=items_by_id,
        expected_schedule_ids=s1_ids,
        expected_binding_sha=s1_binding_sha,
        expected_device=expected_device,
    )
    verify_phase2c1_eval_rows(
        gen_rows=gen_rows,
        cand_rows=cand_rows,
        cells_by_id=cells_by_id,
        expected_cell_ids=s2_ids,
        expected_mask_sha_by_cell=mask_sha_by_cell,
        expected_binding_sha=s2_binding_sha,
        expected_device=expected_device,
        expected_cap=expected_cap,
    )

    raw_dir = dest_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    probe_p = raw_dir / "six_layer_probe.jsonl"
    resp_p = raw_dir / "responses.jsonl"
    cand_p = raw_dir / "candidate_scores.jsonl"
    probe_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in probe_rows), encoding="utf-8")
    resp_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gen_rows), encoding="utf-8")
    cand_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cand_rows), encoding="utf-8")

    man_out = {
        **s1_man,
        "assembled_at_utc": datetime.now(timezone.utc).isoformat(),
        "binding_sha256": s2_binding_sha,
        "binding": s2_binding,
        "stage1_binding_sha256": s1_binding_sha,
        "stage1_binding": s1_binding,
        "stage2_binding_sha256": s2_binding_sha,
        "stage2_binding": s2_binding,
        "shard_stage": "all_assembled",
        "shard_table_id": None,
        "worker_hosts": worker_hosts,
    }
    write_new_json(dest_dir / "run_manifest.json", man_out)

    ops_by_cell: dict[str, Any] = {}
    for cond, arm in PHASE2C1_STAGE2_CELLS:
        lbl = f"{cond}__{arm}"
        sub_g = [r for r in gen_rows if r["condition"] == cond and r["arm"] == arm]
        sub_c = [r for r in cand_rows if r["condition"] == cond and r["arm"] == arm]
        outs = sorted(r["output_tokens"] for r in sub_g)
        allocs = [
            r["memory_measurements"]["cuda_peak_allocated_mb"]
            for r in sub_g
            if (r.get("memory_measurements") or {}).get("cuda_peak_allocated_mb") is not None
        ]
        resvs = [
            r["memory_measurements"]["cuda_peak_reserved_mb"]
            for r in sub_g
            if (r.get("memory_measurements") or {}).get("cuda_peak_reserved_mb") is not None
        ]
        ops_by_cell[lbl] = {
            "n_prompts": len(sub_g),
            "cap_hits": sum(1 for r in sub_g if r["hit_cap"]),
            "mean_output_tokens": round(sum(outs) / len(outs), 1),
            "median_output_tokens": round(0.5 * (outs[len(outs) // 2 - 1] + outs[len(outs) // 2]), 1),
            "mean_gen_seconds": round(sum(r["total_seconds"] for r in sub_g) / len(sub_g), 2),
            "mean_cand_seconds": round(sum(r["total_cand_seconds"] for r in sub_c) / len(sub_c), 2),
            "peak_cuda_allocated_mb": round(max(allocs), 1) if allocs else None,
            "peak_cuda_reserved_mb": round(max(resvs), 1) if resvs else None,
        }

    summary = {
        "schema_version": "retrieval_v3_phase2c1_operational_summary_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "binding_sha256": s2_binding_sha,
        "binding": s2_binding,
        "stage1_binding_sha256": s1_binding_sha,
        "stage2_binding_sha256": s2_binding_sha,
        "worker_hosts": worker_hosts,
        "n_stage1_probes": len(probe_rows),
        "n_stage2_cells": len(gen_rows),
        "six_layer_probe_jsonl_sha256": sha256_file(probe_p),
        "responses_jsonl_sha256": sha256_file(resp_p),
        "candidate_scores_jsonl_sha256": sha256_file(cand_p),
        "operational_by_cell": ops_by_cell,
        "total_probe_seconds": round(sum(r["probe_seconds"] for r in probe_rows), 2),
        "total_generation_seconds": round(sum(r["total_seconds"] for r in gen_rows), 2),
        "total_candidate_seconds": round(sum(r["total_cand_seconds"] for r in cand_rows), 2),
        "modal_cost_receipts": list(modal_cost_receipts or []),
        "note": "Operational summary only (scores, candidate gaps, and layer telemetry analyzed strictly offline).",
    }
    write_new_json(dest_dir / "summary.json", summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2C-1 reduced-scope runner (32 probes + 40 paired eval cells).")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/retrieval_v3/phase2b1")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--protocol", type=Path, default=ROOT / "protocols/retrieval_v3_phase2c1.md")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--attn-impl", type=str, default="sdpa")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--authorized-limit-usd", type=float, default=0.90)
    p.add_argument("--rate-per-hr", type=float, default=0.73)
    p.add_argument("--export-buffer-seconds", type=float, default=180.0)
    p.add_argument("--shutdown-buffer-seconds", type=float, default=60.0)
    p.add_argument("--initial-elapsed-pod-seconds", type=float, default=0.0)
    p.add_argument("--unposted-charges-usd", type=float, default=0.0)
    p.add_argument("--default-probe-seconds", type=float, default=6.5)
    p.add_argument("--pilot-report", type=Path, default=None)
    p.add_argument("--addendum", type=Path, default=None)
    p.add_argument("--stage", type=str, default="all", choices=("all", "stage1", "stage2"))
    p.add_argument("--table-id", type=str, default=None)
    p.add_argument("--assemble-shards", action="store_true")
    p.add_argument("--shards-root", type=Path, default=None)
    p.add_argument("--modal-receipts-json", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    add_p = None if args.addendum is None else (args.addendum if args.addendum.is_absolute() else (ROOT / args.addendum))

    if args.assemble_shards:
        if args.shards_root is None:
            raise ValueError("--shards-root is required with --assemble-shards")
        proto_p = args.protocol if args.protocol.is_absolute() else (ROOT / args.protocol)
        sh_root = args.shards_root if args.shards_root.is_absolute() else (ROOT / args.shards_root)
        receipts = None
        if args.modal_receipts_json is not None and args.modal_receipts_json.is_file():
            receipts = json.loads(args.modal_receipts_json.read_text(encoding="utf-8"))
        summary = assemble_and_verify_phase2c1_shards(
            data_root=args.data_root if args.data_root.is_absolute() else (ROOT / args.data_root),
            stage1_shard_dir=sh_root / "stage1_probes",
            stage2_table_shard_dirs=[
                sh_root / f"phase2b1_dev_64k_t00{i}" for i in range(4)
            ],
            dest_dir=args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir),
            expected_protocol_sha256=sha256_file(proto_p),
            expected_addendum_sha256=None if add_p is None else sha256_file(add_p),
            expected_device=args.device,
            expected_cap=args.max_new_tokens,
            modal_cost_receipts=receipts,
        )
        print(
            json.dumps(
                {
                    "assembled_and_verified": True,
                    "stage1_binding_sha256": summary["stage1_binding_sha256"],
                    "stage2_binding_sha256": summary["stage2_binding_sha256"],
                    "n_stage1_probes": summary["n_stage1_probes"],
                    "n_stage2_cells": summary["n_stage2_cells"],
                },
                indent=2,
            ),
            flush=True,
        )
        return

    run_phase2c1_eval(
        data_root=args.data_root if args.data_root.is_absolute() else (ROOT / args.data_root),
        model_dir=args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir),
        protocol_path=args.protocol if args.protocol.is_absolute() else (ROOT / args.protocol),
        out_dir=args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir),
        device=args.device,
        dtype_str=args.dtype,
        attn_impl=args.attn_impl,
        max_new_tokens=args.max_new_tokens,
        prefill_chunk=args.prefill_chunk,
        resume=args.resume,
        authorized_limit_usd=args.authorized_limit_usd,
        rate_per_hr=args.rate_per_hr,
        export_buffer_seconds=args.export_buffer_seconds,
        shutdown_buffer_seconds=args.shutdown_buffer_seconds,
        initial_elapsed_pod_seconds=args.initial_elapsed_pod_seconds,
        unposted_charges_usd=args.unposted_charges_usd,
        default_probe_seconds=args.default_probe_seconds,
        pilot_report=(
            None if args.pilot_report is None else (args.pilot_report if args.pilot_report.is_absolute() else (ROOT / args.pilot_report))
        ),
        addendum_path=add_p,
        stage=args.stage,
        table_id=args.table_id,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()

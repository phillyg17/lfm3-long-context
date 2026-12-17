#!/usr/bin/env python3
"""
Phase 2C-1 Matched Prose Control Runner & Shard Assembler (`todo_retrieval_phase2c1_control.md`):
  - Runs 16 paired free generations + 16 two-candidate evaluations on original Phase 2B.1
    `dev_64k` `mid_0` prose prompts (`seeds 322100..322103`, 4 tables x 2 queries x 2 arms:
    `baseline_unhooked` vs `mask_prose_keep_two`).
  - Never sends dense `mid_1118` prompts to the model; reuses only verified dense blocked
    token indices on the matched `mid_0` prose prompts via pinned Option A (`src/lfm3_lc/phase2c.py`).
  - Supports:
      * `--dry-run` (fully offline: verifies parent §4 hashes, checkpoint fingerprint, full
        10/10 alignment proof, 16-cell schedule & 2 shards, planning forecast; optionally
        writes `alignment_audit.json` and `schedule_16_cells.json`).
      * `--shard {shard_0,shard_1,all}` (requires frozen non-DRAFT protocol, passing pilot
        receipt, and clear budget journal stop_flag; strictly score-blind logs; exclusive raw
        outputs & manifests).
      * `--assemble-shards` (strictly validates all 16 generation + 16 candidate rows across
        `shard_0` and `shard_1` and writes immutable assembled `run_manifest.json`, raw JSONLs,
        and score-blind `summary.json`).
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

from lfm3_lc.mechanistic import chunked_prefill_with_cache  # noqa: E402
from lfm3_lc.phase1b import score_candidates_from_preserved_cache  # noqa: E402
from lfm3_lc.phase2b import compute_candidate_prefix_gaps, load_phase2b_dataset  # noqa: E402
from lfm3_lc.phase2c import phase2c_query_kv_mask_context  # noqa: E402
from lfm3_lc.phase2c1_control import (  # noqa: E402
    CONTROL_ARMS,
    CONTROL_CONDITION,
    EXPECTED_CHECKPOINT_FINGERPRINT,
    PARENT_PHASE2C1_EXPECTED_MASKS,
    PROPOSED_STUDY_CEILING_USD,
    SHARD_MAX_TIMEOUT_SECONDS,
    SHARD_TABLE_GROUPS,
    BudgetStopActiveError,
    build_locked_control_budget_policy,
    build_phase2c1_control_alignment_audit,
    build_phase2c1_control_mask_spec,
    build_phase2c1_control_schedule,
    build_phase2c1_control_shards,
    compute_phase2c1_control_forecast,
    init_or_load_control_journal,
    render_phase2c1_control_prompt,
    serialize_phase2c1_control_schedule,
    verify_phase2c1_control_input_hashes,
    verify_control_shard,
    check_control_pilot_receipt,
)
from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    execution_identity,
    sha256_file,
    sha256_json,
    write_new_json,
)
from lfm3_lc.retrieval_v3 import derive_group_seed  # noqa: E402
from lfm3_lc.runner import GLOBAL_LAYERS, Lfm3LocalRunner  # noqa: E402
from lfm3_lc.v3_budget import MODAL_A10_USD_PER_SEC  # noqa: E402

FORBIDDEN_SCORE_KEYS = {
    "final_answer_correct",
    "official_score",
    "strict_completion_score",
    "accuracy",
    "free_correct",
    "free_rate_pct",
    "net_diff_masked_minus_baseline",
    "decision",
}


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


def _assert_no_score_keys(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_SCORE_KEYS:
                raise ValueError(f"Operational artifact leaked score key {path + '.' + k}")
            _assert_no_score_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_score_keys(item, f"{path}[{i}]")


def verify_phase2c1_control_eval_rows(
    *,
    gen_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    cells_by_id: dict[str, dict[str, Any]],
    expected_cell_ids: list[str],
    expected_mask_sha_by_cell: dict[str, str | None],
    expected_binding_sha: str,
    expected_device: str,
    expected_cap: int = 4096,
    expected_n_masked_by_cell: dict[str, int] | None = None,
    expected_n_visible_by_cell: dict[str, int] | None = None,
) -> None:
    """
    Strictly validate generation and candidate rows against the locked 16-cell (or 8-cell shard)
    schedule, paired seeds, candidate orders, prose condition, mask hashes, hook coverage,
    single backend, and provenance binding.
    """
    expected_ids = set(expected_cell_ids)
    seen_g: set[str] = set()
    seed_by_item: dict[str, int] = {}
    cand_order_by_item: dict[str, list[str]] = {}

    for r in gen_rows:
        _assert_no_score_keys(r)
        cid = r.get("cell_id")
        if not cid or cid in seen_g:
            raise ValueError(f"Duplicate or missing control gen row cell_id: {cid!r}")
        if cid not in cells_by_id:
            raise ValueError(f"Unknown control gen cell_id: {cid!r}")
        seen_g.add(cid)
        cell = cells_by_id[cid]

        if r.get("condition") != CONTROL_CONDITION:
            raise ValueError(f"Non-prose condition on gen {cid}: {r.get('condition')!r}")
        if r.get("arm") != cell["arm"]:
            raise ValueError(f"Arm mismatch on gen {cid}: {r.get('arm')!r} != {cell['arm']!r}")
        if r.get("provenance_binding_sha256") != expected_binding_sha:
            raise ValueError(f"Stale provenance binding on gen {cid}")
        if r.get("device") != expected_device:
            raise ValueError(f"Mixed backend on gen {cid}: {r.get('device')!r} != {expected_device!r}")
        if r.get("prompt_sha256") != cell["prompt_sha256"]:
            raise ValueError(f"Prompt hash mismatch on gen {cid}")
        if r.get("rendered_sha256") != cell["rendered_sha256"]:
            raise ValueError(f"Rendered prompt hash mismatch on gen {cid}")
        if int(r.get("max_new_tokens", -1)) != int(expected_cap):
            raise ValueError(f"Cap mismatch on gen {cid}: {r.get('max_new_tokens')} != {expected_cap}")
        if bool(r.get("enable_thinking", True)):
            raise ValueError(f"Thinking must be disabled on gen {cid}")
        if str(r.get("assistant_prefix", "")) != "":
            raise ValueError(f"Unexpected answer priming prefix on gen {cid}: {r.get('assistant_prefix')!r}")

        exp_seed = derive_group_seed(cell["base_group_id"], run_seed=42)
        if int(r.get("seed_used", -1)) != int(cell["sampling_seed"]) or int(r.get("seed_used", -1)) != exp_seed:
            raise ValueError(f"Seed mismatch on gen {cid}: {r.get('seed_used')} != {exp_seed}")
        iid = cell["item_id"]
        if iid in seed_by_item and seed_by_item[iid] != int(r["seed_used"]):
            raise ValueError(f"Paired arms used different seeds on {iid}")
        seed_by_item[iid] = int(r["seed_used"])

        if r.get("mask_sha256") != expected_mask_sha_by_cell.get(cid):
            raise ValueError(
                f"Mask SHA256 mismatch on gen {cid}: {r.get('mask_sha256')} != {expected_mask_sha_by_cell.get(cid)}"
            )
        if expected_n_masked_by_cell is not None and int(r.get("n_masked_tokens", -1)) != int(
            expected_n_masked_by_cell[cid]
        ):
            raise ValueError(f"n_masked_tokens mismatch on gen {cid}")
        if expected_n_visible_by_cell is not None and int(r.get("n_visible_prompt_tokens", -1)) != int(
            expected_n_visible_by_cell[cid]
        ):
            raise ValueError(f"n_visible_prompt_tokens mismatch on gen {cid}")

        if cell["arm"] == "baseline_unhooked":
            if r.get("hook_call_counts"):
                raise ValueError(f"Unexpected hooks on baseline gen {cid}: {r.get('hook_call_counts')}")
            if r.get("mask_sha256") is not None or int(r.get("n_masked_tokens", 0)) != 0:
                raise ValueError(f"Baseline gen {cid} recorded non-empty mask metadata")
        else:
            hcc = r.get("hook_call_counts") or {}
            if sorted(int(k) for k in hcc.keys()) != list(GLOBAL_LAYERS) or any(int(v) <= 0 for v in hcc.values()):
                raise ValueError(f"Missing active global-layer hook counts on masked gen {cid}: {hcc}")
            if "composed_mask_calls" in r:
                cmc = r.get("composed_mask_calls") or {}
                if sorted(int(k) for k in cmc.keys()) != list(GLOBAL_LAYERS) or any(int(v) <= 0 for v in cmc.values()):
                    raise ValueError(f"Missing active composed_mask_calls on masked gen {cid}: {cmc}")
            if "decode_key_select_calls" in r and int(r.get("output_tokens", 0)) > 1:
                dsc = r.get("decode_key_select_calls") or {}
                if sorted(int(k) for k in dsc.keys()) != list(GLOBAL_LAYERS) or any(int(v) <= 0 for v in dsc.values()):
                    raise ValueError(f"Missing active decode_key_select_calls on masked gen {cid}: {dsc}")
            if r.get("mask_sha256") is None or int(r.get("n_masked_tokens", 0)) <= 0:
                raise ValueError(f"Masked gen {cid} missing non-empty mask metadata")

    seen_c: set[str] = set()
    for r in cand_rows:
        _assert_no_score_keys(r)
        cid = r.get("cell_id")
        if not cid or cid in seen_c:
            raise ValueError(f"Duplicate or missing control cand row cell_id: {cid!r}")
        if cid not in cells_by_id:
            raise ValueError(f"Unknown control cand cell_id: {cid!r}")
        seen_c.add(cid)
        cell = cells_by_id[cid]

        if r.get("condition") != CONTROL_CONDITION:
            raise ValueError(f"Non-prose condition on cand {cid}: {r.get('condition')!r}")
        if r.get("arm") != cell["arm"]:
            raise ValueError(f"Arm mismatch on cand {cid}")
        if r.get("provenance_binding_sha256") != expected_binding_sha:
            raise ValueError(f"Stale provenance binding on cand {cid}")
        if r.get("device") != expected_device:
            raise ValueError(f"Mixed backend on cand {cid}")
        if r.get("prompt_sha256") != cell["prompt_sha256"]:
            raise ValueError(f"Prompt hash mismatch on cand {cid}")
        if list(r.get("candidate_score_order") or []) != list(cell["candidate_score_order"]):
            raise ValueError(f"Candidate score order mismatch on {cid}")
        iid = cell["item_id"]
        if iid in cand_order_by_item and cand_order_by_item[iid] != list(r["candidate_score_order"]):
            raise ValueError(f"Paired arms used different candidate_score_order on {iid}")
        cand_order_by_item[iid] = list(r["candidate_score_order"])

        if r.get("mask_sha256") != expected_mask_sha_by_cell.get(cid):
            raise ValueError(f"Mask SHA256 mismatch on cand {cid}")
        if cell["arm"] == "baseline_unhooked" and r.get("hook_call_counts"):
            raise ValueError(f"Unexpected hooks on baseline cand {cid}")
        if cell["arm"] != "baseline_unhooked":
            hcc = r.get("hook_call_counts") or {}
            if sorted(int(k) for k in hcc.keys()) != list(GLOBAL_LAYERS) or any(int(v) <= 0 for v in hcc.values()):
                raise ValueError(f"Missing active global-layer hook counts on masked cand {cid}: {hcc}")
            if "composed_mask_calls" in r:
                cmc = r.get("composed_mask_calls") or {}
                if sorted(int(k) for k in cmc.keys()) != list(GLOBAL_LAYERS) or any(int(v) <= 0 for v in cmc.values()):
                    raise ValueError(f"Missing active composed_mask_calls on masked cand {cid}: {cmc}")
        for v_lbl in ("v1", "v2"):
            v_obj = r.get(v_lbl) or {}
            if len(v_obj.get("token_logps") or []) < 5:
                raise ValueError(f"Missing/short {v_lbl} token_logps on cand {cid}")
        if len(r["v1"]["token_logps"]) != len(r["v2"]["token_logps"]):
            raise ValueError(f"Candidate token_logps length mismatch on cand {cid}")
        for k_lbl in ("k1", "k2", "k5", "all"):
            if k_lbl not in (r.get("prefix_gaps") or {}):
                raise ValueError(f"Missing prefix gap {k_lbl} on cand {cid}")

    if seen_g != expected_ids or seen_c != expected_ids:
        raise ValueError(
            f"Incomplete control eval rows: missing_gen={len(expected_ids - seen_g)}, "
            f"missing_cand={len(expected_ids - seen_c)}"
        )
    if [r["cell_id"] for r in gen_rows] != expected_cell_ids:
        raise ValueError("Generation row execution order diverged from locked schedule")
    if [r["cell_id"] for r in cand_rows] != expected_cell_ids:
        raise ValueError("Candidate row execution order diverged from locked schedule")


def _precompute_and_verify_dev_masks(
    *,
    tokenizer: Any,
    prompts: dict[str, str],
    schedule: list[tuple[str, list[dict[str, Any]]]],
) -> dict[str, dict[str, Any]]:
    """Build and prove masks for all 16 dev cells (and assert q1 == q2 mask hashes per table)."""
    specs_by_cell: dict[str, dict[str, Any]] = {}
    for tid, grp in schedule:
        exp_parent = PARENT_PHASE2C1_EXPECTED_MASKS[("dev_64k", tid)]
        for cell in grp:
            prose_it = cell["item_meta"]
            dense_it = cell["dense_item_meta"]
            spec = build_phase2c1_control_mask_spec(
                tokenizer=tokenizer,
                prose_prompt_text=prompts[prose_it["item_id"]],
                prose_item_meta=prose_it,
                dense_prompt_text=prompts[dense_it["item_id"]],
                dense_item_meta=dense_it,
                arm=cell["arm"],
                expected_parent_mask_sha256=exp_parent["mask_sha256"],
                expected_visible_prompt_tokens=exp_parent["visible_prompt_tokens"],
            )
            specs_by_cell[cell["cell_id"]] = spec
        # Verify q1/q2 mask hash equality on masked arm
        c1 = f"{tid}_mid_0_q1__mask_prose_keep_two"
        c2 = f"{tid}_mid_0_q2__mask_prose_keep_two"
        if specs_by_cell[c1]["mask_sha256"] != specs_by_cell[c2]["mask_sha256"]:
            raise ValueError(f"q1/q2 mask_sha256 mismatch on {tid}")
    return specs_by_cell


def _build_operational_by_arm(
    gen_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    ops: dict[str, Any] = {}
    for arm in CONTROL_ARMS:
        sub_g = [r for r in gen_rows if r["arm"] == arm]
        sub_c = [r for r in cand_rows if r["arm"] == arm]
        outs = sorted(int(r["output_tokens"]) for r in sub_g)
        mid = len(outs) // 2
        med_out = outs[mid] if len(outs) % 2 == 1 else 0.5 * (outs[mid - 1] + outs[mid])
        allocs = [
            float(r["memory_measurements"]["cuda_peak_allocated_mb"])
            for r in sub_g
            if (r.get("memory_measurements") or {}).get("cuda_peak_allocated_mb") is not None
        ]
        resvs = [
            float(r["memory_measurements"]["cuda_peak_reserved_mb"])
            for r in sub_g
            if (r.get("memory_measurements") or {}).get("cuda_peak_reserved_mb") is not None
        ]
        ops[arm] = {
            "n_prompts": len(sub_g),
            "cap_hits": sum(1 for r in sub_g if r["hit_cap"]),
            "mean_output_tokens": round(sum(outs) / len(outs), 2),
            "median_output_tokens": round(float(med_out), 2),
            "total_output_tokens": sum(outs),
            "mean_gen_seconds": round(sum(float(r["total_seconds"]) for r in sub_g) / len(sub_g), 2),
            "mean_cand_seconds": round(sum(float(r["total_cand_seconds"]) for r in sub_c) / len(sub_c), 2),
            "peak_cuda_allocated_mb": round(max(allocs), 1) if allocs else None,
            "peak_cuda_reserved_mb": round(max(resvs), 1) if resvs else None,
        }
    return ops


def run_phase2c1_control_eval(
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
    shard: str = "all",
    pilot_report: Path | None = None,
    journal_path: Path | None = None,
    run_id: str | None = None,
    resume: bool = False,
    verify_historical_context_files: bool = False,
    write_prep_artifacts_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    if shard not in ("all", "shard_0", "shard_1"):
        raise ValueError(f"Unsupported shard: {shard!r}; expected all, shard_0, or shard_1")
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Protocol file not found: {protocol_path}")
    if not dry_run:
        if "DRAFT" in protocol_path.name.upper():
            raise ValueError(f"Refusing scored execution against DRAFT protocol: {protocol_path}")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if pilot_report is None or not pilot_report.is_file():
            raise FileNotFoundError(f"Passing pilot report required before scored eval: {pilot_report}")
        pilot_doc = json.loads(pilot_report.read_text(encoding="utf-8"))
        if not (pilot_doc.get("checks") or {}).get("all_passed"):
            raise RuntimeError("Pilot report did not pass all checks; refusing scored eval")
        pilot_sha = sha256_file(pilot_report)
        ok, reasons, _ = check_control_pilot_receipt(pilot_report, pilot_sha)
        if not ok or f"Pilot SHA256 {pilot_sha}" not in protocol_path.read_text().splitlines():
            raise ValueError(f"Failed or unbound pilot: {reasons}")
    else:
        pilot_sha = sha256_file(pilot_report) if (pilot_report is not None and pilot_report.is_file()) else None

    # Check persistent budget journal stop flag BEFORE any model load
    if not dry_run and journal_path is not None and journal_path.exists():
        policy = build_locked_control_budget_policy()
        j_run_id = run_id or json.loads(journal_path.read_text(encoding="utf-8")).get("run_id", "")
        journal = init_or_load_control_journal(journal_path, run_id=j_run_id, policy=policy)
        if journal.get("stop_flag"):
            raise BudgetStopActiveError(
                f"Persistent stop_flag active in {journal_path}; refusing to run scored evaluation."
            )

    verified_hashes = verify_phase2c1_control_input_hashes(
        data_root,
        repo_root=ROOT,
        verify_historical_context_files=verify_historical_context_files,
    )
    ckpt = checkpoint_manifest_hashes(model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_CHECKPOINT_FINGERPRINT:
        raise ValueError(f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']}")

    dev_items, dev_prompts, dev_meta = load_phase2b_dataset(data_root / "dev_64k")
    schedule = build_phase2c1_control_schedule(dev_items)
    shards_map = build_phase2c1_control_shards(schedule)
    flat_cells = [c for _, grp in schedule for c in grp]
    flat_cell_ids = [c["cell_id"] for c in flat_cells]
    cells_by_id = {c["cell_id"]: c for c in flat_cells}

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    alignment_audit = build_phase2c1_control_alignment_audit(
        data_root=data_root,
        tokenizer=tok,
        repo_root=ROOT,
        verify_historical_context_files=verify_historical_context_files,
    )
    mask_specs = _precompute_and_verify_dev_masks(
        tokenizer=tok, prompts=dev_prompts, schedule=schedule
    )

    mask_sha_by_cell = {cid: mask_specs[cid]["mask_sha256"] for cid in flat_cell_ids}
    n_masked_by_cell = {cid: int(mask_specs[cid]["n_masked_tokens"]) for cid in flat_cell_ids}
    n_visible_by_cell = {cid: int(mask_specs[cid]["n_visible_prompt_tokens"]) for cid in flat_cell_ids}
    mask_manifest_sha = sha256_json(
        [
            {
                "cell_id": cid,
                "arm": cells_by_id[cid]["arm"],
                "n_masked_tokens": n_masked_by_cell[cid],
                "n_visible_prompt_tokens": n_visible_by_cell[cid],
                "mask_sha256": mask_sha_by_cell[cid],
            }
            for cid in flat_cell_ids
        ]
    )

    exec_id_full = execution_identity(ROOT, entrypoint=Path(__file__), device=device)
    worker_host = exec_id_full.get("host")
    exec_id_binding = {k: v for k, v in exec_id_full.items() if k != "host"}

    binding = {
        "schema_version": "retrieval_v3_phase2c1_control_eval_v1",
        "protocol_path": protocol_path.name,
        "protocol_sha256": sha256_file(protocol_path),
        "pilot_report_sha256": pilot_sha,
        "allocation_audit_sha256": verified_hashes["allocation_audit.json"],
        "items_manifest_sha256": dev_meta["items_manifest_sha256"],
        "prompts_gz_sha256": dev_meta["prompts_gz_sha256"],
        "schedule_sha256": sha256_json(flat_cell_ids),
        "mask_manifest_sha256": mask_manifest_sha,
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "device": device,
        "dtype": dtype_str,
        "attn_implementation": attn_impl,
        "prefill_chunk_size": int(prefill_chunk),
        "enable_thinking": False,
        "assistant_prefix": "",
        "temperature": 0.6,
        "top_p": 0.95,
        "max_new_tokens": int(max_new_tokens),
        "global_layers": list(GLOBAL_LAYERS),
        "condition": CONTROL_CONDITION,
        "arms": list(CONTROL_ARMS),
        "execution_identity": exec_id_binding,
    }
    binding_sha = sha256_json(binding)

    if dry_run:
        sched_doc = serialize_phase2c1_control_schedule(schedule)
        policy = build_locked_control_budget_policy(rate_usd_per_sec=MODAL_A10_USD_PER_SEC)
        plan_full = compute_phase2c1_control_forecast(
            policy=policy,
            remaining_cells_by_arm={"baseline_unhooked": 8, "mask_prose_keep_two": 8},
            n_remaining_jobs=3,
            next_job_name="pilot",
            next_job_cells_by_arm={"baseline_unhooked": 0, "mask_prose_keep_two": 0},
            next_job_timeout_seconds=policy["pilot_timeout_seconds"],
            include_pilot=True,
        )
        plan_shard0 = compute_phase2c1_control_forecast(
            policy=policy,
            remaining_cells_by_arm={"baseline_unhooked": 8, "mask_prose_keep_two": 8},
            n_remaining_jobs=2,
            next_job_name="shard_0",
            next_job_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
            next_job_timeout_seconds=policy["shard_timeout_seconds"],
            include_pilot=False,
        )
        prep_paths: dict[str, str] = {}
        if write_prep_artifacts_dir is not None:
            write_prep_artifacts_dir.mkdir(parents=True, exist_ok=True)
            audit_p = write_prep_artifacts_dir / "alignment_audit.json"
            sched_p = write_prep_artifacts_dir / "schedule_16_cells.json"
            audit_p.write_text(json.dumps(alignment_audit, indent=2) + "\n", encoding="utf-8")
            sched_p.write_text(json.dumps(sched_doc, indent=2) + "\n", encoding="utf-8")
            prep_paths = {
                "alignment_audit_json": str(audit_p),
                "alignment_audit_sha256": sha256_file(audit_p),
                "schedule_16_cells_json": str(sched_p),
                "schedule_16_cells_sha256": sha256_file(sched_p),
            }
        res = {
            "dry_run": True,
            "cloud_spend_usd": 0.0,
            "n_alignment_pairs_verified": alignment_audit["n_pairs_verified"],
            "alignment_all_passed": alignment_audit["all_passed"],
            "five_table_masks": alignment_audit["by_table"],
            "n_scheduled_cells": sched_doc["n_unique_cells"],
            "shards": sched_doc["shards"],
            "schedule_sha256": sched_doc["schedule_sha256"],
            "mask_manifest_sha256": mask_manifest_sha,
            "binding_sha256": binding_sha,
            "protocol_path": str(protocol_path),
            "protocol_sha256": binding["protocol_sha256"],
            "verified_data_hashes_count": len(verified_hashes),
            "planning_budget_policy": policy,
            "planning_forecast_all_3_jobs": plan_full,
            "planning_forecast_two_shards": plan_shard0,
            "prep_artifacts": prep_paths,
        }
        print(json.dumps(res, indent=2), flush=True)
        return res

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "run_manifest.json"
    summary_p = out_dir / "summary.json"
    shard_sum_p = out_dir / "shard_summary.json"
    resp_p = raw_dir / "responses.jsonl"
    cand_p = raw_dir / "candidate_scores.jsonl"

    if summary_p.exists() or (shard != "all" and shard_sum_p.exists()):
        raise FileExistsError(f"Refusing to overwrite completed Phase 2C-1 control output in {out_dir}")

    done_gen: dict[str, dict[str, Any]] = {}
    done_cand: dict[str, dict[str, Any]] = {}
    if resp_p.exists() or cand_p.exists() or manifest_p.exists():
        if not resume:
            raise FileExistsError(f"Refusing to overwrite existing outputs without --resume: {out_dir}")
        prev_man = json.loads(manifest_p.read_text(encoding="utf-8"))
        if prev_man.get("binding_sha256") != binding_sha:
            raise ValueError("Resume binding_sha256 mismatch")
        if resp_p.exists():
            for ln in resp_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("provenance_binding_sha256") != binding_sha or r["cell_id"] in done_gen:
                        raise ValueError(f"Invalid or duplicate gen row on resume: {r.get('cell_id')}")
                    done_gen[r["cell_id"]] = r
        if cand_p.exists():
            for ln in cand_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("provenance_binding_sha256") != binding_sha or r["cell_id"] in done_cand:
                        raise ValueError(f"Invalid or duplicate cand row on resume: {r.get('cell_id')}")
                    done_cand[r["cell_id"]] = r
    else:
        write_new_json(
            manifest_p,
            {
                "schema_version": "retrieval_v3_phase2c1_control_manifest_v1",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "binding_sha256": binding_sha,
                "binding": binding,
                "worker_host": worker_host,
                "shard": shard,
                "suppress_live_scores": True,
                "scheduled_cells": flat_cell_ids,
                "mask_summary": {
                    cid: {
                        "arm": cells_by_id[cid]["arm"],
                        "n_masked_tokens": n_masked_by_cell[cid],
                        "n_visible_prompt_tokens": n_visible_by_cell[cid],
                        "mask_sha256": mask_sha_by_cell[cid],
                        "reference_dense_item_id": cells_by_id[cid]["reference_dense_item_id"],
                    }
                    for cid in flat_cell_ids
                },
            },
        )

    active_cells = flat_cells if shard == "all" else shards_map[shard]
    active_ids = [c["cell_id"] for c in active_cells]
    pending = [c for c in active_cells if c["cell_id"] not in done_gen or c["cell_id"] not in done_cand]

    print(
        f"[phase2c1_control_eval] shard={shard} done_gen={len(done_gen)}/{len(active_cells)} "
        f"done_cand={len(done_cand)}/{len(active_cells)} device={device} cap={max_new_tokens}",
        flush=True,
    )

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    runner = (
        Lfm3LocalRunner(model_dir, device=device, dtype=dtype_map[dtype_str], attn_implementation=attn_impl)
        if pending
        else None
    )

    with resp_p.open("a", encoding="utf-8") as rf, cand_p.open("a", encoding="utf-8") as cf:
        for cell in active_cells:
            cid = cell["cell_id"]
            if cid in done_gen and cid in done_cand:
                continue
            assert runner is not None
            it = cell["item_meta"]
            iid = it["item_id"]
            arm = cell["arm"]
            spec = mask_specs[cid]
            q_start = int(spec["question_start"])
            # Render ONLY the original `mid_0` prose prompt (NEVER the dense reference!)
            rendered = render_phase2c1_control_prompt(runner.tokenizer, dev_prompts[iid])
            p_ids_list = runner.tokenizer.encode(rendered, add_special_tokens=False)
            n_in = len(p_ids_list)
            if n_in != int(spec["input_tokens"]):
                raise RuntimeError(f"Token count mismatch on {cid}: {n_in} != {spec['input_tokens']}")

            if cid not in done_gen:
                _clear_dev(device)
                # Explicit RNG reset before request (runner.generate_one also creates a fresh CPU Generator)
                torch.manual_seed(int(cell["sampling_seed"]))
                if arm == "baseline_unhooked":
                    hook_counts: dict[str, int] = {}
                    composed_counts: dict[str, int] = {}
                    decode_sel_counts: dict[str, int] = {}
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
                    composed_counts = {str(k): int(v) for k, v in st_g["composed_mask_calls"].items()}
                    decode_sel_counts = {str(k): int(v) for k, v in st_g["decode_key_select_calls"].items()}

                row_g = {
                    "cell_id": cid,
                    "shard_id": cell["shard_id"],
                    "item_id": iid,
                    "reference_dense_item_id": cell["reference_dense_item_id"],
                    "table_id": it["table_id"],
                    "table_index": int(it["table_index"]),
                    "generator_seed": int(it["generator_seed"]),
                    "condition": CONTROL_CONDITION,
                    "arm": arm,
                    "query_tag": it["query_tag"],
                    "input_tokens": int(out["input_tokens"]),
                    "question_start": q_start,
                    "n_masked_tokens": int(spec["n_masked_tokens"]),
                    "n_visible_prompt_tokens": int(spec["n_visible_prompt_tokens"]),
                    "mask_sha256": mask_sha_by_cell[cid],
                    "enable_thinking": False,
                    "assistant_prefix": "",
                    "max_new_tokens": int(max_new_tokens),
                    "output_tokens": int(out["output_tokens"]),
                    "generated_token_ids": [int(x) for x in out["generated_token_ids"]],
                    "raw_generation": out["raw_generation"],
                    "stop_reason": out["stop_reason"],
                    "hit_cap": bool(out["hit_cap"]),
                    "seed_used": int(cell["sampling_seed"]),
                    "device": device,
                    "prompt_sha256": it["prompt_sha256"],
                    "rendered_sha256": it["rendered_sha256"],
                    "provenance_binding_sha256": binding_sha,
                    "hook_call_counts": hook_counts,
                    "composed_mask_calls": composed_counts,
                    "decode_key_select_calls": decode_sel_counts,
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
                torch.manual_seed(int(cell["sampling_seed"]))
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
                with ctx_c as st_c:
                    # Fresh matched-arm cache, then independent deep copies per candidate inside score_candidates_from_preserved_cache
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
                cand_hook_counts = (
                    {str(k): int(v) for k, v in st_c["call_counts"].items()}
                    if st_c is not None
                    else {}
                )
                cand_composed_counts = (
                    {str(k): int(v) for k, v in st_c["composed_mask_calls"].items()}
                    if st_c is not None
                    else {}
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
                    "shard_id": cell["shard_id"],
                    "item_id": iid,
                    "reference_dense_item_id": cell["reference_dense_item_id"],
                    "table_id": it["table_id"],
                    "table_index": int(it["table_index"]),
                    "condition": CONTROL_CONDITION,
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
                    "hook_call_counts": cand_hook_counts,
                    "composed_mask_calls": cand_composed_counts,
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
            # Strictly operational score-blind logging (zero scores or D_k printed!)
            print(
                f"[CTRL {len(done_gen):2d}/{len(active_cells):2d}] {cid:50s} | "
                f"out={rg['output_tokens']:4d} cap={int(rg['hit_cap'])} "
                f"gen={rg['total_seconds']:5.1f}s cand={rc['total_cand_seconds']:4.1f}s",
                flush=True,
            )

    gen_rows = [json.loads(l) for l in resp_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    cand_rows = [json.loads(l) for l in cand_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    verify_phase2c1_control_eval_rows(
        gen_rows=gen_rows,
        cand_rows=cand_rows,
        cells_by_id=cells_by_id,
        expected_cell_ids=active_ids,
        expected_mask_sha_by_cell=mask_sha_by_cell,
        expected_binding_sha=binding_sha,
        expected_device=device,
        expected_cap=int(max_new_tokens),
        expected_n_masked_by_cell=n_masked_by_cell,
        expected_n_visible_by_cell=n_visible_by_cell,
    )

    if shard != "all":
        obs_by_arm = {
            arm: [int(r["output_tokens"]) for r in gen_rows if r["arm"] == arm]
            for arm in CONTROL_ARMS
        }
        shard_info = {
            "shard_completed": True,
            "shard": shard,
            "tables": list(SHARD_TABLE_GROUPS[shard]),
            "binding_sha256": binding_sha,
            "worker_host": worker_host,
            "n_cells": len(gen_rows),
            "responses_jsonl_sha256": sha256_file(resp_p),
            "candidate_scores_jsonl_sha256": sha256_file(cand_p),
            "observed_output_tokens_by_arm": obs_by_arm,
            "total_output_tokens": sum(int(r["output_tokens"]) for r in gen_rows),
            "total_generation_seconds": round(sum(float(r["total_seconds"]) for r in gen_rows), 2),
            "total_candidate_seconds": round(sum(float(r["total_cand_seconds"]) for r in cand_rows), 2),
        }
        write_new_json(shard_sum_p, shard_info)
        print(json.dumps(shard_info, indent=2), flush=True)
        return shard_info

    ops_by_arm = _build_operational_by_arm(gen_rows, cand_rows)
    summary = {
        "schema_version": "retrieval_v3_phase2c1_control_operational_summary_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "binding_sha256": binding_sha,
        "binding": binding,
        "n_cells": len(gen_rows),
        "responses_jsonl_sha256": sha256_file(resp_p),
        "candidate_scores_jsonl_sha256": sha256_file(cand_p),
        "operational_by_arm": ops_by_arm,
        "total_generation_seconds": round(sum(float(r["total_seconds"]) for r in gen_rows), 2),
        "total_candidate_seconds": round(sum(float(r["total_cand_seconds"]) for r in cand_rows), 2),
        "note": "Operational summary only (scores and candidate gaps analyzed strictly offline).",
    }
    write_new_json(summary_p, summary)
    print(json.dumps({"completed": True, "n_cells": len(gen_rows), "operational_by_arm": ops_by_arm}, indent=2), flush=True)
    return summary


def assemble_and_verify_phase2c1_control_shards(
    *,
    data_root: Path,
    shard_dirs: list[Path],
    dest_dir: Path,
    expected_protocol_sha256: str,
    expected_pilot_sha256: str | None = None,
    expected_device: str = "cuda",
    expected_cap: int = 4096,
    billing_receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Assemble the two sequential shards (`shard_0: t000,t001`, `shard_1: t002,t003`) into one
    verified, immutable Phase 2C-1 prose-control run directory (`run_manifest.json`,
    `summary.json`, and `raw/{responses,candidate_scores}.jsonl`).
    """
    if (dest_dir / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite completed assembled summary: {dest_dir / 'summary.json'}")
    if len(shard_dirs) != 2:
        raise ValueError(f"Expected exactly 2 shard directories (shard_0, shard_1), got {len(shard_dirs)}")

    dev_items, _, _ = load_phase2b_dataset(data_root / "dev_64k")
    schedule = build_phase2c1_control_schedule(dev_items)
    flat_cells = [c for _, grp in schedule for c in grp]
    flat_ids = [c["cell_id"] for c in flat_cells]
    cells_by_id = {c["cell_id"]: c for c in flat_cells}

    common_binding_sha: str | None = None
    common_binding: dict[str, Any] | None = None
    first_man: dict[str, Any] | None = None
    worker_hosts: dict[str, str | None] = {}
    gen_rows: list[dict[str, Any]] = []
    cand_rows: list[dict[str, Any]] = []

    for name, s_dir in zip(SHARD_TABLE_GROUPS, shard_dirs):
        verify_control_shard(s_dir, name, expected_protocol_sha256, expected_pilot_sha256)
        man = json.loads((s_dir / "run_manifest.json").read_text(encoding="utf-8"))
        b_sha = man["binding_sha256"]
        bind = man["binding"]
        if bind.get("protocol_sha256") != expected_protocol_sha256:
            raise ValueError(f"Shard protocol_sha256 mismatch on {s_dir.name}")
        if expected_pilot_sha256 is not None and bind.get("pilot_report_sha256") != expected_pilot_sha256:
            raise ValueError(f"Shard pilot_report_sha256 mismatch on {s_dir.name}")
        if bind.get("device") != expected_device:
            raise ValueError(f"Shard device mismatch on {s_dir.name}")
        if common_binding_sha is None:
            common_binding_sha = b_sha
            common_binding = bind
            first_man = man
        elif b_sha != common_binding_sha:
            raise ValueError(f"Inconsistent binding_sha256 across shards on {s_dir.name}: {b_sha} != {common_binding_sha}")
        worker_hosts[s_dir.name] = man.get("worker_host")
        gen_rows.extend(
            json.loads(l)
            for l in (s_dir / "raw/responses.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
        cand_rows.extend(
            json.loads(l)
            for l in (s_dir / "raw/candidate_scores.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )

    assert common_binding_sha is not None and common_binding is not None and first_man is not None
    mask_sha_by_cell = {cid: cells_by_id[cid]["expected_mask_sha256"] for cid in flat_ids}
    if any(first_man["mask_summary"][cid]["mask_sha256"] != mask_sha_by_cell[cid] for cid in flat_ids):
        raise ValueError("Shard mask hashes disagree with the original schedule")
    n_masked_by_cell = {cid: int(first_man["mask_summary"][cid]["n_masked_tokens"]) for cid in flat_ids}
    n_visible_by_cell = {cid: cells_by_id[cid]["expected_visible_prompt_tokens"] for cid in flat_ids}

    verify_phase2c1_control_eval_rows(
        gen_rows=gen_rows,
        cand_rows=cand_rows,
        cells_by_id=cells_by_id,
        expected_cell_ids=flat_ids,
        expected_mask_sha_by_cell=mask_sha_by_cell,
        expected_binding_sha=common_binding_sha,
        expected_device=expected_device,
        expected_cap=expected_cap,
        expected_n_masked_by_cell=n_masked_by_cell,
        expected_n_visible_by_cell=n_visible_by_cell,
    )

    raw_dir = dest_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    resp_p = raw_dir / "responses.jsonl"
    cand_p = raw_dir / "candidate_scores.jsonl"
    if resp_p.exists() or cand_p.exists():
        raise FileExistsError(f"Refusing to overwrite existing assembled raw files in {raw_dir}")
    resp_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gen_rows), encoding="utf-8")
    cand_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cand_rows), encoding="utf-8")

    man_out = {
        **first_man,
        "assembled_at_utc": datetime.now(timezone.utc).isoformat(),
        "shard": "all_assembled",
        "worker_hosts": worker_hosts,
    }
    write_new_json(dest_dir / "run_manifest.json", man_out)

    ops_by_arm = _build_operational_by_arm(gen_rows, cand_rows)
    summary = {
        "schema_version": "retrieval_v3_phase2c1_control_operational_summary_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "binding_sha256": common_binding_sha,
        "binding": common_binding,
        "worker_hosts": worker_hosts,
        "n_cells": len(gen_rows),
        "responses_jsonl_sha256": sha256_file(resp_p),
        "candidate_scores_jsonl_sha256": sha256_file(cand_p),
        "operational_by_arm": ops_by_arm,
        "total_generation_seconds": round(sum(float(r["total_seconds"]) for r in gen_rows), 2),
        "total_candidate_seconds": round(sum(float(r["total_cand_seconds"]) for r in cand_rows), 2),
        "per_job_billing_receipts": list(billing_receipts or []),
        "note": "Operational summary only (scores and candidate gaps analyzed strictly offline).",
    }
    write_new_json(dest_dir / "summary.json", summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2C-1 matched prose control runner & assembler.")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/retrieval_v3/phase2b1")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / "protocols/retrieval_v3_phase2c1_control_DRAFT.md",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results/retrieval_v3/phase2c1_control/eval_modal_a10",
    )
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--attn-impl", type=str, default="sdpa")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--shard", type=str, default="all", choices=("all", "shard_0", "shard_1"))
    p.add_argument("--pilot-report", type=Path, default=None)
    p.add_argument("--journal-path", type=Path, default=None)
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--assemble-shards", action="store_true")
    p.add_argument("--shards-root", type=Path, default=None)
    p.add_argument("--billing-receipts-json", type=Path, default=None)
    p.add_argument("--write-prep-artifacts-dir", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    def _abs(path: Path | None) -> Path | None:
        if path is None:
            return None
        return path if path.is_absolute() else (ROOT / path)

    if args.assemble_shards:
        if args.shards_root is None:
            raise ValueError("--shards-root is required with --assemble-shards")
        sh_root = _abs(args.shards_root)
        assert sh_root is not None
        proto_p = _abs(args.protocol)
        assert proto_p is not None
        pilot_p = _abs(args.pilot_report)
        receipts = None
        rcp_p = _abs(args.billing_receipts_json)
        if rcp_p is not None and rcp_p.is_file():
            receipts = json.loads(rcp_p.read_text(encoding="utf-8"))
        summary = assemble_and_verify_phase2c1_control_shards(
            data_root=_abs(args.data_root) or (ROOT / "data/retrieval_v3/phase2b1"),
            shard_dirs=[sh_root / "shard_0", sh_root / "shard_1"],
            dest_dir=_abs(args.out_dir) or (ROOT / "results/retrieval_v3/phase2c1_control/eval_modal_a10"),
            expected_protocol_sha256=sha256_file(proto_p),
            expected_pilot_sha256=None if pilot_p is None else sha256_file(pilot_p),
            expected_device=args.device,
            expected_cap=args.max_new_tokens,
            billing_receipts=receipts,
        )
        print(
            json.dumps(
                {
                    "assembled_and_verified": True,
                    "binding_sha256": summary["binding_sha256"],
                    "n_cells": summary["n_cells"],
                },
                indent=2,
            ),
            flush=True,
        )
        return

    run_phase2c1_control_eval(
        data_root=_abs(args.data_root) or (ROOT / "data/retrieval_v3/phase2b1"),
        model_dir=_abs(args.model_dir) or (ROOT / "models/LFM3-1.7B"),
        protocol_path=_abs(args.protocol) or (ROOT / "protocols/retrieval_v3_phase2c1_control_DRAFT.md"),
        out_dir=_abs(args.out_dir) or (ROOT / "results/retrieval_v3/phase2c1_control/eval_modal_a10"),
        device=args.device,
        dtype_str=args.dtype,
        attn_impl=args.attn_impl,
        max_new_tokens=args.max_new_tokens,
        prefill_chunk=args.prefill_chunk,
        shard=args.shard,
        pilot_report=_abs(args.pilot_report),
        journal_path=_abs(args.journal_path),
        run_id=args.run_id,
        resume=args.resume,
        verify_historical_context_files=args.dry_run,
        write_prep_artifacts_dir=_abs(args.write_prep_artifacts_dir),
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()

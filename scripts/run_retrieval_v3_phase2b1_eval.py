#!/usr/bin/env python3
"""
Phase 2B.1 Primary Evaluation Runner: 4 Tables x 8 Conditions x 2 Queries = 64 Scored Prompts.

Strict controls (`todo_retrieval_phase2b1.md` §3):
  - Verifies remote data/allocation_audit.json hashes + model fingerprint `877972c76376710f377f06b5`.
  - Embeds frozen `protocols/retrieval_v3_phase2b1.md` SHA256 into `run_manifest.json`.
  - Follows exact manifest order grouped by table (NEVER regroups by condition); verifies all 4
    crossed `(pair1_first_in_body, first_query)` combinations and group-shared seeds.
  - Unrestricted free generation (`max_new_tokens=4096`, `temp=0.6`, `top_p=0.95`, `enable_thinking=False`,
    no prefix, zero hooks, explicit cache & RNG reset per request) + separate preserved-cache 2-candidate
    likelihood scoring in manifest order (`candidate_score_order`), recording `prefix_gaps` (`k1, k2, k5, all`).
  - Pre-table 25%-contingency budget gate on ALL remaining work (+ optional Layer-14 replay time if
    predeclared) + 180s export + 60s shutdown buffer.
  - Operational telemetry ONLY (`suppress_live_scores=True`; zero scores or D_k printed).
  - Exclusive writes, verified `--resume`, and strict 64-item integrity check before `summary.json`.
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
    PHASE2B1_CONDITIONS,
    build_phase2b1_manifest_schedule,
    check_phase2b1_budget_gate,
)
from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    execution_identity,
    sha256_file,
    sha256_json,
    write_new_json,
)
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402
from run_retrieval_v3_phase2a_eval import query_live_pod_uptime_seconds  # noqa: E402
from run_retrieval_v3_phase2b1_pilot import verify_phase2b1_data_hashes  # noqa: E402

EXPECTED_FP = "877972c76376710f377f06b5"


def _clear_dev(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def verify_phase2b1_saved_rows(
    *,
    gen_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
    expected_schedule_ids: list[str],
    expected_binding_sha: str,
    expected_device: str,
    expected_cap: int = 4096,
) -> None:
    """Reject missing cells, duplicate IDs, stale bindings, mixed backends, seed/order mismatches, or hooks."""
    expected_ids = set(expected_schedule_ids)
    seen_g: set[str] = set()
    for r in gen_rows:
        iid = r["item_id"]
        if iid in seen_g:
            raise ValueError(f"Duplicate generation row: {iid}")
        if iid not in items_by_id:
            raise ValueError(f"Unknown generation item_id: {iid}")
        seen_g.add(iid)
        it = items_by_id[iid]
        if r.get("provenance_binding_sha256") != expected_binding_sha:
            raise ValueError(f"Stale binding on gen {iid}")
        if r.get("device") != expected_device:
            raise ValueError(f"Mixed backend on gen {iid}: {r.get('device')} != {expected_device}")
        if r.get("prompt_sha256") != it["prompt_sha256"]:
            raise ValueError(f"Prompt hash mismatch on gen {iid}")
        if int(r.get("max_new_tokens", -1)) != int(expected_cap):
            raise ValueError(f"Cap mismatch on gen {iid}")
        if int(r.get("seed_used", -1)) != int(it["sampling_seed"]):
            raise ValueError(f"Seed mismatch on gen {iid}")
        if r.get("hook_call_counts"):
            raise ValueError(f"Unexpected hooks on gen {iid}")

    seen_c: set[str] = set()
    for r in cand_rows:
        iid = r["item_id"]
        if iid in seen_c:
            raise ValueError(f"Duplicate candidate row: {iid}")
        if iid not in items_by_id:
            raise ValueError(f"Unknown candidate item_id: {iid}")
        seen_c.add(iid)
        it = items_by_id[iid]
        if r.get("provenance_binding_sha256") != expected_binding_sha:
            raise ValueError(f"Stale binding on cand {iid}")
        if r.get("device") != expected_device:
            raise ValueError(f"Mixed backend on cand {iid}")
        if r.get("prompt_sha256") != it["prompt_sha256"]:
            raise ValueError(f"Prompt hash mismatch on cand {iid}")
        if list(r.get("candidate_score_order") or []) != list(it["candidate_score_order"]):
            raise ValueError(f"Candidate order mismatch on {iid}")
        for k_lbl in ("k1", "k2", "k5", "all"):
            if k_lbl not in (r.get("prefix_gaps") or {}):
                raise ValueError(f"Missing prefix gap {k_lbl} on {iid}")

    if seen_g != expected_ids or seen_c != expected_ids:
        raise ValueError(
            f"Incomplete Phase 2B.1 rows: missing_gen={len(expected_ids - seen_g)}, "
            f"missing_cand={len(expected_ids - seen_c)}"
        )
    if [r["item_id"] for r in gen_rows] != expected_schedule_ids:
        raise ValueError("Generation execution order diverged from manifest schedule")
    if [r["item_id"] for r in cand_rows] != expected_schedule_ids:
        raise ValueError("Candidate execution order diverged from manifest schedule")


def run_phase2b1_eval(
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
    authorized_limit_usd: float | None = 1.25,
    rate_per_hr: float = 1.10,
    export_buffer_seconds: float = 180.0,
    shutdown_buffer_seconds: float = 60.0,
    initial_elapsed_pod_seconds: float = 0.0,
    unposted_charges_usd: float = 0.0,
    reserve_probe_seconds: float = 0.0,
    default_prompt_seconds: float = 28.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not dry_run and device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Frozen Phase 2B.1 protocol must exist before scoring: {protocol_path}")

    verified_hashes = verify_phase2b1_data_hashes(data_root)
    dataset_dir = data_root / "dev_64k"
    items, prompts, ds_meta = load_phase2b_dataset(dataset_dir)
    items_by_id = {it["item_id"]: it for it in items}
    table_schedules = build_phase2b1_manifest_schedule(items, require_four_crossed_combos=True)
    flat_item_ids = [it["item_id"] for _, grp in table_schedules for it in grp]

    ckpt = checkpoint_manifest_hashes(model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_FP:
        raise ValueError(f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']}")

    exec_id = execution_identity(ROOT, entrypoint=Path(__file__), device=device)
    binding = {
        "schema_version": "retrieval_v3_phase2b1_eval_v1",
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "allocation_audit_sha256": verified_hashes["allocation_audit.json"],
        "dataset_dir": str(dataset_dir),
        "items_manifest_sha256": ds_meta["items_manifest_sha256"],
        "prompts_gz_sha256": ds_meta["prompts_gz_sha256"],
        "schedule_items_sha256": sha256_json(flat_item_ids),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "device": device,
        "dtype": dtype_str,
        "attn_implementation": attn_impl,
        "prefill_chunk_size": int(prefill_chunk),
        "enable_thinking": False,
        "temperature": 0.6,
        "top_p": 0.95,
        "max_new_tokens": int(max_new_tokens),
        "conditions": list(PHASE2B1_CONDITIONS),
        "reserve_probe_seconds": float(reserve_probe_seconds),
        "execution_identity": exec_id,
    }
    binding_sha = sha256_json(binding)

    if dry_run:
        res = {
            "dry_run": True,
            "total_items": len(flat_item_ids),
            "tables": [tid for tid, _ in table_schedules],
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
    resp_p = raw_dir / "responses.jsonl"
    cand_p = raw_dir / "candidate_scores.jsonl"
    if summary_p.exists():
        raise FileExistsError(f"Refusing to overwrite completed Phase 2B.1 summary: {summary_p}")

    done_gen: dict[str, dict[str, Any]] = {}
    done_cand: dict[str, dict[str, Any]] = {}
    if resp_p.exists() or cand_p.exists():
        if not resume:
            raise FileExistsError(f"Refusing to overwrite existing Phase 2B.1 outputs without --resume: {out_dir}")
        prev_man = json.loads(manifest_p.read_text(encoding="utf-8"))
        if prev_man.get("binding_sha256") != binding_sha:
            raise ValueError("Resume binding mismatch")
        if resp_p.exists():
            for ln in resp_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("provenance_binding_sha256") != binding_sha:
                        raise ValueError(f"Stale gen row on resume: {r.get('item_id')}")
                    if r["item_id"] in done_gen:
                        raise ValueError(f"Duplicate gen row on resume: {r['item_id']}")
                    done_gen[r["item_id"]] = r
        if cand_p.exists():
            for ln in cand_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("provenance_binding_sha256") != binding_sha:
                        raise ValueError(f"Stale cand row on resume: {r.get('item_id')}")
                    if r["item_id"] in done_cand:
                        raise ValueError(f"Duplicate cand row on resume: {r['item_id']}")
                    done_cand[r["item_id"]] = r
    else:
        write_new_json(
            manifest_p,
            {
                "schema_version": "retrieval_v3_phase2b1_manifest_v1",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "binding_sha256": binding_sha,
                "binding": binding,
                "suppress_live_scores": True,
                "total_items": len(flat_item_ids),
                "schedule_items": flat_item_ids,
            },
        )

    pending = [iid for iid in flat_item_ids if iid not in done_gen or iid not in done_cand]
    print(
        f"[phase2b1_eval] total={len(flat_item_ids)} done_gen={len(done_gen)} done_cand={len(done_cand)} "
        f"pending={len(pending)} device={device} cap={max_new_tokens} limit_usd={authorized_limit_usd} "
        f"reserve_probe_s={reserve_probe_seconds:.0f}",
        flush=True,
    )

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    runner = (
        Lfm3LocalRunner(model_dir, device=device, dtype=dtype_map[dtype_str], attn_implementation=attn_impl)
        if pending
        else None
    )

    t0_all = time.perf_counter()
    completed_now = 0
    budget_stopped = False
    budget_log: list[dict[str, Any]] = []

    with resp_p.open("a", encoding="utf-8") as rf, cand_p.open("a", encoding="utf-8") as cf:
        for tid, t_items in table_schedules:
            rem_t = [it for it in t_items if it["item_id"] not in done_gen or it["item_id"] not in done_cand]
            if not rem_t:
                continue

            # Pre-table 25%-contingency budget gate on ALL remaining prompts (+ reserved probe time)
            if authorized_limit_usd is not None:
                live_up = query_live_pod_uptime_seconds()
                elapsed_pod = (
                    live_up if live_up is not None else (initial_elapsed_pod_seconds + (time.perf_counter() - t0_all))
                )
                rem_total_prompts = sum(
                    1 for iid in flat_item_ids if iid not in done_gen or iid not in done_cand
                )
                obs_times = [
                    done_gen[k]["total_seconds"] + done_cand[k]["total_cand_seconds"]
                    for k in done_gen
                    if k in done_cand
                ]
                obs_avg = (sum(obs_times) / len(obs_times)) if obs_times else float(default_prompt_seconds)
                proj_rem_s = rem_total_prompts * obs_avg + float(reserve_probe_seconds)
                gate = check_phase2b1_budget_gate(
                    authorized_limit_usd=authorized_limit_usd,
                    all_in_usd_per_hr=rate_per_hr,
                    elapsed_pod_seconds=elapsed_pod,
                    projected_remaining_work_seconds=proj_rem_s,
                    export_buffer_seconds=export_buffer_seconds,
                    shutdown_buffer_seconds=shutdown_buffer_seconds,
                    contingency_factor=1.25,
                    unposted_charges_usd=unposted_charges_usd,
                )
                budget_log.append(
                    {"table_id": tid, "remaining_total_prompts": rem_total_prompts, "obs_avg_s": round(obs_avg, 2), **gate}
                )
                print(
                    f"[BUDGET GATE] before {tid}: elapsed={gate['elapsed_pod_seconds']:.0f}s "
                    f"(${gate['elapsed_usd']:.3f}) rem_n={rem_total_prompts} avg={obs_avg:.1f}s "
                    f"proj_25pct=${gate['projected_total_usd']:.3f}/${gate['authorized_limit_usd']:.2f} "
                    f"allowed={gate['allowed']}",
                    flush=True,
                )
                if not gate["allowed"]:
                    print(f"[BUDGET CUTOFF] Stopping cleanly before {tid}!", flush=True)
                    budget_stopped = True
                    break

            for it in rem_t:
                assert runner is not None
                iid = it["item_id"]
                raw_prompt = prompts[iid]
                rendered, _ = runner.render_prompt(raw_prompt, enable_thinking=False)
                p_ids_list = runner.tokenizer.encode(rendered, add_special_tokens=False)
                n_in = len(p_ids_list)
                if n_in != int(it["spans"]["input_tokens"]):
                    raise RuntimeError(f"Input token count mismatch on {iid}: {n_in} != {it['spans']['input_tokens']}")

                if iid not in done_gen:
                    out = runner.generate_one(
                        rendered,
                        max_new_tokens=int(max_new_tokens),
                        do_sample=True,
                        temperature=0.6,
                        top_p=0.95,
                        seed=int(it["sampling_seed"]),
                        prefill_chunk_size=int(prefill_chunk),
                    )
                    row_g = {
                        "item_id": iid,
                        "table_id": it["table_id"],
                        "table_index": int(it["table_index"]),
                        "condition": it["condition"],
                        "position_bucket": it["position_bucket"],
                        "background_kind": it["background_kind"],
                        "n_distractor_uuid_rows": int(it["n_distractor_uuid_rows"]),
                        "n_structured_rows": int(it.get("n_structured_rows", 0)),
                        "query_tag": it["query_tag"],
                        "input_tokens": int(out["input_tokens"]),
                        "distance_requested_to_query_tokens": int(it["spans"]["distance_requested_to_query_tokens"]),
                        "max_new_tokens": int(max_new_tokens),
                        "output_tokens": int(out["output_tokens"]),
                        "generated_token_ids": [int(x) for x in out["generated_token_ids"]],
                        "raw_generation": out["raw_generation"],
                        "stop_reason": out["stop_reason"],
                        "hit_cap": bool(out["hit_cap"]),
                        "seed_used": int(it["sampling_seed"]),
                        "device": device,
                        "prompt_sha256": it["prompt_sha256"],
                        "body_sha256": it["body_sha256"],
                        "provenance_binding_sha256": binding_sha,
                        "hook_call_counts": {},
                        "prefill_seconds": round(float(out["prefill_seconds"]), 4),
                        "ttft_seconds": round(float(out["ttft_seconds"]), 4),
                        "decode_seconds": round(float(out["decode_seconds"]), 4),
                        "decode_tok_per_s": round(float(out["decode_tok_per_s"]), 3),
                        "total_seconds": round(float(out["total_seconds"]), 4),
                        "memory_measurements": out["memory_measurements"],
                    }
                    rf.write(json.dumps(row_g, ensure_ascii=False) + "\n")
                    rf.flush()
                    done_gen[iid] = row_g
                    _clear_dev(device)

                if iid not in done_cand:
                    p_ids = torch.tensor([p_ids_list], device=device, dtype=torch.long)
                    t_c0 = time.perf_counter()
                    pkv, last_logits = chunked_prefill_with_cache(
                        runner.model, p_ids, prefill_chunk_size=int(prefill_chunk)
                    )
                    if device == "cuda":
                        torch.cuda.synchronize()
                    pre_c_s = time.perf_counter() - t_c0

                    order = list(it["candidate_score_order"])
                    seq_map = {
                        "v1": [int(x) for x in it["value1_token_ids"]],
                        "v2": [int(x) for x in it["value2_token_ids"]],
                    }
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
                    sc_s = time.perf_counter() - t_s0
                    del pkv, last_logits, p_ids
                    _clear_dev(device)

                    pgaps = compute_candidate_prefix_gaps(
                        v1_token_logps=sc["v1"]["token_logps"],
                        v2_token_logps=sc["v2"]["token_logps"],
                    )
                    row_c = {
                        "item_id": iid,
                        "table_id": it["table_id"],
                        "table_index": int(it["table_index"]),
                        "condition": it["condition"],
                        "query_tag": it["query_tag"],
                        "candidate_score_order": order,
                        "input_tokens": n_in,
                        "prefill_seconds_cand": round(pre_c_s, 4),
                        "score_seconds_cand": round(sc_s, 4),
                        "total_cand_seconds": round(pre_c_s + sc_s, 4),
                        "v1": sc["v1"],
                        "v2": sc["v2"],
                        "prefix_gaps": pgaps,
                        "device": device,
                        "prompt_sha256": it["prompt_sha256"],
                        "provenance_binding_sha256": binding_sha,
                    }
                    cf.write(json.dumps(row_c, ensure_ascii=False) + "\n")
                    cf.flush()
                    done_cand[iid] = row_c

                completed_now += 1
                rg = done_gen[iid]
                rc = done_cand[iid]
                elapsed_all = time.perf_counter() - t0_all
                eta_m = (elapsed_all / completed_now) * max(0, len(pending) - completed_now) / 60.0
                # STRICT OPERATIONAL LOGGING ONLY (zero scores or D_k printed!)
                print(
                    f"[{len(done_gen):2d}/{len(flat_item_ids)}] {iid} | "
                    f"in={rg['input_tokens']} dist={rg['distance_requested_to_query_tokens']:5d} "
                    f"out={rg['output_tokens']:4d} cap={int(rg['hit_cap'])} "
                    f"gen={rg['total_seconds']:5.1f}s cand={rc['total_cand_seconds']:4.1f}s eta={eta_m:4.1f}m",
                    flush=True,
                )

    if budget_stopped:
        (out_dir / "incomplete_budget_stop.json").write_text(
            json.dumps(
                {
                    "status": "incomplete_budget_cutoff",
                    "completed_gen": len(done_gen),
                    "completed_cand": len(done_cand),
                    "total_items": len(flat_item_ids),
                    "budget_log": budget_log,
                    "stopped_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise SystemExit(2)

    gen_rows = [json.loads(l) for l in resp_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    cand_rows = [json.loads(l) for l in cand_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    verify_phase2b1_saved_rows(
        gen_rows=gen_rows,
        cand_rows=cand_rows,
        items_by_id=items_by_id,
        expected_schedule_ids=flat_item_ids,
        expected_binding_sha=binding_sha,
        expected_device=device,
        expected_cap=max_new_tokens,
    )

    ops_by_cond: dict[str, Any] = {}
    for cond in PHASE2B1_CONDITIONS:
        sub_g = [r for r in gen_rows if r["condition"] == cond]
        sub_c = [r for r in cand_rows if r["condition"] == cond]
        outs = sorted(r["output_tokens"] for r in sub_g)
        tots = sorted(r["total_seconds"] for r in sub_g)
        c_alloc = [
            r["memory_measurements"]["cuda_peak_allocated_mb"]
            for r in sub_g
            if (r.get("memory_measurements") or {}).get("cuda_peak_allocated_mb") is not None
        ]
        c_resv = [
            r["memory_measurements"]["cuda_peak_reserved_mb"]
            for r in sub_g
            if (r.get("memory_measurements") or {}).get("cuda_peak_reserved_mb") is not None
        ]
        ops_by_cond[cond] = {
            "n_prompts": len(sub_g),
            "cap_hits": sum(1 for r in sub_g if r["hit_cap"]),
            "mean_output_tokens": round(sum(outs) / len(outs), 1),
            "median_output_tokens": round(0.5 * (outs[len(outs) // 2 - 1] + outs[len(outs) // 2]), 1),
            "mean_gen_seconds": round(sum(tots) / len(tots), 2),
            "mean_cand_seconds": round(sum(r["total_cand_seconds"] for r in sub_c) / len(sub_c), 2),
            "peak_cuda_allocated_mb": round(max(c_alloc), 1) if c_alloc else None,
            "peak_cuda_reserved_mb": round(max(c_resv), 1) if c_resv else None,
        }

    summary = {
        "schema_version": "retrieval_v3_phase2b1_operational_summary_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "binding_sha256": binding_sha,
        "binding": binding,
        "n_prompts": len(gen_rows),
        "responses_jsonl_sha256": sha256_file(resp_p),
        "candidate_scores_jsonl_sha256": sha256_file(cand_p),
        "operational_by_condition": ops_by_cond,
        "total_generation_seconds": round(sum(r["total_seconds"] for r in gen_rows), 2),
        "total_candidate_seconds": round(sum(r["total_cand_seconds"] for r in cand_rows), 2),
        "budget_log": budget_log,
        "note": "Operational summary only (scores and candidate gaps analyzed strictly offline after all 64 prompts complete).",
    }
    write_new_json(summary_p, summary)
    print(json.dumps({"completed": True, "n_prompts": len(gen_rows), "ops_by_condition": ops_by_cond}, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2B.1 64-prompt eval runner (score-blind operational logging).")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/retrieval_v3/phase2b1")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--protocol", type=Path, default=ROOT / "protocols/retrieval_v3_phase2b1.md")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--attn-impl", type=str, default="sdpa")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--authorized-limit-usd", type=float, default=1.25)
    p.add_argument("--rate-per-hr", type=float, default=1.10)
    p.add_argument("--export-buffer-seconds", type=float, default=180.0)
    p.add_argument("--shutdown-buffer-seconds", type=float, default=60.0)
    p.add_argument("--initial-elapsed-pod-seconds", type=float, default=0.0)
    p.add_argument("--unposted-charges-usd", type=float, default=0.0)
    p.add_argument("--reserve-probe-seconds", type=float, default=0.0)
    p.add_argument("--default-prompt-seconds", type=float, default=28.0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    run_phase2b1_eval(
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
        reserve_probe_seconds=args.reserve_probe_seconds,
        default_prompt_seconds=args.default_prompt_seconds,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Phase 2B Evaluation Runner: 4 Fresh 64K Tables x 5 Matched Conditions x 2 Queries = 40 Prompts.

For every prompt in the deterministic counterbalanced Latin-square schedule:
  1. Runs unrestricted free generation (`max_new_tokens = 4096`, `temp = 0.6`, `top_p = 0.95`,
     `enable_thinking = False`, group-shared `derive_group_seed(base_group_id, 42)`), resetting
     KV/conv cache and RNG before every call, zero forward hooks.
  2. Runs separate cache-safe two-candidate likelihood scoring (`score_candidates_from_preserved_cache`)
     in counterbalanced candidate order (`[v1, v2]` vs. `[v2, v1]`), recording exact per-token
     log-probabilities and prefix gaps at k in {1, 2, 5, all}.
  3. Logs operational telemetry ONLY (`suppress_live_scores = True`; zero scores or D_k printed
     during inference; all grading and gap analysis runs offline after all 40 prompts complete).
  4. Enforces pre-table live GraphQL budget cutoff gate, exclusive writes, resumable table batches,
     and strict 40-prompt integrity verification before finalizing `summary.json`.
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
from lfm3_lc.phase2a import check_phase2a_budget_cutoff  # noqa: E402
from lfm3_lc.phase2b import (  # noqa: E402
    PHASE2B_CONDITIONS,
    build_phase2b_condition_schedule,
    compute_candidate_prefix_gaps,
    load_phase2b_dataset,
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

EXPECTED_FP = "877972c76376710f377f06b5"


def _clear_dev(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def verify_phase2b_saved_rows(
    *,
    gen_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
    expected_binding_sha: str,
    expected_device: str,
    expected_cap: int = 4096,
) -> None:
    """Verify exact 40-prompt coverage, hashes, seeds, backend, zero hooks, and prefix gaps."""
    expected_ids = set(items_by_id.keys())
    seen_g: set[str] = set()
    for r in gen_rows:
        iid = r["item_id"]
        if iid in seen_g:
            raise ValueError(f"Duplicate generation row: {iid}")
        seen_g.add(iid)
        it = items_by_id[iid]
        if r.get("provenance_binding_sha256") != expected_binding_sha:
            raise ValueError(f"Binding mismatch on gen {iid}")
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
        seen_c.add(iid)
        it = items_by_id[iid]
        if r.get("provenance_binding_sha256") != expected_binding_sha:
            raise ValueError(f"Binding mismatch on cand {iid}")
        if r.get("device") != expected_device:
            raise ValueError(f"Mixed backend on cand {iid}")
        if r.get("prompt_sha256") != it["prompt_sha256"]:
            raise ValueError(f"Prompt hash mismatch on cand {iid}")
        for k_lbl in ("k1", "k2", "k5", "all"):
            if k_lbl not in (r.get("prefix_gaps") or {}):
                raise ValueError(f"Missing prefix gap {k_lbl} on {iid}")

    if seen_g != expected_ids or seen_c != expected_ids:
        raise ValueError(
            f"Incomplete Phase 2B rows: missing_gen={len(expected_ids - seen_g)}, "
            f"missing_cand={len(expected_ids - seen_c)}"
        )


def run_phase2b_eval(
    *,
    dataset_dir: Path,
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
    initial_elapsed_pod_seconds: float = 0.0,
) -> dict[str, Any]:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Frozen Phase 2B protocol must exist before scoring: {protocol_path}")

    items, prompts, ds_meta = load_phase2b_dataset(dataset_dir)
    items_by_id = {it["item_id"]: it for it in items}
    tables = sorted({it["table_id"] for it in items})
    by_tcq = {(it["table_id"], it["condition"], it["query_tag"]): it for it in items}

    table_schedules: list[tuple[str, list[dict[str, Any]]]] = []
    flat_item_ids: list[str] = []
    for t_idx, tid in enumerate(tables):
        sch = build_phase2b_condition_schedule(t_idx)
        t_items: list[dict[str, Any]] = []
        for q_tag, cond in sch["ordered_cells"]:
            it = by_tcq[(tid, cond, q_tag)]
            assert it["query_order"] == sch["query_order"]
            assert it["condition_order"] == sch["cond_order_by_query"][q_tag]
            t_items.append(it)
            flat_item_ids.append(it["item_id"])
        table_schedules.append((tid, t_items))

    ckpt = checkpoint_manifest_hashes(model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_FP:
        raise ValueError(f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "run_manifest.json"
    summary_p = out_dir / "summary.json"
    resp_p = raw_dir / "responses.jsonl"
    cand_p = raw_dir / "candidate_scores.jsonl"
    if summary_p.exists():
        raise FileExistsError(f"Refusing to overwrite completed Phase 2B summary: {summary_p}")

    exec_id = execution_identity(ROOT, entrypoint=Path(__file__), device=device)
    binding = {
        "schema_version": "retrieval_v3_phase2b_eval_v1",
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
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
        "conditions": list(PHASE2B_CONDITIONS),
        "execution_identity": exec_id,
    }
    binding_sha = sha256_json(binding)

    done_gen: dict[str, dict[str, Any]] = {}
    done_cand: dict[str, dict[str, Any]] = {}
    if resp_p.exists() or cand_p.exists():
        if not resume:
            raise FileExistsError(f"Refusing to overwrite existing Phase 2B outputs without --resume: {out_dir}")
        prev_man = json.loads(manifest_p.read_text(encoding="utf-8"))
        if prev_man.get("binding_sha256") != binding_sha:
            raise ValueError("Resume binding mismatch")
        if resp_p.exists():
            for ln in resp_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    done_gen[r["item_id"]] = r
        if cand_p.exists():
            for ln in cand_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    done_cand[r["item_id"]] = r
    else:
        write_new_json(
            manifest_p,
            {
                "schema_version": "retrieval_v3_phase2b_manifest_v1",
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
        f"[phase2b_eval] total={len(flat_item_ids)} done_gen={len(done_gen)} done_cand={len(done_cand)} "
        f"pending={len(pending)} device={device} cap={max_new_tokens} limit_usd={authorized_limit_usd}",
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

            if authorized_limit_usd is not None:
                live_up = query_live_pod_uptime_seconds()
                elapsed_pod = (
                    live_up if live_up is not None else (initial_elapsed_pod_seconds + (time.perf_counter() - t0_all))
                )
                obs_times = [
                    done_gen[k]["total_seconds"] + done_cand[k]["total_cand_seconds"]
                    for k in done_gen
                    if k in done_cand
                ]
                obs_avg = (sum(obs_times) / len(obs_times)) if obs_times else 35.0
                gate = check_phase2a_budget_cutoff(
                    authorized_limit_usd=authorized_limit_usd,
                    all_in_usd_per_hr=rate_per_hr,
                    elapsed_pod_seconds=elapsed_pod,
                    projected_next_batch_seconds=len(rem_t) * obs_avg,
                    export_buffer_seconds=export_buffer_seconds,
                    contingency_factor=1.0,
                )
                budget_log.append({"table_id": tid, "prompts_remaining_in_table": len(rem_t), **gate})
                print(
                    f"[BUDGET GATE] before {tid}: elapsed={gate['elapsed_pod_seconds']:.0f}s "
                    f"(${gate['elapsed_usd']:.3f}) proj_total=${gate['projected_total_usd']:.3f}/${gate['authorized_limit_usd']:.2f} "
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
                if int(n_in) != int(it["spans"]["input_tokens"]):
                    raise RuntimeError(f"Input token count mismatch on {iid}: {n_in} != {it['spans']['input_tokens']}")

                # 1. Unrestricted free generation (baseline sampling, cap 4096)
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

                # 2. Preserved-cache two-candidate likelihood scoring (prefix gaps k=1, 2, 5, all)
                if iid not in done_cand:
                    p_ids = torch.tensor(
                        [p_ids_list],
                        device=device,
                        dtype=torch.long,
                    )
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
                        prompt_len=int(n_in),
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
                        "input_tokens": int(n_in),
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

    gen_rows = list(done_gen.values())
    cand_rows = list(done_cand.values())
    verify_phase2b_saved_rows(
        gen_rows=gen_rows,
        cand_rows=cand_rows,
        items_by_id=items_by_id,
        expected_binding_sha=binding_sha,
        expected_device=device,
        expected_cap=max_new_tokens,
    )

    ops_by_cond: dict[str, Any] = {}
    for cond in PHASE2B_CONDITIONS:
        sub_g = [r for r in gen_rows if r["condition"] == cond]
        sub_c = [r for r in cand_rows if r["condition"] == cond]
        outs = sorted(r["output_tokens"] for r in sub_g)
        tots = sorted(r["total_seconds"] for r in sub_g)
        c_alloc = [r["memory_measurements"]["cuda_peak_allocated_mb"] for r in sub_g if (r.get("memory_measurements") or {}).get("cuda_peak_allocated_mb") is not None]
        c_resv = [r["memory_measurements"]["cuda_peak_reserved_mb"] for r in sub_g if (r.get("memory_measurements") or {}).get("cuda_peak_reserved_mb") is not None]
        ops_by_cond[cond] = {
            "n_prompts": len(sub_g),
            "cap_hits": sum(1 for r in sub_g if r["hit_cap"]),
            "mean_output_tokens": round(sum(outs) / len(outs), 1),
            "median_output_tokens": round(0.5 * (outs[len(outs) // 2 - 1] + outs[len(outs) // 2]), 1) if len(outs) % 2 == 0 else float(outs[len(outs) // 2]),
            "mean_gen_seconds": round(sum(tots) / len(tots), 2),
            "mean_cand_seconds": round(sum(r["total_cand_seconds"] for r in sub_c) / len(sub_c), 2),
            "peak_cuda_allocated_mb": round(max(c_alloc), 1) if c_alloc else None,
            "peak_cuda_reserved_mb": round(max(c_resv), 1) if c_resv else None,
        }

    summary = {
        "schema_version": "retrieval_v3_phase2b_operational_summary_v1",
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
        "note": "Operational summary only (scores and candidate gaps analyzed strictly offline after all 40 prompts complete).",
    }
    write_new_json(summary_p, summary)
    print(json.dumps({"completed": True, "n_prompts": len(gen_rows), "ops_by_condition": ops_by_cond}, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2B 64K distance vs. distractor eval runner (operational logging only).")
    p.add_argument("--dataset-dir", type=Path, default=ROOT / "data/retrieval_v3/phase2b/dev_64k")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--protocol", type=Path, default=ROOT / "protocols/retrieval_v3_phase2b.md")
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
    p.add_argument("--initial-elapsed-pod-seconds", type=float, default=0.0)
    args = p.parse_args()

    run_phase2b_eval(
        dataset_dir=args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir),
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
        initial_elapsed_pod_seconds=args.initial_elapsed_pod_seconds,
    )


if __name__ == "__main__":
    main()

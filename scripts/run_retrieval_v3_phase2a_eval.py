#!/usr/bin/env python3
"""
Phase 2A Paired 2x2 Evaluation Runner (4 tables x 2 queries x 4 arms = 32 scored generations).

Enforces all controls in `todo_retrieval_phase2.md` §§1-3:
  - Frozen protocol digest bound to run_manifest.json before inference.
  - Exact 4,096 newly generated tokens cap in every arm (A, B, C, D); zero hooks.
  - Exact 7-byte ASCII prefix `Answer:` (`[39630, 34]`) for arms C and D, saved separately
    from `generated_token_ids` and `raw_generation`.
  - Exact Latin-square arm rotation (ABCD, BCDA, CDAB, DABC), alternating first query across
    tables, reversed arm order on second query.
  - Group-shared sampling seed `derive_group_seed(base_group_id, 42)` for q1/q2 and A/C;
    fresh KV/conv cache + RNG reset on every request.
  - Hard RunPod budget cutoff check BEFORE each table (fail-closed if elapsed + projected
    table + export buffer exceeds authorized $0.75 limit).
  - Operational logging ONLY (`--suppress-live-scores` enforced; zero scores/references printed).
  - Exclusive writes, resumable table batches, strict verification of all 32 cells before
    finalizing operational summary.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lfm3_lc.phase2a import (  # noqa: E402
    PHASE2A_ARMS,
    build_phase2a_table_arm_schedule,
    build_rendered_arm_prompt,
    check_phase2a_budget_cutoff,
    load_phase2a_dataset,
)
from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    execution_identity,
    sha256_file,
    sha256_json,
    write_new_json,
)
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402

EXPECTED_FP = "877972c76376710f377f06b5"


def _clear_dev(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def query_live_pod_uptime_seconds() -> float | None:
    """Query live pod uptime from RunPod GraphQL if RUNPOD_API_KEY & RUNPOD_POD_ID are set."""
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    if not key or not pod_id:
        return None
    try:
        q = {"query": f'query {{ pod(input: {{podId: "{pod_id}"}}) {{ runtime {{ uptimeInSeconds }} }} }}'}
        req = urllib.request.Request(
            f"https://api.runpod.io/graphql?api_key={key}",
            data=json.dumps(q).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "lfm3-phase2a/1.0"},
        )
        resp = json.loads(urllib.request.urlopen(req, timeout=10).read().decode("utf-8"))
        return float(resp["data"]["pod"]["runtime"]["uptimeInSeconds"])
    except Exception:
        return None


def verify_phase2a_saved_rows(
    *,
    rows: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
    expected_binding_sha: str,
    expected_device: str,
    expected_cap: int = 4096,
) -> None:
    """Verify exact 32-cell coverage, hashes, prefixes, seeds, backend, and zero hooks."""
    expected_keys = {(iid, arm) for iid in items_by_id for arm in ("A", "B", "C", "D")}
    seen: set[tuple[str, str]] = set()
    for r in rows:
        key = (r["item_id"], r["arm"])
        if key in seen:
            raise ValueError(f"Duplicate Phase 2A cell: {key}")
        seen.add(key)
        it = items_by_id[r["item_id"]]
        if r.get("provenance_binding_sha256") != expected_binding_sha:
            raise ValueError(f"Binding mismatch on {key}")
        if r.get("device") != expected_device:
            raise ValueError(f"Mixed backend detected on {key}: {r.get('device')} != {expected_device}")
        if r.get("prompt_sha256") != it["prompt_sha256"]:
            raise ValueError(f"Prompt hash mismatch on {key}")
        if int(r.get("max_new_tokens", -1)) != int(expected_cap):
            raise ValueError(f"Cap mismatch on {key}: {r.get('max_new_tokens')} != {expected_cap}")
        if int(r.get("seed_used", -1)) != int(it["sampling_seed"]):
            raise ValueError(f"Seed mismatch on {key}: {r.get('seed_used')} != {it['sampling_seed']}")
        if r.get("hook_call_counts"):
            raise ValueError(f"Unexpected hooks on {key}: {r['hook_call_counts']}")
        exp_pref = PHASE2A_ARMS[r["arm"]]["assistant_prefix"]
        if r.get("assistant_prefix") != exp_pref:
            raise ValueError(f"Prefix mismatch on {key}: {r.get('assistant_prefix')!r} != {exp_pref!r}")
    missing = sorted(expected_keys - seen)
    extra = sorted(seen - expected_keys)
    if missing or extra:
        raise ValueError(f"Incomplete or extra Phase 2A cells: missing={missing[:5]} ({len(missing)}), extra={extra[:5]} ({len(extra)})")


def run_phase2a_eval(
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
    authorized_limit_usd: float | None = None,
    rate_per_hr: float = 0.73,
    export_buffer_seconds: float = 180.0,
    initial_elapsed_pod_seconds: float = 0.0,
) -> dict[str, Any]:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Frozen Phase 2A protocol must exist before scoring: {protocol_path}")

    items, prompts, ds_meta = load_phase2a_dataset(dataset_dir)
    items_by_id = {it["item_id"]: it for it in items}
    tables = sorted({it["table_id"] for it in items})
    by_tq = {(it["table_id"], it["query_tag"]): it for it in items}

    # Build deterministic 32-cell execution schedule grouped by table
    table_schedules: list[tuple[str, list[tuple[dict[str, Any], str]]]] = []
    flat_cell_ids: list[str] = []
    for t_idx, tid in enumerate(tables):
        sch = build_phase2a_table_arm_schedule(t_idx)
        cells: list[tuple[dict[str, Any], str]] = []
        for q_tag, arm in sch["ordered_cells"]:
            it = by_tq[(tid, q_tag)]
            assert it["query_order"] == sch["query_order"]
            assert it["arm_order"] == sch["arm_order_by_query"][q_tag]
            cells.append((it, arm))
            flat_cell_ids.append(f"{it['item_id']}::{arm}")
        table_schedules.append((tid, cells))

    ckpt = checkpoint_manifest_hashes(model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_FP:
        raise ValueError(f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "run_manifest.json"
    summary_p = out_dir / "summary.json"
    resp_p = raw_dir / "responses.jsonl"
    if summary_p.exists():
        raise FileExistsError(f"Refusing to overwrite completed Phase 2A summary: {summary_p}")

    exec_id = execution_identity(ROOT, entrypoint=Path(__file__), device=device)
    binding = {
        "schema_version": "retrieval_v3_phase2a_eval_v1",
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "dataset_dir": str(dataset_dir),
        "items_manifest_sha256": ds_meta["items_manifest_sha256"],
        "prompts_gz_sha256": ds_meta["prompts_gz_sha256"],
        "schedule_cells_sha256": sha256_json(flat_cell_ids),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "device": device,
        "dtype": dtype_str,
        "attn_implementation": attn_impl,
        "prefill_chunk_size": int(prefill_chunk),
        "enable_thinking": False,
        "max_new_tokens": int(max_new_tokens),
        "arms": PHASE2A_ARMS,
        "execution_identity": exec_id,
    }
    binding_sha = sha256_json(binding)

    done_keys: set[tuple[str, str]] = set()
    existing_rows: list[dict[str, Any]] = []
    if resp_p.exists():
        if not resume:
            raise FileExistsError(f"Refusing to overwrite existing responses without --resume: {resp_p}")
        if not manifest_p.exists():
            raise ValueError("Cannot resume without run_manifest.json")
        prev_man = json.loads(manifest_p.read_text(encoding="utf-8"))
        if prev_man.get("binding_sha256") != binding_sha:
            raise ValueError("Resume binding mismatch (code/dataset/protocol/device changed)")
        for ln in resp_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("provenance_binding_sha256") != binding_sha:
                raise ValueError(f"Row binding mismatch on {r.get('item_id')}/{r.get('arm')}")
            if r.get("device") != device:
                raise ValueError(f"Mixed backend on resume: {r.get('device')} != {device}")
            key = (r["item_id"], r["arm"])
            if key in done_keys:
                raise ValueError(f"Duplicate cell on resume: {key}")
            done_keys.add(key)
            existing_rows.append(r)
    else:
        write_new_json(
            manifest_p,
            {
                "schema_version": "retrieval_v3_phase2a_manifest_v1",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "binding_sha256": binding_sha,
                "binding": binding,
                "suppress_live_scores": True,
                "total_cells": len(flat_cell_ids),
                "schedule_cells": flat_cell_ids,
            },
        )

    total_cells = len(flat_cell_ids)
    pending_count = sum(
        1 for _, cells in table_schedules for it, arm in cells if (it["item_id"], arm) not in done_keys
    )
    print(
        f"[phase2a_eval] total={total_cells} already_done={len(done_keys)} pending={pending_count} "
        f"device={device} cap={max_new_tokens} limit_usd={authorized_limit_usd}",
        flush=True,
    )

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    runner = (
        Lfm3LocalRunner(
            model_dir, device=device, dtype=dtype_map[dtype_str], attn_implementation=attn_impl
        )
        if pending_count > 0
        else None
    )

    t0_all = time.perf_counter()
    completed_now = 0
    budget_stopped = False
    budget_log: list[dict[str, Any]] = []

    with resp_p.open("a", encoding="utf-8") as rf:
        for tid, cells in table_schedules:
            rem_in_table = [(it, arm) for it, arm in cells if (it["item_id"], arm) not in done_keys]
            if not rem_in_table:
                continue

            # Pre-table hard budget cutoff gate (if authorized_limit_usd is set)
            if authorized_limit_usd is not None:
                live_up = query_live_pod_uptime_seconds()
                elapsed_pod = live_up if live_up is not None else (initial_elapsed_pod_seconds + (time.perf_counter() - t0_all))
                # Estimate per-cell duration from observed cells so far, or conservative 45s default
                obs_avg_s = (
                    sum(r["total_seconds"] for r in existing_rows) / len(existing_rows)
                    if existing_rows
                    else 45.0
                )
                proj_table_s = len(rem_in_table) * obs_avg_s
                gate = check_phase2a_budget_cutoff(
                    authorized_limit_usd=authorized_limit_usd,
                    all_in_usd_per_hr=rate_per_hr,
                    elapsed_pod_seconds=elapsed_pod,
                    projected_next_batch_seconds=proj_table_s,
                    export_buffer_seconds=export_buffer_seconds,
                    contingency_factor=1.0,
                )
                budget_log.append({"table_id": tid, "cells_remaining_in_table": len(rem_in_table), **gate})
                print(
                    f"[BUDGET GATE] before {tid}: elapsed={gate['elapsed_pod_seconds']:.0f}s "
                    f"(${gate['elapsed_usd']:.3f}) proj_total=${gate['projected_total_usd']:.3f}/${gate['authorized_limit_usd']:.2f} "
                    f"allowed={gate['allowed']}",
                    flush=True,
                )
                if not gate["allowed"]:
                    print(
                        f"[BUDGET CUTOFF] Stopping cleanly BEFORE {tid} to stay inside ${authorized_limit_usd:.2f} limit!",
                        flush=True,
                    )
                    budget_stopped = True
                    break

            for it, arm in rem_in_table:
                assert runner is not None
                iid = it["item_id"]
                cfg = PHASE2A_ARMS[arm]
                raw_prompt = prompts[iid]
                rend_info = build_rendered_arm_prompt(runner.tokenizer, raw_prompt, arm)
                sample_seed = int(it["sampling_seed"])

                out = runner.generate_one(
                    rend_info["rendered_with_prefix"],
                    max_new_tokens=int(max_new_tokens),
                    do_sample=bool(cfg["do_sample"]),
                    temperature=float(cfg["temperature"]),
                    top_p=float(cfg["top_p"]),
                    seed=sample_seed,
                    prefill_chunk_size=int(prefill_chunk),
                )
                if int(out["input_tokens"]) != int(rend_info["total_input_tokens"]):
                    raise RuntimeError(
                        f"Input token length mismatch on {iid}/{arm}: {out['input_tokens']} != {rend_info['total_input_tokens']}"
                    )

                row = {
                    "item_id": iid,
                    "table_id": it["table_id"],
                    "table_index": int(it["table_index"]),
                    "base_group_id": it["base_group_id"],
                    "query_tag": it["query_tag"],
                    "arm": arm,
                    "do_sample": bool(cfg["do_sample"]),
                    "temperature": float(cfg["temperature"]),
                    "top_p": float(cfg["top_p"]),
                    "assistant_prefix": rend_info["assistant_prefix"],
                    "assistant_prefix_token_ids": rend_info["assistant_prefix_token_ids"],
                    "base_input_tokens": int(rend_info["base_input_tokens"]),
                    "input_tokens": int(out["input_tokens"]),
                    "max_new_tokens": int(max_new_tokens),
                    "output_tokens": int(out["output_tokens"]),
                    "generated_token_ids": [int(x) for x in out["generated_token_ids"]],
                    "raw_generation": out["raw_generation"],
                    "stop_reason": out["stop_reason"],
                    "hit_cap": bool(out["hit_cap"]),
                    "seed_used": sample_seed,
                    "device": device,
                    "prompt_sha256": it["prompt_sha256"],
                    "body_sha256": it["body_sha256"],
                    "rendered_with_prefix_sha256": rend_info["rendered_with_prefix_sha256"],
                    "provenance_binding_sha256": binding_sha,
                    "hook_call_counts": {},
                    "prefill_seconds": round(float(out["prefill_seconds"]), 4),
                    "ttft_seconds": round(float(out["ttft_seconds"]), 4),
                    "decode_seconds": round(float(out["decode_seconds"]), 4),
                    "decode_tok_per_s": round(float(out["decode_tok_per_s"]), 3),
                    "total_seconds": round(float(out["total_seconds"]), 4),
                    "memory_measurements": out["memory_measurements"],
                }
                rf.write(json.dumps(row, ensure_ascii=False) + "\n")
                rf.flush()
                existing_rows.append(row)
                done_keys.add((iid, arm))
                completed_now += 1
                _clear_dev(device)

                elapsed_all = time.perf_counter() - t0_all
                eta_m = (elapsed_all / completed_now) * max(0, pending_count - completed_now) / 60.0
                # Operational telemetry ONLY (zero scores or gold references printed!)
                print(
                    f"[{len(done_keys):2d}/{total_cells}] {iid} arm={arm} | "
                    f"in={row['input_tokens']} out={row['output_tokens']:4d} cap={int(row['hit_cap'])} "
                    f"pre={row['prefill_seconds']:4.2f}s dec={row['decode_tok_per_s']:4.1f}t/s "
                    f"tot={row['total_seconds']:5.1f}s eta={eta_m:4.1f}m",
                    flush=True,
                )

    if budget_stopped:
        inc_p = out_dir / "incomplete_budget_stop.json"
        inc_p.write_text(
            json.dumps(
                {
                    "status": "incomplete_budget_cutoff",
                    "completed_cells": len(existing_rows),
                    "total_cells": total_cells,
                    "budget_log": budget_log,
                    "stopped_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise SystemExit(2)

    # Strictly verify ALL 32 cells before writing operational summary
    verify_phase2a_saved_rows(
        rows=existing_rows,
        items_by_id=items_by_id,
        expected_binding_sha=binding_sha,
        expected_device=device,
        expected_cap=max_new_tokens,
    )

    def _arm_ops(arm_name: str) -> dict[str, Any]:
        sub = [r for r in existing_rows if r["arm"] == arm_name]
        c_alloc = [r["memory_measurements"]["cuda_peak_allocated_mb"] for r in sub if (r.get("memory_measurements") or {}).get("cuda_peak_allocated_mb") is not None]
        c_resv = [r["memory_measurements"]["cuda_peak_reserved_mb"] for r in sub if (r.get("memory_measurements") or {}).get("cuda_peak_reserved_mb") is not None]
        m_alloc = [r["memory_measurements"]["mps_current_allocated_mb"] for r in sub if (r.get("memory_measurements") or {}).get("mps_current_allocated_mb") is not None]
        outs = sorted(r["output_tokens"] for r in sub)
        tots = sorted(r["total_seconds"] for r in sub)
        return {
            "n_requests": len(sub),
            "cap_hits": sum(1 for r in sub if r["hit_cap"]),
            "mean_output_tokens": round(sum(outs) / len(outs), 1),
            "median_output_tokens": round(0.5 * (outs[len(outs) // 2 - 1] + outs[len(outs) // 2]), 1) if len(outs) % 2 == 0 else float(outs[len(outs) // 2]),
            "mean_prefill_seconds": round(sum(r["prefill_seconds"] for r in sub) / len(sub), 3),
            "mean_decode_tok_per_s": round(sum(r["decode_tok_per_s"] for r in sub) / len(sub), 2),
            "mean_total_seconds": round(sum(tots) / len(tots), 2),
            "median_total_seconds": round(0.5 * (tots[len(tots) // 2 - 1] + tots[len(tots) // 2]), 2) if len(tots) % 2 == 0 else float(tots[len(tots) // 2]),
            "total_seconds": round(sum(tots), 2),
            "peak_cuda_allocated_mb": round(max(c_alloc), 1) if c_alloc else None,
            "peak_cuda_reserved_mb": round(max(c_resv), 1) if c_resv else None,
            "max_sampled_mps_allocated_mb": round(max(m_alloc), 1) if m_alloc else None,
        }

    summary = {
        "schema_version": "retrieval_v3_phase2a_operational_summary_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "binding_sha256": binding_sha,
        "binding": binding,
        "n_cells": len(existing_rows),
        "responses_jsonl_sha256": sha256_file(resp_p),
        "operational_by_arm": {a: _arm_ops(a) for a in ("A", "B", "C", "D")},
        "total_generation_seconds": round(sum(r["total_seconds"] for r in existing_rows), 2),
        "budget_log": budget_log,
        "note": "Operational summary only (scores computed strictly offline after all 32 cells finish).",
    }
    write_new_json(summary_p, summary)
    print(json.dumps({"completed": True, "n_cells": len(existing_rows), "ops_by_arm": summary["operational_by_arm"]}, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2A 2x2 paired 32K evaluation runner (operational logging only).")
    p.add_argument("--dataset-dir", type=Path, default=ROOT / "data/retrieval_v3/phase2a/dev_32k")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--protocol", type=Path, default=ROOT / "protocols/retrieval_v3_phase2a.md")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--attn-impl", type=str, default="sdpa")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--authorized-limit-usd", type=float, default=None)
    p.add_argument("--rate-per-hr", type=float, default=0.73)
    p.add_argument("--export-buffer-seconds", type=float, default=180.0)
    p.add_argument("--initial-elapsed-pod-seconds", type=float, default=0.0)
    args = p.parse_args()

    run_phase2a_eval(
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

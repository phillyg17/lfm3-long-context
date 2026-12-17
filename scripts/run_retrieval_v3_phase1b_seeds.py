#!/usr/bin/env python3
"""
Phase 1B Section B.3: Multi-seed repeatability of 16K baseline A/B on Apple M1 Max MPS.

Reuses existing seed-42 baseline A/B generations from Phase 1 read-only, and runs fresh
baseline A/B generations for run_seeds 43 and 44 across all 16 groups (64 new generations).

Invariants:
  - Exact prompt bytes from `data/retrieval_v3/phase1_local_16k` (read-only, SHA256-verified).
  - Exact pinned LFM3-1.7B (`877972c76376710f377f06b5`), MPS BF16, SDPA, prefill_chunk=4096,
    enable_thinking=False, temperature=0.6, top_p=0.95, max_new_tokens=4096.
  - Per-group seed derived via `derive_group_seed(base_group_id, run_seed)` so A and B share
    the exact same RNG seed within each (base_group_id, run_seed) pair.
  - Baseline only (zero hooks), cache + RNG reset per request.
  - Operational telemetry only during execution (`--suppress-live-scores` enforced; offline grading).
  - Exclusive writes & verified resume on identical provenance binding.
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

from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    execution_identity,
    sha256_file,
    sha256_json,
    write_new_json,
)
from lfm3_lc.retrieval_v3 import derive_group_seed, load_phase1_dataset  # noqa: E402
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402

EXPECTED_FP = "877972c76376710f377f06b5"


def _clear_device_cache(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def build_seed_schedule(
    items: list[dict[str, Any]],
    *,
    run_seeds: list[int],
    variants: tuple[str, ...] = ("A", "B"),
) -> list[dict[str, Any]]:
    """Build deterministic in-memory schedule with fresh derived group-shared seeds."""
    selected = [it for it in items if it["variant"] in variants]
    selected.sort(key=lambda x: (int(x["group_index"]), x["variant"]))
    entries: list[dict[str, Any]] = []
    for rs in run_seeds:
        for it in selected:
            derived = derive_group_seed(it["base_group_id"], run_seed=int(rs))
            entries.append(
                {
                    "run_seed": int(rs),
                    "derived_seed": int(derived),
                    "item_id": it["item_id"],
                    "base_group_id": it["base_group_id"],
                    "group_index": int(it["group_index"]),
                    "variant": it["variant"],
                    "prompt_sha256": it["prompt_sha256"],
                    "expected_input_tokens": int(it["spans"]["input_tokens"]),
                }
            )
    return entries


def run_multiseed_baseline_ab(
    *,
    dataset_dir: Path,
    model_dir: Path,
    out_dir: Path,
    run_seeds: list[int],
    device: str = "mps",
    dtype_str: str = "bfloat16",
    attn_impl: str = "sdpa",
    max_new_tokens: int = 4096,
    temperature: float = 0.6,
    top_p: float = 0.95,
    prefill_chunk: int = 4096,
    resume: bool = False,
) -> dict[str, Any]:
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")

    items, prompts, ds_meta = load_phase1_dataset(dataset_dir)
    entries = build_seed_schedule(items, run_seeds=run_seeds, variants=("A", "B"))
    if not entries:
        raise ValueError("Empty schedule")

    ckpt = checkpoint_manifest_hashes(model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_FP:
        raise ValueError(f"Unexpected checkpoint_fingerprint: {ckpt['checkpoint_fingerprint']} != {EXPECTED_FP}")

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "run_manifest.json"
    summary_p = out_dir / "summary.json"
    resp_p = raw_dir / "responses.jsonl"

    if summary_p.exists():
        raise FileExistsError(f"Refusing to overwrite completed run summary: {summary_p}")

    exec_id = execution_identity(ROOT, entrypoint=Path(__file__), device=device)
    binding = {
        "schema_version": "retrieval_v3_phase1b_multiseed_ab_v1",
        "dataset_dir": str(dataset_dir),
        "items_manifest_sha256": ds_meta["items_manifest_sha256"],
        "prompts_gz_sha256": ds_meta["prompts_gz_sha256"],
        "run_seeds": [int(s) for s in run_seeds],
        "schedule_sha256": sha256_json(entries),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "arm": "baseline",
        "device": device,
        "dtype": dtype_str,
        "attn_implementation": attn_impl,
        "prefill_chunk_size": int(prefill_chunk),
        "enable_thinking": False,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": bool(temperature > 0.0),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "execution_identity": exec_id,
    }
    binding_sha = sha256_json(binding)

    done_keys: set[tuple[int, str]] = set()
    existing_rows: list[dict[str, Any]] = []
    if resp_p.exists():
        if not resume:
            raise FileExistsError(f"Refusing to overwrite existing responses without --resume: {resp_p}")
        prev_man = json.loads(manifest_p.read_text(encoding="utf-8"))
        if prev_man.get("binding_sha256") != binding_sha:
            raise ValueError("Resume binding mismatch")
        for ln in resp_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("provenance_binding_sha256") != binding_sha:
                raise ValueError(f"Row binding mismatch on {r.get('item_id')}/seed{r.get('run_seed')}")
            key = (int(r["run_seed"]), r["item_id"])
            if key in done_keys:
                raise ValueError(f"Duplicate row on resume: {key}")
            done_keys.add(key)
            existing_rows.append(r)
    else:
        write_new_json(
            manifest_p,
            {
                "schema_version": "retrieval_v3_phase1b_multiseed_manifest_v1",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "binding_sha256": binding_sha,
                "binding": binding,
                "suppress_live_scores": True,
                "total_requests": len(entries),
                "schedule": entries,
            },
        )

    pending = [e for e in entries if (e["run_seed"], e["item_id"]) not in done_keys]
    print(
        f"[phase1b_seeds] total={len(entries)} already_done={len(done_keys)} pending={len(pending)} "
        f"run_seeds={run_seeds} device={device} cap={max_new_tokens}",
        flush=True,
    )

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    runner = (
        Lfm3LocalRunner(
            model_dir,
            device=device,
            dtype=dtype_map[dtype_str],
            attn_implementation=attn_impl,
        )
        if pending
        else None
    )

    t0_all = time.perf_counter()
    completed_now = 0
    with resp_p.open("a", encoding="utf-8") as rf:
        for e in pending:
            assert runner is not None
            iid = e["item_id"]
            raw_prompt = prompts[iid]
            rendered, _ = runner.render_prompt(raw_prompt, enable_thinking=False)
            out = runner.generate_one(
                rendered,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0.0),
                temperature=temperature,
                top_p=top_p,
                seed=e["derived_seed"],
                prefill_chunk_size=prefill_chunk,
            )
            if int(out["input_tokens"]) != e["expected_input_tokens"]:
                raise RuntimeError(
                    f"Input token length mismatch on {iid}: {out['input_tokens']} != {e['expected_input_tokens']}"
                )
            row = {
                "item_id": iid,
                "base_group_id": e["base_group_id"],
                "group_index": e["group_index"],
                "variant": e["variant"],
                "arm": "baseline",
                "run_seed": e["run_seed"],
                "seed_used": e["derived_seed"],
                "prompt_sha256": e["prompt_sha256"],
                "provenance_binding_sha256": binding_sha,
                "hook_call_counts": {},
                "input_tokens": int(out["input_tokens"]),
                "output_tokens": int(out["output_tokens"]),
                "generated_token_ids": [int(x) for x in out["generated_token_ids"]],
                "raw_generation": out["raw_generation"],
                "stop_reason": out["stop_reason"],
                "hit_cap": bool(out["hit_cap"]),
                "prefill_seconds": round(float(out["prefill_seconds"]), 4),
                "decode_seconds": round(float(out["decode_seconds"]), 4),
                "decode_tok_per_s": round(float(out["decode_tok_per_s"]), 3),
                "total_seconds": round(float(out["total_seconds"]), 4),
                "memory_measurements": out["memory_measurements"],
            }
            rf.write(json.dumps(row, ensure_ascii=False) + "\n")
            rf.flush()
            existing_rows.append(row)
            completed_now += 1
            _clear_device_cache(device)

            elapsed_all = time.perf_counter() - t0_all
            eta_m = (elapsed_all / completed_now) * (len(pending) - completed_now) / 60.0
            print(
                f"[{len(done_keys) + completed_now:2d}/{len(entries)}] rs={e['run_seed']} {iid} | "
                f"seed={e['derived_seed']} in={row['input_tokens']} out={row['output_tokens']:4d} "
                f"cap={int(row['hit_cap'])} pre={row['prefill_seconds']:5.1f}s "
                f"dec={row['decode_tok_per_s']:4.1f}t/s eta={eta_m:5.1f}m",
                flush=True,
            )

    expected_keys = {(e["run_seed"], e["item_id"]) for e in entries}
    actual_keys = {(int(r["run_seed"]), r["item_id"]) for r in existing_rows}
    if expected_keys != actual_keys or len(existing_rows) != len(expected_keys):
        raise RuntimeError(f"Coverage mismatch: {len(existing_rows)} vs {len(expected_keys)}")

    # Verify saved seeds match derive_group_seed exactly
    for r in existing_rows:
        exp_s = derive_group_seed(r["base_group_id"], run_seed=int(r["run_seed"]))
        if int(r["seed_used"]) != exp_s:
            raise RuntimeError(f"Saved seed mismatch on {r['item_id']}/rs={r['run_seed']}: {r['seed_used']} != {exp_s}")

    m_alloc = [
        r["memory_measurements"]["mps_current_allocated_mb"]
        for r in existing_rows
        if (r.get("memory_measurements") or {}).get("mps_current_allocated_mb") is not None
    ]
    ops_by_seed = {}
    for rs in run_seeds:
        sub = [r for r in existing_rows if int(r["run_seed"]) == int(rs)]
        ops_by_seed[str(rs)] = {
            "n_requests": len(sub),
            "cap_hits": sum(1 for r in sub if r["hit_cap"]),
            "mean_output_tokens": round(sum(r["output_tokens"] for r in sub) / len(sub), 1),
            "mean_prefill_seconds": round(sum(r["prefill_seconds"] for r in sub) / len(sub), 3),
            "mean_decode_tok_per_s": round(sum(r["decode_tok_per_s"] for r in sub) / len(sub), 2),
            "total_seconds": round(sum(r["total_seconds"] for r in sub), 2),
        }

    summary = {
        "schema_version": "retrieval_v3_phase1b_multiseed_operational_summary_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "binding_sha256": binding_sha,
        "binding": binding,
        "n_requests": len(existing_rows),
        "responses_jsonl_sha256": sha256_file(resp_p),
        "max_sampled_mps_allocated_mb": round(max(m_alloc), 1) if m_alloc else None,
        "operational_by_run_seed": ops_by_seed,
        "total_seconds": round(sum(r["total_seconds"] for r in existing_rows), 2),
        "note": "Operational summary only (scores computed offline).",
    }
    write_new_json(summary_p, summary)
    print(json.dumps({"completed": True, "n_requests": len(existing_rows), "ops": ops_by_seed}, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1B multi-seed baseline A/B repeatability runner.")
    p.add_argument("--dataset-dir", type=Path, default=ROOT / "data/retrieval_v3/phase1_local_16k")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--run-seeds", type=int, nargs="+", required=True)
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--attn-impl", type=str, default="sdpa")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    run_multiseed_baseline_ab(
        dataset_dir=args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir),
        model_dir=args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir),
        out_dir=args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir),
        run_seeds=args.run_seeds,
        device=args.device,
        dtype_str=args.dtype,
        attn_impl=args.attn_impl,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        prefill_chunk=args.prefill_chunk,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

"""
Retrieval v3 Phase 1 behavioral runner (local M1 Max MPS and Modal L4 CUDA worker).

Enforces all shared scientific controls (todo_retrieval_followup.md §Shared Controls):
  - Exact pinned LFM3-1.7B BF16, SDPA, 4096 prefill chunks, thinking disabled.
  - Sampling temp=0.6, top_p=0.95, seed derived from `base_group_id` (shared across A–F and arms).
  - Counterbalanced arm order (`item["arm_order"]`) within every group and variant.
  - Explicit KV/conv cache + RNG reset per request; exact 6-global-layer hook verification.
  - Always saves `generated_token_ids`, latency, peak CUDA or sampled MPS memory.
  - `--suppress-live-scores` ON BY DEFAULT: logs operational metrics only (ZERO scores in stdout/stderr!).
  - Exclusive writes & verified resume on identical provenance binding.
"""

from __future__ import annotations

import argparse
import contextlib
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
from lfm3_lc.retrieval_v3 import load_phase1_dataset  # noqa: E402
from lfm3_lc.runner import GLOBAL_LAYERS, Lfm3LocalRunner, global_logit_scale_intervention  # noqa: E402

EXPECTED_FP = "877972c76376710f377f06b5"


def _clear_device_cache(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def run_phase1_behavioral(
    *,
    dataset_dir: Path,
    model_dir: Path,
    out_dir: Path,
    device: str = "mps",
    dtype_str: str = "bfloat16",
    attn_impl: str = "sdpa",
    max_new_tokens: int = 4096,
    temperature: float = 0.6,
    top_p: float = 0.95,
    prefill_chunk: int = 4096,
    group_start: int | None = None,
    group_end: int | None = None,
    suppress_live_scores: bool = True,
    resume: bool = False,
) -> dict[str, Any]:
    items, prompts, ds_meta = load_phase1_dataset(dataset_dir)
    if group_start is not None or group_end is not None:
        lo = group_start if group_start is not None else 0
        hi = group_end if group_end is not None else 10**9
        items = [it for it in items if lo <= int(it["group_index"]) < hi]
    if not items:
        raise ValueError("No items selected for execution")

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
        "schema_version": "retrieval_v3_phase1_behavioral_v1",
        "dataset_dir": str(dataset_dir),
        "items_manifest_sha256": ds_meta["items_manifest_sha256"],
        "prompts_gz_sha256": ds_meta["prompts_gz_sha256"],
        "selected_item_ids_sha256": sha256_json([it["item_id"] for it in items]),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "device": device,
        "dtype": dtype_str,
        "attn_implementation": attn_impl,
        "prefill_chunk_size": int(prefill_chunk),
        "enable_thinking": False,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": bool(temperature > 0.0),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "arms": {"baseline": {"c": 0.0, "l0": 8192}, "scaled": {"c": 0.10, "l0": 8192}},
        "execution_identity": exec_id,
    }
    binding_sha = sha256_json(binding)

    done_keys: set[tuple[str, str]] = set()
    existing_rows: list[dict[str, Any]] = []
    if resp_p.exists():
        if not resume:
            raise FileExistsError(f"Refusing to overwrite existing responses without --resume: {resp_p}")
        if not manifest_p.exists():
            raise ValueError(f"Cannot resume without existing run_manifest.json in {out_dir}")
        prev_man = json.loads(manifest_p.read_text(encoding="utf-8"))
        if prev_man.get("binding_sha256") != binding_sha:
            raise ValueError("Resume binding mismatch — start a fresh output directory")
        for ln in resp_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("provenance_binding_sha256") != binding_sha:
                raise ValueError(f"Row binding mismatch on {r.get('item_id')}/{r.get('arm')}")
            key = (r["item_id"], r["arm"])
            if key in done_keys:
                raise ValueError(f"Duplicate row in resume file: {key}")
            done_keys.add(key)
            existing_rows.append(r)
    else:
        write_new_json(
            manifest_p,
            {
                "schema_version": "retrieval_v3_phase1_run_manifest_v1",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "binding_sha256": binding_sha,
                "binding": binding,
                "suppress_live_scores": bool(suppress_live_scores),
                "total_pairs": len(items),
                "total_requests": 2 * len(items),
            },
        )

    # Build ordered execution schedule honoring counterbalanced per-item arm_order
    schedule: list[tuple[dict[str, Any], str]] = []
    for it in items:
        for arm in it["arm_order"]:
            if (it["item_id"], arm) not in done_keys:
                schedule.append((it, arm))

    print(
        f"[v3_phase1_behavioral] total_reqs={2*len(items)} already_done={len(done_keys)} pending={len(schedule)} "
        f"device={device} cap={max_new_tokens} suppress_live_scores={suppress_live_scores}",
        flush=True,
    )

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if schedule:
        runner = Lfm3LocalRunner(
            model_dir,
            device=device,
            dtype=dtype_map[dtype_str],
            attn_implementation=attn_impl,
        )
    else:
        runner = None

    t0_all = time.perf_counter()
    completed_now = 0
    with resp_p.open("a", encoding="utf-8") as rf:
        for it, arm in schedule:
            assert runner is not None
            iid = it["item_id"]
            raw_prompt = prompts[iid]
            rendered, _ = runner.render_prompt(raw_prompt, enable_thinking=False)
            sample_seed = int(it["sampling_seed"])

            ctx = (
                global_logit_scale_intervention(runner.model, c=0.10, l0=8192, mode="scale")
                if arm == "scaled"
                else contextlib.nullcontext(None)
            )
            with ctx as tracker:
                out = runner.generate_one(
                    rendered,
                    max_new_tokens=max_new_tokens,
                    do_sample=(temperature > 0.0),
                    temperature=temperature,
                    top_p=top_p,
                    seed=sample_seed,
                    prefill_chunk_size=prefill_chunk,
                )

            # Verify exact hook activation invariant immediately
            if arm == "scaled":
                assert tracker is not None
                active_layers = sorted(int(k) for k, v in tracker["call_counts"].items() if int(v) > 0)
                if tuple(active_layers) != GLOBAL_LAYERS:
                    raise RuntimeError(f"Unexpected scaled hook layers on {iid}: {active_layers}")
                hook_counts = {str(k): int(v) for k, v in tracker["call_counts"].items()}
            else:
                hook_counts = {}

            row = {
                "item_id": iid,
                "base_group_id": it["base_group_id"],
                "group_index": int(it["group_index"]),
                "variant": it["variant"],
                "arm": arm,
                "arm_order": list(it["arm_order"]),
                "prompt_sha256": it["prompt_sha256"],
                "provenance_binding_sha256": binding_sha,
                "seed_used": sample_seed,
                "hook_call_counts": hook_counts,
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
            avg_s = elapsed_all / completed_now
            eta_m = avg_s * (len(schedule) - completed_now) / 60.0
            # Operational telemetry ONLY (zero scores printed!)
            print(
                f"[{len(done_keys) + completed_now:3d}/{2*len(items)}] {iid} ({arm:8s}) | "
                f"in={row['input_tokens']} out={row['output_tokens']:4d} cap={int(row['hit_cap'])} "
                f"pre={row['prefill_seconds']:5.1f}s dec={row['decode_tok_per_s']:4.1f}t/s eta={eta_m:5.1f}m",
                flush=True,
            )

    # Final completeness & pairing verification
    expected_pairs = {(it["item_id"], arm) for it in items for arm in ("baseline", "scaled")}
    actual_pairs = {(r["item_id"], r["arm"]) for r in existing_rows}
    if expected_pairs != actual_pairs or len(existing_rows) != len(expected_pairs):
        raise RuntimeError(f"Incomplete or duplicate responses: got {len(existing_rows)} vs expected {len(expected_pairs)}")

    # Operational summary ONLY (no accuracy scores inside operational summary!)
    def _arm_ops(arm_name: str) -> dict[str, Any]:
        ar = [r for r in existing_rows if r["arm"] == arm_name]
        c_alloc = [r["memory_measurements"]["cuda_peak_allocated_mb"] for r in ar if r["memory_measurements"].get("cuda_peak_allocated_mb") is not None]
        c_resv = [r["memory_measurements"]["cuda_peak_reserved_mb"] for r in ar if r["memory_measurements"].get("cuda_peak_reserved_mb") is not None]
        m_alloc = [r["memory_measurements"]["mps_current_allocated_mb"] for r in ar if r["memory_measurements"].get("mps_current_allocated_mb") is not None]
        return {
            "n_requests": len(ar),
            "cap_hits": sum(1 for r in ar if r["hit_cap"]),
            "mean_input_tokens": round(sum(r["input_tokens"] for r in ar) / len(ar), 1),
            "mean_output_tokens": round(sum(r["output_tokens"] for r in ar) / len(ar), 1),
            "mean_prefill_seconds": round(sum(r["prefill_seconds"] for r in ar) / len(ar), 3),
            "mean_decode_tok_per_s": round(sum(r["decode_tok_per_s"] for r in ar) / len(ar), 2),
            "mean_total_seconds": round(sum(r["total_seconds"] for r in ar) / len(ar), 3),
            "total_seconds": round(sum(r["total_seconds"] for r in ar), 2),
            "peak_cuda_allocated_mb": round(max(c_alloc), 1) if c_alloc else None,
            "peak_cuda_reserved_mb": round(max(c_resv), 1) if c_resv else None,
            "max_sampled_mps_allocated_mb": round(max(m_alloc), 1) if m_alloc else None,
        }

    summary = {
        "schema_version": "retrieval_v3_phase1_operational_summary_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "binding_sha256": binding_sha,
        "binding": binding,
        "n_pairs": len(items),
        "n_requests": len(existing_rows),
        "responses_jsonl_sha256": sha256_file(resp_p),
        "operational_by_arm": {
            "baseline": _arm_ops("baseline"),
            "scaled": _arm_ops("scaled"),
        },
        "note": "Operational summary only (scores computed strictly offline after all frozen shards finish).",
    }
    write_new_json(summary_p, summary)
    print(json.dumps({"completed": True, "n_requests": len(existing_rows), "operational_by_arm": summary["operational_by_arm"]}, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Retrieval v3 Phase 1 behavioral runner (operational logging only).")
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--attn-impl", type=str, default="sdpa")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--group-start", type=int, default=None)
    p.add_argument("--group-end", type=int, default=None)
    p.add_argument("--suppress-live-scores", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    run_phase1_behavioral(
        dataset_dir=args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir),
        model_dir=args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir),
        out_dir=args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir),
        device=args.device,
        dtype_str=args.dtype,
        attn_impl=args.attn_impl,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        prefill_chunk=args.prefill_chunk,
        group_start=args.group_start,
        group_end=args.group_end,
        suppress_live_scores=args.suppress_live_scores,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

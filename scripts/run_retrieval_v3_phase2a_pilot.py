#!/usr/bin/env python3
"""
Phase 2A Timing, Baseline Parity, Greedy Argmax, and Prefix-Boundary Pilot.

Runs strictly on the separate unscored timing table (`data/retrieval_v3/phase2a/timing_32k`,
seed 320000) with a short cap (`--max-new-tokens 128` by default) to:
  1. Verify Arm A reproduces `Lfm3LocalRunner.generate_one` bit-for-bit on identical seed/prompt/device.
  2. Verify Arm B greedy argmax is 100% deterministic across repeated runs.
  3. Verify Arms C and D append exact 7-byte ASCII `Answer:` (`[39630, 34]`) with unchanged
     pre-prefix input tokens and save the prefix separately from newly generated tokens.
  4. Measure 32K prefill seconds, decode tok/s, and peak VRAM/MPS memory across all 4 arms
     and reforecast 32-cell Phase 2A wall time & cost against the $0.75 RunPod limit.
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

from lfm3_lc.phase2a import (  # noqa: E402
    PHASE2A_ARMS,
    build_rendered_arm_prompt,
    check_phase2a_budget_cutoff,
    load_phase2a_dataset,
)
from lfm3_lc.provenance import checkpoint_manifest_hashes, write_new_json  # noqa: E402
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402

EXPECTED_FP = "877972c76376710f377f06b5"


def _clear_dev(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def run_single_arm_generation(
    *,
    runner: Lfm3LocalRunner,
    raw_prompt: str,
    arm: str,
    sampling_seed: int,
    max_new_tokens: int,
    prefill_chunk: int = 4096,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Shared single-cell generation helper for Phase 2A (prefix kept separate from continuation)."""
    cfg = PHASE2A_ARMS[arm]
    rend_info = build_rendered_arm_prompt(runner.tokenizer, raw_prompt, arm)
    out = runner.generate_one(
        rend_info["rendered_with_prefix"],
        max_new_tokens=int(max_new_tokens),
        do_sample=bool(cfg["do_sample"]),
        temperature=float(cfg["temperature"]),
        top_p=float(cfg["top_p"]),
        seed=int(sampling_seed),
        prefill_chunk_size=int(prefill_chunk),
    )
    if int(out["input_tokens"]) != int(rend_info["total_input_tokens"]):
        raise RuntimeError(
            f"Input token count mismatch on arm {arm}: {out['input_tokens']} != {rend_info['total_input_tokens']}"
        )
    return rend_info, out


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2A 32K timing, parity, and prefix pilot.")
    p.add_argument("--timing-dir", type=Path, default=ROOT / "data/retrieval_v3/phase2a/timing_32k")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--out-file", type=Path, default=ROOT / "results/retrieval_v3/phase2a/pilot/pilot_report.json")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--authorized-limit-usd", type=float, default=0.75)
    p.add_argument("--rate-per-hr", type=float, default=0.73)
    p.add_argument("--elapsed-pod-seconds", type=float, default=0.0)
    args = p.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")

    ckpt = checkpoint_manifest_hashes(args.model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_FP:
        raise ValueError(f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']}")

    out_p = args.out_file if args.out_file.is_absolute() else (ROOT / args.out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        raise FileExistsError(f"Refusing to overwrite existing pilot report: {out_p}")

    items, prompts, _ = load_phase2a_dataset(
        args.timing_dir if args.timing_dir.is_absolute() else (ROOT / args.timing_dir)
    )
    it = next(x for x in items if x["query_tag"] == "q1")
    raw_prompt = prompts[it["item_id"]]
    seed = int(it["sampling_seed"])

    runner = Lfm3LocalRunner(
        args.model_dir, device=args.device, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    t0 = time.perf_counter()

    # 1. Baseline Arm A parity vs direct original Lfm3LocalRunner.render_prompt + generate_one
    orig_rendered, _ = runner.render_prompt(raw_prompt, enable_thinking=False)
    orig_out = runner.generate_one(
        orig_rendered,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        seed=seed,
        prefill_chunk_size=args.prefill_chunk,
    )
    _clear_dev(args.device)

    arm_results: dict[str, Any] = {}
    arm_a_out = None
    arm_b_out1 = None
    for arm in ("A", "B", "C", "D"):
        rend_info, out = run_single_arm_generation(
            runner=runner,
            raw_prompt=raw_prompt,
            arm=arm,
            sampling_seed=seed,
            max_new_tokens=args.max_new_tokens,
            prefill_chunk=args.prefill_chunk,
        )
        _clear_dev(args.device)
        if arm == "A":
            arm_a_out = out
        if arm == "B":
            arm_b_out1 = out
        arm_results[arm] = {
            "base_input_tokens": rend_info["base_input_tokens"],
            "total_input_tokens": rend_info["total_input_tokens"],
            "assistant_prefix": rend_info["assistant_prefix"],
            "assistant_prefix_token_ids": rend_info["assistant_prefix_token_ids"],
            "output_tokens": int(out["output_tokens"]),
            "stop_reason": out["stop_reason"],
            "hit_cap": bool(out["hit_cap"]),
            "prefill_seconds": float(out["prefill_seconds"]),
            "decode_seconds": float(out["decode_seconds"]),
            "total_seconds": float(out["total_seconds"]),
            "decode_tok_per_s": float(out["decode_tok_per_s"]),
            "memory_measurements": out["memory_measurements"],
        }
        print(
            f"[PHASE2A PILOT] arm={arm} in={rend_info['total_input_tokens']} "
            f"pref_toks={rend_info['assistant_prefix_token_ids']} out={out['output_tokens']} "
            f"pre={out['prefill_seconds']:.2f}s dec={out['decode_tok_per_s']:.1f}t/s",
            flush=True,
        )

    # 2. Verify Arm B greedy argmax repeatability on same prompt
    _, arm_b_out2 = run_single_arm_generation(
        runner=runner,
        raw_prompt=raw_prompt,
        arm="B",
        sampling_seed=seed + 999,  # greedy must ignore seed completely!
        max_new_tokens=args.max_new_tokens,
        prefill_chunk=args.prefill_chunk,
    )
    _clear_dev(args.device)

    assert arm_a_out is not None and arm_b_out1 is not None
    baseline_parity_ok = (
        arm_a_out["generated_token_ids"] == orig_out["generated_token_ids"]
        and arm_a_out["raw_generation"] == orig_out["raw_generation"]
    )
    greedy_deterministic_ok = (
        arm_b_out1["generated_token_ids"] == arm_b_out2["generated_token_ids"]
        and arm_b_out1["raw_generation"] == arm_b_out2["raw_generation"]
    )
    prefix_tokens_ok = (
        arm_results["C"]["assistant_prefix_token_ids"] == [39630, 34]
        and arm_results["D"]["assistant_prefix_token_ids"] == [39630, 34]
        and arm_results["C"]["total_input_tokens"] == arm_results["A"]["base_input_tokens"] + 2
        and arm_results["D"]["total_input_tokens"] == arm_results["B"]["base_input_tokens"] + 2
    )
    if not (baseline_parity_ok and greedy_deterministic_ok and prefix_tokens_ok):
        raise RuntimeError(
            f"Pilot checks FAILED: baseline_parity={baseline_parity_ok}, "
            f"greedy_det={greedy_deterministic_ok}, prefix_ok={prefix_tokens_ok}"
        )

    mean_pre_s = sum(arm_results[a]["prefill_seconds"] for a in ("A", "B", "C", "D")) / 4.0
    mean_dec_tps = sum(arm_results[a]["decode_tok_per_s"] for a in ("A", "B", "C", "D")) / 4.0
    pilot_elapsed_s = time.perf_counter() - t0

    # Reforecast scenarios for 32 scored generations
    # Scenario 1 (realistic based on Phase 1B 32K avg 2736 tok for A + shorter for prefixed/greedy ~1500 tok avg)
    # Scenario 2 (Phase 1B 32K average 2736 tok across all 32 cells)
    # Scenario 3 (absolute worst-case all 32 cells hit 4096 cap)
    sec_per_req_1500 = mean_pre_s + 1500.0 / max(mean_dec_tps, 1.0)
    sec_per_req_2736 = mean_pre_s + 2736.0 / max(mean_dec_tps, 1.0)
    sec_per_req_4096 = mean_pre_s + 4096.0 / max(mean_dec_tps, 1.0)

    elapsed_total_now = float(args.elapsed_pod_seconds) + pilot_elapsed_s
    budget_realistic = check_phase2a_budget_cutoff(
        authorized_limit_usd=args.authorized_limit_usd,
        all_in_usd_per_hr=args.rate_per_hr,
        elapsed_pod_seconds=elapsed_total_now,
        projected_next_batch_seconds=32.0 * sec_per_req_1500,
        export_buffer_seconds=180.0,
        contingency_factor=1.25,
    )
    budget_phase1b_avg = check_phase2a_budget_cutoff(
        authorized_limit_usd=args.authorized_limit_usd,
        all_in_usd_per_hr=args.rate_per_hr,
        elapsed_pod_seconds=elapsed_total_now,
        projected_next_batch_seconds=32.0 * sec_per_req_2736,
        export_buffer_seconds=180.0,
        contingency_factor=1.0,
    )
    budget_worst_cap = check_phase2a_budget_cutoff(
        authorized_limit_usd=args.authorized_limit_usd,
        all_in_usd_per_hr=args.rate_per_hr,
        elapsed_pod_seconds=elapsed_total_now,
        projected_next_batch_seconds=32.0 * sec_per_req_4096,
        export_buffer_seconds=180.0,
        contingency_factor=1.0,
    )

    gpu_name = torch.cuda.get_device_name(0) if (args.device == "cuda" and torch.cuda.is_available()) else None
    payload = {
        "schema_version": "retrieval_v3_phase2a_pilot_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "device": args.device,
        "gpu_name": gpu_name,
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "prefill_chunk_size": args.prefill_chunk,
        "pilot_max_new_tokens": args.max_new_tokens,
        "timing_item_id": it["item_id"],
        "pilot_elapsed_seconds": round(pilot_elapsed_s, 2),
        "checks": {
            "baseline_arm_A_exact_parity": baseline_parity_ok,
            "greedy_arm_B_deterministic_across_seeds": greedy_deterministic_ok,
            "prefix_token_boundary_exact": prefix_tokens_ok,
            "all_passed": True,
        },
        "measured_speed": {
            "mean_prefill_seconds": round(mean_pre_s, 3),
            "mean_decode_tok_per_s": round(mean_dec_tps, 2),
        },
        "by_arm": arm_results,
        "reforecast_32_cells": {
            "avg_1500tok_with_25pct_contingency": budget_realistic,
            "phase1b_avg_2736tok_raw": budget_phase1b_avg,
            "worst_case_4096tok_raw": budget_worst_cap,
        },
    }
    write_new_json(out_p, payload)
    print(json.dumps({"pilot_passed": True, "measured_speed": payload["measured_speed"], "reforecast": payload["reforecast_32_cells"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

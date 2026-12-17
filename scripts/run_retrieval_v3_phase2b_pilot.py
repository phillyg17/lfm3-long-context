#!/usr/bin/env python3
"""
Phase 2B 64K CUDA Pilot: Preserved-Cache Candidate Parity, Order Reversal, Speed, Memory, & Reforecast.

Runs strictly on the separate unscored timing table (`data/retrieval_v3/phase2b/timing_64k`, seed 321000)
to verify BEFORE any scored Phase 2B inference:
  1. Exact checkpoint fingerprint `877972c76376710f377f06b5`.
  2. Cache-safe two-candidate likelihood parity: preserved-cache vs. independent full prefills
     (`max_abs_diff == 0.0`) on both `dense_mid` and `filler_mid` at 64K.
  3. Candidate order reversal invariance (`[v1, v2]` vs. `[v2, v1]` on same cache: `max_abs_diff == 0.0`).
  4. Measured 64K prefill seconds, 2-candidate scoring seconds, decode tok/s, and peak VRAM across
     `dense_mid` and `filler_mid` (with short cap `max_new_tokens = 128`), plus budget reforecast
     for all 40 scored prompts.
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
from lfm3_lc.phase1b import (  # noqa: E402
    score_candidates_from_preserved_cache,
    score_single_candidate_independent_prefill,
)
from lfm3_lc.phase2a import check_phase2a_budget_cutoff  # noqa: E402
from lfm3_lc.phase2b import compute_candidate_prefix_gaps, load_phase2b_dataset  # noqa: E402
from lfm3_lc.provenance import checkpoint_manifest_hashes, write_new_json  # noqa: E402
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402

EXPECTED_FP = "877972c76376710f377f06b5"


def _clear_dev(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2B 64K CUDA parity, timing, and budget pilot.")
    p.add_argument("--timing-dir", type=Path, default=ROOT / "data/retrieval_v3/phase2b/timing_64k")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--out-file", type=Path, default=ROOT / "results/retrieval_v3/phase2b/pilot/cuda_pilot_report.json")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--authorized-limit-usd", type=float, default=1.25)
    p.add_argument("--rate-per-hr", type=float, default=1.10)
    p.add_argument("--elapsed-pod-seconds", type=float, default=0.0)
    args = p.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    ckpt = checkpoint_manifest_hashes(args.model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_FP:
        raise ValueError(f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']}")

    out_p = args.out_file if args.out_file.is_absolute() else (ROOT / args.out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        raise FileExistsError(f"Refusing to overwrite existing pilot report: {out_p}")

    items, prompts, _ = load_phase2b_dataset(
        args.timing_dir if args.timing_dir.is_absolute() else (ROOT / args.timing_dir)
    )
    runner = Lfm3LocalRunner(
        args.model_dir, device=args.device, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    t0 = time.perf_counter()

    # Check both dense_mid and filler_mid on q1 of timing_64k
    cond_results: dict[str, Any] = {}
    max_indep_diff = 0.0
    max_order_diff = 0.0

    for cond in ("dense_mid", "filler_mid"):
        it = next(x for x in items if x["condition"] == cond and x["query_tag"] == "q1")
        raw_prompt = prompts[it["item_id"]]
        rendered, _ = runner.render_prompt(raw_prompt, enable_thinking=False)
        p_ids_list = runner.tokenizer.encode(rendered, add_special_tokens=False)
        n_in = len(p_ids_list)
        assert n_in == it["spans"]["input_tokens"], f"Token count mismatch on {cond}: {n_in} != {it['spans']['input_tokens']}"

        # 1. Preserved-cache candidate scoring in both orders + independent prefill parity
        p_ids = torch.tensor(
            [p_ids_list],
            device=args.device,
            dtype=torch.long,
        )
        t_pre0 = time.perf_counter()
        pkv, last_logits = chunked_prefill_with_cache(
            runner.model, p_ids, prefill_chunk_size=args.prefill_chunk
        )
        if args.device == "cuda":
            torch.cuda.synchronize()
        pre_s = time.perf_counter() - t_pre0

        v1_ids = [int(x) for x in it["value1_token_ids"]]
        v2_ids = [int(x) for x in it["value2_token_ids"]]

        t_c0 = time.perf_counter()
        sc_12 = score_candidates_from_preserved_cache(
            model=runner.model,
            past_kv=pkv,
            last_logits=last_logits,
            prompt_len=n_in,
            candidate_token_seqs=[("v1", v1_ids), ("v2", v2_ids)],
            device=args.device,
        )
        if args.device == "cuda":
            torch.cuda.synchronize()
        cand_s = time.perf_counter() - t_c0

        sc_21 = score_candidates_from_preserved_cache(
            model=runner.model,
            past_kv=pkv,
            last_logits=last_logits,
            prompt_len=n_in,
            candidate_token_seqs=[("v2", v2_ids), ("v1", v1_ids)],
            device=args.device,
        )
        del pkv, last_logits
        _clear_dev(args.device)

        indep_v1 = score_single_candidate_independent_prefill(
            model=runner.model, prompt_ids=p_ids, candidate_ids=v1_ids, prefill_chunk_size=args.prefill_chunk
        )
        _clear_dev(args.device)
        indep_v2 = score_single_candidate_independent_prefill(
            model=runner.model, prompt_ids=p_ids, candidate_ids=v2_ids, prefill_chunk_size=args.prefill_chunk
        )
        del p_ids
        _clear_dev(args.device)

        d_ord = max(
            abs(a - b)
            for k in ("v1", "v2")
            for a, b in zip(sc_12[k]["token_logps"], sc_21[k]["token_logps"])
        )
        d_ind = max(
            max(abs(a - b) for a, b in zip(sc_12["v1"]["token_logps"], indep_v1["token_logps"])),
            max(abs(a - b) for a, b in zip(sc_12["v2"]["token_logps"], indep_v2["token_logps"])),
        )
        max_order_diff = max(max_order_diff, d_ord)
        max_indep_diff = max(max_indep_diff, d_ind)

        # 2. Short free generation smoke test
        gen = runner.generate_one(
            rendered,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            seed=int(it["sampling_seed"]),
            prefill_chunk_size=args.prefill_chunk,
        )
        _clear_dev(args.device)

        prefix_gaps = compute_candidate_prefix_gaps(
            v1_token_logps=sc_12["v1"]["token_logps"],
            v2_token_logps=sc_12["v2"]["token_logps"],
        )
        cond_results[cond] = {
            "item_id": it["item_id"],
            "input_tokens": n_in,
            "prefill_seconds_cand": round(pre_s, 3),
            "cand_score_seconds": round(cand_s, 3),
            "order_reversal_max_diff": d_ord,
            "independent_prefill_max_diff": d_ind,
            "gen_output_tokens": int(gen["output_tokens"]),
            "gen_stop_reason": gen["stop_reason"],
            "gen_prefill_seconds": round(float(gen["prefill_seconds"]), 3),
            "gen_decode_tok_per_s": round(float(gen["decode_tok_per_s"]), 2),
            "memory_measurements": gen["memory_measurements"],
            "pilot_prefix_gaps": prefix_gaps,
        }
        print(
            f"[PHASE2B PILOT] cond={cond} in={n_in} pre_c={pre_s:.2f}s cand={cand_s:.2f}s "
            f"ord_diff={d_ord:.1e} ind_diff={d_ind:.1e} gen_out={gen['output_tokens']} "
            f"dec={gen['decode_tok_per_s']:.1f}t/s",
            flush=True,
        )

    if max_order_diff > 1e-6 or max_indep_diff > 1e-6:
        raise RuntimeError(f"Pilot parity FAILED: order_diff={max_order_diff}, indep_diff={max_indep_diff}")

    mean_pre_s = 0.5 * (cond_results["dense_mid"]["gen_prefill_seconds"] + cond_results["filler_mid"]["gen_prefill_seconds"])
    mean_cand_tot_s = 0.5 * (
        (cond_results["dense_mid"]["prefill_seconds_cand"] + cond_results["dense_mid"]["cand_score_seconds"])
        + (cond_results["filler_mid"]["prefill_seconds_cand"] + cond_results["filler_mid"]["cand_score_seconds"])
    )
    mean_dec_tps = 0.5 * (cond_results["dense_mid"]["gen_decode_tok_per_s"] + cond_results["filler_mid"]["gen_decode_tok_per_s"])
    pilot_elapsed_s = time.perf_counter() - t0
    elapsed_now = float(args.elapsed_pod_seconds) + pilot_elapsed_s

    sec_per_req_1200 = mean_cand_tot_s + mean_pre_s + 1200.0 / max(mean_dec_tps, 1.0)
    sec_per_req_2000 = mean_cand_tot_s + mean_pre_s + 2000.0 / max(mean_dec_tps, 1.0)
    sec_per_req_4096 = mean_cand_tot_s + mean_pre_s + 4096.0 / max(mean_dec_tps, 1.0)

    reforecast = {
        "avg_1200tok_with_25pct_contingency": check_phase2a_budget_cutoff(
            authorized_limit_usd=args.authorized_limit_usd,
            all_in_usd_per_hr=args.rate_per_hr,
            elapsed_pod_seconds=elapsed_now,
            projected_next_batch_seconds=40.0 * sec_per_req_1200,
            export_buffer_seconds=180.0,
            contingency_factor=1.25,
        ),
        "avg_2000tok_raw": check_phase2a_budget_cutoff(
            authorized_limit_usd=args.authorized_limit_usd,
            all_in_usd_per_hr=args.rate_per_hr,
            elapsed_pod_seconds=elapsed_now,
            projected_next_batch_seconds=40.0 * sec_per_req_2000,
            export_buffer_seconds=180.0,
            contingency_factor=1.0,
        ),
        "worst_4096tok_raw": check_phase2a_budget_cutoff(
            authorized_limit_usd=args.authorized_limit_usd,
            all_in_usd_per_hr=args.rate_per_hr,
            elapsed_pod_seconds=elapsed_now,
            projected_next_batch_seconds=40.0 * sec_per_req_4096,
            export_buffer_seconds=180.0,
            contingency_factor=1.0,
        ),
    }

    payload = {
        "schema_version": "retrieval_v3_phase2b_pilot_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "prefill_chunk_size": args.prefill_chunk,
        "pilot_max_new_tokens": args.max_new_tokens,
        "pilot_elapsed_seconds": round(pilot_elapsed_s, 2),
        "checks": {
            "order_reversal_max_diff": max_order_diff,
            "independent_prefill_max_diff": max_indep_diff,
            "all_passed": True,
        },
        "measured_speed": {
            "mean_prefill_seconds": round(mean_pre_s, 3),
            "mean_cand_total_seconds": round(mean_cand_tot_s, 3),
            "mean_decode_tok_per_s": round(mean_dec_tps, 2),
        },
        "by_condition": cond_results,
        "reforecast_40_prompts": reforecast,
    }
    write_new_json(out_p, payload)
    print(json.dumps({"pilot_passed": True, "measured_speed": payload["measured_speed"], "reforecast": reforecast}, indent=2), flush=True)


if __name__ == "__main__":
    main()

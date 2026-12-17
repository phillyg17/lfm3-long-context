#!/usr/bin/env python3
"""
Phase 2C-1 Matched Prose Control Pilot (`todo_retrieval_phase2c1_control.md` §5):
  - Runs ONLY on unscored `timing_64k` (`seed=322000`), pairing `mid_0` prose with the
    matching `mid_1118` dense reference (`mask_sha256 = af024ddf1d...`, 190 visible prompt tokens).
  - Never sends `mid_1118` dense prompts to the model.
  - Supports fully offline `--dry-run` (verifies hashes, checkpoint fingerprint, timing alignment,
    and planning forecast with zero model loading or remote compute).
  - In active mode (only after explicit owner authorization):
      1. Empty-restriction non-bypass parity vs unhooked on `mid_0 q1`: identical top-1 and
         max abs full-vocab logit diff <= 1e-4 at prefill AND all 128 identical-prefix decode steps,
         candidate log-prob diff <= 1e-4, exact 0.0 reversed-order diff, active-path coverage.
      2. Real mask (`mask_prose_keep_two`) cache integrity on `mid_0 q1`: exact 0.0 pre-question
         cache diff across 13 conv states, 5 sliding-window KV, 6 global KV, and mixed-chunk
         body hidden outputs.
      3. Timed 128-token generation + candidate scoring + reversed-order check (0.0 diff) on
         both `baseline_unhooked` and `mask_prose_keep_two` (separate per-arm speeds & peak VRAM).
      4. Predeclared per-arm reforecast under the $0.75 study ceiling & 720s shard timeout.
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
from lfm3_lc.phase2c import (  # noqa: E402
    phase2c_query_kv_mask_context,
    verify_phase2c_cache_integrity,
    verify_phase2c_empty_mask_parity,
)
from lfm3_lc.phase2c1_control import (  # noqa: E402
    CONTROL_ARMS,
    CONTROL_CONDITION,
    EXPECTED_CHECKPOINT_FINGERPRINT,
    PARENT_PHASE2C1_EXPECTED_MASKS,
    PROPOSED_STUDY_CEILING_USD,
    REFERENCE_DENSE_CONDITION,
    SHARD_MAX_TIMEOUT_SECONDS,
    TIMING_SEED,
    build_locked_control_budget_policy,
    build_phase2c1_control_mask_spec,
    compute_phase2c1_control_forecast,
    render_phase2c1_control_prompt,
    verify_phase2c1_control_input_hashes,
)
from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    execution_identity,
    write_new_json,
)
from lfm3_lc.runner import GLOBAL_LAYERS, Lfm3LocalRunner  # noqa: E402
from lfm3_lc.v3_budget import MODAL_A10_USD_PER_SEC  # noqa: E402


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


def run_phase2c1_control_pilot(
    *,
    data_root: Path,
    model_dir: Path,
    out_file: Path | None = None,
    device: str = "cuda",
    decode_steps: int = 128,
    prefill_chunk: int = 4096,
    rate_usd_per_sec: float = MODAL_A10_USD_PER_SEC,
    study_ceiling_usd: float = PROPOSED_STUDY_CEILING_USD,
    verify_historical_context_files: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not dry_run and device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for pilot but unavailable")

    verified_hashes = verify_phase2c1_control_input_hashes(
        data_root,
        repo_root=ROOT,
        verify_historical_context_files=verify_historical_context_files,
    )
    ckpt = checkpoint_manifest_hashes(model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_CHECKPOINT_FINGERPRINT:
        raise ValueError(
            f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']} != {EXPECTED_CHECKPOINT_FINGERPRINT}"
        )

    if out_file is not None and not dry_run:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        if out_file.exists():
            raise FileExistsError(f"Refusing to overwrite existing pilot report: {out_file}")

    items_t, prompts_t, _ = load_phase2b_dataset(data_root / "timing_64k")
    by_cq = {(it["condition"], it["query_tag"]): it for it in items_t}
    tid = items_t[0]["table_id"]
    exp_parent = PARENT_PHASE2C1_EXPECTED_MASKS[("timing_64k", tid)]

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    specs_q: dict[str, dict[str, Any]] = {}
    for q_tag in ("q1", "q2"):
        p_it = by_cq[(CONTROL_CONDITION, q_tag)]
        d_it = by_cq[(REFERENCE_DENSE_CONDITION, q_tag)]
        if int(p_it["generator_seed"]) != TIMING_SEED:
            raise ValueError(f"Unexpected timing seed: {p_it['generator_seed']} != {TIMING_SEED}")
        specs_q[q_tag] = build_phase2c1_control_mask_spec(
            tokenizer=tok,
            prose_prompt_text=prompts_t[p_it["item_id"]],
            prose_item_meta=p_it,
            dense_prompt_text=prompts_t[d_it["item_id"]],
            dense_item_meta=d_it,
            arm="mask_prose_keep_two",
            expected_parent_mask_sha256=exp_parent["mask_sha256"],
            expected_visible_prompt_tokens=exp_parent["visible_prompt_tokens"],
        )
    if specs_q["q1"]["mask_sha256"] != specs_q["q2"]["mask_sha256"]:
        raise RuntimeError("Timing q1/q2 mask_sha256 mismatch!")

    policy = build_locked_control_budget_policy(
        rate_usd_per_sec=rate_usd_per_sec,
        study_ceiling_usd=study_ceiling_usd,
    )

    if dry_run:
        plan_forecast = compute_phase2c1_control_forecast(
            policy=policy,
            remaining_cells_by_arm={"baseline_unhooked": 8, "mask_prose_keep_two": 8},
            n_remaining_jobs=3,
            next_job_name="pilot",
            next_job_cells_by_arm={"baseline_unhooked": 0, "mask_prose_keep_two": 0},
            next_job_timeout_seconds=policy["pilot_timeout_seconds"],
            include_pilot=True,
        )
        res = {
            "dry_run": True,
            "timing_table_id": tid,
            "timing_seed": TIMING_SEED,
            "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
            "timing_mask_sha256": specs_q["q1"]["mask_sha256"],
            "timing_visible_prompt_tokens": specs_q["q1"]["n_visible_prompt_tokens"],
            "timing_n_masked_tokens": specs_q["q1"]["n_masked_tokens"],
            "q1_q2_mask_equal": True,
            "retained_id_mismatches": 0,
            "verified_data_hashes_count": len(verified_hashes),
            "planning_forecast": plan_forecast,
        }
        print(json.dumps(res, indent=2), flush=True)
        return res

    runner = Lfm3LocalRunner(
        model_dir, device=device, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    t0 = time.perf_counter()

    it_q1 = by_cq[(CONTROL_CONDITION, "q1")]
    spec_q1 = specs_q["q1"]
    rend_q1 = render_phase2c1_control_prompt(runner.tokenizer, prompts_t[it_q1["item_id"]])
    p_ids_list = runner.tokenizer.encode(rend_q1, add_special_tokens=False)
    n_in = len(p_ids_list)
    if n_in != int(spec_q1["input_tokens"]):
        raise RuntimeError(f"Timing token count mismatch: {n_in} != {spec_q1['input_tokens']}")
    q_start = int(spec_q1["question_start"])
    v1_ids = [int(x) for x in it_q1["value1_token_ids"]]
    v2_ids = [int(x) for x in it_q1["value2_token_ids"]]
    p_ids = torch.tensor([p_ids_list], device=device, dtype=torch.long)

    # 1. Empty-restriction non-bypass parity vs unhooked on `mid_0 q1` (prefill + 128 decode steps + cands)
    _clear_dev(device)
    par_em = verify_phase2c_empty_mask_parity(
        model=runner.model,
        input_ids=p_ids,
        start_query_pos=q_start,
        candidate_seqs=[("v1", v1_ids), ("v2", v2_ids)],
        decode_steps=int(decode_steps),
        prefill_chunk_size=int(prefill_chunk),
        max_abs_tol=1e-4,
        target_layers=GLOBAL_LAYERS,
    )
    if device == "cuda":
        torch.cuda.synchronize()
        par_em["peak_cuda_allocated_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        par_em["peak_cuda_reserved_mb"] = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
    else:
        par_em["peak_cuda_allocated_mb"] = None
        par_em["peak_cuda_reserved_mb"] = None
    print(
        f"[PILOT EMPTY-MASK] mid_0 pre={par_em['max_prefill_logit_diff']:.2e} "
        f"dec({decode_steps})={par_em['max_decode_step_logit_diff']:.2e} "
        f"cand={par_em['max_cand_logp_diff_vs_sdpa']:.2e} "
        f"rev=({par_em['max_cand_order_reversal_diff_baseline']:.1e},"
        f"{par_em['max_cand_order_reversal_diff_empty_mask']:.1e}) "
        f"cache={par_em['cache_integrity']['passed']} passed={par_em['passed']}",
        flush=True,
    )
    if not par_em["passed"]:
        raise RuntimeError(f"Non-bypass empty-mask parity FAILED on timing mid_0: {par_em}")

    # 2. Real-mask (`mask_prose_keep_two`) pre-question cache integrity on `mid_0 q1` (exact 0.0 diff)
    _clear_dev(device)
    real_cache_chk = verify_phase2c_cache_integrity(
        model=runner.model,
        input_ids=p_ids,
        start_query_pos=q_start,
        masked_key_indices=spec_q1["masked_token_indices"],
        prefill_chunk_size=int(prefill_chunk),
        target_layers=GLOBAL_LAYERS,
    )
    print(
        f"[PILOT REAL-MASK CACHE] mid_0 pre_kv={real_cache_chk['prefix_only_max_kv_diff']:.1e} "
        f"pre_sw={real_cache_chk['prefix_only_max_sliding_kv_diff']:.1e} "
        f"pre_conv={real_cache_chk['prefix_only_max_conv_diff']:.1e} "
        f"mixed_h={real_cache_chk['mixed_chunk_max_body_hidden_diff']:.1e} "
        f"passed={real_cache_chk['passed']}",
        flush=True,
    )
    if not real_cache_chk["passed"]:
        raise RuntimeError(f"Real-mask cache integrity FAILED on timing mid_0: {real_cache_chk}")

    # 3. Timed 128-token generation + candidate scoring + reversed-order check for both arms
    active_timings: dict[str, Any] = {}
    for arm in CONTROL_ARMS:
        _clear_dev(device)
        if arm == "baseline_unhooked":
            gen = runner.generate_one(
                rend_q1,
                max_new_tokens=int(decode_steps),
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                seed=int(it_q1["sampling_seed"]),
                prefill_chunk_size=int(prefill_chunk),
            )
            hook_counts: dict[str, int] = {}
            composed_counts: dict[str, int] = {}
            decode_sel_counts: dict[str, int] = {}
        else:
            with phase2c_query_kv_mask_context(
                runner.model,
                masked_key_indices=spec_q1["masked_token_indices"],
                start_query_pos=q_start,
                target_layers=GLOBAL_LAYERS,
            ) as st_g:
                gen = runner.generate_one(
                    rend_q1,
                    max_new_tokens=int(decode_steps),
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    seed=int(it_q1["sampling_seed"]),
                    prefill_chunk_size=int(prefill_chunk),
                )
            hook_counts = {str(k): int(v) for k, v in st_g["call_counts"].items()}
            composed_counts = {str(k): int(v) for k, v in st_g["composed_mask_calls"].items()}
            decode_sel_counts = {str(k): int(v) for k, v in st_g["decode_key_select_calls"].items()}
            if any(v <= 0 for v in composed_counts.values()):
                raise RuntimeError(f"Active masked path did not fire composed mask calls: {composed_counts}")
            if int(gen["output_tokens"]) > 1 and any(v <= 0 for v in decode_sel_counts.values()):
                raise RuntimeError(f"Active masked path did not fire decode key select calls: {decode_sel_counts}")

        _clear_dev(device)
        tc0 = time.perf_counter()
        ctx_c = (
            phase2c_query_kv_mask_context(
                runner.model,
                masked_key_indices=spec_q1["masked_token_indices"],
                start_query_pos=q_start,
                target_layers=GLOBAL_LAYERS,
            )
            if arm != "baseline_unhooked"
            else _null_ctx()
        )
        with ctx_c as st_c:
            pkv, last_logits = chunked_prefill_with_cache(
                runner.model, p_ids, prefill_chunk_size=int(prefill_chunk)
            )
            sc_fwd = score_candidates_from_preserved_cache(
                model=runner.model,
                past_kv=pkv,
                last_logits=last_logits,
                prompt_len=n_in,
                candidate_token_seqs=[("v1", v1_ids), ("v2", v2_ids)],
                device=device,
            )
            if device == "cuda":
                torch.cuda.synchronize()
            cand_s = time.perf_counter() - tc0
            sc_rev = score_candidates_from_preserved_cache(
                model=runner.model,
                past_kv=pkv,
                last_logits=last_logits,
                prompt_len=n_in,
                candidate_token_seqs=[("v2", v2_ids), ("v1", v1_ids)],
                device=device,
            )
        cand_hook_counts = (
            {str(k): int(v) for k, v in st_c["call_counts"].items()}
            if st_c is not None
            else {}
        )
        if device == "cuda":
            torch.cuda.synchronize()
            cand_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            cand_resv = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
        else:
            cand_alloc = cand_resv = None
        del pkv, last_logits
        _clear_dev(device)

        rev_diff = max(
            abs(a - b) for k in ("v1", "v2") for a, b in zip(sc_fwd[k]["token_logps"], sc_rev[k]["token_logps"])
        )
        if rev_diff != 0.0:
            raise RuntimeError(f"Active candidate order reversal non-zero on ({arm}): {rev_diff}")

        dec_tps = max(float(gen["decode_tok_per_s"]), 1.0)
        active_timings[arm] = {
            "item_id": it_q1["item_id"],
            "input_tokens": n_in,
            "final_chunk_tokens": n_in % int(prefill_chunk) or int(prefill_chunk),
            "query_tail_tokens": n_in - q_start,
            "n_masked_tokens": spec_q1["n_masked_tokens"] if arm != "baseline_unhooked" else 0,
            "n_visible_prompt_tokens": (
                spec_q1["n_visible_prompt_tokens"] if arm != "baseline_unhooked" else n_in
            ),
            "mask_sha256": spec_q1["mask_sha256"] if arm != "baseline_unhooked" else None,
            "hook_call_counts": hook_counts,
            "composed_mask_calls": composed_counts,
            "decode_key_select_calls": decode_sel_counts,
            "cand_hook_call_counts": cand_hook_counts,
            "cand_order_reversal_diff": rev_diff,
            "gen_output_tokens": int(gen["output_tokens"]),
            "gen_prefill_seconds": round(float(gen["prefill_seconds"]), 3),
            "gen_decode_tok_per_s": round(dec_tps, 2),
            "gen_decode_seconds_per_tok": round(1.0 / dec_tps, 5),
            "gen_memory_measurements": gen["memory_measurements"],
            "cand_total_seconds": round(cand_s, 3),
            "cand_peak_cuda_allocated_mb": cand_alloc,
            "cand_peak_cuda_reserved_mb": cand_resv,
            "pilot_prefix_gaps": compute_candidate_prefix_gaps(
                v1_token_logps=sc_fwd["v1"]["token_logps"], v2_token_logps=sc_fwd["v2"]["token_logps"]
            ),
        }
        print(
            f"[PILOT ACTIVE] {arm:24s} pre={gen['prefill_seconds']:.2f}s dec={dec_tps:.1f}t/s "
            f"out={gen['output_tokens']} cand={cand_s:.2f}s rev={rev_diff:.1e}",
            flush=True,
        )

    del p_ids
    _clear_dev(device)
    pilot_elapsed_s = time.perf_counter() - t0

    measured_speeds_by_arm = {
        arm: {
            "prefill_s": active_timings[arm]["gen_prefill_seconds"],
            "cand_s": active_timings[arm]["cand_total_seconds"],
            "decode_s_per_tok": active_timings[arm]["gen_decode_seconds_per_tok"],
        }
        for arm in CONTROL_ARMS
    }

    reforecast_remaining_shards = compute_phase2c1_control_forecast(
        policy=policy,
        remaining_cells_by_arm={"baseline_unhooked": 8, "mask_prose_keep_two": 8},
        n_remaining_jobs=2,
        next_job_name="shard_0",
        next_job_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
        next_job_timeout_seconds=SHARD_MAX_TIMEOUT_SECONDS,
        include_pilot=False,
        speeds_by_arm=measured_speeds_by_arm,
    )

    payload = {
        "schema_version": "retrieval_v3_phase2c1_control_pilot_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_identity": execution_identity(ROOT, entrypoint=Path(__file__), device=device),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "prefill_chunk_size": int(prefill_chunk),
        "pilot_decode_steps": int(decode_steps),
        "timing_table_id": tid,
        "timing_seed": TIMING_SEED,
        "timing_mask_sha256": spec_q1["mask_sha256"],
        "timing_visible_prompt_tokens": spec_q1["n_visible_prompt_tokens"],
        "pilot_elapsed_seconds": round(pilot_elapsed_s, 2),
        "verified_data_hashes": verified_hashes,
        "checks": {
            "empty_mask_active_path_parity": par_em,
            "real_mask_cache_integrity": real_cache_chk,
            "active_cand_order_reversal_zero": all(
                active_timings[a]["cand_order_reversal_diff"] == 0.0 for a in CONTROL_ARMS
            ),
            "active_path_coverage_verified": True,
            "all_passed": bool(
                par_em["passed"]
                and real_cache_chk["passed"]
                and all(active_timings[a]["cand_order_reversal_diff"] == 0.0 for a in CONTROL_ARMS)
            ),
        },
        "measured_speeds_by_arm": measured_speeds_by_arm,
        "active_timings": active_timings,
        "reforecast_remaining_two_shards": reforecast_remaining_shards,
    }
    if out_file is not None:
        write_new_json(out_file, payload)
    print(
        json.dumps(
            {
                "pilot_passed": payload["checks"]["all_passed"],
                "measured_speeds_by_arm": measured_speeds_by_arm,
                "reforecast_remaining_two_shards": reforecast_remaining_shards,
            },
            indent=2,
        ),
        flush=True,
    )
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2C-1 matched prose control timing_64k pilot.")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/retrieval_v3/phase2b1")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--out-file", type=Path, default=ROOT / "results/retrieval_v3/phase2c1_control/pilot/cuda_pilot_report.json")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--decode-steps", type=int, default=128)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--rate-usd-per-sec", type=float, default=MODAL_A10_USD_PER_SEC)
    p.add_argument("--study-ceiling-usd", type=float, default=PROPOSED_STUDY_CEILING_USD)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    run_phase2c1_control_pilot(
        data_root=args.data_root if args.data_root.is_absolute() else (ROOT / args.data_root),
        model_dir=args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir),
        out_file=None if args.dry_run else (args.out_file if args.out_file.is_absolute() else (ROOT / args.out_file)),
        device=args.device,
        decode_steps=args.decode_steps,
        prefill_chunk=args.prefill_chunk,
        rate_usd_per_sec=args.rate_usd_per_sec,
        study_ceiling_usd=args.study_ceiling_usd,
        verify_historical_context_files=args.dry_run,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()

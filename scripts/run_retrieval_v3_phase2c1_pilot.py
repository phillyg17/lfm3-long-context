#!/usr/bin/env python3
"""
Phase 2C-1 64K CUDA Pilot (`phase2c_plan.md` §§CUDA pilot & Cost and time limits):
  - Verifies all 9/9 `data/retrieval_v3/phase2b1/` reference SHA256 hashes + checkpoint fingerprint.
  - Runs unscored `timing_64k` (`q1`) across ALL FOUR conditions (`mid_0`, `mid_560`, `mid_1118`, `mid_structured`):
      1. Six-layer read-only replay parity (`<= 1e-4` full-vocab logit diff, identical top-1, teardown).
      2. Non-bypass empty-mask parity across mixed chunk + multi-token candidates (`<= 1e-4` vs baseline,
         `0.0` order reversal with independent cache copies) + 128 identical-prefix decode steps comparing
         full-vocab logits & top-1 at EVERY step (`<= 1e-4`) + prefix-only & mixed-chunk cache integrity.
      3. Real masks (`mask_all_1118` & `mask_558_keep_560` on `mid_1118`; `mask_all_1118` on `mid_structured`):
         exact line coverage, q1/q2 mask hash equality, cache integrity at boundaries, active candidate-order
         invariance (`0.0` diff), per-layer hook counts, measured wall times, and peak CUDA allocated/reserved MiB.
      4. Full-output 25%-contingency budget reforecast using saved Phase 2B.1 per-item output lengths
         (47,410 projected tokens across 40 cells + sensitivity case with an extra 4,096-token cap hit)
         strictly under the `$0.90` ceiling.
"""

from __future__ import annotations

import argparse
import copy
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
from lfm3_lc.phase2b1 import build_phase2b1_all_record_layout  # noqa: E402
from lfm3_lc.phase2c import (  # noqa: E402
    PHASE2C1_STAGE1_CONDITIONS,
    build_phase2c1_schedule,
    build_phase2c_line_mask_spec,
    load_phase2b1_saved_output_lengths,
    phase2c_query_kv_mask_context,
    project_phase2c1_budget,
    verify_phase2c_cache_integrity,
    verify_phase2c_empty_mask_parity,
    verify_phase2c_six_layer_probe_parity,
)
from lfm3_lc.provenance import checkpoint_manifest_hashes, execution_identity, write_new_json  # noqa: E402
from lfm3_lc.runner import GLOBAL_LAYERS, Lfm3LocalRunner  # noqa: E402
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


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2C-1 64K CUDA pilot (4 timing conditions, 128-step parity, full-output forecast).")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/retrieval_v3/phase2b1")
    p.add_argument("--phase2b1-items-csv", type=Path, default=ROOT / "reports/retrieval_v3/phase2b1/phase2b1_items.csv")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--out-file", type=Path, default=ROOT / "results/retrieval_v3/phase2c1/pilot/cuda_pilot_report.json")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--decode-steps", type=int, default=128)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--authorized-limit-usd", type=float, default=0.90)
    p.add_argument("--rate-per-hr", type=float, default=0.73)
    p.add_argument("--elapsed-pod-seconds", type=float, default=0.0)
    p.add_argument("--unposted-charges-usd", type=float, default=0.0)
    args = p.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    data_root = args.data_root if args.data_root.is_absolute() else (ROOT / args.data_root)
    verified_hashes = verify_phase2b1_data_hashes(data_root)

    ckpt = checkpoint_manifest_hashes(args.model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_FP:
        raise ValueError(f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']}")

    out_p = args.out_file if args.out_file.is_absolute() else (ROOT / args.out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        raise FileExistsError(f"Refusing to overwrite existing pilot report: {out_p}")

    items_t, prompts_t, _ = load_phase2b_dataset(data_root / "timing_64k")
    by_cq = {(it["condition"], it["query_tag"]): it for it in items_t}
    mid560_q1_prompt = prompts_t[by_cq[("mid_560", "q1")]["item_id"]]

    # Load saved Phase 2B.1 per-item output lengths & dev_64k Stage-2 cells for realistic full-output forecast
    csv_p = args.phase2b1_items_csv if args.phase2b1_items_csv.is_absolute() else (ROOT / args.phase2b1_items_csv)
    saved_out_lens = load_phase2b1_saved_output_lengths(csv_p)
    dev_items, _, _ = load_phase2b_dataset(data_root / "dev_64k")
    _, dev_s2_sched = build_phase2c1_schedule(dev_items)
    dev_s2_cells = [c for _, grp in dev_s2_sched for c in grp]

    runner = Lfm3LocalRunner(
        args.model_dir, device=args.device, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    t0 = time.perf_counter()

    # 1. Verify all 3 timing q1/q2 paired complete-line masks
    mask_specs: dict[tuple[str, str], dict[str, Any]] = {}
    for cond, arm in (
        ("mid_1118", "mask_all_1118"),
        ("mid_1118", "mask_558_keep_560"),
        ("mid_structured", "mask_all_1118"),
    ):
        specs_q = {}
        for q in ("q1", "q2"):
            it = by_cq[(cond, q)]
            rend, _ = runner.render_prompt(prompts_t[it["item_id"]], enable_thinking=False)
            specs_q[q] = build_phase2c_line_mask_spec(
                tokenizer=runner.tokenizer,
                rendered_prompt=rend,
                item_meta=it,
                arm=arm,
                mid560_prompt_text=mid560_q1_prompt if arm == "mask_558_keep_560" else None,
            )
        if specs_q["q1"]["mask_sha256"] != specs_q["q2"]["mask_sha256"]:
            raise RuntimeError(f"q1/q2 mask_sha256 mismatch on timing_64k ({cond}, {arm})")
        mask_specs[(cond, arm)] = specs_q["q1"]

    # 2. All 4 timing conditions (`mid_0`, `mid_560`, `mid_1118`, `mid_structured`, `q1`):
    #    6-layer read-only replay parity + non-bypass empty-mask parity (mixed chunk + cands + 128 decode steps!)
    probe6_checks: dict[str, Any] = {}
    empty_mask_checks: dict[str, Any] = {}
    for cond in PHASE2C1_STAGE1_CONDITIONS:
        it = by_cq[(cond, "q1")]
        rend, _ = runner.render_prompt(prompts_t[it["item_id"]], enable_thinking=False)
        p_ids_list = runner.tokenizer.encode(rend, add_special_tokens=False)
        p_ids = torch.tensor([p_ids_list], device=args.device, dtype=torch.long)
        v1_ids = [int(x) for x in it["value1_token_ids"]]
        v2_ids = [int(x) for x in it["value2_token_ids"]]
        q_start = int(it["spans"]["question_start"])

        # 2a. Six-layer read-only replay parity & synchronized wall time
        _clear_dev(args.device)
        lay = build_phase2b1_all_record_layout(tokenizer=runner.tokenizer, rendered_prompt=rend, item_meta=it)
        cap_pos = [int(lay["last_question_pos"]), int(lay["last_prompt_pos"])]
        tp0 = time.perf_counter()
        par_p6 = verify_phase2c_six_layer_probe_parity(
            model=runner.model,
            input_ids=p_ids,
            layout=lay,
            capture_positions=cap_pos,
            prefill_chunk_size=args.prefill_chunk,
            max_abs_tol=1e-4,
            target_layers=GLOBAL_LAYERS,
        )
        if args.device == "cuda":
            torch.cuda.synchronize()
            p6_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            p6_resv = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
        else:
            p6_alloc = p6_resv = None
        p6_s = (time.perf_counter() - tp0) / 2.0
        probe6_checks[cond] = {
            **par_p6,
            "est_single_probe_seconds": round(p6_s, 3),
            "peak_cuda_allocated_mb": p6_alloc,
            "peak_cuda_reserved_mb": p6_resv,
        }
        print(
            f"[PILOT 6L-PROBE]   {cond:14s} diff={par_p6['max_abs_diff']:.2e} top1={par_p6['top1_agree']} "
            f"est={p6_s:.2f}s alloc={p6_alloc}MB",
            flush=True,
        )
        if not par_p6["passed"]:
            raise RuntimeError(f"Six-layer probe parity FAILED on {cond}: {par_p6}")

        # 2b. Non-bypass empty-mask parity across mixed chunk + cands + 128 identical-prefix decode steps
        _clear_dev(args.device)
        par_em = verify_phase2c_empty_mask_parity(
            model=runner.model,
            input_ids=p_ids,
            start_query_pos=q_start,
            candidate_seqs=[("v1", v1_ids), ("v2", v2_ids)],
            decode_steps=args.decode_steps,
            prefill_chunk_size=args.prefill_chunk,
            max_abs_tol=1e-4,
            target_layers=GLOBAL_LAYERS,
        )
        if args.device == "cuda":
            torch.cuda.synchronize()
            em_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            em_resv = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
        else:
            em_alloc = em_resv = None
        par_em["peak_cuda_allocated_mb"] = em_alloc
        par_em["peak_cuda_reserved_mb"] = em_resv
        empty_mask_checks[cond] = par_em
        print(
            f"[PILOT EMPTY-MASK] {cond:14s} pre={par_em['max_prefill_logit_diff']:.2e} "
            f"dec({args.decode_steps})={par_em['max_decode_step_logit_diff']:.2e} "
            f"cand={par_em['max_cand_logp_diff_vs_sdpa']:.2e} rev=({par_em['max_cand_order_reversal_diff_baseline']:.1e},"
            f"{par_em['max_cand_order_reversal_diff_empty_mask']:.1e}) cache={par_em['cache_integrity']['passed']} "
            f"passed={par_em['passed']}",
            flush=True,
        )
        if not par_em["passed"]:
            raise RuntimeError(f"Non-bypass empty-mask parity FAILED on {cond}: {par_em}")
        del p_ids
        _clear_dev(args.device)

    # 3. Real masks + unhooked baselines: cache integrity, active cand order reversal, timings, peak VRAM
    active_timings: dict[str, Any] = {}
    for cond, arm in (
        ("mid_1118", "baseline_unhooked"),
        ("mid_1118", "mask_all_1118"),
        ("mid_1118", "mask_558_keep_560"),
        ("mid_structured", "baseline_unhooked"),
        ("mid_structured", "mask_all_1118"),
    ):
        it = by_cq[(cond, "q1")]
        rend, _ = runner.render_prompt(prompts_t[it["item_id"]], enable_thinking=False)
        p_ids_list = runner.tokenizer.encode(rend, add_special_tokens=False)
        n_in = len(p_ids_list)
        q_start = int(it["spans"]["question_start"])
        v1_ids = [int(x) for x in it["value1_token_ids"]]
        v2_ids = [int(x) for x in it["value2_token_ids"]]
        p_ids = torch.tensor([p_ids_list], device=args.device, dtype=torch.long)

        # Verify boundary cache integrity under real mask
        cache_chk = None
        if arm != "baseline_unhooked":
            _clear_dev(args.device)
            cache_chk = verify_phase2c_cache_integrity(
                model=runner.model,
                input_ids=p_ids,
                start_query_pos=q_start,
                masked_key_indices=mask_specs[(cond, arm)]["masked_token_indices"],
                prefill_chunk_size=args.prefill_chunk,
                target_layers=GLOBAL_LAYERS,
            )
            if not cache_chk["passed"]:
                raise RuntimeError(f"Real-mask cache integrity FAILED on ({cond}, {arm}): {cache_chk}")

        # Timed 128-token generation
        _clear_dev(args.device)
        if arm == "baseline_unhooked":
            gen = runner.generate_one(
                rend, max_new_tokens=args.decode_steps, do_sample=True, temperature=0.6, top_p=0.95,
                seed=int(it["sampling_seed"]), prefill_chunk_size=args.prefill_chunk,
            )
            hook_counts = {}
        else:
            with phase2c_query_kv_mask_context(
                runner.model,
                masked_key_indices=mask_specs[(cond, arm)]["masked_token_indices"],
                start_query_pos=q_start,
                target_layers=GLOBAL_LAYERS,
            ) as st_g:
                gen = runner.generate_one(
                    rend, max_new_tokens=args.decode_steps, do_sample=True, temperature=0.6, top_p=0.95,
                    seed=int(it["sampling_seed"]), prefill_chunk_size=args.prefill_chunk,
                )
            hook_counts = {str(k): int(v) for k, v in st_g["call_counts"].items()}

        # Timed complete candidate pair + active reversed-order invariance check (0.0 diff)
        _clear_dev(args.device)
        tc0 = time.perf_counter()
        ctx_c = (
            phase2c_query_kv_mask_context(
                runner.model,
                masked_key_indices=mask_specs[(cond, arm)]["masked_token_indices"],
                start_query_pos=q_start,
                target_layers=GLOBAL_LAYERS,
            )
            if arm != "baseline_unhooked"
            else _null_ctx()
        )
        with ctx_c:
            pkv, last_logits = chunked_prefill_with_cache(runner.model, p_ids, prefill_chunk_size=args.prefill_chunk)
            sc_fwd = score_candidates_from_preserved_cache(
                model=runner.model, past_kv=pkv, last_logits=last_logits, prompt_len=n_in,
                candidate_token_seqs=[("v1", v1_ids), ("v2", v2_ids)], device=args.device,
            )
            if args.device == "cuda":
                torch.cuda.synchronize()
            cand_s = time.perf_counter() - tc0
            sc_rev = score_candidates_from_preserved_cache(
                model=runner.model, past_kv=pkv, last_logits=last_logits, prompt_len=n_in,
                candidate_token_seqs=[("v2", v2_ids), ("v1", v1_ids)], device=args.device,
            )
        if args.device == "cuda":
            torch.cuda.synchronize()
            cand_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            cand_resv = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
        else:
            cand_alloc = cand_resv = None
        del pkv, last_logits, p_ids
        _clear_dev(args.device)

        rev_diff = max(
            abs(a - b) for k in ("v1", "v2") for a, b in zip(sc_fwd[k]["token_logps"], sc_rev[k]["token_logps"])
        )
        if rev_diff != 0.0:
            raise RuntimeError(f"Active candidate order reversal non-zero on ({cond}, {arm}): {rev_diff}")

        key_lbl = f"{cond}__{arm}"
        dec_tps = max(float(gen["decode_tok_per_s"]), 1.0)
        active_timings[key_lbl] = {
            "input_tokens": n_in,
            "final_chunk_tokens": n_in % args.prefill_chunk or args.prefill_chunk,
            "query_tail_tokens": n_in - q_start,
            "n_masked_lines": mask_specs[(cond, arm)]["n_masked_lines"] if arm != "baseline_unhooked" else 0,
            "n_masked_tokens": mask_specs[(cond, arm)]["n_masked_tokens"] if arm != "baseline_unhooked" else 0,
            "mask_sha256": mask_specs[(cond, arm)]["mask_sha256"] if arm != "baseline_unhooked" else None,
            "hook_call_counts": hook_counts,
            "cache_integrity": cache_chk,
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
            f"[PILOT ACTIVE]     {key_lbl:32s} pre={gen['prefill_seconds']:.2f}s dec={dec_tps:.1f}t/s "
            f"cand={cand_s:.2f}s rev={rev_diff:.1e} alloc={gen['memory_measurements'].get('cuda_peak_allocated_mb')}MB",
            flush=True,
        )

    pilot_elapsed_s = time.perf_counter() - t0
    elapsed_now = float(args.elapsed_pod_seconds) + pilot_elapsed_s

    mean_p6_s = sum(v["est_single_probe_seconds"] for v in probe6_checks.values()) / len(probe6_checks)
    base_keys = ["mid_1118__baseline_unhooked", "mid_structured__baseline_unhooked"]
    mask_keys = ["mid_1118__mask_all_1118", "mid_1118__mask_558_keep_560", "mid_structured__mask_all_1118"]

    b_pre = sum(active_timings[k]["gen_prefill_seconds"] for k in base_keys) / len(base_keys)
    b_dec_s = sum(active_timings[k]["gen_decode_seconds_per_tok"] for k in base_keys) / len(base_keys)
    b_cand = sum(active_timings[k]["cand_total_seconds"] for k in base_keys) / len(base_keys)

    m_pre = sum(active_timings[k]["gen_prefill_seconds"] for k in mask_keys) / len(mask_keys)
    m_dec_s = sum(active_timings[k]["gen_decode_seconds_per_tok"] for k in mask_keys) / len(mask_keys)
    m_cand = sum(active_timings[k]["cand_total_seconds"] for k in mask_keys) / len(mask_keys)

    # Full-output forecast using exact Phase 2B.1 per-item saved lengths (47,410 tokens) + extra cap-hit sensitivity
    reforecast = {
        "full_output_matched_phase2b1_with_25pct": project_phase2c1_budget(
            remaining_probe_count=32,
            remaining_cells=dev_s2_cells,
            saved_output_tokens_by_item=saved_out_lens,
            probe_seconds_per_prompt=mean_p6_s + 0.35,
            baseline_prefill_s=b_pre,
            baseline_decode_s_per_tok=b_dec_s,
            baseline_cand_s=b_cand,
            masked_prefill_s=m_pre,
            masked_decode_s_per_tok=m_dec_s,
            masked_cand_s=m_cand,
            elapsed_pod_seconds=elapsed_now,
            rate_per_hr=args.rate_per_hr,
            authorized_limit_usd=args.authorized_limit_usd,
            extra_cap_hit_tokens=0,
            extra_overhead_seconds=60.0,  # protocol freeze + transfer margin
            unposted_charges_usd=args.unposted_charges_usd,
        ),
        "sensitivity_extra_cap_hit_4096_with_25pct": project_phase2c1_budget(
            remaining_probe_count=32,
            remaining_cells=dev_s2_cells,
            saved_output_tokens_by_item=saved_out_lens,
            probe_seconds_per_prompt=mean_p6_s + 0.35,
            baseline_prefill_s=b_pre,
            baseline_decode_s_per_tok=b_dec_s,
            baseline_cand_s=b_cand,
            masked_prefill_s=m_pre,
            masked_decode_s_per_tok=m_dec_s,
            masked_cand_s=m_cand,
            elapsed_pod_seconds=elapsed_now,
            rate_per_hr=args.rate_per_hr,
            authorized_limit_usd=args.authorized_limit_usd,
            extra_cap_hit_tokens=4096,
            extra_overhead_seconds=60.0,
            unposted_charges_usd=args.unposted_charges_usd,
        ),
    }

    payload = {
        "schema_version": "retrieval_v3_phase2c1_pilot_v2",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_identity": execution_identity(ROOT, entrypoint=Path(__file__), device=args.device),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "prefill_chunk_size": args.prefill_chunk,
        "pilot_decode_steps": args.decode_steps,
        "pilot_elapsed_seconds": round(pilot_elapsed_s, 2),
        "verified_remote_data_hashes": verified_hashes,
        "checks": {
            "six_layer_probe_parity": probe6_checks,
            "empty_mask_active_path_parity": empty_mask_checks,
            "all_passed": True,
        },
        "measured_speed": {
            "mean_six_layer_probe_seconds": round(mean_p6_s, 3),
            "baseline_prefill_seconds": round(b_pre, 3),
            "baseline_decode_s_per_tok": round(b_dec_s, 5),
            "baseline_cand_seconds": round(b_cand, 3),
            "masked_prefill_seconds": round(m_pre, 3),
            "masked_decode_s_per_tok": round(m_dec_s, 5),
            "masked_cand_seconds": round(m_cand, 3),
        },
        "active_timings": active_timings,
        "reforecast_phase2c1": reforecast,
    }
    write_new_json(out_p, payload)
    print(json.dumps({"pilot_passed": True, "measured_speed": payload["measured_speed"], "reforecast": reforecast}, indent=2), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Phase 2B.1 64K CUDA Pilot:
  - Verifies remote dataset & allocation_audit.json SHA256 hashes + model checkpoint fingerprint.
  - Verifies preserved-cache 2-candidate parity vs. independent prefills & order reversal (`0.0` diff).
  - Verifies Layer-14 streaming attention probe full-vocabulary logit parity (`<= 1e-4`, top-1 identical)
    and hook cleanup on BOTH `mid_1118` and `mid_structured` (`1,120` records incl. non-hex fields).
  - Measures 64K prefill, candidate score, Layer-14 probe, and decode speed on unscored `timing_64k`
    (`mid_0`, `mid_1118`, `mid_structured`) and produces 25%-contingency budget reforecasts WITH and
    WITHOUT the optional 48-prompt Layer-14 replay under the authorized RunPod limit.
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
from lfm3_lc.phase2b import compute_candidate_prefix_gaps, load_phase2b_dataset  # noqa: E402
from lfm3_lc.phase2b1 import (  # noqa: E402
    build_phase2b1_all_record_layout,
    check_phase2b1_budget_gate,
    verify_phase2b1_layer14_parity,
)
from lfm3_lc.provenance import checkpoint_manifest_hashes, sha256_file, write_new_json  # noqa: E402
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402

EXPECTED_FP = "877972c76376710f377f06b5"
EXPECTED_REF_DATA_HASHES = {
    "allocation_audit.json": "062ef9eee00be568b9bc56911a0c9178db540a6b6933a05da5e77f73d6e3b1b9",
    "timing_64k/items_manifest.jsonl": "3a8c440424b735276191a3c035f739265465b09d677bdc7af17e04de3d259c6d",
    "timing_64k/prompts.jsonl.gz": "fb035984ed80852b1c4b79a168383202676232c87859d21d071f74284815b8a1",
    "timing_64k/dataset_meta.json": "c31d5bd05ea697db10bf0132898a1c1fa49870bb3331864d74d5240d39262ffd",
    "dev_64k/items_manifest.jsonl": "58d5cfb8cd31b078d4a90da512e7c88c460db69bba8f6ffc98b30d04ec5d2f72",
    "dev_64k/prompts.jsonl.gz": "9b4e72ca7fda591cf6bb5b0099d57d9760e32cb006df85fbbd9892f63455a8d1",
    "dev_64k/dataset_meta.json": "d2392882aa0acb22a172ec1c44e19565fa50d3a6ea97f73561865929f5e72af1",
}
EXPECTED_GENERATOR_SHA = "7c455cbb34bf212e42ea2fdc3ca21e7be1c55068d60aaff708ef8b1db8b90020"
EXPECTED_SOURCE_SHA = "8d31e1b660e0f2180bcca6d238e18f77921df9d158611582b860da1762b6d3dd"


def _clear_dev(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def verify_phase2b1_data_hashes(data_root: Path) -> dict[str, str]:
    """Verify allocation_audit.json, generator/source hashes, and all timing_64k & dev_64k reference hashes."""
    audit_p = data_root / "allocation_audit.json"
    if not audit_p.is_file():
        raise FileNotFoundError(f"Missing allocation_audit.json in {data_root}")
    audit_sha = sha256_file(audit_p)
    if audit_sha != EXPECTED_REF_DATA_HASHES["allocation_audit.json"]:
        raise ValueError(
            f"allocation_audit.json hash mismatch: {audit_sha} != {EXPECTED_REF_DATA_HASHES['allocation_audit.json']}"
        )
    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    if audit.get("generator_sha256") != EXPECTED_GENERATOR_SHA:
        raise ValueError(f"Unexpected generator_sha256 in audit: {audit.get('generator_sha256')}")
    if audit.get("source_sha256") != EXPECTED_SOURCE_SHA:
        raise ValueError(f"Unexpected source_sha256 in audit: {audit.get('source_sha256')}")
    gen_p = ROOT / "scripts/prepare_retrieval_v3_phase2b1.py"
    if gen_p.is_file() and sha256_file(gen_p) != EXPECTED_GENERATOR_SHA:
        raise ValueError(f"On-disk prepare_retrieval_v3_phase2b1.py hash drift: {sha256_file(gen_p)}")
    verified: dict[str, str] = {
        "allocation_audit.json": audit_sha,
        "audit_generator_sha256": EXPECTED_GENERATOR_SHA,
        "audit_source_sha256": EXPECTED_SOURCE_SHA,
    }
    for rel, ref_sha in EXPECTED_REF_DATA_HASHES.items():
        if rel == "allocation_audit.json":
            continue
        if audit["outputs"].get(rel) != ref_sha:
            raise ValueError(f"Audit outputs mismatch on {rel}: {audit['outputs'].get(rel)} != {ref_sha}")
        actual = sha256_file(data_root / rel)
        if actual != ref_sha:
            raise ValueError(f"Data hash mismatch on {rel}: {actual} != {ref_sha}")
        verified[rel] = actual
    return verified


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2B.1 64K CUDA parity, Layer-14 probe, and budget pilot.")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/retrieval_v3/phase2b1")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--out-file", type=Path, default=ROOT / "results/retrieval_v3/phase2b1/pilot/cuda_pilot_report.json")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--authorized-limit-usd", type=float, default=1.25)
    p.add_argument("--rate-per-hr", type=float, default=1.10)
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

    items, prompts, _ = load_phase2b_dataset(data_root / "timing_64k")
    runner = Lfm3LocalRunner(
        args.model_dir, device=args.device, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    t0 = time.perf_counter()

    cond_results: dict[str, Any] = {}
    max_ord_diff = 0.0
    max_ind_diff = 0.0
    probe_checks: dict[str, Any] = {}

    for cond in ("mid_0", "mid_1118", "mid_structured"):
        it = next(x for x in items if x["condition"] == cond and x["query_tag"] == "q1")
        raw_prompt = prompts[it["item_id"]]
        rendered, _ = runner.render_prompt(raw_prompt, enable_thinking=False)
        p_ids_list = runner.tokenizer.encode(rendered, add_special_tokens=False)
        n_in = len(p_ids_list)
        if n_in != int(it["spans"]["input_tokens"]):
            raise RuntimeError(f"Token mismatch on {cond}: {n_in} != {it['spans']['input_tokens']}")

        p_ids = torch.tensor([p_ids_list], device=args.device, dtype=torch.long)
        t_pre0 = time.perf_counter()
        pkv, last_logits = chunked_prefill_with_cache(runner.model, p_ids, prefill_chunk_size=args.prefill_chunk)
        if args.device == "cuda":
            torch.cuda.synchronize()
        pre_s = time.perf_counter() - t_pre0

        v1_ids = [int(x) for x in it["value1_token_ids"]]
        v2_ids = [int(x) for x in it["value2_token_ids"]]
        t_c0 = time.perf_counter()
        sc_12 = score_candidates_from_preserved_cache(
            model=runner.model, past_kv=pkv, last_logits=last_logits, prompt_len=n_in,
            candidate_token_seqs=[("v1", v1_ids), ("v2", v2_ids)], device=args.device,
        )
        if args.device == "cuda":
            torch.cuda.synchronize()
        cand_s = time.perf_counter() - t_c0

        sc_21 = score_candidates_from_preserved_cache(
            model=runner.model, past_kv=pkv, last_logits=last_logits, prompt_len=n_in,
            candidate_token_seqs=[("v2", v2_ids), ("v1", v1_ids)], device=args.device,
        )
        del pkv, last_logits
        _clear_dev(args.device)

        ind_v1 = score_single_candidate_independent_prefill(
            model=runner.model, prompt_ids=p_ids, candidate_ids=v1_ids, prefill_chunk_size=args.prefill_chunk
        )
        _clear_dev(args.device)
        ind_v2 = score_single_candidate_independent_prefill(
            model=runner.model, prompt_ids=p_ids, candidate_ids=v2_ids, prefill_chunk_size=args.prefill_chunk
        )
        _clear_dev(args.device)

        d_ord = max(
            abs(a - b) for k in ("v1", "v2") for a, b in zip(sc_12[k]["token_logps"], sc_21[k]["token_logps"])
        )
        d_ind = max(
            max(abs(a - b) for a, b in zip(sc_12["v1"]["token_logps"], ind_v1["token_logps"])),
            max(abs(a - b) for a, b in zip(sc_12["v2"]["token_logps"], ind_v2["token_logps"])),
        )
        max_ord_diff = max(max_ord_diff, d_ord)
        max_ind_diff = max(max_ind_diff, d_ind)

        # Layer-14 parity & timing check on mid_1118 and mid_structured (including 1,118 non-hex records!)
        if cond in ("mid_1118", "mid_structured"):
            lay = build_phase2b1_all_record_layout(tokenizer=runner.tokenizer, rendered_prompt=rendered, item_meta=it)
            cap_pos = [int(lay["last_question_pos"]), int(lay["last_prompt_pos"])]
            t_p0 = time.perf_counter()
            par = verify_phase2b1_layer14_parity(
                model=runner.model, input_ids=p_ids, layout=lay, capture_positions=cap_pos,
                prefill_chunk_size=args.prefill_chunk, max_abs_tol=1e-4, target_layer=14,
            )
            if args.device == "cuda":
                torch.cuda.synchronize()
            probe_s = (time.perf_counter() - t_p0) / 2.0  # verify runs 2 prefills (unhooked + hooked)
            _clear_dev(args.device)
            probe_checks[cond] = {
                **par,
                "n_records_mapped": lay["n_records"],
                "est_single_probe_seconds": round(probe_s, 3),
            }
            if not par["passed"]:
                raise RuntimeError(f"Layer-14 parity FAILED on {cond}: {par}")

        del p_ids
        _clear_dev(args.device)

        gen = runner.generate_one(
            rendered, max_new_tokens=args.max_new_tokens, do_sample=True,
            temperature=0.6, top_p=0.95, seed=int(it["sampling_seed"]), prefill_chunk_size=args.prefill_chunk,
        )
        _clear_dev(args.device)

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
            "pilot_prefix_gaps": compute_candidate_prefix_gaps(
                v1_token_logps=sc_12["v1"]["token_logps"], v2_token_logps=sc_12["v2"]["token_logps"]
            ),
        }
        print(
            f"[PHASE2B.1 PILOT] cond={cond:14s} in={n_in} pre={pre_s:.2f}s cand={cand_s:.2f}s "
            f"ord={d_ord:.1e} ind={d_ind:.1e} gen_out={gen['output_tokens']} dec={gen['decode_tok_per_s']:.1f}t/s",
            flush=True,
        )

    if max_ord_diff > 1e-6 or max_ind_diff > 1e-6:
        raise RuntimeError(f"Candidate parity FAILED: ord={max_ord_diff}, ind={max_ind_diff}")

    mean_pre_s = sum(cond_results[c]["gen_prefill_seconds"] for c in cond_results) / len(cond_results)
    mean_cand_tot_s = sum(
        cond_results[c]["prefill_seconds_cand"] + cond_results[c]["cand_score_seconds"] for c in cond_results
    ) / len(cond_results)
    mean_dec_tps = sum(cond_results[c]["gen_decode_tok_per_s"] for c in cond_results) / len(cond_results)
    mean_probe_s = sum(probe_checks[c]["est_single_probe_seconds"] for c in probe_checks) / len(probe_checks)
    pilot_elapsed_s = time.perf_counter() - t0
    elapsed_now = float(args.elapsed_pod_seconds) + pilot_elapsed_s

    # Realistic 64-prompt forecast based on Phase 2B empirical condition speeds:
    # 16 prose prompts (mid_0, far_0) ~25 tok, 8 far_1118 ~550 tok, 8 mid_1118 ~1950 tok,
    # 32 intermediate/structured prompts: low scenario ~600 tok avg, high scenario ~1100 tok avg
    def _prompt_s(avg_tok: float) -> float:
        return mean_cand_tot_s + mean_pre_s + avg_tok / max(mean_dec_tps, 1.0)

    proj_64_base_s = (
        16 * _prompt_s(30.0)
        + 8 * _prompt_s(550.0)
        + 8 * _prompt_s(1950.0)
        + 32 * _prompt_s(750.0)
    )
    proj_64_heavy_s = (
        16 * _prompt_s(30.0)
        + 8 * _prompt_s(550.0)
        + 8 * _prompt_s(1950.0)
        + 32 * _prompt_s(1200.0)
    )
    proj_48_probe_s = 48.0 * (mean_probe_s + 0.35)

    reforecast = {
        "primary_64_base_with_25pct": check_phase2b1_budget_gate(
            authorized_limit_usd=args.authorized_limit_usd, all_in_usd_per_hr=args.rate_per_hr,
            elapsed_pod_seconds=elapsed_now, projected_remaining_work_seconds=proj_64_base_s,
            export_buffer_seconds=180.0, shutdown_buffer_seconds=60.0, contingency_factor=1.25,
            unposted_charges_usd=args.unposted_charges_usd,
        ),
        "primary_64_plus_48probe_base_with_25pct": check_phase2b1_budget_gate(
            authorized_limit_usd=args.authorized_limit_usd, all_in_usd_per_hr=args.rate_per_hr,
            elapsed_pod_seconds=elapsed_now, projected_remaining_work_seconds=proj_64_base_s + proj_48_probe_s,
            export_buffer_seconds=180.0, shutdown_buffer_seconds=60.0, contingency_factor=1.25,
            unposted_charges_usd=args.unposted_charges_usd,
        ),
        "primary_64_heavy_with_25pct": check_phase2b1_budget_gate(
            authorized_limit_usd=args.authorized_limit_usd, all_in_usd_per_hr=args.rate_per_hr,
            elapsed_pod_seconds=elapsed_now, projected_remaining_work_seconds=proj_64_heavy_s,
            export_buffer_seconds=180.0, shutdown_buffer_seconds=60.0, contingency_factor=1.25,
            unposted_charges_usd=args.unposted_charges_usd,
        ),
        "primary_64_plus_48probe_heavy_with_25pct": check_phase2b1_budget_gate(
            authorized_limit_usd=args.authorized_limit_usd, all_in_usd_per_hr=args.rate_per_hr,
            elapsed_pod_seconds=elapsed_now, projected_remaining_work_seconds=proj_64_heavy_s + proj_48_probe_s,
            export_buffer_seconds=180.0, shutdown_buffer_seconds=60.0, contingency_factor=1.25,
            unposted_charges_usd=args.unposted_charges_usd,
        ),
    }

    payload = {
        "schema_version": "retrieval_v3_phase2b1_pilot_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "prefill_chunk_size": args.prefill_chunk,
        "pilot_max_new_tokens": args.max_new_tokens,
        "pilot_elapsed_seconds": round(pilot_elapsed_s, 2),
        "verified_remote_data_hashes": verified_hashes,
        "checks": {
            "order_reversal_max_diff": max_ord_diff,
            "independent_prefill_max_diff": max_ind_diff,
            "layer14_probe_parity": probe_checks,
            "all_passed": True,
        },
        "measured_speed": {
            "mean_prefill_seconds": round(mean_pre_s, 3),
            "mean_cand_total_seconds": round(mean_cand_tot_s, 3),
            "mean_decode_tok_per_s": round(mean_dec_tps, 2),
            "mean_layer14_probe_seconds": round(mean_probe_s, 3),
        },
        "by_condition": cond_results,
        "reforecast_64_prompts": reforecast,
    }
    write_new_json(out_p, payload)
    print(
        json.dumps(
            {
                "pilot_passed": True,
                "measured_speed": payload["measured_speed"],
                "layer14_parity": probe_checks,
                "reforecast": reforecast,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Phase 1B Section C.3 & C.4 MPS Pilot:
  1. Short synthetic pilot (seed 311001, 24 rows) validating:
       - Response-boundary tokenization exactness
       - Cache-safe candidate scoring vs. independent full prefills (exact parity)
       - Candidate order reversal `[v1, v2]` vs `[v2, v1]` (zero contamination)
       - Non-mutation of preserved source `past_key_values`
       - Extended 6-global-layer streaming probe full-vocab logit parity & hook cleanup
  2. Nested length feasibility pilot on `data/retrieval_v3/phase1b/pilot_nested` (seed 311000)
     across 16K, 32K, 64K, and 128K:
       - Measures prefill time, two-candidate cache-clone scoring time, streaming probe time,
         and sampled MPS allocated/driver memory.
       - Records feasibility and exact failure/omission reason if 128K (or any length) is
         unsafe or infeasible on local M1 Max MPS.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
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
    build_phase1b_span_layout,
    clone_hybrid_cache,
    load_phase1b_dataset,
    phase1b_streaming_probe_context,
    score_candidates_from_preserved_cache,
    score_single_candidate_independent_prefill,
    verify_phase1b_probe_parity,
)
from lfm3_lc.provenance import checkpoint_manifest_hashes, write_new_json  # noqa: E402
from lfm3_lc.retrieval_v3 import (  # noqa: E402
    HEADER_TEXT,
    _deterministic_uuid,
    _question_text,
    _row_text,
    parse_prompt_rows,
)
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402

EXPECTED_FP = "877972c76376710f377f06b5"


def _device_mem_mb(device: str) -> dict[str, float | None]:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        return {
            "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024**2), 2),
            "cuda_current_allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2),
        }
    if device == "mps" and hasattr(torch, "mps"):
        try:
            torch.mps.synchronize()
        except Exception:
            pass
        cur = round(torch.mps.current_allocated_memory() / (1024**2), 2)
        drv = round(torch.mps.driver_allocated_memory() / (1024**2), 2) if hasattr(torch.mps, "driver_allocated_memory") else None
        return {"mps_current_allocated_mb": cur, "mps_driver_allocated_mb": drv}
    return {}


def _clear_device(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def _sync_device(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


@torch.no_grad()
def run_short_cache_and_parity_validation(runner: Lfm3LocalRunner) -> dict[str, Any]:
    """Validate cache-clone parity vs independent prefill, order reversal, and probe parity."""
    rng = random.Random(311001)  # Pilot seed range 311000-311009
    rows = [(_deterministic_uuid(rng), _deterministic_uuid(rng)) for _ in range(24)]
    req_row, alt_row = 11, 15
    q_key, v1 = rows[req_row - 1]
    _, v2 = rows[alt_row - 1]
    raw_prompt = HEADER_TEXT + "".join(_row_text(k, v) for k, v in rows) + _question_text(q_key, variant="A")
    rendered, _ = runner.render_prompt(raw_prompt, enable_thinking=False)

    layout = build_phase1b_span_layout(
        tokenizer=runner.tokenizer,
        rendered_prompt=rendered,
        rows=rows,
        requested_row_1based=req_row,
        alternate_row_1based=alt_row,
        query_key=q_key,
    )
    prompt_ids = runner.tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids.to(runner.device)
    prompt_len = int(prompt_ids.shape[1])
    v1_ids = [int(x) for x in runner.tokenizer.encode(v1, add_special_tokens=False)]
    v2_ids = [int(x) for x in runner.tokenizer.encode(v2, add_special_tokens=False)]

    # Verify response boundary exactness
    full1 = runner.tokenizer.encode(rendered + v1, add_special_tokens=False)
    full2 = runner.tokenizer.encode(rendered + v2, add_special_tokens=False)
    boundary_ok = (full1 == prompt_ids[0].tolist() + v1_ids) and (full2 == prompt_ids[0].tolist() + v2_ids)

    # 1. Independent full prefills (ground truth)
    dev_str = str(runner.device)
    ind_v1 = score_single_candidate_independent_prefill(
        model=runner.model, prompt_ids=prompt_ids, candidate_ids=v1_ids, prefill_chunk_size=4096
    )
    _clear_device(dev_str)
    ind_v2 = score_single_candidate_independent_prefill(
        model=runner.model, prompt_ids=prompt_ids, candidate_ids=v2_ids, prefill_chunk_size=4096
    )
    _clear_device(dev_str)

    # 2. Single prefill + preserved cache in forward order [v1, v2], THEN reverse order [v2, v1] on SAME cache!
    pkv, last_logits = chunked_prefill_with_cache(runner.model, prompt_ids, prefill_chunk_size=4096)
    fwd = score_candidates_from_preserved_cache(
        model=runner.model,
        past_kv=pkv,
        last_logits=last_logits,
        prompt_len=prompt_len,
        candidate_token_seqs=[("v1", v1_ids), ("v2", v2_ids)],
        device=runner.device,
    )
    rev = score_candidates_from_preserved_cache(
        model=runner.model,
        past_kv=pkv,
        last_logits=last_logits,
        prompt_len=prompt_len,
        candidate_token_seqs=[("v2", v2_ids), ("v1", v1_ids)],
        device=runner.device,
    )
    del pkv, last_logits
    _clear_device(dev_str)

    def _max_tok_diff(a: dict[str, Any], b: dict[str, Any]) -> float:
        return max(abs(x - y) for x, y in zip(a["token_logps"], b["token_logps"]))

    diff_fwd_vs_ind_v1 = _max_tok_diff(fwd["v1"], ind_v1)
    diff_fwd_vs_ind_v2 = _max_tok_diff(fwd["v2"], ind_v2)
    diff_rev_vs_fwd_v1 = _max_tok_diff(rev["v1"], fwd["v1"])
    diff_rev_vs_fwd_v2 = _max_tok_diff(rev["v2"], fwd["v2"])

    # 3. Probe full-vocab logit parity & hook restoration
    orig_forwards = [runner.model.model.layers[i].self_attn.forward for i in (2, 6, 10, 14, 18, 22)]
    parity = verify_phase1b_probe_parity(
        model=runner.model,
        input_ids=prompt_ids,
        layout=layout,
        capture_positions=[layout["last_question_pos"], layout["last_prompt_pos"]],
        prefill_chunk_size=4096,
    )
    after_forwards = [runner.model.model.layers[i].self_attn.forward for i in (2, 6, 10, 14, 18, 22)]
    hooks_restored = orig_forwards == after_forwards
    _clear_device(dev_str)

    passed = bool(
        boundary_ok
        and diff_fwd_vs_ind_v1 == 0.0
        and diff_fwd_vs_ind_v2 == 0.0
        and diff_rev_vs_fwd_v1 == 0.0
        and diff_rev_vs_fwd_v2 == 0.0
        and parity["passed"]
        and hooks_restored
    )
    return {
        "prompt_tokens": prompt_len,
        "boundary_exact": boundary_ok,
        "max_tok_logp_diff_fwd_vs_ind_v1": diff_fwd_vs_ind_v1,
        "max_tok_logp_diff_fwd_vs_ind_v2": diff_fwd_vs_ind_v2,
        "max_tok_logp_diff_rev_vs_fwd_v1": diff_rev_vs_fwd_v1,
        "max_tok_logp_diff_rev_vs_fwd_v2": diff_rev_vs_fwd_v2,
        "probe_logit_parity": parity,
        "hooks_restored": hooks_restored,
        "passed": passed,
    }


@torch.no_grad()
def run_length_feasibility_pilot(
    runner: Lfm3LocalRunner,
    pilot_dir: Path,
    lengths: list[str],
    max_prefill_seconds: float = 360.0,
) -> dict[str, Any]:
    """Measure prefill, two-candidate scoring, probe timing, and MPS memory at each length."""
    items, prompts, _ = load_phase1b_dataset(pilot_dir)
    results: dict[str, Any] = {}

    for ln_name in lengths:
        it = next(x for x in items if x["length_label"] == ln_name and x["query_tag"] == "q1")
        raw_prompt = prompts[it["item_id"]]
        rendered, _ = runner.render_prompt(raw_prompt, enable_thinking=False)
        pairs, q_key = parse_prompt_rows(raw_prompt)
        layout = build_phase1b_span_layout(
            tokenizer=runner.tokenizer,
            rendered_prompt=rendered,
            rows=pairs,
            requested_row_1based=int(it["requested_row_1based"]),
            alternate_row_1based=int(it["alternate_row_1based"]),
            query_key=q_key,
        )
        prompt_ids = runner.tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids.to(runner.device)
        prompt_len = int(prompt_ids.shape[1])
        v1_ids = list(it["value1_token_ids"])
        v2_ids = list(it["value2_token_ids"])

        print(f"[PILOT {ln_name}] Testing {it['item_id']} ({prompt_len} tokens)...", flush=True)
        entry: dict[str, Any] = {
            "item_id": it["item_id"],
            "n_rows": int(it["n_rows"]),
            "input_tokens": prompt_len,
            "feasible": False,
        }
        dev_str = str(runner.device)
        try:
            _clear_device(dev_str)
            if dev_str == "cuda" and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            with phase1b_streaming_probe_context(
                runner.model,
                capture_positions=[layout["last_question_pos"], layout["last_prompt_pos"]],
                layout=layout,
            ) as pstate:
                pkv, last_logits = chunked_prefill_with_cache(runner.model, prompt_ids, prefill_chunk_size=4096)
            _sync_device(dev_str)
            t_prefill_probe = time.perf_counter() - t0
            mem_after_prefill = _device_mem_mb(dev_str)

            t1 = time.perf_counter()
            cand_fwd = score_candidates_from_preserved_cache(
                model=runner.model,
                past_kv=pkv,
                last_logits=last_logits,
                prompt_len=prompt_len,
                candidate_token_seqs=[("value1", v1_ids), ("value2", v2_ids)],
                device=runner.device,
            )
            _sync_device(dev_str)
            t_cand = time.perf_counter() - t1
            mem_after_cand = _device_mem_mb(dev_str)

            # Quick order-reversal check on 16K pilot too
            order_diff = None
            if ln_name == "16k":
                cand_rev = score_candidates_from_preserved_cache(
                    model=runner.model,
                    past_kv=pkv,
                    last_logits=last_logits,
                    prompt_len=prompt_len,
                    candidate_token_seqs=[("value2", v2_ids), ("value1", v1_ids)],
                    device=runner.device,
                )
                order_diff = max(
                    max(abs(a - b) for a, b in zip(cand_fwd[k]["token_logps"], cand_rev[k]["token_logps"]))
                    for k in ("value1", "value2")
                )

            # Quick 32-token decode speed check
            del pkv, last_logits, pstate
            _clear_device(dev_str)
            t2 = time.perf_counter()
            gen_chk = runner.generate_one(
                rendered,
                max_new_tokens=32,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                seed=int(it["sampling_seed"]),
                prefill_chunk_size=4096,
            )
            _sync_device(dev_str)
            t_gen32 = time.perf_counter() - t2
            mem_after_gen = _device_mem_mb(dev_str)
            _clear_device(dev_str)

            feasible = bool(t_prefill_probe <= max_prefill_seconds)
            entry.update(
                {
                    "feasible": feasible,
                    "prefill_with_probe_seconds": round(t_prefill_probe, 3),
                    "two_candidate_score_seconds": round(t_cand, 3),
                    "unhooked_prefill_seconds": round(float(gen_chk["prefill_seconds"]), 3),
                    "decode_32tok_tok_per_s": round(float(gen_chk["decode_tok_per_s"]), 2),
                    "gen32_total_seconds": round(t_gen32, 3),
                    "order_reversal_max_diff": order_diff,
                    "mem_after_prefill": mem_after_prefill,
                    "mem_after_cand": mem_after_cand,
                    "mem_after_gen": mem_after_gen,
                    "reason": "ok" if feasible else f"prefill_seconds {t_prefill_probe:.1f}s > {max_prefill_seconds}s",
                }
            )
            print(
                f"  [{ln_name}] feasible={feasible} prefill+probe={t_prefill_probe:.1f}s "
                f"unhooked_pre={gen_chk['prefill_seconds']:.1f}s cand={t_cand:.1f}s "
                f"dec={gen_chk['decode_tok_per_s']:.1f}t/s mem={mem_after_prefill}",
                flush=True,
            )
        except BaseException as exc:
            _clear_device(dev_str)
            entry.update(
                {
                    "feasible": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "mem_on_error": _device_mem_mb(dev_str),
                }
            )
            print(f"  [{ln_name}] INFEASIBLE: {type(exc).__name__}: {exc}", flush=True)
        results[ln_name] = entry
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1B timing, memory, cache-integrity, and parity pilot.")
    p.add_argument("--pilot-dir", type=Path, default=ROOT / "data/retrieval_v3/phase1b/pilot_nested")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--out-file", type=Path, default=ROOT / "results/retrieval_v3/phase1b/pilot/pilot_report.json")
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--lengths", nargs="+", default=["16k", "32k", "64k", "128k"])
    p.add_argument("--max-prefill-seconds", type=float, default=360.0)
    args = p.parse_args()

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    ckpt = checkpoint_manifest_hashes(args.model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_FP:
        raise ValueError(f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']}")

    out_p = args.out_file if args.out_file.is_absolute() else (ROOT / args.out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        raise FileExistsError(f"Refusing to overwrite existing pilot report: {out_p}")

    runner = Lfm3LocalRunner(args.model_dir, device=args.device, dtype=torch.bfloat16, attn_implementation="sdpa")
    t0 = time.perf_counter()
    short_val = run_short_cache_and_parity_validation(runner)
    print(f"[SHORT VALIDATION] passed={short_val['passed']} -> {json.dumps(short_val)}", flush=True)
    if not short_val["passed"]:
        raise RuntimeError(f"Short cache/parity validation failed: {short_val}")

    len_res = run_length_feasibility_pilot(
        runner,
        args.pilot_dir if args.pilot_dir.is_absolute() else (ROOT / args.pilot_dir),
        lengths=args.lengths,
        max_prefill_seconds=args.max_prefill_seconds,
    )
    gpu_name = torch.cuda.get_device_name(0) if (args.device == "cuda" and torch.cuda.is_available()) else None
    payload = {
        "schema_version": "retrieval_v3_phase1b_pilot_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "device": args.device,
        "gpu_name": gpu_name,
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "prefill_chunk_size": 4096,
        "total_pilot_seconds": round(time.perf_counter() - t0, 2),
        "short_validation": short_val,
        "by_length": len_res,
        "feasible_lengths": [ln for ln in args.lengths if len_res.get(ln, {}).get("feasible")],
    }
    write_new_json(out_p, payload)
    print(f"[DONE] Wrote pilot report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

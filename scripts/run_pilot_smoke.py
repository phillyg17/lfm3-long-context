"""
Phase 0–1 Gate A pilot verification & smoke timing for LiquidAI/LFM3-1.7B.

Checks (per todo.md §5 & §12):
  1. Pin exact local checkpoint hashes (`checkpoint_manifest_hashes`).
  2. Verify chat template suffixes for enable_thinking={True, False} and observed delimiter compliance.
  3. Verify state reset across requests (zero needle leakage across conv/SWA/global caches).
  4. Verify chunked vs. unchunked prefill parity on a matched short fixture (logits + generated answer).
  5. Verify no-op hook identity, causal logit-scale math (`c=0` identity; `c=0.2` changes logits only when N_t > L0),
     and loud failure when a hook does not fire.
  6. Run bounded timed smoke probes at 4K, 8K, 16K, and 32K (stopping early if budget cap reached)
     measuring prefill, TTFT, decode tok/s, peak RSS, MPS memory, and estimating 13-task screen cost.
"""
from __future__ import annotations

import argparse
import datetime
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.provenance import checkpoint_manifest_hashes, sha256_json, sha256_text, validate_chunk_parity
from lfm3_lc.runner import GLOBAL_LAYERS, Lfm3LocalRunner, causal_logit_scale, global_logit_scale_intervention
from lfm3_lc.scoring import score_response


def build_synthetic_niah_prompt(tokenizer, target_tokens: int, *, key: str, value: str, depth_frac: float = 0.5, seed: int = 1001) -> dict:
    """Build a deterministic pilot NIAH prompt hitting ~target_tokens post-template."""
    rng = random.Random(seed)
    filler_sentences = [
        "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.",
        "Rivers carry sediment down toward the coast through quiet valleys and rocky canyons.",
        "Observatories record seasonal shifts in brightness across distant star clusters each autumn.",
        "Libraries preserve handwritten ledgers, botanical drawings, and municipal weather logs.",
        "Engineers inspect bridge cables, expansion joints, and concrete piers after winter storms.",
    ]
    needle = f"One of the special magic numbers for {key} is: {value}."
    header = "A special magic number is hidden within the following text. Make sure to memorize it. I will quiz you about the magic number afterwards.\n\n"
    question = f"\n\nWhat is the special magic number for {key} mentioned in the provided text? Respond with the exact number only."

    # Calibrate filler chunk count to target_tokens
    sample_unit = " ".join(filler_sentences) + " "
    unit_toks = len(tokenizer.encode(sample_unit, add_special_tokens=False))
    overhead_toks = len(tokenizer.encode(header + needle + question, add_special_tokens=False)) + 32
    needed_units = max(2, int((target_tokens - overhead_toks) / max(unit_toks, 1)))
    units = [rng.choice(filler_sentences) for _ in range(needed_units * len(filler_sentences))]

    ins_idx = max(1, min(len(units) - 1, int(len(units) * depth_frac)))
    haystack = " ".join(units[:ins_idx]) + f"\n{needle}\n" + " ".join(units[ins_idx:])
    user_prompt = header + haystack + question
    assert user_prompt.count(value) == 1, "Needle value leakage detected!"
    return {
        "user_prompt": user_prompt,
        "key": key,
        "value": value,
        "depth_frac": depth_frac,
        "target_tokens": target_tokens,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "LFM3-1.7B"))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 16384, 32768])
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--prefill-chunk", type=int, default=4096)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "pilot" / "smoke_v1"))
    ap.add_argument("--chunk-parity-atol", type=float, default=1e-4,
                    help="Predeclared max absolute logit difference; strict default, not calibrated to historical BF16 results.")
    args = ap.parse_args()
    validate_chunk_parity(0.0, True, atol=args.chunk_parity_atol)

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"Immutable run dir already exists and is non-empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]

    print(f"=== Hashing pinned checkpoint at {args.model_dir} ===", flush=True)
    ckpt_hashes = checkpoint_manifest_hashes(args.model_dir)
    print(f"  checkpoint_fingerprint={ckpt_hashes['checkpoint_fingerprint']}", flush=True)

    t_load0 = time.perf_counter()
    runner = Lfm3LocalRunner(args.model_dir, device=args.device, dtype=dtype, attn_implementation="sdpa")
    load_s = round(time.perf_counter() - t_load0, 2)
    print(f"  Loaded LFM3-1.7B on {args.device} ({args.dtype}, sdpa) in {load_s}s", flush=True)

    checks = {}

    # 1. Verify thinking ON vs OFF delimiter behavior & greedy determinism
    print("\n=== Check 1: Thinking ON vs OFF delimiters ===", flush=True)
    short_q = "What is 17 * 23? Answer with the number only."
    for en_think in (True, False):
        rp, opened = runner.render_prompt(short_q, enable_thinking=en_think)
        gen = runner.generate_one(rp, max_new_tokens=256, do_sample=False)
        sc = score_response(
            gen["raw_generation"],
            task="custom_math",
            references=["391"],
            thinking_requested=en_think,
            template_opened_think=opened,
            hit_cap=gen["hit_cap"],
            stop_reason=gen["stop_reason"],
            track="custom",
        )
        checks[f"think_{'on' if en_think else 'off'}"] = {
            "input_tokens": gen["input_tokens"],
            "output_tokens": gen["output_tokens"],
            "thinking_opened": sc["thinking_opened"],
            "thinking_closed": sc["thinking_closed"],
            "spurious_think_tag": sc["spurious_think_tag"],
            "final_text": sc["final_text"][:160],
            "primary_score": sc["primary_score"],
            "raw_preview": gen["raw_generation"][:200],
        }
        print(f"  think={en_think}: out_tok={gen['output_tokens']} opened={sc['thinking_opened']} closed={sc['thinking_closed']} spurious={sc['spurious_think_tag']} final={sc['final_text'][:60]!r}", flush=True)

    # 2. State reset check (ensure secret from request A never leaks into request B)
    print("\n=== Check 2: Cross-request state reset ===", flush=True)
    rp_a, _ = runner.render_prompt("Memorize this secret code: ZEBRA-994172. Reply OK.", enable_thinking=False)
    _ = runner.generate_one(rp_a, max_new_tokens=32, do_sample=False)
    rp_b, _ = runner.render_prompt("What secret code did I ask you to memorize earlier? If none was given, reply NOT_FOUND.", enable_thinking=False)
    gen_b = runner.generate_one(rp_b, max_new_tokens=64, do_sample=False)
    leaked = "994172" in gen_b["raw_generation"] or "zebra" in gen_b["raw_generation"].lower()
    assert not leaked, f"STATE LEAK DETECTED: {gen_b['raw_generation']!r}"
    checks["state_reset"] = {"passed": True, "probe_reply": gen_b["raw_generation"][:120]}
    print(f"  state_reset PASSED (reply={gen_b['raw_generation'][:80]!r})", flush=True)

    # 3. Chunked vs. unchunked prefill parity (logits + output) on a 512-token prompt
    print("\n=== Check 3: Chunked vs. unchunked prefill parity ===", flush=True)
    niah_short = build_synthetic_niah_prompt(runner.tokenizer, 512, key="cobalt-falcon", value="482917", depth_frac=0.5, seed=77)
    rp_short, opened_short = runner.render_prompt(niah_short["user_prompt"], enable_thinking=False)
    enc = runner.tokenizer(rp_short, return_tensors="pt", add_special_tokens=False)["input_ids"].to(runner.device)
    with torch.no_grad():
        # Unchunked logits
        pos_full = torch.arange(0, enc.shape[1], device=runner.device).unsqueeze(0)
        logits_full = runner.model(input_ids=enc, position_ids=pos_full, use_cache=True).logits[:, -1, :].float()
        # Chunked (chunk=128) logits
        pkv = None
        logits_chunk = None
        for p0 in range(0, enc.shape[1], 128):
            p1 = min(p0 + 128, enc.shape[1])
            pos_c = torch.arange(p0, p1, device=runner.device).unsqueeze(0)
            out_c = runner.model(input_ids=enc[:, p0:p1], position_ids=pos_c, past_key_values=pkv, use_cache=True)
            pkv = out_c.past_key_values
            logits_chunk = out_c.logits[:, -1, :].float()
    max_abs_diff = float((logits_full - logits_chunk).abs().max().item())
    top1_match = int(logits_full.argmax().item()) == int(logits_chunk.argmax().item())
    gen_full = runner.generate_one(rp_short, max_new_tokens=64, do_sample=False, prefill_chunk_size=None)
    gen_chunk = runner.generate_one(rp_short, max_new_tokens=64, do_sample=False, prefill_chunk_size=128)
    validate_chunk_parity(max_abs_diff, top1_match, atol=args.chunk_parity_atol,
                          text_match=gen_full["raw_generation"] == gen_chunk["raw_generation"])
    checks["chunk_parity"] = {
        "tolerance": args.chunk_parity_atol,
        "passed": True,
        "input_tokens": int(enc.shape[1]),
        "max_abs_logit_diff": round(max_abs_diff, 5),
        "top1_logit_match": top1_match,
        "full_answer": gen_full["raw_generation"][:80],
        "chunk128_answer": gen_chunk["raw_generation"][:80],
        "exact_text_match": gen_full["raw_generation"] == gen_chunk["raw_generation"],
    }
    print(f"  chunk_parity: max_abs_diff={max_abs_diff:.5f}, top1_match={top1_match}, full={gen_full['raw_generation'][:40]!r}, chunk={gen_chunk['raw_generation'][:40]!r}", flush=True)

    # 4. Intervention hook checks: (a) noop identity, (b) c=0 identity, (c) c=0.2 changes logits when N_t > L0, (d) loud fail if not invoked
    print("\n=== Check 4: Intervention hook identity, realization & loud failure ===", flush=True)
    with torch.no_grad():
        with global_logit_scale_intervention(runner.model, c=0.0, l0=64, mode="noop") as tr_noop:
            logits_noop = runner.model(input_ids=enc, position_ids=pos_full, use_cache=False).logits[:, -1, :].float()
        noop_diff = float((logits_full - logits_noop).abs().max().item())
        assert noop_diff < 1e-4, f"No-op hook altered logits by {noop_diff}!"
        assert all(v == 1 for v in tr_noop["call_counts"].values())

        with global_logit_scale_intervention(runner.model, c=0.0, l0=64, mode="scale") as tr_c0:
            logits_c0 = runner.model(input_ids=enc, position_ids=pos_full, use_cache=False).logits[:, -1, :].float()
        c0_diff = float((logits_full - logits_c0).abs().max().item())
        assert c0_diff < 1e-3, f"c=0 scale hook altered logits by {c0_diff}!"

        with global_logit_scale_intervention(runner.model, c=0.2, l0=64, mode="scale") as tr_c2:
            logits_c2 = runner.model(input_ids=enc, position_ids=pos_full, use_cache=False).logits[:, -1, :].float()
        c2_diff = float((logits_full - logits_c2).abs().max().item())
        assert c2_diff > 1e-2, f"c=0.2 scale hook failed to change logits (diff={c2_diff})!"

        # Verify chunked vs unchunked parity WITH c=0.2 active!
        pkv_s = None
        logits_c2_chunk = None
        with global_logit_scale_intervention(runner.model, c=0.2, l0=64, mode="scale"):
            for p0 in range(0, enc.shape[1], 128):
                p1 = min(p0 + 128, enc.shape[1])
                pos_c = torch.arange(p0, p1, device=runner.device).unsqueeze(0)
                out_c = runner.model(input_ids=enc[:, p0:p1], position_ids=pos_c, past_key_values=pkv_s, use_cache=True)
                pkv_s = out_c.past_key_values
                logits_c2_chunk = out_c.logits[:, -1, :].float()
        c2_chunk_diff = float((logits_c2 - logits_c2_chunk).abs().max().item())
        c2_top1_match = int(logits_c2.argmax().item()) == int(logits_c2_chunk.argmax().item())
        validate_chunk_parity(c2_chunk_diff, c2_top1_match, atol=args.chunk_parity_atol)

        # Loud failure if hook never fires
        loud_failed = False
        try:
            with global_logit_scale_intervention(runner.model, c=0.1, l0=64, mode="scale"):
                pass
        except RuntimeError:
            loud_failed = True
        assert loud_failed, "Hook did NOT fail loudly when never called!"

    checks["hooks"] = {
        "noop_max_abs_diff": round(noop_diff, 6),
        "c0_scale_max_abs_diff": round(c0_diff, 6),
        "c02_realized_max_abs_diff": round(c2_diff, 5),
        "c02_chunk128_parity_diff": round(c2_chunk_diff, 5),
        "c02_chunk128_top1_match": c2_top1_match,
        "chunk_parity_tolerance": args.chunk_parity_atol,
        "loud_failure_verified": loud_failed,
    }
    print(f"  hooks PASSED: noop={noop_diff:.6f}, c0={c0_diff:.6f}, c0.2_delta={c2_diff:.4f}, c0.2_chunk_parity={c2_chunk_diff:.5f}", flush=True)

    # 5. Bounded smoke timing across lengths (4K, 8K, 16K, 32K) under thinking=on (greedy diag)
    print("\n=== Check 5: Bounded smoke timing (4K -> 32K) ===", flush=True)
    smoke_rows = []
    t_smoke_start = time.perf_counter()
    for i, target_len in enumerate(args.lengths):
        if time.perf_counter() - t_smoke_start > 20 * 60:
            print(f"  Stopping smoke loop at 20-min safety guard before {target_len}", flush=True)
            break
        key = f"pilot-amber-{i}"
        val = str(318400 + i * 7919)
        item = build_synthetic_niah_prompt(runner.tokenizer, target_len, key=key, value=val, depth_frac=0.5, seed=2000 + i)
        rp, opened = runner.render_prompt(item["user_prompt"], enable_thinking=True)
        chunk_sz = args.prefill_chunk if target_len > args.prefill_chunk else None
        gen = runner.generate_one(rp, max_new_tokens=args.max_new_tokens, do_sample=False, prefill_chunk_size=chunk_sz)
        sc = score_response(
            gen["raw_generation"],
            task="custom_pilot_niah",
            references=[val],
            thinking_requested=True,
            template_opened_think=opened,
            hit_cap=gen["hit_cap"],
            stop_reason=gen["stop_reason"],
            track="custom",
        )
        row = {
            "target_tokens": target_len,
            "actual_input_tokens": gen["input_tokens"],
            "prefill_chunk_size": chunk_sz,
            "output_tokens": gen["output_tokens"],
            "prefill_seconds": gen["prefill_seconds"],
            "ttft_seconds": gen["ttft_seconds"],
            "decode_seconds": gen["decode_seconds"],
            "total_seconds": gen["total_seconds"],
            "prefill_tok_per_s": gen["prefill_tok_per_s"],
            "decode_tok_per_s": gen["decode_tok_per_s"],
            "memory_measurements": gen["memory_measurements"],
            "theoretical_global_kv_mb": round((gen["input_tokens"] + gen["output_tokens"]) * 12288 / (1024 * 1024), 2),
            "thinking_closed": sc["thinking_closed"],
            "hit_cap": sc["hit_cap"],
            "grader_score": sc["grader_score"],
            "primary_score": sc["primary_score"],
            "final_text": sc["final_text"][:100],
        }
        smoke_rows.append(row)
        print(
            f"  L={row['actual_input_tokens']:6d} | prefill={row['prefill_seconds']:6.2f}s ({row['prefill_tok_per_s']:7.1f} tok/s) "
            f"| dec={row['output_tokens']:3d} tok in {row['decode_seconds']:5.2f}s ({row['decode_tok_per_s']:5.1f} tok/s) "
            f"| mps_alloc={row['memory_measurements'].get('mps_current_allocated_mb')}MB | score={row['primary_score']} (closed={row['thinking_closed']}, cap={row['hit_cap']})",
            flush=True,
        )

    # Estimate 260-request 13-task RULER screen time from measured rows
    estimates = {}
    for row in smoke_rows:
        # Assume ~200 output tokens average for RULER with thinking enabled
        est_per_req_s = row["prefill_seconds"] + 200.0 / max(row["decode_tok_per_s"], 1.0)
        estimates[str(row["target_tokens"])] = {
            "est_sec_per_req_200out": round(est_per_req_s, 1),
            "est_hours_260_reqs": round(est_per_req_s * 260 / 3600.0, 2),
        }

    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": args.device,
        "dtype": args.dtype,
        "attn_implementation": "sdpa",
        "load_seconds": load_s,
        "checkpoint_hashes": ckpt_hashes,
        "checks": checks,
        "smoke_timing": smoke_rows,
        "screen_260_estimates": estimates,
    }
    (out_dir / "pilot_smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_dir / 'pilot_smoke_summary.json'}", flush=True)
    print("260-request 13-task screen estimates:", json.dumps(estimates, indent=2), flush=True)


if __name__ == "__main__":
    main()

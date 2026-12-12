"""Pilot calibration of decoding policy (greedy vs published temp=0.6), output budget (1024), and 64K MPS timing."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lfm3_lc.runner import Lfm3LocalRunner
from lfm3_lc.scoring import score_response
from run_pilot_smoke import build_synthetic_niah_prompt


def main():
    out_dir = ROOT / "results" / "pilot" / "policy_64k_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = Lfm3LocalRunner(ROOT / "models" / "LFM3-1.7B", device="mps", dtype=torch.bfloat16)

    item8k = build_synthetic_niah_prompt(runner.tokenizer, 8192, key="pilot-amber-1", value="326319", depth_frac=0.5, seed=2001)
    rows = []

    for label, en_think, do_samp, temp, top_p, max_nt in [
        ("8K_think_on_greedy_1024", True, False, 0.0, 1.0, 1024),
        ("8K_think_on_pub06_1024", True, True, 0.6, 0.95, 1024),
        ("8K_think_off_pub06_256", False, True, 0.6, 0.95, 256),
    ]:
        rp, opened = runner.render_prompt(item8k["user_prompt"], enable_thinking=en_think)
        gen = runner.generate_one(rp, max_new_tokens=max_nt, do_sample=do_samp, temperature=temp, top_p=top_p, seed=42, prefill_chunk_size=4096)
        sc = score_response(
            gen["raw_generation"],
            task="custom_pilot_niah",
            references=["326319"],
            thinking_requested=en_think,
            template_opened_think=opened,
            hit_cap=gen["hit_cap"],
            stop_reason=gen["stop_reason"],
            track="custom",
        )
        rec = {
            "label": label,
            "input_tokens": gen["input_tokens"],
            "output_tokens": gen["output_tokens"],
            "prefill_seconds": gen["prefill_seconds"],
            "decode_tok_per_s": gen["decode_tok_per_s"],
            "thinking_opened": sc["thinking_opened"],
            "thinking_closed": sc["thinking_closed"],
            "spurious_think_tag": sc["spurious_think_tag"],
            "hit_cap": sc["hit_cap"],
            "repetition_flag": sc["repetition_flag"],
            "grader_score": sc["grader_score"],
            "primary_score": sc["primary_score"],
            "final_text": sc["final_text"][:160],
            "raw_head": gen["raw_generation"][:240],
        }
        rows.append(rec)
        print(f"{label}: in={rec['input_tokens']} out={rec['output_tokens']} ({rec['decode_tok_per_s']} tok/s) closed={rec['thinking_closed']} cap={rec['hit_cap']} rep={rec['repetition_flag']} score={rec['primary_score']} | final={rec['final_text'][:60]!r}", flush=True)

    # 64K timed probe
    item64k = build_synthetic_niah_prompt(runner.tokenizer, 65536, key="pilot-amber-64k", value="948271", depth_frac=0.5, seed=2064)
    rp64, op64 = runner.render_prompt(item64k["user_prompt"], enable_thinking=True)
    gen64 = runner.generate_one(rp64, max_new_tokens=1024, do_sample=True, temperature=0.6, top_p=0.95, seed=42, prefill_chunk_size=4096)
    sc64 = score_response(
        gen64["raw_generation"],
        task="custom_pilot_niah",
        references=["948271"],
        thinking_requested=True,
        template_opened_think=op64,
        hit_cap=gen64["hit_cap"],
        stop_reason=gen64["stop_reason"],
        track="custom",
    )
    rec64 = {
        "label": "64K_think_on_pub06_1024",
        "input_tokens": gen64["input_tokens"],
        "output_tokens": gen64["output_tokens"],
        "prefill_seconds": gen64["prefill_seconds"],
        "prefill_tok_per_s": gen64["prefill_tok_per_s"],
        "decode_seconds": gen64["decode_seconds"],
        "decode_tok_per_s": gen64["decode_tok_per_s"],
        "memory_measurements": gen64["memory_measurements"],
        "theoretical_global_kv_mb": round((gen64["input_tokens"] + gen64["output_tokens"]) * 12288 / (1024 * 1024), 2),
        "thinking_closed": sc64["thinking_closed"],
        "hit_cap": sc64["hit_cap"],
        "repetition_flag": sc64["repetition_flag"],
        "grader_score": sc64["grader_score"],
        "primary_score": sc64["primary_score"],
        "final_text": sc64["final_text"][:160],
        "raw_head": gen64["raw_generation"][:240],
    }
    rows.append(rec64)
    print(f"64K_think_on_pub06_1024: in={rec64['input_tokens']} prefill={rec64['prefill_seconds']}s ({rec64['prefill_tok_per_s']} tok/s) out={rec64['output_tokens']} ({rec64['decode_tok_per_s']} tok/s) mps={rec64['memory_measurements']} closed={rec64['thinking_closed']} cap={rec64['hit_cap']} score={rec64['primary_score']} final={rec64['final_text'][:60]!r}", flush=True)

    (out_dir / "policy_64k_summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Saved {out_dir / 'policy_64k_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

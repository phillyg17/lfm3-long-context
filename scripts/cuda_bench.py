"""Quick CUDA BF16 throughput, VRAM, Triton-kernel, and hook-parity benchmark (16K -> 128K)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lfm3_lc.mechanistic import verify_hook_full_logit_parity  # noqa: E402
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402
from run_pilot_smoke import build_synthetic_niah_prompt  # noqa: E402


def main() -> None:
    out_dir = ROOT / "results" / "pilot" / "cuda_bench_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = Lfm3LocalRunner(ROOT / "models" / "LFM3-1.7B", device="cuda", dtype=torch.bfloat16, attn_implementation="sdpa")
    conv_mod = sys.modules[runner.model.model.layers[0].conv.__class__.__module__]
    x_t = torch.randn(1, 2048, 32, device="cuda", dtype=torch.bfloat16)
    w_t = runner.model.model.layers[0].conv.conv.weight
    triton_avail = conv_mod.is_triton_available() if hasattr(conv_mod, "is_triton_available") else None
    with torch.no_grad():
        conv_active = conv_mod.can_use_lfm3_conv(x_t, w_t)
    print(
        f"GPU={torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)} "
        f"triton_avail={triton_avail} lfm3_conv_active={conv_active}",
        flush=True,
    )

    niah512 = build_synthetic_niah_prompt(runner.tokenizer, 512, key="cobalt-falcon", value="482917", depth_frac=0.5, seed=77)
    rp512, _ = runner.render_prompt(niah512["user_prompt"], enable_thinking=False)
    ids512 = runner.tokenizer(rp512, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
    parity = verify_hook_full_logit_parity(runner.model, ids512, prefill_chunk_size=128, max_abs_tol=1e-4)
    print("Full-vocab hook parity:", parity, flush=True)

    # Warmup
    _ = runner.generate_one(rp512, max_new_tokens=32, do_sample=False)

    rows = []
    for L, chunks in [(16384, [4096, 16384]), (65536, [4096, 16384, 32768]), (131072, [4096, 16384, 32768])]:
        item = build_synthetic_niah_prompt(runner.tokenizer, L, key=f"bench-{L}", value="739184", depth_frac=0.5, seed=L)
        rp, _ = runner.render_prompt(item["user_prompt"], enable_thinking=False)
        for ch in chunks:
            g = runner.generate_one(rp, max_new_tokens=64, do_sample=False, prefill_chunk_size=ch)
            row = {
                "target_len": L,
                "input_tokens": g["input_tokens"],
                "chunk": ch,
                "prefill_s": g["prefill_seconds"],
                "prefill_tps": g["prefill_tok_per_s"],
                "decode_toks": g["output_tokens"],
                "decode_tps": g["decode_tok_per_s"],
                "cuda_peak_alloc_mb": g["memory_measurements"].get("cuda_peak_allocated_mb"),
                "cuda_peak_res_mb": g["memory_measurements"].get("cuda_peak_reserved_mb"),
                "hit_answer": "739184" in g["raw_generation"],
            }
            rows.append(row)
            print(
                f"L={row['input_tokens']:6d} ch={ch:5d} | pre={row['prefill_s']:5.2f}s ({row['prefill_tps']:8.1f} tok/s) "
                f"| dec={row['decode_tps']:6.1f} tok/s ({row['decode_toks']} tok) "
                f"| VRAM={row['cuda_peak_alloc_mb']:6.1f}MB (res={row['cuda_peak_res_mb']:6.1f}MB) "
                f"| hit={row['hit_answer']}",
                flush=True,
            )

    payload = {
        "gpu_name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "triton_avail": triton_avail,
        "lfm3_conv_active": conv_active,
        "parity": parity,
        "rows": rows,
    }
    (out_dir / "bench.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

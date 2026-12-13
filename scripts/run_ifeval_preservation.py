"""Resumable, provenance-bound Official IFEval strict prompt-level preservation runner."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.ifeval_eval import grade_ifeval_strict_prompt  # noqa: E402
from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    execution_identity,
    require_incomplete_run,
    sha256_file,
    sha256_json,
    sha256_text,
    summarize_memory_samples,
    validate_response_rows,
    write_new_json,
)
from lfm3_lc.runner import Lfm3LocalRunner, global_logit_scale_intervention  # noqa: E402


def git_head_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description="Run Official IFEval strict prompt-level preservation check.")
    p.add_argument("--input-jsonl", type=Path, required=True, help="Path to official google/IFEval input_data.jsonl")
    p.add_argument("--limit", type=int, default=None, help="Optional limit (full IFEval is 541)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=ROOT / "models" / "LFM3-1.7B")
    p.add_argument("--device", default="mps")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--attn-impl", default="sdpa")
    p.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--intervention-mode", choices=["none", "global_logit_scale"], default="none")
    p.add_argument("--logit-scale-c", type=float, default=0.0)
    p.add_argument("--logit-scale-l0", type=int, default=8192)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    in_path = args.input_jsonl if args.input_jsonl.is_absolute() else (ROOT / args.input_jsonl)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    model_dir = args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir)

    raw_items = _load_jsonl(in_path)
    if args.limit is not None:
        raw_items = raw_items[: args.limit]
    items = [
        {
            "item_id": f"ifeval_{int(r['key']):06d}",
            "key": int(r["key"]),
            "task": "ifeval_strict_prompt",
            "prompt": str(r["prompt"]),
            "instruction_id_list": list(r["instruction_id_list"]),
            "kwargs": list(r["kwargs"]),
            "prompt_sha256": sha256_text(str(r["prompt"])),
        }
        for r in raw_items
    ]

    require_incomplete_run(out_dir)
    ckpt = checkpoint_manifest_hashes(model_dir)
    binding = {
        "execution_identity": execution_identity(ROOT, Path(__file__).resolve(), args.device),
        "schema_version": "ifeval_preservation_v1",
        "input_jsonl_sha256": sha256_file(in_path),
        "selected_items_sha256": sha256_text("\n".join(it["item_id"] for it in items)),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "enable_thinking": bool(args.enable_thinking),
        "max_new_tokens": int(args.max_new_tokens),
        "do_sample": bool(args.temperature > 0.0),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "seed": int(args.seed),
        "dtype": args.dtype,
        "attn_implementation": args.attn_impl,
        "prefill_chunk_size": int(args.prefill_chunk),
        "intervention_mode": args.intervention_mode,
        "logit_scale_c": float(args.logit_scale_c),
        "logit_scale_l0": int(args.logit_scale_l0),
    }
    binding_hash = sha256_json(binding)

    raw_dir = out_dir / "raw"
    manifest_path = out_dir / "run_manifest.json"
    summary_path = out_dir / "summary.json"
    responses_path = raw_dir / "responses.jsonl"
    graded_path = raw_dir / "graded.jsonl"

    if manifest_path.exists() and not args.resume:
        raise FileExistsError(f"Run manifest already exists (pass --resume): {manifest_path}")
    raw_dir.mkdir(parents=True, exist_ok=True)

    if manifest_path.exists():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prev.get("binding") != binding:
            raise ValueError(f"Resume binding mismatch!\nExisting: {prev.get('binding')}\nRequested: {binding}")
    else:
        manifest = {
            "schema_version": "ifeval_preservation_v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_head_sha": git_head_sha(),
            "command": " ".join(sys.argv),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device": args.device,
            "checkpoint": ckpt,
            "binding": binding,
            "binding_sha256": binding_hash,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    existing_resp = _load_jsonl(responses_path)
    existing_grad = _load_jsonl(graded_path)
    done_ids = {r["item_id"] for r in existing_resp}
    if {g["item_id"] for g in existing_grad} != done_ids:
        raise ValueError("Desynced responses.jsonl vs graded.jsonl")

    pending = [it for it in items if it["item_id"] not in done_ids]
    print(f"[IFEval] total={len(items)} done={len(done_ids)} pending={len(pending)}", flush=True)

    if pending:
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        runner = Lfm3LocalRunner(
            model_dir=model_dir,
            device=args.device,
            dtype=dtype_map[args.dtype],
            attn_implementation=args.attn_impl,
        )
        t0 = time.perf_counter()
        with responses_path.open("a", encoding="utf-8") as rf, graded_path.open("a", encoding="utf-8") as gf:
            for idx, it in enumerate(pending, 1):
                rendered, opened = runner.render_prompt(it["prompt"], enable_thinking=bool(args.enable_thinking))
                item_seed = (int(args.seed) + int(sha256_text(it["item_id"])[:8], 16)) & 0x7FFFFFFF
                gen_kwargs = {
                    "max_new_tokens": int(args.max_new_tokens),
                    "do_sample": bool(args.temperature > 0.0),
                    "temperature": float(args.temperature),
                    "top_p": float(args.top_p),
                    "seed": item_seed,
                    "prefill_chunk_size": args.prefill_chunk,
                }
                if args.intervention_mode == "global_logit_scale":
                    with global_logit_scale_intervention(
                        runner.model, c=float(args.logit_scale_c), l0=int(args.logit_scale_l0), mode="scale"
                    ) as tr:
                        out = runner.generate_one(rendered, **gen_kwargs)
                    hook_calls = dict(tr["call_counts"])
                else:
                    out = runner.generate_one(rendered, **gen_kwargs)
                    hook_calls = None

                grade = grade_ifeval_strict_prompt(
                    out["raw_generation"],
                    instruction_id_list=it["instruction_id_list"],
                    kwargs_list=it["kwargs"],
                    thinking_requested=bool(args.enable_thinking),
                    template_opened_think=opened,
                    hit_cap=out["hit_cap"],
                )
                resp_row = {
                    "item_id": it["item_id"],
                    "task": it["task"],
                    "prompt_sha256": it["prompt_sha256"],
                    "provenance_binding_sha256": binding_hash,
                    "infrastructure_error": None,
                    "seed_used": item_seed,
                    "hook_call_counts": hook_calls,
                    **out,
                }
                grad_row = {
                    "item_id": it["item_id"],
                    "task": it["task"],
                    "instruction_id_list": it["instruction_id_list"],
                    **grade,
                }
                rf.write(json.dumps(resp_row, ensure_ascii=False) + "\n")
                rf.flush()
                gf.write(json.dumps(grad_row, ensure_ascii=False) + "\n")
                gf.flush()
                existing_resp.append(resp_row)
                existing_grad.append(grad_row)

                done_n = len(existing_resp)
                if done_n % 25 == 0 or done_n == len(items):
                    eta_m = ((time.perf_counter() - t0) / idx) * (len(items) - done_n) / 60.0
                    cur_pct = 100.0 * sum(g["passed"] for g in existing_grad) / done_n
                    print(f"[{done_n:3d}/{len(items)}] strict_prompt={cur_pct:.2f}% eta={eta_m:.1f}m", flush=True)

    validate_response_rows(
        rows=existing_resp,
        expected_item_ids=[it["item_id"] for it in items],
        expected_binding_hash=binding_hash,
    )
    n = len(existing_grad)
    unsupported_rows = [g for g in existing_grad if g["unsupported_instructions"]]
    summary = {
        "schema_version": "ifeval_preservation_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_items": n,
        "strict_prompt_pass_pct": round(100.0 * sum(g["passed"] for g in existing_grad) / n, 2),
        "raw_strict_prompt_pass_pct": round(100.0 * sum(g["raw_strict_prompt_pass"] for g in existing_grad) / n, 2),
        "n_items_with_unsupported_verifier": len(unsupported_rows),
        "cap_hit_rate_pct": round(100.0 * sum(1.0 for r in existing_resp if r["hit_cap"]) / n, 2),
        "mean_input_tokens": round(sum(r["input_tokens"] for r in existing_resp) / n, 1),
        "mean_output_tokens": round(sum(r["output_tokens"] for r in existing_resp) / n, 1),
        "total_seconds": round(sum(r["total_seconds"] for r in existing_resp), 1),
        **summarize_memory_samples(existing_resp),
        "binding_sha256": binding_hash,
        "binding": binding,
        "responses_jsonl_sha256": sha256_file(responses_path),
        "graded_jsonl_sha256": sha256_file(graded_path),
    }
    write_new_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

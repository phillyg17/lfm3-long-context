#!/usr/bin/env python3
"""
Phase 1B Section C.4 & C.5 Matched Query-Switch Evaluation Runner (MPS BF16, Baseline Only).

For every prompt (table x frozen length x {q1, q2}):
  1. Unrestricted free generation (`temperature=0.6`, `top_p=0.95`, `max_new_tokens=4096`,
     `enable_thinking=False`, group-shared `sampling_seed`, zero hooks, fresh cache & RNG).
  2. Separate two-candidate likelihood comparison (`score_candidates_from_preserved_cache`):
     scores BOTH full UUID continuations (`value1`, `value2`) under the unchanged prompt from
     independent deep-copied caches (never mutating the source cache). Candidate evaluation
     order is counterbalanced across prompts and recorded.

Strict operational logging (`--suppress-live-scores` enforced: zero accuracy or preference
scores printed during execution; all grading and D(q) evaluation happen strictly offline).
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
    load_phase1b_dataset,
    score_candidates_from_preserved_cache,
)
from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    execution_identity,
    sha256_file,
    sha256_json,
    write_new_json,
)
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402

EXPECTED_FP = "877972c76376710f377f06b5"


def _clear_device(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def run_phase1b_eval(
    *,
    dataset_dir: Path,
    model_dir: Path,
    out_dir: Path,
    lengths: list[str],
    protocol_path: Path,
    device: str = "mps",
    dtype_str: str = "bfloat16",
    attn_impl: str = "sdpa",
    max_new_tokens: int = 4096,
    temperature: float = 0.6,
    top_p: float = 0.95,
    prefill_chunk: int = 4096,
    resume: bool = False,
) -> dict[str, Any]:
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Frozen protocol must exist before inference: {protocol_path}")

    items, prompts, ds_meta = load_phase1b_dataset(dataset_dir)
    selected = [it for it in items if it["length_label"] in set(lengths)]
    if not selected:
        raise ValueError(f"No items found for lengths={lengths}")
    if len(selected) > 32:
        raise ValueError(f"Exceeds Section C.3 maximum 32 free generations: {len(selected)}")

    # Order by length then table then counterbalanced query_order
    len_rank = {l: i for i, l in enumerate(lengths)}
    selected.sort(
        key=lambda x: (
            len_rank[x["length_label"]],
            int(x["table_index"]),
            x["query_order"].index(x["query_tag"]),
        )
    )

    ckpt = checkpoint_manifest_hashes(model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_FP:
        raise ValueError(f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "run_manifest.json"
    summary_p = out_dir / "summary.json"
    resp_p = raw_dir / "responses.jsonl"
    if summary_p.exists():
        raise FileExistsError(f"Refusing to overwrite completed run summary: {summary_p}")

    exec_id = execution_identity(ROOT, entrypoint=Path(__file__), device=device)
    binding = {
        "schema_version": "retrieval_v3_phase1b_eval_v1",
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "dataset_dir": str(dataset_dir),
        "items_manifest_sha256": ds_meta["items_manifest_sha256"],
        "prompts_gz_sha256": ds_meta["prompts_gz_sha256"],
        "lengths": list(lengths),
        "selected_item_ids_sha256": sha256_json([it["item_id"] for it in selected]),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "arm": "baseline",
        "device": device,
        "dtype": dtype_str,
        "attn_implementation": attn_impl,
        "prefill_chunk_size": int(prefill_chunk),
        "enable_thinking": False,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": bool(temperature > 0.0),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "execution_identity": exec_id,
    }
    binding_sha = sha256_json(binding)

    done_ids: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    if resp_p.exists():
        if not resume:
            raise FileExistsError(f"Refusing to overwrite existing responses without --resume: {resp_p}")
        prev_man = json.loads(manifest_p.read_text(encoding="utf-8"))
        if prev_man.get("binding_sha256") != binding_sha:
            raise ValueError("Resume binding mismatch")
        for ln in resp_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("provenance_binding_sha256") != binding_sha:
                raise ValueError(f"Row binding mismatch on {r.get('item_id')}")
            if r["item_id"] in done_ids:
                raise ValueError(f"Duplicate item on resume: {r['item_id']}")
            done_ids.add(r["item_id"])
            existing_rows.append(r)
    else:
        write_new_json(
            manifest_p,
            {
                "schema_version": "retrieval_v3_phase1b_eval_manifest_v1",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "binding_sha256": binding_sha,
                "binding": binding,
                "suppress_live_scores": True,
                "total_requests": len(selected),
            },
        )

    pending = [it for it in selected if it["item_id"] not in done_ids]
    print(
        f"[phase1b_eval] total={len(selected)} already_done={len(done_ids)} pending={len(pending)} "
        f"lengths={lengths} device={device} cap={max_new_tokens}",
        flush=True,
    )

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    runner = (
        Lfm3LocalRunner(
            model_dir,
            device=device,
            dtype=dtype_map[dtype_str],
            attn_implementation=attn_impl,
        )
        if pending
        else None
    )

    t0_all = time.perf_counter()
    completed_now = 0
    with resp_p.open("a", encoding="utf-8") as rf:
        for idx, it in enumerate(pending):
            assert runner is not None
            iid = it["item_id"]
            raw_prompt = prompts[iid]
            rendered, _ = runner.render_prompt(raw_prompt, enable_thinking=False)

            # 1. Unrestricted free generation (clean baseline, group-shared seed, zero hooks)
            out = runner.generate_one(
                rendered,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0.0),
                temperature=temperature,
                top_p=top_p,
                seed=int(it["sampling_seed"]),
                prefill_chunk_size=prefill_chunk,
            )
            if int(out["input_tokens"]) != int(it["spans"]["input_tokens"]):
                raise RuntimeError(f"Input token length mismatch on {iid}")
            _clear_device(device)

            # 2. Separate two-candidate likelihood comparison from preserved cache copies
            prompt_ids = runner.tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids.to(runner.device)
            prompt_len = int(prompt_ids.shape[1])
            v1_ids = [int(x) for x in it["value1_token_ids"]]
            v2_ids = [int(x) for x in it["value2_token_ids"]]
            # Counterbalance scoring order across prompts
            cand_order = ["value1", "value2"] if ((int(it["table_index"]) + (0 if it["query_tag"] == "q1" else 1)) % 2 == 0) else ["value2", "value1"]
            cand_seqs = [(name, v1_ids if name == "value1" else v2_ids) for name in cand_order]

            t_c0 = time.perf_counter()
            pkv, last_logits = chunked_prefill_with_cache(runner.model, prompt_ids, prefill_chunk_size=prefill_chunk)
            cand_scores = score_candidates_from_preserved_cache(
                model=runner.model,
                past_kv=pkv,
                last_logits=last_logits,
                prompt_len=prompt_len,
                candidate_token_seqs=cand_seqs,
                device=runner.device,
            )
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            elif device == "mps" and hasattr(torch, "mps"):
                torch.mps.synchronize()
            cand_seconds = time.perf_counter() - t_c0
            del pkv, last_logits, prompt_ids
            _clear_device(device)

            row = {
                "item_id": iid,
                "table_id": it["table_id"],
                "table_index": int(it["table_index"]),
                "length_label": it["length_label"],
                "base_group_id": it["base_group_id"],
                "query_tag": it["query_tag"],
                "arm": "baseline",
                "prompt_sha256": it["prompt_sha256"],
                "body_sha256": it["body_sha256"],
                "provenance_binding_sha256": binding_sha,
                "seed_used": int(it["sampling_seed"]),
                "hook_call_counts": {},
                "input_tokens": int(out["input_tokens"]),
                "output_tokens": int(out["output_tokens"]),
                "generated_token_ids": [int(x) for x in out["generated_token_ids"]],
                "raw_generation": out["raw_generation"],
                "stop_reason": out["stop_reason"],
                "hit_cap": bool(out["hit_cap"]),
                "prefill_seconds": round(float(out["prefill_seconds"]), 4),
                "decode_seconds": round(float(out["decode_seconds"]), 4),
                "decode_tok_per_s": round(float(out["decode_tok_per_s"]), 3),
                "total_gen_seconds": round(float(out["total_seconds"]), 4),
                "memory_measurements": out["memory_measurements"],
                "candidate_scoring_order": cand_order,
                "candidate_scoring_seconds": round(cand_seconds, 4),
                "candidate_scores": cand_scores,
            }
            rf.write(json.dumps(row, ensure_ascii=False) + "\n")
            rf.flush()
            existing_rows.append(row)
            completed_now += 1

            elapsed = time.perf_counter() - t0_all
            eta_m = (elapsed / completed_now) * (len(pending) - completed_now) / 60.0
            # Operational telemetry ONLY — zero scores or D(q) values printed!
            print(
                f"[{len(done_ids) + completed_now:2d}/{len(selected)}] {iid} | "
                f"in={row['input_tokens']} out={row['output_tokens']:4d} cap={int(row['hit_cap'])} "
                f"gen={row['total_gen_seconds']:5.1f}s cand={row['candidate_scoring_seconds']:5.1f}s eta={eta_m:5.1f}m",
                flush=True,
            )

    expected_ids = {it["item_id"] for it in selected}
    actual_ids = {r["item_id"] for r in existing_rows}
    if expected_ids != actual_ids or len(existing_rows) != len(expected_ids):
        raise RuntimeError(f"Coverage mismatch: {len(existing_rows)} vs {len(expected_ids)}")

    ops_by_len = {}
    for ln in lengths:
        sub = [r for r in existing_rows if r["length_label"] == ln]
        ops_by_len[ln] = {
            "n_requests": len(sub),
            "cap_hits": sum(1 for r in sub if r["hit_cap"]),
            "mean_input_tokens": round(sum(r["input_tokens"] for r in sub) / len(sub), 1),
            "mean_output_tokens": round(sum(r["output_tokens"] for r in sub) / len(sub), 1),
            "mean_gen_seconds": round(sum(r["total_gen_seconds"] for r in sub) / len(sub), 2),
            "mean_cand_seconds": round(sum(r["candidate_scoring_seconds"] for r in sub) / len(sub), 2),
        }

    c_alloc = [
        r["memory_measurements"]["cuda_peak_allocated_mb"]
        for r in existing_rows
        if (r.get("memory_measurements") or {}).get("cuda_peak_allocated_mb") is not None
    ]
    c_resv = [
        r["memory_measurements"]["cuda_peak_reserved_mb"]
        for r in existing_rows
        if (r.get("memory_measurements") or {}).get("cuda_peak_reserved_mb") is not None
    ]
    m_alloc = [
        r["memory_measurements"]["mps_current_allocated_mb"]
        for r in existing_rows
        if (r.get("memory_measurements") or {}).get("mps_current_allocated_mb") is not None
    ]
    summary = {
        "schema_version": "retrieval_v3_phase1b_eval_operational_summary_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "binding_sha256": binding_sha,
        "binding": binding,
        "n_requests": len(existing_rows),
        "responses_jsonl_sha256": sha256_file(resp_p),
        "peak_cuda_allocated_mb": round(max(c_alloc), 1) if c_alloc else None,
        "peak_cuda_reserved_mb": round(max(c_resv), 1) if c_resv else None,
        "max_sampled_mps_allocated_mb": round(max(m_alloc), 1) if m_alloc else None,
        "operational_by_length": ops_by_len,
        "total_seconds": round(sum(r["total_gen_seconds"] + r["candidate_scoring_seconds"] for r in existing_rows), 2),
        "note": "Operational summary only (scores and D(q) computed offline).",
    }
    write_new_json(summary_p, summary)
    print(json.dumps({"completed": True, "n_requests": len(existing_rows), "ops": ops_by_len}, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1B matched query-switch evaluation runner.")
    p.add_argument("--dataset-dir", type=Path, default=ROOT / "data/retrieval_v3/phase1b/eval_nested")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--protocol", type=Path, default=ROOT / "protocols/retrieval_v3_phase1b.md")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--lengths", nargs="+", required=True)
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--attn-impl", type=str, default="sdpa")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    run_phase1b_eval(
        dataset_dir=args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir),
        model_dir=args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir),
        out_dir=args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir),
        lengths=args.lengths,
        protocol_path=args.protocol if args.protocol.is_absolute() else (ROOT / args.protocol),
        device=args.device,
        dtype_str=args.dtype,
        attn_impl=args.attn_impl,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        prefill_chunk=args.prefill_chunk,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

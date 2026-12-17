"""Resumable, provenance-bound Official RULER evaluation runner for LFM3-1.7B."""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    execution_identity,
    require_incomplete_run,
    write_new_json,
    summarize_memory_samples,
    sha256_file,
    sha256_json,
    sha256_text,
    validate_response_rows,
)
from lfm3_lc.ruler_adapter import load_ruler_dataset  # noqa: E402
from lfm3_lc.runner import Lfm3LocalRunner, global_logit_scale_intervention  # noqa: E402
from lfm3_lc.scoring import score_response  # noqa: E402


def git_head_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * q
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (k - lo) * (s[hi] - s[lo]))


def build_binding(
    *,
    checkpoint_fp: str,
    dataset_meta: dict[str, Any],
    selected_item_ids: list[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    b = {
        "execution_identity": execution_identity(ROOT, Path(__file__).resolve(), args.device),
        "checkpoint_fingerprint": checkpoint_fp,
        "dataset_items_manifest_sha256": dataset_meta["items_manifest_sha256"],
        "dataset_prompts_gz_sha256": dataset_meta["prompts_gz_sha256"],
        "selected_items_sha256": sha256_text("\n".join(selected_item_ids)),
        "enable_thinking": bool(args.enable_thinking),
        "max_new_tokens": int(args.max_new_tokens),
        "do_sample": bool(args.temperature > 0.0),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "seed": int(args.seed),
        "dtype": args.dtype,
        "attn_implementation": args.attn_impl,
        "prefill_chunk_size": args.prefill_chunk,
        "intervention_mode": args.intervention_mode,
        "logit_scale_c": float(args.logit_scale_c),
        "logit_scale_l0": int(args.logit_scale_l0),
    }
    if getattr(args, "think_budget_tokens", None) is not None:
        b["think_budget_tokens"] = int(args.think_budget_tokens)
    if getattr(args, "close_think_on_repeat", False):
        b["close_think_on_repeat"] = True
    return b


def load_existing_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def summarize_graded(
    items: list[dict[str, Any]],
    responses_by_id: dict[str, dict[str, Any]],
    graded_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for it in items:
        iid = it["item_id"]
        g = graded_by_id[iid]
        r = responses_by_id[iid]
        merged = {**g, **r}
        by_task[it["task"]].append(merged)
        by_family[it["family"]].append(merged)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        out_toks = [float(x["output_tokens"]) for x in rows]
        in_toks = [float(x["input_tokens"]) for x in rows]
        prefill_s = [float(x["prefill_seconds"]) for x in rows]
        decode_tps = [float(x["decode_tok_per_s"]) for x in rows if x["output_tokens"] > 0]
        total_s = [float(x["total_seconds"]) for x in rows]
        return {
            "n": n,
            "official_score_pct": round(100.0 * sum(x["official_score"] for x in rows) / n, 2),
            "strict_completion_pct": round(100.0 * sum(x["strict_completion_score"] for x in rows) / n, 2),
            "exact_all_pct": round(100.0 * sum(1.0 for x in rows if x["official_score"] >= 0.9999) / n, 2),
            "unclosed_think_rate_pct": round(
                100.0 * sum(1.0 for x in rows if x["opened_think"] and not x["closed_think"]) / n, 2
            ),
            "cap_hit_rate_pct": round(100.0 * sum(1.0 for x in rows if x["hit_cap"]) / n, 2),
            "repetition_rate_pct": round(100.0 * sum(1.0 for x in rows if x["has_repetition"]) / n, 2),
            "spurious_think_rate_pct": round(100.0 * sum(1.0 for x in rows if x["spurious_think_tag"]) / n, 2),
            "mean_input_tokens": round(sum(in_toks) / n, 1),
            "mean_output_tokens": round(sum(out_toks) / n, 1),
            "p50_output_tokens": round(percentile(out_toks, 0.50), 1),
            "p95_output_tokens": round(percentile(out_toks, 0.95), 1),
            "mean_prefill_seconds": round(sum(prefill_s) / n, 2),
            "mean_decode_tok_per_s": round(sum(decode_tps) / max(len(decode_tps), 1), 2),
            "total_seconds": round(sum(total_s), 1),
            **summarize_memory_samples(rows),
        }

    per_task = {t: _agg(rows) for t, rows in by_task.items()}
    per_family = {f: _agg(rows) for f, rows in by_family.items()}
    all_rows = [row for rows in by_task.values() for row in rows]
    macro_official = round(sum(v["official_score_pct"] for v in per_task.values()) / len(per_task), 2)
    macro_strict = round(sum(v["strict_completion_pct"] for v in per_task.values()) / len(per_task), 2)

    return {
        "n_items": len(all_rows),
        "n_tasks": len(per_task),
        "macro_official_score_pct": macro_official,
        "macro_strict_completion_pct": macro_strict,
        "overall_micro": _agg(all_rows),
        "per_family": per_family,
        "per_task": per_task,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run resumable Official RULER evaluation on LFM3-1.7B.")
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=ROOT / "models" / "LFM3-1.7B")
    p.add_argument("--device", default="mps")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--attn-impl", default="sdpa")
    p.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--tasks", nargs="+", default=None, help="Optional subset of tasks")
    p.add_argument("--limit-per-task", type=int, default=None, help="Optional cap on items per task")
    p.add_argument("--intervention-mode", choices=["none", "global_logit_scale"], default="none")
    p.add_argument("--logit-scale-c", type=float, default=0.0)
    p.add_argument("--logit-scale-l0", type=int, default=8192)
    p.add_argument("--think-budget-tokens", type=int, default=None)
    p.add_argument("--close-think-on-repeat", action="store_true")
    p.add_argument("--save-token-ids", action="store_true", help="Save generated_token_ids in raw/responses.jsonl for exact cap-view verification")
    p.add_argument("--suppress-live-scores", action="store_true", help="Hide per-item, task and macro scores from stdout. Save grades and summary on disk.")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    dataset_dir = args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    model_dir = args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir)

    all_items, prompts, dataset_meta = load_ruler_dataset(dataset_dir)

    selected_items: list[dict[str, Any]] = []
    per_task_counts: dict[str, int] = defaultdict(int)
    task_filter = set(args.tasks) if args.tasks else None
    for it in all_items:
        t = it["task"]
        if task_filter is not None and t not in task_filter:
            continue
        if args.limit_per_task is not None and per_task_counts[t] >= args.limit_per_task:
            continue
        per_task_counts[t] += 1
        selected_items.append(it)

    if not selected_items:
        raise ValueError("No items matched the requested --tasks / --limit-per-task filters.")

    require_incomplete_run(out_dir)
    ckpt_info = checkpoint_manifest_hashes(model_dir)
    binding = build_binding(
        checkpoint_fp=ckpt_info["checkpoint_fingerprint"],
        dataset_meta=dataset_meta,
        selected_item_ids=[it["item_id"] for it in selected_items],
        args=args,
    )
    binding_hash = sha256_json(binding)

    raw_dir = out_dir / "raw"
    manifest_path = out_dir / "run_manifest.json"
    summary_path = out_dir / "summary.json"
    responses_path = raw_dir / "responses.jsonl"
    graded_path = raw_dir / "graded.jsonl"

    if summary_path.exists():
        raise FileExistsError(f"Refusing to overwrite completed run directory: {out_dir}")
    if manifest_path.exists() and not args.resume:
        raise FileExistsError(f"Run manifest already exists (pass --resume to continue): {manifest_path}")

    raw_dir.mkdir(parents=True, exist_ok=True)

    if manifest_path.exists():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prev_manifest.get("binding") != binding:
            raise ValueError(
                f"Resume binding mismatch!\nExisting: {prev_manifest.get('binding')}\nRequested: {binding}"
            )
    else:
        run_manifest = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_head_sha": git_head_sha(),
            "command": " ".join(sys.argv),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device": args.device,
            "checkpoint": ckpt_info,
            "dataset_meta": dataset_meta,
            "selected_item_count": len(selected_items),
            "selected_tasks": sorted({it["task"] for it in selected_items}),
            "binding": binding,
        }
        manifest_path.write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")

    existing_responses = load_existing_jsonl(responses_path)
    existing_graded = load_existing_jsonl(graded_path)
    done_ids: set[str] = set()
    for row in existing_responses:
        iid = row["item_id"]
        if iid in done_ids:
            raise ValueError(f"Duplicate item_id in existing responses.jsonl: {iid}")
        done_ids.add(iid)

    graded_ids = {row["item_id"] for row in existing_graded}
    if graded_ids != done_ids:
        raise ValueError(
            f"Desynced raw/responses.jsonl ({len(done_ids)}) vs raw/graded.jsonl ({len(graded_ids)})"
        )

    pending_items = [it for it in selected_items if it["item_id"] not in done_ids]
    print(
        f"[RULER screen] total={len(selected_items)} already_done={len(done_ids)} "
        f"pending={len(pending_items)} think={args.enable_thinking} max_new={args.max_new_tokens} "
        f"temp={args.temperature} top_p={args.top_p} intervention={args.intervention_mode}",
        flush=True,
    )

    if pending_items:
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        runner = Lfm3LocalRunner(
            model_dir=model_dir,
            device=args.device,
            dtype=dtype_map[args.dtype],
            attn_implementation=args.attn_impl,
        )

        t_loop_start = time.perf_counter()
        completed_this_session = 0

        with (
            responses_path.open("a", encoding="utf-8") as rf,
            graded_path.open("a", encoding="utf-8") as gf,
        ):
            for it in pending_items:
                iid = it["item_id"]
                prompt_text = prompts[iid]
                rendered, prompt_opened_think = runner.render_prompt(
                    prompt_text, enable_thinking=bool(args.enable_thinking)
                )
                # Deterministic per-item sampling seed derived from run seed + item_id hash
                item_seed = (int(args.seed) + int(sha256_text(iid)[:8], 16)) & 0x7FFFFFFF

                gen_kwargs = {
                    "max_new_tokens": int(args.max_new_tokens),
                    "do_sample": bool(args.temperature > 0.0),
                    "temperature": float(args.temperature),
                    "top_p": float(args.top_p),
                    "seed": item_seed,
                    "prefill_chunk_size": args.prefill_chunk,
                    "think_budget_tokens": args.think_budget_tokens,
                    "close_think_on_repeat": bool(args.close_think_on_repeat),
                }
                if args.intervention_mode == "global_logit_scale":
                    with global_logit_scale_intervention(
                        runner.model,
                        c=float(args.logit_scale_c),
                        l0=int(args.logit_scale_l0),
                        mode="scale",
                    ) as tracker:
                        out = runner.generate_one(rendered, **gen_kwargs)
                    hook_calls = dict(tracker["call_counts"])
                else:
                    out = runner.generate_one(rendered, **gen_kwargs)
                    hook_calls = None

                grade = score_response(
                    out["raw_generation"],
                    task=it["task"],
                    references=it["references"],
                    thinking_requested=bool(args.enable_thinking),
                    template_opened_think=prompt_opened_think,
                    hit_cap=out["hit_cap"],
                    stop_reason=out["stop_reason"],
                    track="ruler",
                )

                out_to_save = dict(out)
                if not args.save_token_ids:
                    out_to_save.pop("generated_token_ids", None)

                resp_row = {
                    "item_id": iid,
                    "task": it["task"],
                    "family": it["family"],
                    "partition": it["partition"],
                    "prompt_sha256": it["prompt_sha256"],
                    "provenance_binding_sha256": binding_hash,
                    "infrastructure_error": None,
                    "seed_used": item_seed,
                    "hook_call_counts": hook_calls,
                    **out_to_save,
                }
                grade_row = {
                    "item_id": iid,
                    "task": it["task"],
                    "family": it["family"],
                    "metric": it["metric"],
                    "source_group": it.get("source_group"),
                    "references": it["references"],
                    "scoring_policy_id": grade["scoring_policy_id"],
                    "official_score": grade["grader_score"],
                    "strict_completion_score": grade["strict_completion_score"],
                    "opened_think": grade["thinking_opened"],
                    "closed_think": grade["thinking_closed"],
                    "spurious_think_tag": grade["spurious_think_tag"],
                    "has_repetition": grade["repetition_flag"],
                    "think_chars": len(grade["reasoning_text"]),
                    "final_chars": len(grade["final_text"]),
                    "final_text_preview": grade["final_text"][:240],
                }

                rf.write(json.dumps(resp_row, ensure_ascii=False) + "\n")
                rf.flush()
                gf.write(json.dumps(grade_row, ensure_ascii=False) + "\n")
                gf.flush()

                existing_responses.append(resp_row)
                existing_graded.append(grade_row)
                completed_this_session += 1

                done_total = len(existing_responses)
                elapsed = time.perf_counter() - t_loop_start
                avg_per_item = elapsed / completed_this_session
                eta_min = (avg_per_item * (len(selected_items) - done_total)) / 60.0
                if args.suppress_live_scores:
                    print(
                        f"[{done_total:3d}/{len(selected_items)}] {it['task']:15s} #{it['index']:02d} | "
                        f"cap={int(out['hit_cap'])} in={out['input_tokens']} out={out['output_tokens']:4d} "
                        f"pre={out['prefill_seconds']:5.1f}s dec={out['decode_tok_per_s']:4.1f}t/s "
                        f"eta={eta_min:5.1f}m",
                        flush=True,
                    )
                else:
                    print(
                        f"[{done_total:3d}/{len(selected_items)}] {it['task']:15s} #{it['index']:02d} | "
                        f"off={grade_row['official_score']:.2f} str={grade_row['strict_completion_score']:.2f} "
                        f"closed={int(grade_row['closed_think'])} cap={int(out['hit_cap'])} "
                        f"in={out['input_tokens']} out={out['output_tokens']:4d} "
                        f"pre={out['prefill_seconds']:5.1f}s dec={out['decode_tok_per_s']:4.1f}t/s "
                        f"eta={eta_min:5.1f}m",
                        flush=True,
                    )

    # Final strict provenance validation before writing summary.json
    validate_response_rows(
        rows=existing_responses,
        expected_item_ids=[it["item_id"] for it in selected_items],
        expected_binding_hash=binding_hash,
    )
    responses_by_id = {r["item_id"]: r for r in existing_responses}
    graded_by_id = {g["item_id"]: g for g in existing_graded}
    summary = summarize_graded(selected_items, responses_by_id, graded_by_id)
    summary["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    summary["binding_sha256"] = binding_hash
    summary["binding"] = binding
    summary["responses_jsonl_sha256"] = sha256_file(responses_path)
    summary["graded_jsonl_sha256"] = sha256_file(graded_path)
    write_new_json(summary_path, summary)
    print_screen_summary(summary, suppress_live_scores=args.suppress_live_scores)


def print_screen_summary(summary: dict[str, Any], *, suppress_live_scores: bool) -> None:
    # A shard ends before the paired screen is complete. Its scores must stay offline.
    if suppress_live_scores:
        print("[RULER screen] Complete. Saved verified run summary.", flush=True)
        return

    print("\n=== SCREEN SUMMARY ===", flush=True)
    print(
        f"Macro Official RULER: {summary['macro_official_score_pct']:.2f}% | "
        f"Macro Strict Completion: {summary['macro_strict_completion_pct']:.2f}%",
        flush=True,
    )
    for t, st in summary["per_task"].items():
        print(
            f"  {t:16s}: off={st['official_score_pct']:6.2f}% str={st['strict_completion_pct']:6.2f}% "
            f"uncl={st['unclosed_think_rate_pct']:5.1f}% cap={st['cap_hit_rate_pct']:5.1f}% "
            f"mean_out={st['mean_output_tokens']:6.1f} p95_out={st['p95_output_tokens']:6.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

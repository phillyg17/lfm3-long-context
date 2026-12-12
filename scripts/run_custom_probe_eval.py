"""
Phase 3 resumable, provenance-bound behavioral evaluation runner for custom probes
(`mk_interference` and `vt_multihop`), covering ALL variants (`factorial`,
`short_evidence_control`, `missing_evidence_control`) to establish Gate C behavioral
contrasts before mechanism attribution (todo.md §7 & §11).
"""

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

from lfm3_lc.custom_probes import load_custom_probe_dataset  # noqa: E402
from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    sha256_file,
    sha256_json,
    sha256_text,
    validate_response_rows,
)
from lfm3_lc.runner import Lfm3LocalRunner, global_logit_scale_intervention  # noqa: E402
from lfm3_lc.scoring import score_response  # noqa: E402


def git_status_info() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip())
        return {"git_head_sha": sha, "git_dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"git_head_sha": "unknown", "git_dirty": None}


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


def load_existing_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_binding(
    *,
    checkpoint_fp: str,
    dataset_meta: dict[str, Any],
    selected_item_ids: list[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    b = {
        "schema_version": "custom_probe_eval_v1",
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
        "scoring_policy_id": "custom_strict_completion_v2",
    }
    if args.think_budget_tokens is not None:
        b["think_budget_tokens"] = int(args.think_budget_tokens)
    if args.close_think_on_repeat:
        b["close_think_on_repeat"] = True
    return b


def summarize_custom_probe_results(
    items: list[dict[str, Any]],
    responses_by_id: dict[str, dict[str, Any]],
    graded_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Aggregate behavioral results by variant_type, by factorial cell, and separately for the
    `short_control_success_subset` (never hiding all-examples metrics, per todo.md §7).
    """

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        out_toks = [float(x["output_tokens"]) for x in rows]
        in_toks = [float(x["input_tokens"]) for x in rows]
        prefill_s = [float(x["prefill_seconds"]) for x in rows]
        decode_tps = [float(x["decode_tok_per_s"]) for x in rows if x["output_tokens"] > 0]
        total_s = [float(x["total_seconds"]) for x in rows]
        mps_alloc = [float(x["memory_measurements"].get("mps_current_allocated_mb", 0.0)) for x in rows]
        mps_drv = [float(x["memory_measurements"].get("mps_driver_allocated_mb", 0.0)) for x in rows]
        rss_mb = [float(x["memory_measurements"].get("process_peak_rss_mb", 0.0)) for x in rows]

        mh_rows = [x for x in rows if x.get("root_correct") is not None]
        miss_rows = [x for x in rows if x.get("expect_missing")]

        agg: dict[str, Any] = {
            "n": n,
            "n_groups": len({x["group_id"] for x in rows}),
            "raw_grader_score_pct": round(100.0 * sum(x["grader_score"] for x in rows) / n, 2),
            "primary_strict_score_pct": round(100.0 * sum(x["primary_score"] for x in rows) / n, 2),
            "exact_match_pct": round(100.0 * sum(1.0 for x in rows if x["primary_score"] >= 0.9999) / n, 2),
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
            "peak_mps_allocated_mb": round(max(mps_alloc) if mps_alloc else 0.0, 1),
            "peak_mps_driver_mb": round(max(mps_drv) if mps_drv else 0.0, 1),
            "peak_rss_mb": round(max(rss_mb) if rss_mb else 0.0, 1),
        }
        if mh_rows:
            nm = len(mh_rows)
            agg["multihop_metrics"] = {
                "n": nm,
                "root_accuracy_pct": round(100.0 * sum(x["root_correct"] for x in mh_rows) / nm, 2),
                "downstream_hop_recall_pct": round(100.0 * sum(x["downstream_hop_recall"] for x in mh_rows) / nm, 2),
                "downstream_hop_exact_pct": round(100.0 * sum(x["downstream_hop_exact"] for x in mh_rows) / nm, 2),
                "exact_set_match_pct": round(100.0 * sum(x["exact_set_match"] for x in mh_rows) / nm, 2),
            }
        if miss_rows:
            n_ms = len(miss_rows)
            agg["missing_evidence_abstention_pct"] = round(
                100.0 * sum(1.0 for x in miss_rows if x["primary_score"] >= 0.9999) / n_ms, 2
            )
        return agg

    merged_rows: list[dict[str, Any]] = []
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for it in items:
        iid = it["item_id"]
        merged = {**it, **responses_by_id[iid], **graded_by_id[iid]}
        merged_rows.append(merged)
        by_variant[it["variant_type"]].append(merged)
        if it["variant_type"] == "factorial":
            if it.get("num_distractors") is not None:
                cell_key = f"L{it['target_length']}_d{it['num_distractors']}"
            elif it.get("num_hops") is not None:
                cell_key = f"L{it['target_length']}_h{it['num_hops']}"
            else:
                cell_key = f"L{it['target_length']}"
            by_cell[cell_key].append(merged)

    # Separately labeled short-control-success subset analysis (todo.md §7)
    short_ok_groups = {
        r["group_id"]
        for r in by_variant.get("short_evidence_control", [])
        if r["primary_score"] >= 0.9999
    }
    subset_by_cell: dict[str, Any] = {}
    if short_ok_groups:
        for cell_key, rows in by_cell.items():
            sub_rows = [r for r in rows if r["group_id"] in short_ok_groups]
            if sub_rows:
                subset_by_cell[cell_key] = _agg(sub_rows)

    variant_summary = {vt: _agg(rows) for vt, rows in by_variant.items()}
    cell_summary = {ck: _agg(rows) for ck, rows in sorted(by_cell.items())}

    # Explicit Gate C behavioral contrast summary
    short_pct = variant_summary.get("short_evidence_control", {}).get("primary_strict_score_pct")
    fact_pct = variant_summary.get("factorial", {}).get("primary_strict_score_pct")
    miss_pct = variant_summary.get("missing_evidence_control", {}).get("primary_strict_score_pct")
    contrasts = {
        "short_control_primary_pct": short_pct,
        "factorial_overall_primary_pct": fact_pct,
        "short_minus_factorial_pp": round(short_pct - fact_pct, 2)
        if (short_pct is not None and fact_pct is not None)
        else None,
        "missing_evidence_abstention_primary_pct": miss_pct,
        "n_short_control_passing_groups": len(short_ok_groups),
        "n_total_groups": len({r["group_id"] for r in merged_rows}),
    }

    return {
        "n_items": len(merged_rows),
        "overall": _agg(merged_rows),
        "by_variant_type": variant_summary,
        "by_factorial_cell": cell_summary,
        "short_control_success_subset": {
            "label": "SEPARATE_EXPLORATORY_SUBSET_SHORT_CTRL_PASS",
            "passing_groups": sorted(short_ok_groups),
            "by_factorial_cell": subset_by_cell,
        },
        "gate_c_behavioral_contrasts": contrasts,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run Phase 3 behavioral evaluation on custom probes.")
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=ROOT / "models" / "LFM3-1.7B")
    p.add_argument("--device", default="mps")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--attn-impl", default="sdpa")
    p.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument(
        "--variant-types",
        nargs="+",
        default=None,
        help="Optional subset of variant types (default: evaluate ALL variants including short & missing controls).",
    )
    p.add_argument("--max-groups", type=int, default=None)
    p.add_argument("--intervention-mode", choices=["none", "global_logit_scale"], default="none")
    p.add_argument("--logit-scale-c", type=float, default=0.0)
    p.add_argument("--logit-scale-l0", type=int, default=8192)
    p.add_argument("--think-budget-tokens", type=int, default=None)
    p.add_argument("--close-think-on-repeat", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    dataset_dir = args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    model_dir = args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir)

    all_items, prompt_map, dataset_meta = load_custom_probe_dataset(dataset_dir)

    v_filter = set(args.variant_types) if args.variant_types else None
    allowed_groups: set[str] | None = None
    if args.max_groups is not None:
        uniq_g = list(dict.fromkeys(it["group_id"] for it in all_items))
        allowed_groups = set(uniq_g[: args.max_groups])

    selected_items = [
        it
        for it in all_items
        if (v_filter is None or it["variant_type"] in v_filter)
        and (allowed_groups is None or it["group_id"] in allowed_groups)
    ]
    if not selected_items:
        raise ValueError("No custom probe items matched the requested filters.")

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

    if summary_path.exists() and not args.resume:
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
            "schema_version": "custom_probe_eval_v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            **git_status_info(),
            "command": " ".join(sys.argv),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device": args.device,
            "checkpoint": ckpt_info,
            "dataset_meta": dataset_meta,
            "selected_item_count": len(selected_items),
            "selected_item_ids": [it["item_id"] for it in selected_items],
            "selected_variant_types": sorted({it["variant_type"] for it in selected_items}),
            "binding": binding,
            "binding_sha256": binding_hash,
        }
        manifest_path.write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")

    existing_responses = load_existing_jsonl(responses_path)
    existing_graded = load_existing_jsonl(graded_path)
    done_ids = {row["item_id"] for row in existing_responses}
    if len(done_ids) != len(existing_responses):
        raise ValueError("Duplicate item_id in existing responses.jsonl")
    graded_ids = {row["item_id"] for row in existing_graded}
    if graded_ids != done_ids:
        raise ValueError(f"Desynced responses.jsonl ({len(done_ids)}) vs graded.jsonl ({len(graded_ids)})")

    pending_items = [it for it in selected_items if it["item_id"] not in done_ids]
    print(
        f"[Custom Probe Eval] total={len(selected_items)} already_done={len(done_ids)} "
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
                prompt_text = prompt_map[iid]["prompt"]
                rendered, prompt_opened_think = runner.render_prompt(
                    prompt_text, enable_thinking=bool(args.enable_thinking)
                )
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
                    track="custom",
                    expect_missing=bool(it.get("expect_missing", False)),
                    forbidden_values=it.get("forbidden_values"),
                )
                g_out = grade["grader_output"]

                resp_row = {
                    "item_id": iid,
                    "group_id": it["group_id"],
                    "task": it["task"],
                    "family": it["family"],
                    "variant_type": it["variant_type"],
                    "partition": it["partition"],
                    "prompt_sha256": it["prompt_sha256"],
                    "provenance_binding_sha256": binding_hash,
                    "infrastructure_error": None,
                    "seed_used": item_seed,
                    "hook_call_counts": hook_calls,
                    **out,
                }
                grade_row = {
                    "item_id": iid,
                    "group_id": it["group_id"],
                    "task": it["task"],
                    "variant_type": it["variant_type"],
                    "expect_missing": bool(it.get("expect_missing", False)),
                    "references": it["references"],
                    "scoring_policy_id": grade["scoring_policy_id"],
                    "grader_score": grade["grader_score"],
                    "strict_completion_score": grade["strict_completion_score"],
                    "primary_score": grade["primary_score"],
                    "parse_error": grade["parse_error"],
                    "opened_think": grade["thinking_opened"],
                    "closed_think": grade["thinking_closed"],
                    "spurious_think_tag": grade["spurious_think_tag"],
                    "has_repetition": grade["repetition_flag"],
                    "extracted": g_out.get("extracted"),
                    "exact_set_match": g_out.get("exact_set_match"),
                    "root_correct": g_out.get("root_correct"),
                    "downstream_hop_recall": g_out.get("downstream_hop_recall"),
                    "downstream_hop_exact": g_out.get("downstream_hop_exact"),
                    "per_hop_hit": g_out.get("per_hop_hit"),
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
                eta_min = ((elapsed / completed_this_session) * (len(selected_items) - done_total)) / 60.0
                mh_str = ""
                if grade_row["root_correct"] is not None:
                    mh_str = f" root={int(grade_row['root_correct'])} hops={grade_row['downstream_hop_recall']:.2f}"
                print(
                    f"[{done_total:3d}/{len(selected_items)}] {iid:30s} ({it['variant_type'][:10]:10s}) | "
                    f"raw={grade_row['grader_score']:.2f} pri={grade_row['primary_score']:.2f}{mh_str} "
                    f"cap={int(out['hit_cap'])} in={out['input_tokens']} out={out['output_tokens']:4d} "
                    f"eta={eta_min:4.1f}m",
                    flush=True,
                )

    validate_response_rows(
        rows=existing_responses,
        expected_item_ids=[it["item_id"] for it in selected_items],
        expected_binding_hash=binding_hash,
    )
    responses_by_id = {r["item_id"]: r for r in existing_responses}
    graded_by_id = {g["item_id"]: g for g in existing_graded}
    summary = summarize_custom_probe_results(selected_items, responses_by_id, graded_by_id)
    summary["schema_version"] = "custom_probe_eval_v1"
    summary["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    summary["binding_sha256"] = binding_hash
    summary["binding"] = binding
    summary["responses_jsonl_sha256"] = sha256_file(responses_path)
    summary["graded_jsonl_sha256"] = sha256_file(graded_path)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== CUSTOM PROBE BEHAVIORAL SUMMARY ===", flush=True)
    print(json.dumps(summary["gate_c_behavioral_contrasts"], indent=2), flush=True)
    for ck, st in summary["by_factorial_cell"].items():
        mh_s = ""
        if "multihop_metrics" in st:
            mm = st["multihop_metrics"]
            mh_s = f" | root={mm['root_accuracy_pct']:5.1f}% hops={mm['downstream_hop_recall_pct']:5.1f}%"
        print(
            f"  {ck:14s}: raw={st['raw_grader_score_pct']:6.2f}% pri={st['primary_strict_score_pct']:6.2f}% "
            f"cap={st['cap_hit_rate_pct']:5.1f}% out={st['mean_output_tokens']:5.1f}{mh_s}",
            flush=True,
        )


if __name__ == "__main__":
    main()

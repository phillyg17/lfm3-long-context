#!/usr/bin/env python3
"""
Phase 2A Offline Grading, Diagnostics, Paired Contrasts, Screening Decision, & Plotter
(todo_retrieval_phase2.md §4).

Strict scientific invariants:
  - Verifies operational summary contains ZERO live score keys.
  - Verifies exact 32-cell coverage, SHA256 hashes, binding, prefixes, seeds, and single backend.
  - Primary metric: `final_answer_correct_v1` on model-generated continuation ALONE, passing
    original prompt text (reference-blind extraction before accessing references).
  - Sensitivity metric: `final_answer_correct_v1` on full displayed answer
    (`assistant_prefix + raw_generation`), explicitly listing EVERY disagreement.
  - Computes primary `D - A`, exploratory `B - A`, `D - C`, `C - A`, `D - B`, and interaction
    `(D - C) - (B - A)`, with 10,000 whole-table paired bootstrap draws (seed 42).
  - Records source row, first-value errors, key echoes, wrong values, invented UUIDs,
    mentions of correct value before an incorrect final answer, cap hits, first UUID offset,
    mean/median output length, latency, and peak VRAM/MPS memory.
  - Applies the frozen screening decision rule (`evaluate_phase2a_screening_decision`).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_retrieval_v3_phase1 as p1_an  # noqa: E402
from lfm3_lc.phase1b import locate_natural_uuid_token_span  # noqa: E402
from lfm3_lc.phase2a import (  # noqa: E402
    evaluate_phase2a_screening_decision,
    load_phase2a_dataset,
)
from lfm3_lc.provenance import sha256_file  # noqa: E402
from lfm3_lc.retrieval_v3 import (  # noqa: E402
    UUID_RE,
    grade_phase1_item_offline,
)
from run_retrieval_v3_phase2a_eval import verify_phase2a_saved_rows  # noqa: E402


def _whole_table_bootstrap_diff(
    table_deltas: list[float],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap 10,000 draws over whole tables (each element is one table's paired mean diff)."""
    arr = np.asarray(table_deltas, dtype=np.float64)
    n = len(arr)
    obs = float(arr.mean())
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return {
        "diff_pp": round(100.0 * obs, 2),
        "boot_ci95_pp": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "n_tables": n,
        "n_boot": n_boot,
        "seed": seed,
    }


def _paired_contrast(
    scored_by_key: dict[tuple[str, str], dict[str, Any]],
    items: list[dict[str, Any]],
    tables: list[str],
    arm_hi: str,
    arm_lo: str,
    score_col: str = "final_answer_correct",
) -> dict[str, Any]:
    item_wins = 0
    item_losses = 0
    item_both_1 = 0
    item_both_0 = 0
    hi_sum = 0
    lo_sum = 0
    table_deltas = []
    tables_improved = 0
    tables_regressed = 0
    tables_tied = 0
    per_table = {}

    for t in tables:
        t_items = [it["item_id"] for it in items if it["table_id"] == t]
        t_hi = sum(int(scored_by_key[(iid, arm_hi)][score_col]) for iid in t_items)
        t_lo = sum(int(scored_by_key[(iid, arm_lo)][score_col]) for iid in t_items)
        table_deltas.append((t_hi - t_lo) / len(t_items))
        if t_hi > t_lo:
            tables_improved += 1
        elif t_hi < t_lo:
            tables_regressed += 1
        else:
            tables_tied += 1
        per_table[t] = {"hi": t_hi, "lo": t_lo, "net": t_hi - t_lo}
        for iid in t_items:
            vh = int(scored_by_key[(iid, arm_hi)][score_col])
            vl = int(scored_by_key[(iid, arm_lo)][score_col])
            hi_sum += vh
            lo_sum += vl
            if vh == 1 and vl == 0:
                item_wins += 1
            elif vh == 0 and vl == 1:
                item_losses += 1
            elif vh == 1 and vl == 1:
                item_both_1 += 1
            else:
                item_both_0 += 1

    boot = _whole_table_bootstrap_diff(table_deltas, n_boot=10_000, seed=42)
    return {
        "contrast": f"{arm_hi} - {arm_lo}",
        "score_col": score_col,
        "hi_correct": hi_sum,
        "lo_correct": lo_sum,
        "n_items": len(items),
        "net_gain": hi_sum - lo_sum,
        "item_wins": item_wins,
        "item_losses": item_losses,
        "item_both_1": item_both_1,
        "item_both_0": item_both_0,
        "tables_improved": tables_improved,
        "tables_regressed": tables_regressed,
        "tables_tied": tables_tied,
        "per_table": per_table,
        **boot,
    }


def analyze_phase2a_run(
    *,
    dataset_dir: Path,
    run_dir: Path,
    reports_dir: Path,
    out_json: Path,
    tokenizer: Any,
) -> dict[str, Any]:
    items, prompts, ds_meta = load_phase2a_dataset(dataset_dir)
    items_by_id = {it["item_id"]: it for it in items}
    tables = sorted({it["table_id"] for it in items})

    sum_p = run_dir / "summary.json"
    resp_p = run_dir / "raw/responses.jsonl"
    op_summary = p1_an.check_operational_summary_no_scores(sum_p)
    if sha256_file(resp_p) != op_summary["responses_jsonl_sha256"]:
        raise ValueError("responses.jsonl SHA256 mismatch vs operational summary")

    raw_rows = [json.loads(ln) for ln in resp_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_device = op_summary["binding"]["device"]
    verify_phase2a_saved_rows(
        rows=raw_rows,
        items_by_id=items_by_id,
        expected_binding_sha=op_summary["binding_sha256"],
        expected_device=expected_device,
        expected_cap=int(op_summary["binding"]["max_new_tokens"]),
    )

    scored_rows: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []

    for r in sorted(raw_rows, key=lambda x: (x["table_index"], x["query_tag"], x["arm"])):
        it = items_by_id[r["item_id"]]
        prompt_text = prompts[r["item_id"]]
        meta_for_scorer = {**it, "variant": it["query_tag"]}
        gen_ids = r.get("generated_token_ids") or []
        raw_gen = r["raw_generation"]
        prefix = r["assistant_prefix"]
        displayed_gen = prefix + raw_gen

        # 1. Primary grading: continuation ALONE
        g_cont = grade_phase1_item_offline(
            raw_generation=raw_gen,
            hit_cap=bool(r["hit_cap"]),
            stop_reason=str(r["stop_reason"]),
            item_meta=meta_for_scorer,
            prompt_text=prompt_text,
            generated_token_ids=gen_ids,
            tokenizer=tokenizer,
        )
        # 2. Sensitivity grading: full displayed answer (prefix + continuation)
        g_disp = grade_phase1_item_offline(
            raw_generation=displayed_gen,
            hit_cap=bool(r["hit_cap"]),
            stop_reason=str(r["stop_reason"]),
            item_meta=meta_for_scorer,
            prompt_text=prompt_text,
            generated_token_ids=r["assistant_prefix_token_ids"] + gen_ids,
            tokenizer=tokenizer,
        )

        # Diagnostics: mentions of gold key/val, first UUID offset (char & tok)
        raw_lo = raw_gen.lower()
        gold_key = it["target_key"].lower()
        gold_val = it["references"][0].lower()
        mentions_gold_key = gold_key in raw_lo
        mentions_gold_val = gold_val in raw_lo
        mentions_gold_val_before_wrong_final = bool(mentions_gold_val and g_cont["final_answer_correct"] == 0)

        m_first = UUID_RE.search(raw_gen)
        first_uuid_char_offset = int(m_first.start()) if m_first else None
        first_uuid_tok_offset: int | None = None
        if m_first:
            loc = locate_natural_uuid_token_span(
                tokenizer=tokenizer,
                generated_token_ids=gen_ids,
                raw_generation=raw_gen,
                target_uuid=m_first.group(0),
                occurrence="first",
            )
            if loc is not None:
                first_uuid_tok_offset = int(loc["gen_tok_start"])

        if (
            int(g_cont["final_answer_correct"]) != int(g_disp["final_answer_correct"])
            or g_cont["extracted_uuid"] != g_disp["extracted_uuid"]
            or g_cont["scorer_reason"] != g_disp["scorer_reason"]
        ):
            disagreements.append(
                {
                    "item_id": r["item_id"],
                    "arm": r["arm"],
                    "assistant_prefix": prefix,
                    "cont_fac": int(g_cont["final_answer_correct"]),
                    "disp_fac": int(g_disp["final_answer_correct"]),
                    "cont_extracted": g_cont["extracted_uuid"],
                    "disp_extracted": g_disp["extracted_uuid"],
                    "cont_reason": g_cont["scorer_reason"],
                    "disp_reason": g_disp["scorer_reason"],
                    "raw_head": raw_gen[:120],
                }
            )

        mem = r.get("memory_measurements") or {}
        scored_rows.append(
            {
                "item_id": r["item_id"],
                "table_id": it["table_id"],
                "table_index": int(it["table_index"]),
                "query_tag": it["query_tag"],
                "arm": r["arm"],
                "do_sample": bool(r["do_sample"]),
                "assistant_prefix": prefix,
                "seed_used": int(r["seed_used"]),
                "base_input_tokens": int(r["base_input_tokens"]),
                "input_tokens": int(r["input_tokens"]),
                "output_tokens": int(r["output_tokens"]),
                "hit_cap": bool(r["hit_cap"]),
                "stop_reason": r["stop_reason"],
                "prefill_seconds": float(r["prefill_seconds"]),
                "decode_seconds": float(r["decode_seconds"]),
                "total_seconds": float(r["total_seconds"]),
                "decode_tok_per_s": float(r["decode_tok_per_s"]),
                "cuda_peak_allocated_mb": mem.get("cuda_peak_allocated_mb"),
                "cuda_peak_reserved_mb": mem.get("cuda_peak_reserved_mb"),
                "mps_current_allocated_mb": mem.get("mps_current_allocated_mb"),
                "final_answer_correct": int(g_cont["final_answer_correct"]),
                "displayed_final_answer_correct": int(g_disp["final_answer_correct"]),
                "official_score": float(g_cont["official_score"]),
                "strict_completion_score": float(g_cont["strict_completion_score"]),
                "scorer_reason": g_cont["scorer_reason"],
                "displayed_scorer_reason": g_disp["scorer_reason"],
                "response_mode": g_cont["response_mode"],
                "extracted_uuid": g_cont["extracted_uuid"],
                "displayed_extracted_uuid": g_disp["extracted_uuid"],
                "uuid_source_kind": g_cont["uuid_source_kind"],
                "uuid_source_row_1based": g_cont["uuid_source_row_1based"],
                "matches_first_value": bool(g_cont["matches_current_first_value"]),
                "mentions_gold_key": mentions_gold_key,
                "mentions_gold_val": mentions_gold_val,
                "mentions_gold_val_before_wrong_final": mentions_gold_val_before_wrong_final,
                "first_uuid_char_offset": first_uuid_char_offset,
                "first_uuid_tok_offset": first_uuid_tok_offset,
            }
        )

    scored_by_key = {(r["item_id"], r["arm"]): r for r in scored_rows}

    # Per-arm aggregate metrics
    by_arm: dict[str, dict[str, Any]] = {}
    for arm in ("A", "B", "C", "D"):
        sub = [r for r in scored_rows if r["arm"] == arm]
        outs = [r["output_tokens"] for r in sub]
        lats = [r["total_seconds"] for r in sub]
        fu_toks = [r["first_uuid_tok_offset"] for r in sub if r["first_uuid_tok_offset"] is not None]
        both_q_corr = sum(
            1
            for t in tables
            if all(
                scored_by_key[(it["item_id"], arm)]["final_answer_correct"] == 1
                for it in items
                if it["table_id"] == t
            )
        )
        c_alloc = [r["cuda_peak_allocated_mb"] for r in sub if r["cuda_peak_allocated_mb"] is not None]
        c_resv = [r["cuda_peak_reserved_mb"] for r in sub if r["cuda_peak_reserved_mb"] is not None]
        m_alloc = [r["mps_current_allocated_mb"] for r in sub if r["mps_current_allocated_mb"] is not None]

        by_arm[arm] = {
            "n_items": len(sub),
            "n_tables": len(tables),
            "final_answer_correct": sum(r["final_answer_correct"] for r in sub),
            "final_answer_rate_pct": round(100.0 * sum(r["final_answer_correct"] for r in sub) / len(sub), 2),
            "displayed_final_answer_correct": sum(r["displayed_final_answer_correct"] for r in sub),
            "displayed_rate_pct": round(100.0 * sum(r["displayed_final_answer_correct"] for r in sub) / len(sub), 2),
            "both_queries_correct_tables": both_q_corr,
            "official_mean_pct": round(100.0 * sum(r["official_score"] for r in sub) / len(sub), 2),
            "strict_mean_pct": round(100.0 * sum(r["strict_completion_score"] for r in sub) / len(sub), 2),
            "cap_hits": sum(1 for r in sub if r["hit_cap"]),
            "first_value_errors": sum(1 for r in sub if r["uuid_source_kind"] == "first_value"),
            "key_echo_errors": sum(1 for r in sub if r["uuid_source_kind"] == "query_key"),
            "other_key_errors": sum(1 for r in sub if r["uuid_source_kind"] in ("other_key", "first_key", "swap75_key")),
            "wrong_value_other_row_errors": sum(1 for r in sub if r["uuid_source_kind"] in ("other_value", "swap75_value")),
            "invented_uuid_errors": sum(1 for r in sub if r["uuid_source_kind"] == "absent_uuid"),
            "mentions_gold_val_before_wrong_final": sum(1 for r in sub if r["mentions_gold_val_before_wrong_final"]),
            "mentions_gold_key": sum(1 for r in sub if r["mentions_gold_key"]),
            "response_modes": dict(Counter(r["response_mode"] for r in sub)),
            "source_kinds": dict(Counter(r["uuid_source_kind"] for r in sub)),
            "mean_output_tokens": round(statistics.mean(outs), 1),
            "median_output_tokens": round(statistics.median(outs), 1),
            "mean_latency_s": round(statistics.mean(lats), 2),
            "median_latency_s": round(statistics.median(lats), 2),
            "median_first_uuid_tok_offset": round(statistics.median(fu_toks), 1) if fu_toks else None,
            "peak_cuda_allocated_mb": round(max(c_alloc), 1) if c_alloc else None,
            "peak_cuda_reserved_mb": round(max(c_resv), 1) if c_resv else None,
            "max_sampled_mps_allocated_mb": round(max(m_alloc), 1) if m_alloc else None,
        }

    # Predeclared primary + exploratory paired contrasts (continuation-only AND displayed)
    contrasts = {
        "primary_D_minus_A": _paired_contrast(scored_by_key, items, tables, "D", "A", "final_answer_correct"),
        "primary_D_minus_A_displayed": _paired_contrast(scored_by_key, items, tables, "D", "A", "displayed_final_answer_correct"),
        "B_minus_A": _paired_contrast(scored_by_key, items, tables, "B", "A", "final_answer_correct"),
        "B_minus_A_displayed": _paired_contrast(scored_by_key, items, tables, "B", "A", "displayed_final_answer_correct"),
        "C_minus_A": _paired_contrast(scored_by_key, items, tables, "C", "A", "final_answer_correct"),
        "C_minus_A_displayed": _paired_contrast(scored_by_key, items, tables, "C", "A", "displayed_final_answer_correct"),
        "D_minus_C": _paired_contrast(scored_by_key, items, tables, "D", "C", "final_answer_correct"),
        "D_minus_B": _paired_contrast(scored_by_key, items, tables, "D", "B", "final_answer_correct"),
    }

    # Interaction: (D - C) - (B - A) clustered over whole tables
    inter_table_deltas = []
    for t in tables:
        t_iids = [it["item_id"] for it in items if it["table_id"] == t]
        d_s = sum(scored_by_key[(i, "D")]["final_answer_correct"] for i in t_iids)
        c_s = sum(scored_by_key[(i, "C")]["final_answer_correct"] for i in t_iids)
        b_s = sum(scored_by_key[(i, "B")]["final_answer_correct"] for i in t_iids)
        a_s = sum(scored_by_key[(i, "A")]["final_answer_correct"] for i in t_iids)
        inter_table_deltas.append(((d_s - c_s) - (b_s - a_s)) / len(t_iids))
    contrasts["interaction_DC_minus_BA"] = {
        "contrast": "(D - C) - (B - A)",
        "net_interaction": (by_arm["D"]["final_answer_correct"] - by_arm["C"]["final_answer_correct"])
        - (by_arm["B"]["final_answer_correct"] - by_arm["A"]["final_answer_correct"]),
        **_whole_table_bootstrap_diff(inter_table_deltas, n_boot=10_000, seed=42),
    }

    # Frozen screening decision rule
    arm_metrics_for_rule = {
        "A": {
            "cap_hits": by_arm["A"]["cap_hits"],
            "median_latency_s": by_arm["A"]["median_latency_s"],
        }
    }
    for arm, c_key, d_key in (
        ("B", "B_minus_A", "B_minus_A_displayed"),
        ("C", "C_minus_A", "C_minus_A_displayed"),
        ("D", "primary_D_minus_A", "primary_D_minus_A_displayed"),
    ):
        arm_metrics_for_rule[arm] = {
            "net_gain_vs_A": contrasts[c_key]["net_gain"],
            "tables_improved_vs_A": contrasts[c_key]["tables_improved"],
            "item_losses_vs_A": contrasts[c_key]["item_losses"],
            "cap_hits": by_arm[arm]["cap_hits"],
            "displayed_net_gain_vs_A": contrasts[d_key]["net_gain"],
            "median_latency_s": by_arm[arm]["median_latency_s"],
        }
    screening = evaluate_phase2a_screening_decision(arm_metrics=arm_metrics_for_rule)

    # Table-level CSV rows
    table_rows = []
    for t in tables:
        t_iids = sorted(it["item_id"] for it in items if it["table_id"] == t)
        row_t: dict[str, Any] = {"table_id": t}
        for arm in ("A", "B", "C", "D"):
            q1_r = scored_by_key[(t_iids[0], arm)]
            q2_r = scored_by_key[(t_iids[1], arm)]
            row_t[f"{arm}_q1"] = q1_r["final_answer_correct"]
            row_t[f"{arm}_q2"] = q2_r["final_answer_correct"]
            row_t[f"{arm}_sum"] = q1_r["final_answer_correct"] + q2_r["final_answer_correct"]
            row_t[f"{arm}_disp_sum"] = q1_r["displayed_final_answer_correct"] + q2_r["displayed_final_answer_correct"]
            row_t[f"{arm}_caps"] = int(q1_r["hit_cap"]) + int(q2_r["hit_cap"])
            row_t[f"{arm}_mean_out"] = round(0.5 * (q1_r["output_tokens"] + q2_r["output_tokens"]), 1)
            row_t[f"{arm}_mean_lat_s"] = round(0.5 * (q1_r["total_seconds"] + q2_r["total_seconds"]), 2)
        for alt in ("B", "C", "D"):
            row_t[f"{alt}_minus_A"] = row_t[f"{alt}_sum"] - row_t["A_sum"]
        table_rows.append(row_t)

    # Save item & table CSVs
    reports_dir.mkdir(parents=True, exist_ok=True)
    items_csv = reports_dir / "phase2a_items.csv"
    tables_csv = reports_dir / "phase2a_tables.csv"
    with items_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scored_rows[0].keys()))
        w.writeheader()
        w.writerows(scored_rows)
    with tables_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table_rows[0].keys()))
        w.writeheader()
        w.writerows(table_rows)

    # Plot paired accuracy & latency figure
    fig_p = reports_dir / "figures/phase2a_accuracy_latency.png"
    fig_p.parent.mkdir(parents=True, exist_ok=True)
    arms = ["A", "B", "C", "D"]
    arm_labels = [
        "A: Sample\n(empty)",
        "B: Greedy\n(empty)",
        "C: Sample\n(Answer:)",
        "D: Greedy\n(Answer:)",
    ]
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=180)
    dev_lbl = "CUDA BF16" if expected_device == "cuda" else "MPS BF16"
    fig.suptitle(
        f"LFM3-1.7B Phase 2A Paired 2×2 Screen at 32K (4 Tables × 2 Queries = 8 Items/Arm, {dev_lbl})",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Accuracy (Continuation-only vs Displayed sensitivity) + Cap hits
    ax = axes[0]
    x = np.arange(4)
    w = 0.34
    cont_rates = [by_arm[a]["final_answer_rate_pct"] for a in arms]
    disp_rates = [by_arm[a]["displayed_rate_pct"] for a in arms]
    ax.bar(x - w / 2, cont_rates, width=w, color=colors, edgecolor="black", linewidth=0.6, label="Primary (continuation)")
    ax.bar(x + w / 2, disp_rates, width=w, color=colors, alpha=0.45, hatch="//", edgecolor="black", linewidth=0.6, label="Displayed (prefix+cont.)")
    for i, a in enumerate(arms):
        ax.text(x[i] - w / 2, cont_rates[i] + 2.5, f"{by_arm[a]['final_answer_correct']}/8", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(x[i] + w / 2, disp_rates[i] + 2.5, f"{by_arm[a]['displayed_final_answer_correct']}/8", ha="center", fontsize=8)
        ax.text(x[i], -12, f"caps={by_arm[a]['cap_hits']}", ha="center", fontsize=7.5, color="#555555")
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=8.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("final_answer_correct_v1 (%)")
    ax.set_title("A. Accuracy & Cap Hits by Arm")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel 2: Paired per-table accuracy trajectories
    ax = axes[1]
    t_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for ti, t in enumerate(tables):
        ys = [next(r[f"{a}_sum"] for r in table_rows if r["table_id"] == t) for a in arms]
        jitter = (ti - 1.5) * 0.04
        ax.plot(x + jitter, [y + jitter * 0.5 for y in ys], marker="o", linewidth=2.0, color=t_colors[ti], label=t[-4:])
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=8.5)
    ax.set_yticks([0, 1, 2])
    ax.set_ylim(-0.25, 2.35)
    ax.set_ylabel("Correct Queries per Table (out of 2)")
    ax.set_title("B. Paired Table-Level Correct Counts")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", ncol=2)

    # Panel 3: Latency & Output Length Trade-off
    ax = axes[2]
    med_lats = [by_arm[a]["median_latency_s"] for a in arms]
    mean_lats = [by_arm[a]["mean_latency_s"] for a in arms]
    ax.bar(x - 0.18, med_lats, width=0.34, color=colors, edgecolor="black", linewidth=0.6, label="Median latency (s)")
    ax.bar(x + 0.18, mean_lats, width=0.34, color=colors, alpha=0.45, edgecolor="black", linewidth=0.6, label="Mean latency (s)")
    for i, a in enumerate(arms):
        ax.text(x[i] - 0.18, med_lats[i] + max(mean_lats) * 0.02, f"{med_lats[i]:.1f}s", ha="center", fontsize=7.5)
        ax.text(x[i] + 0.18, mean_lats[i] + max(mean_lats) * 0.02, f"{int(by_arm[a]['mean_output_tokens'])}t", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=8.5)
    ax.set_ylim(0, max(mean_lats + med_lats) * 1.22 + 2.0)
    ax.set_ylabel("Seconds / Request (Labels: med s, mean tok)")
    ax.set_title("C. Latency & Output Length by Arm")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")

    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    plt.savefig(fig_p, dpi=180)
    plt.close(fig)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "run_dir": str(run_dir),
        "device": expected_device,
        "protocol_sha256": op_summary["binding"]["protocol_sha256"],
        "responses_jsonl_sha256": op_summary["responses_jsonl_sha256"],
        "n_cells": len(scored_rows),
        "by_arm": by_arm,
        "contrasts": contrasts,
        "screening_decision": screening,
        "continuation_vs_displayed_disagreements": disagreements,
        "per_table": table_rows,
        "artifacts": {
            "items_csv": str(items_csv),
            "tables_csv": str(tables_csv),
            "figure_png": str(fig_p),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Phase 2A analysis -> {out_json}", flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2A offline grading, statistics, screening decision, and figure.")
    p.add_argument("--dataset-dir", type=Path, default=ROOT / "data/retrieval_v3/phase2a/dev_32k")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--reports-dir", type=Path, default=ROOT / "reports/retrieval_v3/phase2a")
    p.add_argument("--out-json", type=Path, default=ROOT / "results/retrieval_v3/phase2a/analysis/phase2a_summary.json")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True)
    analyze_phase2a_run(
        dataset_dir=args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir),
        run_dir=args.run_dir if args.run_dir.is_absolute() else (ROOT / args.run_dir),
        reports_dir=args.reports_dir if args.reports_dir.is_absolute() else (ROOT / args.reports_dir),
        out_json=args.out_json if args.out_json.is_absolute() else (ROOT / args.out_json),
        tokenizer=tok,
    )


if __name__ == "__main__":
    main()

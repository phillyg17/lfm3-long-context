#!/usr/bin/env python3
"""
Phase 2B Offline Grading, Distance-vs-Distractor Contrasts, Prefix-Gap Analysis (k=1,2,5,all), & Plotter.

Strict scientific invariants:
  - Verifies operational summary contains ZERO live score keys.
  - Verifies exact 40-prompt coverage, SHA256 hashes, binding, seeds, zero hooks, and single backend.
  - Grades all 40 unrestricted free generations offline via frozen `final_answer_correct_v1`
    passing original prompt text (zero post-hoc exclusions).
  - Evaluates exact candidate gaps D_k(q) and two-way query switches at k in {1, 2, 5, all}
    for all 4 tables x 5 conditions (`dense_far`, `dense_mid`, `dense_near`, `filler_mid`, `filler_far`).
  - Computes paired whole-table bootstrap contrasts (10,000 draws, seed 42):
      * Distance effect at fixed 1,118 distractors: `dense_near - dense_mid`, `dense_mid - dense_far`, `dense_near - dense_far`
      * Distractor-crowding effect at fixed ~32K distance: `filler_mid - dense_mid`
      * Distractor-crowding effect at fixed ~57.6K distance: `filler_far - dense_far`
      * Distance effect at 0 extra distractors: `filler_mid - filler_far`
      * 2x2 interaction (mid vs far x filler vs dense): `(filler_mid - dense_mid) - (filler_far - dense_far)`
  - Emits item CSV, table-by-condition CSV, machine-readable JSON summary, and clean 3-panel plot.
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
from analyze_retrieval_v3_phase2a import _whole_table_bootstrap_diff  # noqa: E402
from lfm3_lc.phase2b import (  # noqa: E402
    PHASE2B_CONDITIONS,
    evaluate_phase2b_table_prefixes,
    load_phase2b_dataset,
)
from lfm3_lc.provenance import sha256_file  # noqa: E402
from lfm3_lc.retrieval_v3 import grade_phase1_item_offline  # noqa: E402
from run_retrieval_v3_phase2b_eval import verify_phase2b_saved_rows  # noqa: E402


def _paired_condition_contrast(
    scored_by_tcq: dict[tuple[str, str, str], dict[str, Any]],
    tables: list[str],
    cond_hi: str,
    cond_lo: str,
) -> dict[str, Any]:
    hi_sum = lo_sum = wins = losses = both1 = both0 = 0
    t_imp = t_reg = t_tie = 0
    table_deltas = []
    per_table = {}
    for t in tables:
        th = sum(scored_by_tcq[(t, cond_hi, q)]["final_answer_correct"] for q in ("q1", "q2"))
        tl = sum(scored_by_tcq[(t, cond_lo, q)]["final_answer_correct"] for q in ("q1", "q2"))
        table_deltas.append((th - tl) / 2.0)
        if th > tl:
            t_imp += 1
        elif th < tl:
            t_reg += 1
        else:
            t_tie += 1
        per_table[t] = {"hi": th, "lo": tl, "net": th - tl}
        for q in ("q1", "q2"):
            vh = scored_by_tcq[(t, cond_hi, q)]["final_answer_correct"]
            vl = scored_by_tcq[(t, cond_lo, q)]["final_answer_correct"]
            hi_sum += vh
            lo_sum += vl
            if vh == 1 and vl == 0:
                wins += 1
            elif vh == 0 and vl == 1:
                losses += 1
            elif vh == 1 and vl == 1:
                both1 += 1
            else:
                both0 += 1
    boot = _whole_table_bootstrap_diff(table_deltas, n_boot=10_000, seed=42)
    return {
        "contrast": f"{cond_hi} - {cond_lo}",
        "hi_correct": hi_sum,
        "lo_correct": lo_sum,
        "n_items": 2 * len(tables),
        "net_gain": hi_sum - lo_sum,
        "item_wins": wins,
        "item_losses": losses,
        "item_both_1": both1,
        "item_both_0": both0,
        "tables_improved": t_imp,
        "tables_regressed": t_reg,
        "tables_tied": t_tie,
        "per_table": per_table,
        **boot,
    }


def analyze_phase2b_run(
    *,
    dataset_dir: Path,
    run_dir: Path,
    reports_dir: Path,
    out_json: Path,
    tokenizer: Any,
) -> dict[str, Any]:
    items, prompts, ds_meta = load_phase2b_dataset(dataset_dir)
    items_by_id = {it["item_id"]: it for it in items}
    tables = sorted({it["table_id"] for it in items})

    sum_p = run_dir / "summary.json"
    resp_p = run_dir / "raw/responses.jsonl"
    cand_p = run_dir / "raw/candidate_scores.jsonl"
    op_summary = p1_an.check_operational_summary_no_scores(sum_p)
    if sha256_file(resp_p) != op_summary["responses_jsonl_sha256"]:
        raise ValueError("responses.jsonl SHA256 mismatch")
    if sha256_file(cand_p) != op_summary["candidate_scores_jsonl_sha256"]:
        raise ValueError("candidate_scores.jsonl SHA256 mismatch")

    gen_rows = [json.loads(l) for l in resp_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    cand_rows = [json.loads(l) for l in cand_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    expected_device = op_summary["binding"]["device"]
    verify_phase2b_saved_rows(
        gen_rows=gen_rows,
        cand_rows=cand_rows,
        items_by_id=items_by_id,
        expected_binding_sha=op_summary["binding_sha256"],
        expected_device=expected_device,
        expected_cap=int(op_summary["binding"]["max_new_tokens"]),
    )

    cand_by_id = {r["item_id"]: r for r in cand_rows}
    scored_rows: list[dict[str, Any]] = []

    for r in sorted(gen_rows, key=lambda x: (x["table_index"], PHASE2B_CONDITIONS.index(x["condition"]), x["query_tag"])):
        iid = r["item_id"]
        it = items_by_id[iid]
        rc = cand_by_id[iid]
        prompt_text = prompts[iid]
        meta_for_scorer = {**it, "variant": it["query_tag"]}

        g = grade_phase1_item_offline(
            raw_generation=r["raw_generation"],
            hit_cap=bool(r["hit_cap"]),
            stop_reason=str(r["stop_reason"]),
            item_meta=meta_for_scorer,
            prompt_text=prompt_text,
            generated_token_ids=r.get("generated_token_ids") or [],
            tokenizer=tokenizer,
        )
        pg = rc["prefix_gaps"]
        raw_lo = r["raw_generation"].lower()
        gold_in = it["references"][0].lower() in raw_lo
        alt_in = it["alternate_value"].lower() in raw_lo
        ext = (g["extracted_uuid"] or "").lower()
        is_alt_val = bool(ext and ext == it["alternate_value"].lower())
        # For filler prompts, first_value check only applies to dense tables (in filler, pair1/pair2 ARE the only 2 rows)
        is_dense_first_val = bool(it["background_kind"] == "dense_uuid" and g["matches_current_first_value"])

        # Correct-minus-alternate signed gap for this query (positive = prefers requested value)
        sign = 1.0 if it["query_tag"] == "q1" else -1.0
        mem = r.get("memory_measurements") or {}
        scored_rows.append(
            {
                "item_id": iid,
                "table_id": it["table_id"],
                "table_index": int(it["table_index"]),
                "condition": it["condition"],
                "position_bucket": it["position_bucket"],
                "background_kind": it["background_kind"],
                "n_distractor_uuid_rows": int(it["n_distractor_uuid_rows"]),
                "filler_order_label": it["filler_order_label"],
                "query_tag": it["query_tag"],
                "input_tokens": int(r["input_tokens"]),
                "distance_to_query_tokens": int(r["distance_requested_to_query_tokens"]),
                "output_tokens": int(r["output_tokens"]),
                "hit_cap": bool(r["hit_cap"]),
                "stop_reason": r["stop_reason"],
                "gen_seconds": float(r["total_seconds"]),
                "cand_seconds": float(rc["total_cand_seconds"]),
                "cuda_peak_allocated_mb": mem.get("cuda_peak_allocated_mb"),
                "cuda_peak_reserved_mb": mem.get("cuda_peak_reserved_mb"),
                "final_answer_correct": int(g["final_answer_correct"]),
                "official_score": float(g["official_score"]),
                "strict_completion_score": float(g["strict_completion_score"]),
                "scorer_reason": g["scorer_reason"],
                "response_mode": g["response_mode"],
                "extracted_uuid": g["extracted_uuid"],
                "uuid_source_kind": g["uuid_source_kind"],
                "uuid_source_row_1based": g["uuid_source_row_1based"],
                "dense_first_value_error": is_dense_first_val,
                "alternate_value_error": is_alt_val,
                "mentions_gold_val": gold_in,
                "mentions_gold_val_before_wrong_final": bool(gold_in and int(g["final_answer_correct"]) == 0),
                "mentions_alt_val": alt_in,
                "D_k1_v1_minus_v2": pg["k1"]["D_v1_minus_v2"],
                "D_k2_v1_minus_v2": pg["k2"]["D_v1_minus_v2"],
                "D_k5_v1_minus_v2": pg["k5"]["D_v1_minus_v2"],
                "D_all_v1_minus_v2": pg["all"]["D_v1_minus_v2"],
                "req_minus_alt_k1": round(sign * pg["k1"]["D_v1_minus_v2"], 6),
                "req_minus_alt_k2": round(sign * pg["k2"]["D_v1_minus_v2"], 6),
                "req_minus_alt_k5": round(sign * pg["k5"]["D_v1_minus_v2"], 6),
                "req_minus_alt_all": round(sign * pg["all"]["D_v1_minus_v2"], 6),
                "pref_correct_k1": int(sign * pg["k1"]["D_v1_minus_v2"] > 0),
                "pref_correct_k2": int(sign * pg["k2"]["D_v1_minus_v2"] > 0),
                "pref_correct_k5": int(sign * pg["k5"]["D_v1_minus_v2"] > 0),
                "pref_correct_all": int(sign * pg["all"]["D_v1_minus_v2"] > 0),
            }
        )

    scored_by_tcq = {(r["table_id"], r["condition"], r["query_tag"]): r for r in scored_rows}

    # Table-by-condition switch analysis across k in {1, 2, 5, all}
    table_cond_rows: list[dict[str, Any]] = []
    for cond in PHASE2B_CONDITIONS:
        for t in tables:
            r1 = scored_by_tcq[(t, cond, "q1")]
            r2 = scored_by_tcq[(t, cond, "q2")]
            c1 = cand_by_id[r1["item_id"]]
            c2 = cand_by_id[r2["item_id"]]
            pref_sw = evaluate_phase2b_table_prefixes(
                q1_v1_logps=c1["v1"]["token_logps"],
                q1_v2_logps=c1["v2"]["token_logps"],
                q2_v1_logps=c2["v1"]["token_logps"],
                q2_v2_logps=c2["v2"]["token_logps"],
            )
            table_cond_rows.append(
                {
                    "table_id": t,
                    "condition": cond,
                    "n_distractor_uuid_rows": r1["n_distractor_uuid_rows"],
                    "input_tokens": r1["input_tokens"],
                    "mean_dist_tokens": round(0.5 * (r1["distance_to_query_tokens"] + r2["distance_to_query_tokens"]), 1),
                    "free_q1": r1["final_answer_correct"],
                    "free_q2": r2["final_answer_correct"],
                    "free_sum": r1["final_answer_correct"] + r2["final_answer_correct"],
                    "free_both": int(r1["final_answer_correct"] == 1 and r2["final_answer_correct"] == 1),
                    "caps": int(r1["hit_cap"]) + int(r2["hit_cap"]),
                    "k1_switch": int(pref_sw["k1"]["switched_both_directions"]),
                    "k1_D_diff": pref_sw["k1"]["D_diff_q1_minus_q2"],
                    "k2_switch": int(pref_sw["k2"]["switched_both_directions"]),
                    "k2_D_diff": pref_sw["k2"]["D_diff_q1_minus_q2"],
                    "k5_switch": int(pref_sw["k5"]["switched_both_directions"]),
                    "k5_D_diff": pref_sw["k5"]["D_diff_q1_minus_q2"],
                    "all_switch": int(pref_sw["all"]["switched_both_directions"]),
                    "all_D_q1": pref_sw["all"]["D_q1"],
                    "all_D_q2": pref_sw["all"]["D_q2"],
                    "all_D_diff": pref_sw["all"]["D_diff_q1_minus_q2"],
                    "all_status": pref_sw["all"]["switch_status"],
                    "mean_out_tokens": round(0.5 * (r1["output_tokens"] + r2["output_tokens"]), 1),
                    "mean_gen_s": round(0.5 * (r1["gen_seconds"] + r2["gen_seconds"]), 2),
                }
            )

    # Condition-level aggregates
    by_condition: dict[str, dict[str, Any]] = {}
    for cond in PHASE2B_CONDITIONS:
        sub = [r for r in scored_rows if r["condition"] == cond]
        t_sub = [r for r in table_cond_rows if r["condition"] == cond]
        outs = [r["output_tokens"] for r in sub]
        lats = [r["gen_seconds"] for r in sub]
        c_alloc = [r["cuda_peak_allocated_mb"] for r in sub if r["cuda_peak_allocated_mb"] is not None]
        c_resv = [r["cuda_peak_reserved_mb"] for r in sub if r["cuda_peak_reserved_mb"] is not None]

        prefix_summary = {}
        for k_lbl in ("k1", "k2", "k5", "all"):
            gaps = [r[f"req_minus_alt_{k_lbl}"] for r in sub]
            diffs = [r[f"{k_lbl}_D_diff"] for r in t_sub]
            prefix_summary[k_lbl] = {
                "prompts_correct_pref": sum(r[f"pref_correct_{k_lbl}"] for r in sub),
                "tables_switched_both": sum(r[f"{k_lbl}_switch"] for r in t_sub),
                "median_req_minus_alt_gap": round(statistics.median(gaps), 4),
                "mean_req_minus_alt_gap": round(statistics.mean(gaps), 4),
                "median_table_D_diff": round(statistics.median(diffs), 4),
            }

        by_condition[cond] = {
            "n_items": len(sub),
            "n_tables": len(tables),
            "background_kind": sub[0]["background_kind"],
            "position_bucket": sub[0]["position_bucket"],
            "n_distractor_uuid_rows": sub[0]["n_distractor_uuid_rows"],
            "mean_input_tokens": round(statistics.mean(r["input_tokens"] for r in sub), 1),
            "mean_dist_to_query_tokens": round(statistics.mean(r["distance_to_query_tokens"] for r in sub), 1),
            "free_correct": sum(r["final_answer_correct"] for r in sub),
            "free_rate_pct": round(100.0 * sum(r["final_answer_correct"] for r in sub) / len(sub), 2),
            "free_both_tables": sum(r["free_both"] for r in t_sub),
            "cap_hits": sum(1 for r in sub if r["hit_cap"]),
            "dense_first_value_errors": sum(1 for r in sub if r["dense_first_value_error"]),
            "alternate_value_errors": sum(1 for r in sub if r["alternate_value_error"]),
            "mentions_gold_val_before_wrong_final": sum(1 for r in sub if r["mentions_gold_val_before_wrong_final"]),
            "response_modes": dict(Counter(r["response_mode"] for r in sub)),
            "source_kinds": dict(Counter(r["uuid_source_kind"] for r in sub)),
            "mean_output_tokens": round(statistics.mean(outs), 1),
            "median_output_tokens": round(statistics.median(outs), 1),
            "mean_gen_seconds": round(statistics.mean(lats), 2),
            "median_gen_seconds": round(statistics.median(lats), 2),
            "peak_cuda_allocated_mb": round(max(c_alloc), 1) if c_alloc else None,
            "peak_cuda_reserved_mb": round(max(c_resv), 1) if c_resv else None,
            "prefix_gaps": prefix_summary,
        }

    # Predeclared paired contrasts separating distance vs. distractors
    contrasts = {
        "distance_dense_near_minus_mid": _paired_condition_contrast(scored_by_tcq, tables, "dense_near", "dense_mid"),
        "distance_dense_near_minus_far": _paired_condition_contrast(scored_by_tcq, tables, "dense_near", "dense_far"),
        "distance_dense_mid_minus_far": _paired_condition_contrast(scored_by_tcq, tables, "dense_mid", "dense_far"),
        "distractor_filler_mid_minus_dense_mid": _paired_condition_contrast(scored_by_tcq, tables, "filler_mid", "dense_mid"),
        "distractor_filler_far_minus_dense_far": _paired_condition_contrast(scored_by_tcq, tables, "filler_far", "dense_far"),
        "distance_filler_mid_minus_filler_far": _paired_condition_contrast(scored_by_tcq, tables, "filler_mid", "filler_far"),
    }

    # Save CSVs
    reports_dir.mkdir(parents=True, exist_ok=True)
    items_csv = reports_dir / "phase2b_items.csv"
    tables_csv = reports_dir / "phase2b_tables.csv"
    with items_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scored_rows[0].keys()))
        w.writeheader()
        w.writerows(scored_rows)
    with tables_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table_cond_rows[0].keys()))
        w.writeheader()
        w.writerows(table_cond_rows)

    # Clean 3-panel plot (zero overlapping text)
    fig_p = reports_dir / "figures/phase2b_distance_vs_distractors.png"
    fig_p.parent.mkdir(parents=True, exist_ok=True)
    conds = list(PHASE2B_CONDITIONS)
    cond_labels = [
        f"Dense Far\n(~58K, 1118d)\n(caps={by_condition['dense_far']['cap_hits']})",
        f"Dense Mid\n(~32K, 1118d)\n(caps={by_condition['dense_mid']['cap_hits']})",
        f"Dense Near\n(~6K, 1118d)\n(caps={by_condition['dense_near']['cap_hits']})",
        f"Filler Mid\n(~32K, 0d)\n(caps={by_condition['filler_mid']['cap_hits']})",
        f"Filler Far\n(~58K, 0d)\n(caps={by_condition['filler_far']['cap_hits']})",
    ]
    short_labels = ["Dense\nFar", "Dense\nMid", "Dense\nNear", "Filler\nMid", "Filler\nFar"]
    colors = ["#c44e52", "#dd8452", "#4c72b0", "#55a868", "#8172b3"]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.1), dpi=180)
    fig.suptitle(
        "LFM3-1.7B Phase 2B: Distance vs. Competing UUID Distractors at Matched 64K Budget (4 Tables × 2 Queries = 8/Cond)",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(conds))
    # Panel A: Free accuracy vs All-token 2-candidate preference
    ax = axes[0]
    w = 0.36
    free_rates = [by_condition[c]["free_rate_pct"] for c in conds]
    pref_rates = [100.0 * by_condition[c]["prefix_gaps"]["all"]["prompts_correct_pref"] / 8.0 for c in conds]
    ax.bar(x - w / 2, free_rates, width=w, color=colors, edgecolor="black", linewidth=0.6, label="Free accuracy (FAC v1)")
    ax.bar(x + w / 2, pref_rates, width=w, color=colors, alpha=0.42, hatch="//", edgecolor="black", linewidth=0.6, label="2-Cand pref (all tok)")
    for i, c in enumerate(conds):
        ax.text(x[i] - w / 2, free_rates[i] + 2.5, f"{by_condition[c]['free_correct']}/8", ha="center", fontsize=8.0, fontweight="bold")
        ax.text(x[i] + w / 2, pref_rates[i] + 2.5, f"{by_condition[c]['prefix_gaps']['all']['prompts_correct_pref']}/8", ha="center", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels, fontsize=7.5)
    ax.set_ylim(0, 116)
    ax.set_ylabel("Accuracy / Preference Rate (%)")
    ax.set_title("A. Free Accuracy vs. Full-UUID Preference")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.6, loc="upper left")

    # Panel B: Two-way query-switch success (/4 tables) across prefix lengths k=1, 2, 5, all
    ax = axes[1]
    k_keys = ["k1", "k2", "k5", "all"]
    k_xs = np.arange(len(k_keys))
    for ci, c in enumerate(conds):
        ys = [by_condition[c]["prefix_gaps"][k]["tables_switched_both"] for k in k_keys]
        jitter = (ci - 2.0) * 0.045
        ax.plot(k_xs + jitter, [y + jitter * 0.6 for y in ys], marker="o", linewidth=2.0, color=colors[ci], label=short_labels[ci].replace("\n", " "))
    ax.set_xticks(k_xs)
    ax.set_xticklabels(["1 tok", "2 tok", "5 tok", "All tok"], fontsize=8.5)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_ylim(-0.3, 4.45)
    ax.set_ylabel("Tables Switching Both Directions (out of 4)")
    ax.set_title("B. Two-Way Query Switch by Value Prefix Length")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.6, loc="best", ncol=2)

    # Panel C: Median directional candidate separation D_k(q1) - D_k(q2) across k=1, 2, 5, all
    ax = axes[2]
    for ci, c in enumerate(conds):
        ys = [by_condition[c]["prefix_gaps"][k]["median_table_D_diff"] for k in k_keys]
        ax.plot(k_xs, ys, marker="s", linewidth=2.0, color=colors[ci], label=short_labels[ci].replace("\n", " "))
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(k_xs)
    ax.set_xticklabels(["1 tok", "2 tok", "5 tok", "All tok"], fontsize=8.5)
    ax.set_ylabel("Median Table D_k(q1) − D_k(q2) (nats)")
    ax.set_title("C. Directional Candidate Gap vs. Prefix Length")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.6, loc="best", ncol=2)

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    plt.savefig(fig_p, dpi=180)
    plt.close(fig)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "run_dir": str(run_dir),
        "device": expected_device,
        "protocol_sha256": op_summary["binding"]["protocol_sha256"],
        "responses_jsonl_sha256": op_summary["responses_jsonl_sha256"],
        "candidate_scores_jsonl_sha256": op_summary["candidate_scores_jsonl_sha256"],
        "n_prompts": len(scored_rows),
        "by_condition": by_condition,
        "contrasts": contrasts,
        "table_by_condition": table_cond_rows,
        "span_audit": ds_meta.get("span_audit"),
        "artifacts": {
            "items_csv": str(items_csv),
            "tables_csv": str(tables_csv),
            "figure_png": str(fig_p),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Phase 2B analysis -> {out_json}", flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2B offline grading, distance vs distractor contrasts, and plot.")
    p.add_argument("--dataset-dir", type=Path, default=ROOT / "data/retrieval_v3/phase2b/dev_64k")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--reports-dir", type=Path, default=ROOT / "reports/retrieval_v3/phase2b")
    p.add_argument("--out-json", type=Path, default=ROOT / "results/retrieval_v3/phase2b/analysis/phase2b_summary.json")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True)
    analyze_phase2b_run(
        dataset_dir=args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir),
        run_dir=args.run_dir if args.run_dir.is_absolute() else (ROOT / args.run_dir),
        reports_dir=args.reports_dir if args.reports_dir.is_absolute() else (ROOT / args.reports_dir),
        out_json=args.out_json if args.out_json.is_absolute() else (ROOT / args.out_json),
        tokenizer=tok,
    )


if __name__ == "__main__":
    main()

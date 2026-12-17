#!/usr/bin/env python3
"""
Phase 2B.1 Offline Grading, Density-Curve Contrasts, Structured-Control Analysis,
Optional Layer-14 Mechanistic Summary, Predeclared Decision Rule, & Plotter.

Strict scientific invariants (`todo_retrieval_phase2b1.md` §4):
  - Verifies operational summary contains ZERO live score keys and all 64 rows match manifest order.
  - Grades all 64 continuations offline via frozen `final_answer_correct_v1` (priority-aware so a
    correct first valid row is NEVER mislabeled `first_value`, detecting structured non-hex copies
    and separating gold mentions followed by explicit wrong answer vs. cap hit vs. absent final).
  - Primary comparison: `mid_0 - mid_1118`.
  - Secondary comparisons: `far_0 - far_1118`, all 4 adjacent middle density changes,
    `mid_structured - mid_1118`, and `mid_0 - mid_structured` (10,000 whole-table paired bootstrap
    draws, seed 42).
  - Evaluates candidate prefix gaps D_k(q) = log P(v1) - log P(v2) at k in {1, 2, 5, all},
    counting exact ties separately and reporting signed D_k(q1) - D_k(q2) and full two-way switches.
  - If optional Layer-14 replay (`probe_dir`) is present, verifies all 48 middle prompts and
    summarizes frozen heads `(15, 12, 9, 2, 5, 14)` at `last_question_pos` and `last_prompt_pos`
    over ALL record values (including non-hex structured fields).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_retrieval_v3_phase1 as p1_an  # noqa: E402
from analyze_retrieval_v3_phase2a import _whole_table_bootstrap_diff  # noqa: E402
from lfm3_lc.phase2b import evaluate_phase2b_table_prefixes, load_phase2b_dataset  # noqa: E402
from lfm3_lc.phase2b1 import (  # noqa: E402
    PHASE2B1_CONDITIONS,
    PHASE2B1_DENSITY_ORDER,
    PHASE2B1_MIDDLE_CONDITIONS,
    build_phase2b1_manifest_schedule,
    evaluate_phase2b1_decision,
    grade_phase2b1_item_offline,
)
from lfm3_lc.provenance import sha256_file  # noqa: E402
from run_retrieval_v3_phase2b1_eval import verify_phase2b1_saved_rows  # noqa: E402
from run_retrieval_v3_phase2b1_probe import verify_phase2b1_probe_rows  # noqa: E402


def _paired_contrast(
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


def analyze_phase2b1_run(
    *,
    data_root: Path,
    run_dir: Path,
    reports_dir: Path,
    out_json: Path,
    probe_dir: Path | None = None,
) -> dict[str, Any]:
    items, prompts, ds_meta = load_phase2b_dataset(data_root / "dev_64k")
    items_by_id = {it["item_id"]: it for it in items}
    sched = build_phase2b1_manifest_schedule(items, require_four_crossed_combos=True)
    flat_ids = [it["item_id"] for _, grp in sched for it in grp]
    tables = [tid for tid, _ in sched]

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
    verify_phase2b1_saved_rows(
        gen_rows=gen_rows,
        cand_rows=cand_rows,
        items_by_id=items_by_id,
        expected_schedule_ids=flat_ids,
        expected_binding_sha=op_summary["binding_sha256"],
        expected_device=op_summary["binding"]["device"],
        expected_cap=int(op_summary["binding"]["max_new_tokens"]),
    )

    cand_by_id = {r["item_id"]: r for r in cand_rows}
    scored_rows: list[dict[str, Any]] = []

    for r in sorted(gen_rows, key=lambda x: (x["table_index"], PHASE2B1_CONDITIONS.index(x["condition"]), x["query_tag"])):
        iid = r["item_id"]
        it = items_by_id[iid]
        rc = cand_by_id[iid]
        g = grade_phase2b1_item_offline(
            raw_generation=r["raw_generation"],
            hit_cap=bool(r["hit_cap"]),
            stop_reason=str(r["stop_reason"]),
            item_meta=it,
            prompt_text=prompts[iid],
        )
        pg = rc["prefix_gaps"]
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
                "n_structured_rows": int(it.get("n_structured_rows", 0)),
                "query_tag": it["query_tag"],
                "target_slot_1based": int(it["target_slot_1based"]),
                "requested_row_1based": int(it["requested_row_1based"]),
                "input_tokens": int(r["input_tokens"]),
                "distance_to_query_tokens": int(r["distance_requested_to_query_tokens"]),
                "output_tokens": int(r["output_tokens"]),
                "hit_cap": bool(r["hit_cap"]),
                "stop_reason": r["stop_reason"],
                "gen_seconds": float(r["total_seconds"]),
                "cand_seconds": float(rc["total_cand_seconds"]),
                "cuda_peak_allocated_mb": mem.get("cuda_peak_allocated_mb"),
                "cuda_peak_reserved_mb": mem.get("cuda_peak_reserved_mb"),
                **g,
                "D_k1_v1_minus_v2": pg["k1"]["D_v1_minus_v2"],
                "D_k2_v1_minus_v2": pg["k2"]["D_v1_minus_v2"],
                "D_k5_v1_minus_v2": pg["k5"]["D_v1_minus_v2"],
                "D_all_v1_minus_v2": pg["all"]["D_v1_minus_v2"],
                "pref_correct_k1": int(sign * pg["k1"]["D_v1_minus_v2"] > 0),
                "pref_tie_k1": int(pg["k1"]["D_v1_minus_v2"] == 0),
                "pref_correct_k2": int(sign * pg["k2"]["D_v1_minus_v2"] > 0),
                "pref_tie_k2": int(pg["k2"]["D_v1_minus_v2"] == 0),
                "pref_correct_k5": int(sign * pg["k5"]["D_v1_minus_v2"] > 0),
                "pref_tie_k5": int(pg["k5"]["D_v1_minus_v2"] == 0),
                "pref_correct_all": int(sign * pg["all"]["D_v1_minus_v2"] > 0),
                "pref_tie_all": int(pg["all"]["D_v1_minus_v2"] == 0),
            }
        )

    scored_by_tcq = {(r["table_id"], r["condition"], r["query_tag"]): r for r in scored_rows}

    table_cond_rows: list[dict[str, Any]] = []
    for cond in PHASE2B1_CONDITIONS:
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
                    "n_structured_rows": r1["n_structured_rows"],
                    "input_tokens": r1["input_tokens"],
                    "mean_dist_tokens": round(0.5 * (r1["distance_to_query_tokens"] + r2["distance_to_query_tokens"]), 1),
                    "free_q1": r1["final_answer_correct"],
                    "free_q2": r2["final_answer_correct"],
                    "free_sum": r1["final_answer_correct"] + r2["final_answer_correct"],
                    "free_both": int(r1["final_answer_correct"] == 1 and r2["final_answer_correct"] == 1),
                    "caps": int(r1["hit_cap"]) + int(r2["hit_cap"]),
                    "k1_switch": int(pref_sw["k1"]["switched_both_directions"]),
                    "k1_tie": int(pref_sw["k1"]["has_tie"]),
                    "k1_D_diff": pref_sw["k1"]["D_diff_q1_minus_q2"],
                    "k2_switch": int(pref_sw["k2"]["switched_both_directions"]),
                    "k2_tie": int(pref_sw["k2"]["has_tie"]),
                    "k2_D_diff": pref_sw["k2"]["D_diff_q1_minus_q2"],
                    "k5_switch": int(pref_sw["k5"]["switched_both_directions"]),
                    "k5_tie": int(pref_sw["k5"]["has_tie"]),
                    "k5_D_diff": pref_sw["k5"]["D_diff_q1_minus_q2"],
                    "all_switch": int(pref_sw["all"]["switched_both_directions"]),
                    "all_tie": int(pref_sw["all"]["has_tie"]),
                    "all_D_q1": pref_sw["all"]["D_q1"],
                    "all_D_q2": pref_sw["all"]["D_q2"],
                    "all_D_diff": pref_sw["all"]["D_diff_q1_minus_q2"],
                    "all_status": pref_sw["all"]["switch_status"],
                    "mean_out_tokens": round(0.5 * (r1["output_tokens"] + r2["output_tokens"]), 1),
                    "mean_gen_s": round(0.5 * (r1["gen_seconds"] + r2["gen_seconds"]), 2),
                }
            )

    by_condition: dict[str, dict[str, Any]] = {}
    for cond in PHASE2B1_CONDITIONS:
        sub = [r for r in scored_rows if r["condition"] == cond]
        t_sub = [r for r in table_cond_rows if r["condition"] == cond]
        outs = [r["output_tokens"] for r in sub]
        lats = [r["gen_seconds"] for r in sub]
        prefix_summary = {}
        for k_lbl in ("k1", "k2", "k5", "all"):
            diffs = [r[f"{k_lbl}_D_diff"] for r in t_sub]
            prefix_summary[k_lbl] = {
                "prompts_correct_pref": sum(r[f"pref_correct_{k_lbl}"] for r in sub),
                "prompts_tie": sum(r[f"pref_tie_{k_lbl}"] for r in sub),
                "tables_switched_both": sum(r[f"{k_lbl}_switch"] for r in t_sub),
                "tables_with_tie": sum(r[f"{k_lbl}_tie"] for r in t_sub),
                "median_table_D_diff": round(statistics.median(diffs), 4),
                "mean_table_D_diff": round(statistics.mean(diffs), 4),
            }
        by_condition[cond] = {
            "n_items": len(sub),
            "n_tables": len(tables),
            "n_distractor_uuid_rows": sub[0]["n_distractor_uuid_rows"],
            "n_structured_rows": sub[0]["n_structured_rows"],
            "mean_input_tokens": round(statistics.mean(r["input_tokens"] for r in sub), 1),
            "mean_dist_to_query_tokens": round(statistics.mean(r["distance_to_query_tokens"] for r in sub), 1),
            "free_correct": sum(r["final_answer_correct"] for r in sub),
            "free_rate_pct": round(100.0 * sum(r["final_answer_correct"] for r in sub) / len(sub), 2),
            "free_both_tables": sum(r["free_both"] for r in t_sub),
            "cap_hits": sum(1 for r in sub if r["hit_cap"]),
            "first_value_errors": sum(1 for r in sub if r["first_value_error"]),
            "alternate_value_errors": sum(1 for r in sub if r["alternate_value_error"]),
            "key_echo_errors": sum(1 for r in sub if r["key_echo_error"]),
            "structured_nonhex_copy_errors": sum(1 for r in sub if r["structured_nonhex_copy_error"]),
            "malformed_or_absent_id_errors": sum(1 for r in sub if r["malformed_or_absent_id_error"]),
            "gold_mention_then_explicit_wrong": sum(1 for r in sub if r["gold_mention_then_explicit_wrong"]),
            "gold_mention_then_cap": sum(1 for r in sub if r["gold_mention_then_cap"]),
            "gold_mention_then_absent_final": sum(1 for r in sub if r["gold_mention_then_absent_final"]),
            "response_modes": dict(Counter(r["response_mode"] for r in sub)),
            "source_kinds": dict(Counter(r["source_kind"] for r in sub)),
            "mean_output_tokens": round(statistics.mean(outs), 1),
            "median_output_tokens": round(statistics.median(outs), 1),
            "mean_gen_seconds": round(statistics.mean(lats), 2),
            "median_gen_seconds": round(statistics.median(lats), 2),
            "prefix_gaps": prefix_summary,
        }

    # Predeclared primary + secondary contrasts
    contrasts = {
        "primary_mid_0_minus_mid_1118": _paired_contrast(scored_by_tcq, tables, "mid_0", "mid_1118"),
        "secondary_far_0_minus_far_1118": _paired_contrast(scored_by_tcq, tables, "far_0", "far_1118"),
        "adj_mid_140_minus_mid_0": _paired_contrast(scored_by_tcq, tables, "mid_140", "mid_0"),
        "adj_mid_280_minus_mid_140": _paired_contrast(scored_by_tcq, tables, "mid_280", "mid_140"),
        "adj_mid_560_minus_mid_280": _paired_contrast(scored_by_tcq, tables, "mid_560", "mid_280"),
        "adj_mid_1118_minus_mid_560": _paired_contrast(scored_by_tcq, tables, "mid_1118", "mid_560"),
        "secondary_mid_structured_minus_mid_1118": _paired_contrast(scored_by_tcq, tables, "mid_structured", "mid_1118"),
        "secondary_mid_0_minus_mid_structured": _paired_contrast(scored_by_tcq, tables, "mid_0", "mid_structured"),
    }

    decision = evaluate_phase2b1_decision(
        correct_by_cond={c: by_condition[c]["free_correct"] for c in PHASE2B1_CONDITIONS},
        mid_tables_improved=contrasts["primary_mid_0_minus_mid_1118"]["tables_improved"],
        far_tables_improved=contrasts["secondary_far_0_minus_far_1118"]["tables_improved"],
    )

    # Optional Layer-14 mechanistic analysis on 48 middle prompts
    layer14_summary: dict[str, Any] | None = None
    layer14_csv: Path | None = None
    if probe_dir is not None and (probe_dir / "probe_summary.json").is_file():
        p_sum = p1_an.check_operational_summary_no_scores(probe_dir / "probe_summary.json")
        p_jsonl = probe_dir / "raw/layer14_probe.jsonl"
        if sha256_file(p_jsonl) != p_sum["layer14_probe_jsonl_sha256"]:
            raise ValueError("layer14_probe.jsonl SHA256 mismatch")
        p_rows = [json.loads(l) for l in p_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        mid_flat_ids = [it["item_id"] for _, grp in sched for it in grp if it["condition"] in PHASE2B1_MIDDLE_CONDITIONS]
        verify_phase2b1_probe_rows(
            probe_rows=p_rows,
            items_by_id=items_by_id,
            expected_schedule_ids=mid_flat_ids,
            expected_binding_sha=p_sum["binding_sha256"],
            expected_device=p_sum["binding"]["device"],
        )

        l14_flat_rows: list[dict[str, Any]] = []
        for pr in sorted(p_rows, key=lambda x: (x["table_index"], PHASE2B1_MIDDLE_CONDITIONS.index(x["condition"]), x["query_tag"])):
            lq = pr["frozen_layer14_last_question"]
            lp = pr["frozen_layer14_last_prompt"]
            sc_row = scored_by_tcq[(pr["table_id"], pr["condition"], pr["query_tag"])]
            l14_flat_rows.append(
                {
                    "item_id": pr["item_id"],
                    "table_id": pr["table_id"],
                    "condition": pr["condition"],
                    "query_tag": pr["query_tag"],
                    "n_records": pr["n_records"],
                    "n_competitor_records": pr["n_competitor_records"],
                    "free_correct": sc_row["final_answer_correct"],
                    "lq_req_val_mass": lq["req_val_mass"],
                    "lq_req_minus_alt_val": lq["req_minus_alt_val_total"],
                    "lq_req_minus_alt_val_rot": lq["req_minus_alt_val_rot"],
                    "lq_req_minus_alt_val_nope": lq["req_minus_alt_val_nope"],
                    "lq_req_minus_max_comp_val": lq["req_minus_max_comp_val_total"],
                    "lq_median_target_rank_all_vals": lq["median_target_rank_all_vals"],
                    "lq_n_frozen_heads_comp_nonhex": lq["n_frozen_heads_comp_nonhex"],
                    "lq_bos_header_mass": lq["bos_header_mass"],
                    "lp_req_val_mass": lp["req_val_mass"],
                    "lp_req_minus_alt_val": lp["req_minus_alt_val_total"],
                    "lp_req_minus_max_comp_val": lp["req_minus_max_comp_val_total"],
                    "lp_median_target_rank_all_vals": lp["median_target_rank_all_vals"],
                    "lp_n_frozen_heads_comp_nonhex": lp["n_frozen_heads_comp_nonhex"],
                    "lp_bos_header_mass": lp["bos_header_mass"],
                }
            )

        l14_by_cond: dict[str, Any] = {}
        for cond in PHASE2B1_MIDDLE_CONDITIONS:
            sub = [r for r in l14_flat_rows if r["condition"] == cond]
            l14_by_cond[cond] = {
                "n_prompts": len(sub),
                "n_records": sub[0]["n_records"],
                "n_competitor_records": sub[0]["n_competitor_records"],
                "lq_med_req_val_mass": round(statistics.median(r["lq_req_val_mass"] for r in sub), 6),
                "lq_med_req_minus_alt_val": round(statistics.median(r["lq_req_minus_alt_val"] for r in sub), 4),
                "lq_pos_req_minus_alt_val": sum(1 for r in sub if r["lq_req_minus_alt_val"] > 0),
                "lq_med_req_minus_max_comp_val": round(statistics.median(r["lq_req_minus_max_comp_val"] for r in sub), 4),
                "lq_pos_req_minus_max_comp_val": sum(1 for r in sub if r["lq_req_minus_max_comp_val"] > 0),
                "lq_med_target_rank_all_vals": round(statistics.median(r["lq_median_target_rank_all_vals"] for r in sub), 2),
                "lq_med_bos_header_mass": round(statistics.median(r["lq_bos_header_mass"] for r in sub), 6),
                "lp_med_req_val_mass": round(statistics.median(r["lp_req_val_mass"] for r in sub), 6),
                "lp_med_req_minus_alt_val": round(statistics.median(r["lp_req_minus_alt_val"] for r in sub), 4),
                "lp_pos_req_minus_alt_val": sum(1 for r in sub if r["lp_req_minus_alt_val"] > 0),
                "lp_med_req_minus_max_comp_val": round(statistics.median(r["lp_req_minus_max_comp_val"] for r in sub), 4),
                "lp_pos_req_minus_max_comp_val": sum(1 for r in sub if r["lp_req_minus_max_comp_val"] > 0),
                "lp_med_target_rank_all_vals": round(statistics.median(r["lp_median_target_rank_all_vals"] for r in sub), 2),
                "lp_med_bos_header_mass": round(statistics.median(r["lp_bos_header_mass"] for r in sub), 6),
            }
        layer14_summary = {
            "layer14_probe_jsonl_sha256": p_sum["layer14_probe_jsonl_sha256"],
            "n_prompts": len(l14_flat_rows),
            "frozen_heads": [15, 12, 9, 2, 5, 14],
            "by_condition": l14_by_cond,
        }
        reports_dir.mkdir(parents=True, exist_ok=True)
        layer14_csv = reports_dir / "phase2b1_layer14.csv"
        with layer14_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(l14_flat_rows[0].keys()))
            w.writeheader()
            w.writerows(l14_flat_rows)

    # Save item & table CSVs
    reports_dir.mkdir(parents=True, exist_ok=True)
    items_csv = reports_dir / "phase2b1_items.csv"
    tables_csv = reports_dir / "phase2b1_tables.csv"
    with items_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scored_rows[0].keys()))
        w.writeheader()
        w.writerows(scored_rows)
    with tables_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table_cond_rows[0].keys()))
        w.writeheader()
        w.writerows(table_cond_rows)

    # Render clean publication-quality figure (3 panels if no L14, 4 panels 2x2 if L14 included)
    fig_p = reports_dir / "figures/phase2b1_density_and_controls.png"
    fig_p.parent.mkdir(parents=True, exist_ok=True)
    conds = list(PHASE2B1_CONDITIONS)
    short_lbl = [
        f"mid_0\n(c={by_condition['mid_0']['cap_hits']})",
        f"mid_140\n(c={by_condition['mid_140']['cap_hits']})",
        f"mid_280\n(c={by_condition['mid_280']['cap_hits']})",
        f"mid_560\n(c={by_condition['mid_560']['cap_hits']})",
        f"mid_1118\n(c={by_condition['mid_1118']['cap_hits']})",
        f"mid_struct\n(c={by_condition['mid_structured']['cap_hits']})",
        f"far_0\n(c={by_condition['far_0']['cap_hits']})",
        f"far_1118\n(c={by_condition['far_1118']['cap_hits']})",
    ]
    colors = ["#2ca02c", "#66c2a5", "#fc8d62", "#e78ac3", "#d62728", "#9467bd", "#1f77b4", "#8c564b"]

    if layer14_summary is not None:
        fig, axes_2d = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=180)
        axes = [axes_2d[0, 0], axes_2d[0, 1], axes_2d[1, 0], axes_2d[1, 1]]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    fig.suptitle(
        "LFM3-1.7B Phase 2B.1: Competing-Record Density Curve, Structured Control, & 64K Replication (n=4 Tables, 8 Items/Cond)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    x = np.arange(len(conds))
    # Panel A: Free accuracy vs All-token 2-cand preference across all 8 conditions
    ax = axes[0]
    w = 0.36
    fr = [by_condition[c]["free_rate_pct"] for c in conds]
    pr = [100.0 * by_condition[c]["prefix_gaps"]["all"]["prompts_correct_pref"] / 8.0 for c in conds]
    ax.bar(x - w / 2, fr, width=w, color=colors, edgecolor="black", linewidth=0.5, label="Free accuracy (FAC v1)")
    ax.bar(x + w / 2, pr, width=w, color=colors, alpha=0.40, hatch="//", edgecolor="black", linewidth=0.5, label="2-Cand pref (all tok)")
    for i, c in enumerate(conds):
        ax.text(x[i] - w / 2, fr[i] + 2.5, f"{by_condition[c]['free_correct']}/8", ha="center", fontsize=7.5, fontweight="bold")
        ax.text(x[i] + w / 2, pr[i] + 2.5, f"{by_condition[c]['prefix_gaps']['all']['prompts_correct_pref']}/8", ha="center", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbl, fontsize=7.6)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Accuracy / Preference (%)")
    ax.set_title("A. Free Accuracy & Full-UUID Preference (c=caps)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.6, loc="upper center", ncol=2, framealpha=0.92)

    # Panel B: Middle density curve (0, 140, 280, 560, 1118) + mid_structured marker
    ax = axes[1]
    dens_x = np.arange(len(PHASE2B1_DENSITY_ORDER))
    dens_free = [by_condition[c]["free_correct"] for c in PHASE2B1_DENSITY_ORDER]
    dens_sw_k1 = [by_condition[c]["prefix_gaps"]["k1"]["tables_switched_both"] * 2 for c in PHASE2B1_DENSITY_ORDER]
    dens_sw_all = [by_condition[c]["prefix_gaps"]["all"]["tables_switched_both"] * 2 for c in PHASE2B1_DENSITY_ORDER]
    ax.plot(dens_x, dens_free, marker="o", linewidth=2.2, color="#1f77b4", label="Free correct (/8)")
    ax.plot(dens_x, dens_sw_k1, marker="^", linestyle="--", linewidth=1.8, color="#ff7f0e", label="k=1 switches (×2, /8 scale)")
    ax.plot(dens_x, dens_sw_all, marker="s", linestyle=":", linewidth=1.8, color="#2ca02c", label="All-tok switches (×2, /8 scale)")
    # Plot mid_structured at x=5.0
    ax.scatter([5.0], [by_condition["mid_structured"]["free_correct"]], s=95, color="#9467bd", zorder=5, label="mid_structured free (/8)")
    ax.scatter([5.0], [by_condition["mid_structured"]["prefix_gaps"]["all"]["tables_switched_both"] * 2], s=75, marker="s", facecolors="none", edgecolors="#9467bd", linewidths=2.0, zorder=5, label="mid_structured all-sw (×2)")
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["0\n(prose)", "140", "280", "560", "1,118\n(dense)", "struct\n(0 hex)"], fontsize=8.0)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_ylim(-0.5, 8.8)
    ax.set_ylabel("Free Correct (/8) & Two-Way Switches (×2)")
    ax.set_title("B. Middle 32K-Dist Density Curve vs. Structured Control")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.3, loc="best")

    # Panel C: Signed median table D_k(q1) - D_k(q2) across k=1, 2, 5, all
    ax = axes[2]
    k_keys = ["k1", "k2", "k5", "all"]
    k_xs = np.arange(4)
    for ci, c in enumerate(conds):
        ys = [by_condition[c]["prefix_gaps"][k]["median_table_D_diff"] for k in k_keys]
        ax.plot(k_xs, ys, marker="o", linewidth=1.8, color=colors[ci], label=c)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xticks(k_xs)
    ax.set_xticklabels(["1 tok", "2 tok", "5 tok", "All tok"], fontsize=8.5)
    ax.set_ylabel("Median Table D_k(q1) − D_k(q2) (nats)")
    ax.set_title("C. Directional Candidate Separation Across Value Prefixes")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.0, loc="best", ncol=2)

    # Panel D (optional): Layer-14 frozen heads across the 6 middle conditions
    if layer14_summary is not None:
        ax = axes[3]
        mx = np.arange(len(PHASE2B1_MIDDLE_CONDITIONS))
        m_lbls = ["mid_0", "mid_140", "mid_280", "mid_560", "mid_1118", "mid_struct"]
        l14c = layer14_summary["by_condition"]
        lq_alt = [l14c[c]["lq_med_req_minus_alt_val"] for c in PHASE2B1_MIDDLE_CONDITIONS]
        lq_comp = [l14c[c]["lq_med_req_minus_max_comp_val"] for c in PHASE2B1_MIDDLE_CONDITIONS]
        lp_comp = [l14c[c]["lp_med_req_minus_max_comp_val"] for c in PHASE2B1_MIDDLE_CONDITIONS]
        ax.plot(mx, lq_alt, marker="o", linewidth=2.0, color="#2ca02c", label="Last-Q: req − alt val")
        ax.plot(mx, lq_comp, marker="s", linewidth=2.0, color="#d62728", label="Last-Q: req − max comp (all recs)")
        ax.plot(mx, lp_comp, marker="^", linestyle="--", linewidth=1.8, color="#9467bd", label="Last-Prompt: req − max comp")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.set_xticks(mx)
        ax.set_xticklabels(m_lbls, fontsize=8.0)
        ax.set_ylabel("Frozen Layer-14 Median Logit Margin")
        ax.set_title("D. Layer-14 Frozen Heads (15,12,9,2,5,14) Across Middle Conditions")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="best")

    plt.tight_layout(rect=[0, 0.015, 1, 0.945])
    plt.savefig(fig_p, dpi=180)
    plt.close(fig)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root),
        "run_dir": str(run_dir),
        "probe_dir": str(probe_dir) if probe_dir else None,
        "device": op_summary["binding"]["device"],
        "protocol_sha256": op_summary["binding"]["protocol_sha256"],
        "responses_jsonl_sha256": op_summary["responses_jsonl_sha256"],
        "candidate_scores_jsonl_sha256": op_summary["candidate_scores_jsonl_sha256"],
        "n_prompts": len(scored_rows),
        "by_condition": by_condition,
        "contrasts": contrasts,
        "decision": decision,
        "layer14_summary": layer14_summary,
        "table_by_condition": table_cond_rows,
        "artifacts": {
            "items_csv": str(items_csv),
            "tables_csv": str(tables_csv),
            "layer14_csv": str(layer14_csv) if layer14_csv else None,
            "figure_png": str(fig_p),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Phase 2B.1 analysis -> {out_json}", flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2B.1 offline grading, density-curve contrasts, L14 summary, and plot.")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/retrieval_v3/phase2b1")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--probe-dir", type=Path, default=None)
    p.add_argument("--reports-dir", type=Path, default=ROOT / "reports/retrieval_v3/phase2b1")
    p.add_argument("--out-json", type=Path, default=ROOT / "results/retrieval_v3/phase2b1/analysis/phase2b1_summary.json")
    args = p.parse_args()

    analyze_phase2b1_run(
        data_root=args.data_root if args.data_root.is_absolute() else (ROOT / args.data_root),
        run_dir=args.run_dir if args.run_dir.is_absolute() else (ROOT / args.run_dir),
        reports_dir=args.reports_dir if args.reports_dir.is_absolute() else (ROOT / args.reports_dir),
        out_json=args.out_json if args.out_json.is_absolute() else (ROOT / args.out_json),
        probe_dir=(args.probe_dir if args.probe_dir.is_absolute() else (ROOT / args.probe_dir)) if args.probe_dir else None,
    )


if __name__ == "__main__":
    main()

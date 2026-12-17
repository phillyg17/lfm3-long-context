#!/usr/bin/env python3
"""
Phase 1B Offline Analysis & Figure Generator (Sections B.3 and C.4-C.6).

Reads all Phase 1B raw outputs + Phase 1 seed-42 baseline A/B read-only, grades strictly
offline with frozen `final_answer_correct_v1` (passing original prompt text), computes
group-clustered statistics, evaluates matched query-switch D(q) diagnostics, summarizes
the extended 6-global-layer probe (strictly separating prompt, teacher-forced, and natural
generation streams), and writes item-level CSVs + length comparison figure under
`reports/retrieval_v3/phase1b/` and `results/retrieval_v3/phase1b/analysis/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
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
from lfm3_lc.phase1b import (  # noqa: E402
    evaluate_query_switch_table,
    load_phase1b_dataset,
    summarize_frozen_layer14_role,
)
from lfm3_lc.provenance import sha256_file  # noqa: E402
from lfm3_lc.retrieval_v3 import (  # noqa: E402
    FROZEN_LAYER14_HEADS,
    derive_group_seed,
    grade_phase1_item_offline,
    load_phase1_dataset,
)
from lfm3_lc.runner import GLOBAL_LAYERS  # noqa: E402
from lfm3_lc.stats import exact_mcnemar_pvalue, paired_stratified_bootstrap_ci  # noqa: E402


def _med(vals: list[float]) -> float | None:
    return round(float(statistics.median(vals)), 6) if vals else None


def analyze_multiseed_ab(
    tokenizer: Any,
    seed_dirs: list[Path],
    out_csv: Path,
) -> dict[str, Any]:
    """Combine Phase 1 seed-42 baseline A/B (read-only) with Phase 1B seeds 43 & 44."""
    items, prompts, _ = load_phase1_dataset(ROOT / "data/retrieval_v3/phase1_local_16k")
    items_by_id = {it["item_id"]: it for it in items}

    # 1. Load Phase 1 seed-42 baseline A/B via verified Phase 1 loader
    raw_p1, _, _, _, _ = p1_an.load_verified_local_16k(
        ROOT / "data/retrieval_v3/phase1_local_16k",
        [
            ROOT / "results/retrieval_v3/phase1_local_16k/batch_00_g00_07",
            ROOT / "results/retrieval_v3/phase1_local_16k/batch_01_g08_15_attempt02",
        ],
    )
    all_raw: list[dict[str, Any]] = []
    for r in raw_p1:
        if r["arm"] == "baseline" and r["variant"] in ("A", "B"):
            rc = dict(r)
            rc["run_seed"] = 42
            all_raw.append(rc)

    # 2. Load fresh seed-43 & seed-44 batches and verify hashes & derived seeds
    for sdir in seed_dirs:
        sdata = p1_an.check_operational_summary_no_scores(sdir / "summary.json")
        rp = sdir / "raw/responses.jsonl"
        if sha256_file(rp) != sdata["responses_jsonl_sha256"]:
            raise ValueError(f"SHA256 mismatch on {rp}")
        for ln in rp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            it = items_by_id[r["item_id"]]
            if r["prompt_sha256"] != it["prompt_sha256"]:
                raise ValueError(f"Prompt hash mismatch on {r['item_id']}/rs={r['run_seed']}")
            exp_seed = derive_group_seed(it["base_group_id"], run_seed=int(r["run_seed"]))
            if int(r["seed_used"]) != exp_seed:
                raise ValueError(f"Derived seed mismatch on {r['item_id']}/rs={r['run_seed']}: {r['seed_used']} != {exp_seed}")
            if r.get("hook_call_counts"):
                raise ValueError(f"Unexpected hooks on baseline multiseed row {r['item_id']}")
            all_raw.append(r)

    # 3. Grade all rows offline passing original prompt_text
    scored_rows: list[dict[str, Any]] = []
    for r in sorted(all_raw, key=lambda x: (int(x["run_seed"]), x["item_id"])):
        it = items_by_id[r["item_id"]]
        prompt_text = prompts[r["item_id"]]
        g = grade_phase1_item_offline(
            raw_generation=r["raw_generation"],
            hit_cap=bool(r["hit_cap"]),
            stop_reason=str(r["stop_reason"]),
            item_meta={**it, "variant": it.get("variant", it.get("query_tag"))},
            prompt_text=prompt_text,
            generated_token_ids=r.get("generated_token_ids") or [],
            tokenizer=tokenizer,
        )
        scored_rows.append(
            {
                "run_seed": int(r["run_seed"]),
                "seed_used": int(r["seed_used"]),
                "item_id": r["item_id"],
                "base_group_id": it["base_group_id"],
                "group_index": int(it["group_index"]),
                "variant": it["variant"],
                "input_tokens": int(r["input_tokens"]),
                "output_tokens": int(r["output_tokens"]),
                "hit_cap": bool(r["hit_cap"]),
                "stop_reason": str(r["stop_reason"]),
                "total_seconds": round(float(r["total_seconds"]), 3),
                "final_answer_correct": int(g["final_answer_correct"]),
                "official_score": float(g["official_score"]),
                "strict_completion_score": float(g["strict_completion_score"]),
                "response_mode": g["response_mode"],
                "extracted_uuid": g["extracted_uuid"],
                "uuid_source_kind": g["uuid_source_kind"],
                "uuid_source_row_1based": g["uuid_source_row_1based"],
                "matches_current_first_value": bool(g["matches_current_first_value"]),
                "quotes_target_key": it["target_key"].lower() in (r["raw_generation"] or "").lower(),
                "quotes_target_val": it["references"][0].lower() in (r["raw_generation"] or "").lower(),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scored_rows[0].keys()))
        w.writeheader()
        w.writerows(scored_rows)

    run_seeds = sorted({r["run_seed"] for r in scored_rows})
    groups = sorted({r["base_group_id"] for r in scored_rows})
    by_key = {(r["run_seed"], r["base_group_id"], r["variant"]): r for r in scored_rows}

    per_seed = {}
    clustered_pairs = []
    for rs in run_seeds:
        a_corr = sum(by_key[(rs, g, "A")]["final_answer_correct"] for g in groups)
        b_corr = sum(by_key[(rs, g, "B")]["final_answer_correct"] for g in groups)
        losses = [g for g in groups if by_key[(rs, g, "A")]["final_answer_correct"] == 1 and by_key[(rs, g, "B")]["final_answer_correct"] == 0]
        rescues = [g for g in groups if by_key[(rs, g, "A")]["final_answer_correct"] == 0 and by_key[(rs, g, "B")]["final_answer_correct"] == 1]
        both_1 = [g for g in groups if by_key[(rs, g, "A")]["final_answer_correct"] == 1 and by_key[(rs, g, "B")]["final_answer_correct"] == 1]
        both_0 = [g for g in groups if by_key[(rs, g, "A")]["final_answer_correct"] == 0 and by_key[(rs, g, "B")]["final_answer_correct"] == 0]
        a_caps = sum(1 for g in groups if by_key[(rs, g, "A")]["hit_cap"])
        b_caps = sum(1 for g in groups if by_key[(rs, g, "B")]["hit_cap"])
        loss_caps = sum(1 for g in losses if by_key[(rs, g, "B")]["hit_cap"])
        first_switches = sum(
            1
            for g in groups
            if by_key[(rs, g, "A")]["matches_current_first_value"]
            and by_key[(rs, g, "B")]["matches_current_first_value"]
            and by_key[(rs, g, "A")]["extracted_uuid"] != by_key[(rs, g, "B")]["extracted_uuid"]
        )
        per_seed[str(rs)] = {
            "n_groups": len(groups),
            "A_correct": a_corr,
            "B_correct": b_corr,
            "net_B_minus_A": b_corr - a_corr,
            "diff_pp": round(100.0 * (b_corr - a_corr) / len(groups), 2),
            "n_losses_A1_B0": len(losses),
            "n_rescues_A0_B1": len(rescues),
            "n_both_correct": len(both_1),
            "n_both_incorrect": len(both_0),
            "A_cap_hits": a_caps,
            "B_cap_hits": b_caps,
            "loss_B_cap_hits": loss_caps,
            "first_value_switches": first_switches,
            "exact_mcnemar_p": round(exact_mcnemar_pvalue(len(rescues), len(losses)), 6),
            "loss_groups": [g[-4:] for g in losses],
            "rescue_groups": [g[-4:] for g in rescues],
        }
        for g in groups:
            clustered_pairs.append(
                {
                    "stratum": "all",
                    "group": g,
                    "baseline": by_key[(rs, g, "A")]["final_answer_correct"],
                    "candidate": by_key[(rs, g, "B")]["final_answer_correct"],
                }
            )

    # Cluster by base group across seeds (16 independent clusters, 10,000 bootstrap draws, seed=42)
    boot_clustered = paired_stratified_bootstrap_ci(
        clustered_pairs,
        baseline_key="baseline",
        candidate_key="candidate",
        stratum_key="stratum",
        cluster_key="group",
        macro_over_strata=False,
        n_boot=10_000,
        seed=42,
    )

    per_group = []
    for g in groups:
        a_list = [by_key[(rs, g, "A")]["final_answer_correct"] for rs in run_seeds]
        b_list = [by_key[(rs, g, "B")]["final_answer_correct"] for rs in run_seeds]
        diffs = [b - a for a, b in zip(a_list, b_list)]
        per_group.append(
            {
                "base_group_id": g,
                "A_by_seed": a_list,
                "B_by_seed": b_list,
                "A_sum": sum(a_list),
                "B_sum": sum(b_list),
                "net_B_minus_A_across_seeds": sum(diffs),
                "n_loss_seeds": sum(1 for d in diffs if d == -1),
                "n_rescue_seeds": sum(1 for d in diffs if d == 1),
                "consistent_A_across_seeds": len(set(a_list)) == 1,
                "consistent_B_across_seeds": len(set(b_list)) == 1,
                "B_modes_by_seed": [by_key[(rs, g, "B")]["response_mode"] for rs in run_seeds],
                "B_kinds_by_seed": [by_key[(rs, g, "B")]["uuid_source_kind"] for rs in run_seeds],
            }
        )

    return {
        "run_seeds": run_seeds,
        "n_groups": len(groups),
        "total_generations": len(scored_rows),
        "per_seed": per_seed,
        "pooled_group_clustered": {
            "n_group_seed_pairs": len(clustered_pairs),
            "n_independent_clusters": len(groups),
            "A_correct_total": sum(p["baseline"] for p in clustered_pairs),
            "B_correct_total": sum(p["candidate"] for p in clustered_pairs),
            "A_rate_pct": round(100.0 * sum(p["baseline"] for p in clustered_pairs) / len(clustered_pairs), 2),
            "B_rate_pct": round(100.0 * sum(p["candidate"] for p in clustered_pairs) / len(clustered_pairs), 2),
            "diff_B_minus_A_pp": boot_clustered["diff_pp"],
            "group_clustered_boot_ci95_pp": boot_clustered["ci_two_sided_pp"],
            "n_groups_net_negative": sum(1 for x in per_group if x["net_B_minus_A_across_seeds"] < 0),
            "n_groups_net_zero": sum(1 for x in per_group if x["net_B_minus_A_across_seeds"] == 0),
            "n_groups_net_positive": sum(1 for x in per_group if x["net_B_minus_A_across_seeds"] > 0),
            "n_groups_variable_A": sum(1 for x in per_group if not x["consistent_A_across_seeds"]),
            "n_groups_variable_B": sum(1 for x in per_group if not x["consistent_B_across_seeds"]),
        },
        "per_group": per_group,
    }


def analyze_query_switch_and_probe(
    tokenizer: Any,
    dataset_dir: Path,
    eval_response_files: list[Path],
    probe_record_files: list[Path],
    out_items_csv: Path,
    out_tables_csv: Path,
    out_probe_csv: Path,
    fig_path: Path,
) -> dict[str, Any]:
    items, prompts, ds_meta = load_phase1b_dataset(dataset_dir)
    items_by_id = {it["item_id"]: it for it in items}

    eval_rows: dict[str, dict[str, Any]] = {}
    for ef in eval_response_files:
        for ln in ef.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                eval_rows[r["item_id"]] = r

    probe_rows: dict[str, dict[str, Any]] = {}
    for pf in probe_record_files:
        for ln in pf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                probe_rows[r["item_id"]] = r

    lengths_present = [
        ln for ln in ("16k", "32k", "64k", "128k")
        if any(r["length_label"] == ln for r in eval_rows.values())
    ]

    # 1. Item-level grading & candidate logp extraction
    item_records: list[dict[str, Any]] = []
    for iid in sorted(eval_rows.keys()):
        r = eval_rows[iid]
        it = items_by_id[iid]
        prompt_text = prompts[iid]
        g = grade_phase1_item_offline(
            raw_generation=r["raw_generation"],
            hit_cap=bool(r["hit_cap"]),
            stop_reason=str(r["stop_reason"]),
            item_meta={**it, "variant": it.get("variant", it.get("query_tag"))},
            prompt_text=prompt_text,
            generated_token_ids=r.get("generated_token_ids") or [],
            tokenizer=tokenizer,
        )
        c1 = r["candidate_scores"]["value1"]
        c2 = r["candidate_scores"]["value2"]
        d_sum = round(float(c1["sum_logp"]) - float(c2["sum_logp"]), 6)
        d_mean = round(float(c1["mean_logp"]) - float(c2["mean_logp"]), 6)
        d_tok0 = round(float(c1["first_token_logp"]) - float(c2["first_token_logp"]), 6)
        dist_idx = int(it["first_distinguishing_token_idx"])
        d_dist = round(float(c1["token_logps"][dist_idx]) - float(c2["token_logps"][dist_idx]), 6)

        raw_lo = (r["raw_generation"] or "").lower()
        quotes_req_key = it["target_key"].lower() in raw_lo
        quotes_alt_key = it["alternate_key"].lower() in raw_lo
        quotes_req_val = it["references"][0].lower() in raw_lo
        quotes_alt_val = it["alternate_value"].lower() in raw_lo

        # Check if extracted UUID matches alternate value specifically
        extracted_is_alt_val = (g["extracted_uuid"] == it["alternate_value"].lower())
        item_records.append(
            {
                "item_id": iid,
                "table_id": it["table_id"],
                "table_index": int(it["table_index"]),
                "length_label": it["length_label"],
                "query_tag": it["query_tag"],
                "pair1_first_in_body": bool(it["pair1_first_in_body"]),
                "n_rows": int(it["n_rows"]),
                "input_tokens": int(r["input_tokens"]),
                "requested_row_1based": int(it["requested_row_1based"]),
                "alternate_row_1based": int(it["alternate_row_1based"]),
                "value_token_len": int(it["value_token_len"]),
                "first_distinguishing_token_idx": dist_idx,
                "output_tokens": int(r["output_tokens"]),
                "hit_cap": bool(r["hit_cap"]),
                "stop_reason": r["stop_reason"],
                "final_answer_correct": int(g["final_answer_correct"]),
                "official_score": float(g["official_score"]),
                "strict_completion_score": float(g["strict_completion_score"]),
                "response_mode": g["response_mode"],
                "extracted_uuid": g["extracted_uuid"],
                "uuid_source_kind": g["uuid_source_kind"],
                "uuid_source_row_1based": g["uuid_source_row_1based"],
                "extracted_is_alt_val": extracted_is_alt_val,
                "quotes_req_key": quotes_req_key,
                "quotes_alt_key": quotes_alt_key,
                "quotes_req_val": quotes_req_val,
                "quotes_alt_val": quotes_alt_val,
                "cand_order": "/".join(r["candidate_scoring_order"]),
                "sum_logp_v1": float(c1["sum_logp"]),
                "sum_logp_v2": float(c2["sum_logp"]),
                "mean_logp_v1": float(c1["mean_logp"]),
                "mean_logp_v2": float(c2["mean_logp"]),
                "D_sum_v1_minus_v2": d_sum,
                "D_mean_v1_minus_v2": d_mean,
                "D_tok0_v1_minus_v2": d_tok0,
                "D_dist_v1_minus_v2": d_dist,
                "gold_minus_alt_sum_logp": d_sum if it["query_tag"] == "q1" else -d_sum,
                "preferred_candidate_correct": bool(d_sum > 0) if it["query_tag"] == "q1" else bool(d_sum < 0),
                "total_gen_seconds": float(r["total_gen_seconds"]),
                "candidate_scoring_seconds": float(r["candidate_scoring_seconds"]),
            }
        )

    out_items_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_items_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(item_records[0].keys()))
        w.writeheader()
        w.writerows(item_records)

    # 2. Per-table paired query-switch evaluation (Section C.5)
    by_tlq = {(x["table_id"], x["length_label"], x["query_tag"]): x for x in item_records}
    tables = sorted({x["table_id"] for x in item_records})
    table_records: list[dict[str, Any]] = []
    by_length_summary: dict[str, Any] = {}

    for ln in lengths_present:
        ln_tables = []
        for t in tables:
            r1 = by_tlq[(t, ln, "q1")]
            r2 = by_tlq[(t, ln, "q2")]
            sw = evaluate_query_switch_table(
                q1_sum_v1=r1["sum_logp_v1"],
                q1_sum_v2=r1["sum_logp_v2"],
                q2_sum_v1=r2["sum_logp_v1"],
                q2_sum_v2=r2["sum_logp_v2"],
            )
            sw_mean = evaluate_query_switch_table(
                q1_sum_v1=r1["mean_logp_v1"],
                q1_sum_v2=r1["mean_logp_v2"],
                q2_sum_v1=r2["mean_logp_v1"],
                q2_sum_v2=r2["mean_logp_v2"],
            )
            trec = {
                "table_id": t,
                "length_label": ln,
                "input_tokens": r1["input_tokens"],
                "pair1_first_in_body": r1["pair1_first_in_body"],
                "D_q1": sw["D_q1"],
                "D_q2": sw["D_q2"],
                "D_diff_q1_minus_q2": sw["D_diff_q1_minus_q2"],
                "D_mean_diff": sw_mean["D_diff_q1_minus_q2"],
                "q1_preferred": sw["q1_preferred"],
                "q2_preferred": sw["q2_preferred"],
                "has_tie": sw["has_tie"],
                "switched_both_directions": sw["switched_both_directions"],
                "switch_status": sw["switch_status"],
                "q1_free_correct": r1["final_answer_correct"],
                "q2_free_correct": r2["final_answer_correct"],
                "both_free_correct": bool(r1["final_answer_correct"] == 1 and r2["final_answer_correct"] == 1),
                "q1_free_mode": r1["response_mode"],
                "q2_free_mode": r2["response_mode"],
                "q1_free_source_kind": r1["uuid_source_kind"],
                "q2_free_source_kind": r2["uuid_source_kind"],
                "q1_quotes_req_key": r1["quotes_req_key"],
                "q2_quotes_req_key": r2["quotes_req_key"],
            }
            table_records.append(trec)
            ln_tables.append(trec)

        ln_items = [x for x in item_records if x["length_label"] == ln]
        by_length_summary[ln] = {
            "n_tables": len(ln_tables),
            "n_prompts": len(ln_items),
            "mean_input_tokens": round(sum(x["input_tokens"] for x in ln_items) / len(ln_items), 1),
            "tables_switched_both": sum(1 for x in ln_tables if x["switched_both_directions"]),
            "tables_ties": sum(1 for x in ln_tables if x["has_tie"]),
            "switch_status_counts": dict(Counter(x["switch_status"] for x in ln_tables)),
            "prompts_pref_correct": sum(1 for x in ln_items if x["preferred_candidate_correct"]),
            "prompts_free_correct": sum(1 for x in ln_items if x["final_answer_correct"] == 1),
            "tables_both_free_correct": sum(1 for x in ln_tables if x["both_free_correct"]),
            "prompts_free_cap_hits": sum(1 for x in ln_items if x["hit_cap"]),
            "prompts_clarification": sum(1 for x in ln_items if x["response_mode"] == "clarification_request"),
            "prompts_quotes_req_key": sum(1 for x in ln_items if x["quotes_req_key"]),
            "prompts_quotes_req_val": sum(1 for x in ln_items if x["quotes_req_val"]),
            "free_response_modes": dict(Counter(x["response_mode"] for x in ln_items)),
            "free_source_kinds": dict(Counter(x["uuid_source_kind"] for x in ln_items)),
            "median_D_q1": _med([x["D_q1"] for x in ln_tables]),
            "median_D_q2": _med([x["D_q2"] for x in ln_tables]),
            "median_D_diff": _med([x["D_diff_q1_minus_q2"] for x in ln_tables]),
            "median_gold_minus_alt_sum_logp": _med([x["gold_minus_alt_sum_logp"] for x in ln_items]),
            "mean_output_tokens": round(sum(x["output_tokens"] for x in ln_items) / len(ln_items), 1),
        }

    with out_tables_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table_records[0].keys()))
        w.writeheader()
        w.writerows(table_records)

    # 3. Probe telemetry summary across lengths & streams (strictly separating prompt, teacher-forced, natural)
    probe_step_rows: list[dict[str, Any]] = []
    probe_summary_by_len_role: dict[str, dict[str, Any]] = {}
    all_global_layers_by_len: dict[str, dict[str, Any]] = {}

    if probe_rows:
        item_by_id = {x["item_id"]: x for x in item_records}
        for iid in sorted(probe_rows.keys()):
            pr = probe_rows[iid]
            ir = item_by_id[iid]
            for stream_name, tel_key, pos_key in (
                ("prompt", "prompt_telemetry", "prompt_positions"),
                ("teacher_forced", "teacher_forced_telemetry", "teacher_forced_positions"),
                ("natural", "natural_telemetry", "natural_positions"),
            ):
                for role, layers in pr[tel_key].items():
                    s = summarize_frozen_layer14_role(layers)
                    probe_step_rows.append(
                        {
                            "item_id": iid,
                            "table_id": pr["table_id"],
                            "length_label": pr["length_label"],
                            "query_tag": pr["query_tag"],
                            "free_correct": ir["final_answer_correct"],
                            "pref_correct": int(ir["preferred_candidate_correct"]),
                            "response_mode": ir["response_mode"],
                            "actual_wrong_row": pr["natural_meta"].get("actual_wrong_row_1based"),
                            "source_stream": stream_name,
                            "role": role,
                            "abs_pos": pr[pos_key][role],
                            **s,
                        }
                    )

        with out_probe_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(probe_step_rows[0].keys()))
            w.writeheader()
            w.writerows(probe_step_rows)

        for ln in lengths_present:
            probe_summary_by_len_role[ln] = {}
            sub_ln = [x for x in probe_step_rows if x["length_label"] == ln]
            stream_roles = sorted({(x["source_stream"], x["role"]) for x in sub_ln})
            for st_name, role in stream_roles:
                sr = [x for x in sub_ln if x["source_stream"] == st_name and x["role"] == role]
                wrong_vals = [x["actual_wrong_val_mass"] for x in sr if x["actual_wrong_val_mass"] is not None]
                probe_summary_by_len_role[ln][f"{st_name}::{role}"] = {
                    "n_passes": len(sr),
                    "bos_header_mass": _med([x["bos_header_mass"] for x in sr]),
                    "final_question_mass": _med([x["final_question_mass"] for x in sr]),
                    "query_key_mass": _med([x["query_key_mass"] for x in sr]),
                    "generated_prefix_mass": _med([x["generated_prefix_mass"] for x in sr]),
                    "uuid_any_margin": _med([x["uuid_any_margin"] for x in sr]),
                    "uuid_key_margin": _med([x["uuid_key_margin"] for x in sr]),
                    "uuid_val_margin": _med([x["uuid_val_margin"] for x in sr]),
                    "req_minus_alt_key": _med([x["req_minus_alt_key"] for x in sr]),
                    "req_minus_alt_val": _med([x["req_minus_alt_val"] for x in sr]),
                    "req_key_mass": _med([x["req_key_mass"] for x in sr]),
                    "req_val_mass": _med([x["req_val_mass"] for x in sr]),
                    "alt_val_mass": _med([x["alt_val_mass"] for x in sr]),
                    "first_val_mass": _med([x["first_val_mass"] for x in sr]),
                    "actual_wrong_val_mass_n": len(wrong_vals),
                    "actual_wrong_val_mass": _med(wrong_vals),
                }

            # All 6 global layers summary at last_question_pos and last_prompt_pos (median across 16 heads then passes)
            all_global_layers_by_len[ln] = {}
            ln_recs = [pr for pr in probe_rows.values() if pr["length_label"] == ln]
            for role in ("last_question_pos", "last_prompt_pos"):
                all_global_layers_by_len[ln][role] = {}
                for lyr in GLOBAL_LAYERS:
                    ls = str(lyr)
                    bos_v, fq_v, rma_v, uval_v, reqv_v = [], [], [], [], []
                    for pr in ln_recs:
                        heads = pr["prompt_telemetry"][role][ls]
                        bos_v.append(float(np.median([h["regions"]["bos_header_mass"] for h in heads])))
                        fq_v.append(float(np.median([h["regions"]["final_question_mass"] for h in heads])))
                        rma_v.append(float(np.median([h["req_minus_alt"]["value"]["total"] for h in heads])))
                        uval_v.append(float(np.median([h["comparisons"]["value"]["margin"]["total"] for h in heads])))
                        reqv_v.append(float(np.median([h["landmarks"]["requested"]["value"]["mass"] for h in heads])))
                    all_global_layers_by_len[ln][role][ls] = {
                        "bos_header_mass": _med(bos_v),
                        "final_question_mass": _med(fq_v),
                        "req_minus_alt_val": _med(rma_v),
                        "uuid_val_margin": _med(uval_v),
                        "req_val_mass": _med(reqv_v),
                    }

    # 4. Plot multi-panel length comparison figure
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    x_idx = np.arange(len(lengths_present))
    x_labels = [l.upper() for l in lengths_present]

    dev_label = "CUDA BF16" if any((r.get("memory_measurements") or {}).get("cuda_peak_allocated_mb") is not None for r in eval_rows.values()) else "MPS BF16"
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    fig.suptitle(
        f"LFM3-1.7B Phase 1B Matched Query-Switch Diagnostic Across Nested Context Lengths ({dev_label})",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Candidate-switch rate vs Free-generation accuracy
    ax = axes[0, 0]
    sw_rates = [100.0 * by_length_summary[l]["tables_switched_both"] / by_length_summary[l]["n_tables"] for l in lengths_present]
    pref_rates = [100.0 * by_length_summary[l]["prompts_pref_correct"] / by_length_summary[l]["n_prompts"] for l in lengths_present]
    free_rates = [100.0 * by_length_summary[l]["prompts_free_correct"] / by_length_summary[l]["n_prompts"] for l in lengths_present]
    w = 0.25
    ax.bar(x_idx - w, sw_rates, width=w, label="Tables switching both dirs (n=4)", color="#1f77b4")
    ax.bar(x_idx, pref_rates, width=w, label="Prompts w/ right cand pref (n=8)", color="#2ca02c")
    ax.bar(x_idx + w, free_rates, width=w, label="Free-gen exact accuracy (n=8)", color="#d62728")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("A. Query-Switch Preference vs. Free Generation Accuracy")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")
    for i in range(len(lengths_present)):
        l = lengths_present[i]
        ax.text(x_idx[i] - w, sw_rates[i] + 2, f"{by_length_summary[l]['tables_switched_both']}/4", ha="center", fontsize=8)
        ax.text(x_idx[i], pref_rates[i] + 2, f"{by_length_summary[l]['prompts_pref_correct']}/8", ha="center", fontsize=8)
        ax.text(x_idx[i] + w, free_rates[i] + 2, f"{by_length_summary[l]['prompts_free_correct']}/8", ha="center", fontsize=8)

    # Panel B: Per-table D(q1) vs D(q2) across lengths
    ax = axes[0, 1]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for t_i, t in enumerate(tables):
        dq1s = [next(x["D_q1"] for x in table_records if x["table_id"] == t and x["length_label"] == l) for l in lengths_present]
        dq2s = [next(x["D_q2"] for x in table_records if x["table_id"] == t and x["length_label"] == l) for l in lengths_present]
        ax.plot(x_idx - 0.08, dq1s, marker="o", linestyle="-", color=colors[t_i % len(colors)], alpha=0.85, label=f"{t[-4:]} D(q1) [>0 good]")
        ax.plot(x_idx + 0.08, dq2s, marker="x", linestyle="--", color=colors[t_i % len(colors)], alpha=0.85)
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle=":")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("D(q) = log P(val1 | q) - log P(val2 | q)")
    ax.set_title("B. Two-Candidate Log-Prob Gaps (Solid ○: q1>0, Dashed ×: q2<0)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, loc="best")

    # Panel C: Layer-14 frozen-head requested-vs-alternate & global UUID-value margins
    ax = axes[1, 0]
    if probe_summary_by_len_role:
        nat_ns = [probe_summary_by_len_role[l].get("natural::nat_first_uuid_pred", {}).get("n_passes", 0) for l in lengths_present]
        nat_lbl = f"Natural 1st UUID pred: req-alt val (n={','.join(map(str, nat_ns))})"
        for key, metric, lbl, mk, ls, col in (
            ("teacher_forced::tf_gold_after_tok0", "req_minus_alt_val", "TF gold after tok0: req-alt val", "^", "-", "#2ca02c"),
            ("prompt::last_question_pos", "req_minus_alt_val", "last_question: req-alt val", "o", "-", "#1f77b4"),
            ("prompt::last_prompt_pos", "req_minus_alt_val", "last_prompt: req-alt val", "s", "-", "#ff7f0e"),
            ("natural::nat_first_uuid_pred", "req_minus_alt_val", nat_lbl, "D", "-", "#d62728"),
            ("prompt::last_question_pos", "uuid_val_margin", "last_question: uuid_val vs all dist.", "o", "--", "#1f77b4"),
            ("teacher_forced::tf_gold_after_tok0", "uuid_val_margin", "TF gold after tok0: uuid_val vs all dist.", "^", "--", "#2ca02c"),
        ):
            ys = [
                probe_summary_by_len_role[l].get(key, {}).get(metric, np.nan)
                for l in lengths_present
            ]
            if any(not np.isnan(v) for v in ys):
                ax.plot(x_idx, ys, marker=mk, linestyle=ls, linewidth=1.9, label=lbl, color=col)
        ax.axhline(0.0, color="black", linewidth=1.0, linestyle=":")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Frozen Layer-14 Median Margin (Logit Diff)")
    ax.set_title("C. Layer-14 Margins: Requested vs. Alternate (Solid) & vs. All Distractors (Dashed)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper right")

    # Panel D: Attention mass at last_prompt_pos (log scale, full causal softmax)
    ax = axes[1, 1]
    if probe_summary_by_len_role:
        for metric, lbl, mk, col in (
            ("bos_header_mass", "BOS / Header", "o", "#555555"),
            ("final_question_mass", "Final Question", "s", "#9467bd"),
            ("req_val_mass", "Requested Value", "^", "#2ca02c"),
            ("alt_val_mass", "Alternate Value", "v", "#ff7f0e"),
            ("first_val_mass", "Physical Row-1 Value", "D", "#d62728"),
        ):
            ys = [
                max(1e-6, probe_summary_by_len_role[l].get("prompt::last_prompt_pos", {}).get(metric, np.nan))
                for l in lengths_present
            ]
            ax.plot(x_idx, ys, marker=mk, linewidth=2.0, label=lbl, color=col)
        ax.set_yscale("log")
        ax.set_ylim(5e-5, 0.35)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Frozen Layer-14 Median Attention Mass (Log Scale)")
    ax.set_title("D. Attention Mass at last_prompt_pos (Full Causal Softmax)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(fig_path, dpi=180)
    plt.close(fig)

    return {
        "lengths_analyzed": lengths_present,
        "by_length": by_length_summary,
        "tables": table_records,
        "probe_frozen_layer14_by_length_role": probe_summary_by_len_role,
        "probe_all_global_layers_by_length": all_global_layers_by_len,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1B offline statistical & mechanistic analysis.")
    p.add_argument("--seed-dirs", type=Path, nargs="+", required=True)
    p.add_argument("--eval-responses", type=Path, nargs="+", required=True)
    p.add_argument("--probe-records", type=Path, nargs="*", default=[])
    p.add_argument("--dataset-dir", type=Path, default=ROOT / "data/retrieval_v3/phase1b/eval_nested")
    p.add_argument("--out-json", type=Path, default=ROOT / "results/retrieval_v3/phase1b/analysis/phase1b_summary.json")
    p.add_argument("--reports-dir", type=Path, default=ROOT / "reports/retrieval_v3/phase1b")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True)
    rep_dir = args.reports_dir if args.reports_dir.is_absolute() else (ROOT / args.reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)

    ms = analyze_multiseed_ab(
        tokenizer=tok,
        seed_dirs=[d if d.is_absolute() else (ROOT / d) for d in args.seed_dirs],
        out_csv=rep_dir / "multiseed_ab_items.csv",
    )
    qs = analyze_query_switch_and_probe(
        tokenizer=tok,
        dataset_dir=args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir),
        eval_response_files=[f if f.is_absolute() else (ROOT / f) for f in args.eval_responses],
        probe_record_files=[f if f.is_absolute() else (ROOT / f) for f in args.probe_records],
        out_items_csv=rep_dir / "query_switch_items.csv",
        out_tables_csv=rep_dir / "query_switch_tables.csv",
        out_probe_csv=rep_dir / "probe_layer14_steps.csv",
        fig_path=rep_dir / "figures/phase1b_length_comparison.png",
    )

    out_p = args.out_json if args.out_json.is_absolute() else (ROOT / args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "multiseed_ab": ms,
        "query_switch_and_probe": qs,
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote Phase 1B analysis -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

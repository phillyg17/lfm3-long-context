#!/usr/bin/env python3
"""
Phase 2C-1 Offline Grading, Contemporaneous Paired Contrasts, Six-Layer Summary,
Predeclared Ordered Decision Rule, CSV/JSON Export, & 4-Panel Figure (`phase2c_plan.md`).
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
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_retrieval_v3_phase1 as p1_an  # noqa: E402
from analyze_retrieval_v3_phase2a import _whole_table_bootstrap_diff  # noqa: E402
from lfm3_lc.phase2b import evaluate_phase2b_table_prefixes, load_phase2b_dataset  # noqa: E402
from lfm3_lc.phase2b1 import grade_phase2b1_item_offline  # noqa: E402
from lfm3_lc.phase2c import (  # noqa: E402
    PHASE2C1_STAGE1_CONDITIONS,
    PHASE2C1_STAGE2_CELLS,
    build_phase2c1_schedule,
    compare_phase2c_with_phase2b1_layer14,
    evaluate_phase2c1_decision,
)
from lfm3_lc.provenance import sha256_file  # noqa: E402
from lfm3_lc.runner import GLOBAL_LAYERS  # noqa: E402
from run_retrieval_v3_phase2c1_eval import (  # noqa: E402
    verify_phase2c1_eval_rows,
    verify_phase2c1_probe_rows,
)


def _paired_cell_contrast(
    scored_by_tcaq: dict[tuple[str, str, str, str], dict[str, Any]],
    tables: list[str],
    hi_cell: tuple[str, str],
    lo_cell: tuple[str, str],
) -> dict[str, Any]:
    hi_c, hi_a = hi_cell
    lo_c, lo_a = lo_cell
    hi_sum = lo_sum = wins = losses = both1 = both0 = 0
    t_imp = t_reg = t_tie = 0
    table_deltas = []
    per_table = {}
    for t in tables:
        th = sum(scored_by_tcaq[(t, hi_c, hi_a, q)]["final_answer_correct"] for q in ("q1", "q2"))
        tl = sum(scored_by_tcaq[(t, lo_c, lo_a, q)]["final_answer_correct"] for q in ("q1", "q2"))
        table_deltas.append((th - tl) / 2.0)
        if th > tl:
            t_imp += 1
        elif th < tl:
            t_reg += 1
        else:
            t_tie += 1
        per_table[t] = {"hi": th, "lo": tl, "net": th - tl}
        for q in ("q1", "q2"):
            vh = scored_by_tcaq[(t, hi_c, hi_a, q)]["final_answer_correct"]
            vl = scored_by_tcaq[(t, lo_c, lo_a, q)]["final_answer_correct"]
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
        "contrast": f"{hi_c}__{hi_a} - {lo_c}__{lo_a}",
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


def analyze_phase2c1_run(
    *,
    data_root: Path,
    run_dir: Path,
    reports_dir: Path,
    out_json: Path,
    phase2b1_probe_jsonl: Path | None = None,
    addendum_path: Path | None = None,
    same_hw_equiv_json: Path | None = None,
) -> dict[str, Any]:
    items, prompts, _ = load_phase2b_dataset(data_root / "dev_64k")
    items_by_id = {it["item_id"]: it for it in items}
    stage1_sched, stage2_sched = build_phase2c1_schedule(items)
    s1_ids = [it["item_id"] for _, grp in stage1_sched for it in grp]
    s2_cells = [c for _, grp in stage2_sched for c in grp]
    s2_ids = [c["cell_id"] for c in s2_cells]
    cells_by_id = {c["cell_id"]: c for c in s2_cells}
    tables = [tid for tid, _ in stage1_sched]

    sum_p = run_dir / "summary.json"
    man_p = run_dir / "run_manifest.json"
    probe_p = run_dir / "raw/six_layer_probe.jsonl"
    resp_p = run_dir / "raw/responses.jsonl"
    cand_p = run_dir / "raw/candidate_scores.jsonl"

    op_sum = p1_an.check_operational_summary_no_scores(sum_p)
    run_man = json.loads(man_p.read_text(encoding="utf-8"))
    if sha256_file(probe_p) != op_sum["six_layer_probe_jsonl_sha256"]:
        raise ValueError("six_layer_probe.jsonl SHA256 mismatch")
    if sha256_file(resp_p) != op_sum["responses_jsonl_sha256"]:
        raise ValueError("responses.jsonl SHA256 mismatch")
    if sha256_file(cand_p) != op_sum["candidate_scores_jsonl_sha256"]:
        raise ValueError("candidate_scores.jsonl SHA256 mismatch")

    mask_sha_by_cell = {cid: run_man["mask_summary"][cid]["mask_sha256"] for cid in s2_ids}
    # Verify q1/q2 mask equality from saved run manifest
    for tid in tables:
        for cond, arm in PHASE2C1_STAGE2_CELLS:
            if mask_sha_by_cell[f"{tid}_{cond}_q1__{arm}"] != mask_sha_by_cell[f"{tid}_{cond}_q2__{arm}"]:
                raise ValueError(f"Saved q1/q2 mask_sha256 mismatch on ({tid}, {cond}, {arm})")

    probe_rows = [json.loads(l) for l in probe_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    gen_rows = [json.loads(l) for l in resp_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    cand_rows = [json.loads(l) for l in cand_p.read_text(encoding="utf-8").splitlines() if l.strip()]

    s1_bsha = op_sum.get("stage1_binding_sha256") or op_sum["binding_sha256"]
    s2_bsha = op_sum.get("stage2_binding_sha256") or op_sum["binding_sha256"]

    verify_phase2c1_probe_rows(
        probe_rows=probe_rows,
        items_by_id=items_by_id,
        expected_schedule_ids=s1_ids,
        expected_binding_sha=s1_bsha,
        expected_device=op_sum["binding"]["device"],
    )
    verify_phase2c1_eval_rows(
        gen_rows=gen_rows,
        cand_rows=cand_rows,
        cells_by_id=cells_by_id,
        expected_cell_ids=s2_ids,
        expected_mask_sha_by_cell=mask_sha_by_cell,
        expected_binding_sha=s2_bsha,
        expected_device=op_sum["binding"]["device"],
        expected_cap=int(op_sum["binding"]["max_new_tokens"]),
    )

    cand_by_cid = {r["cell_id"]: r for r in cand_rows}
    scored_rows: list[dict[str, Any]] = []
    cell_rank = {pair: idx for idx, pair in enumerate(PHASE2C1_STAGE2_CELLS)}

    for r in sorted(gen_rows, key=lambda x: (x["table_index"], cell_rank[(x["condition"], x["arm"])], x["query_tag"])):
        cid = r["cell_id"]
        iid = r["item_id"]
        it = items_by_id[iid]
        rc = cand_by_cid[cid]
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
                "cell_id": cid,
                "item_id": iid,
                "table_id": it["table_id"],
                "table_index": int(it["table_index"]),
                "condition": it["condition"],
                "arm": r["arm"],
                "query_tag": it["query_tag"],
                "input_tokens": int(r["input_tokens"]),
                "n_masked_lines": int(r["n_masked_lines"]),
                "n_masked_tokens": int(r["n_masked_tokens"]),
                "mask_sha256": r["mask_sha256"],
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

    scored_by_tcaq = {(r["table_id"], r["condition"], r["arm"], r["query_tag"]): r for r in scored_rows}

    table_rows: list[dict[str, Any]] = []
    for cond, arm in PHASE2C1_STAGE2_CELLS:
        for t in tables:
            r1 = scored_by_tcaq[(t, cond, arm, "q1")]
            r2 = scored_by_tcaq[(t, cond, arm, "q2")]
            c1 = cand_by_cid[r1["cell_id"]]
            c2 = cand_by_cid[r2["cell_id"]]
            psw = evaluate_phase2b_table_prefixes(
                q1_v1_logps=c1["v1"]["token_logps"],
                q1_v2_logps=c1["v2"]["token_logps"],
                q2_v1_logps=c2["v1"]["token_logps"],
                q2_v2_logps=c2["v2"]["token_logps"],
            )
            table_rows.append(
                {
                    "table_id": t,
                    "condition": cond,
                    "arm": arm,
                    "cell_key": f"{cond}__{arm}",
                    "n_masked_lines": r1["n_masked_lines"],
                    "free_q1": r1["final_answer_correct"],
                    "free_q2": r2["final_answer_correct"],
                    "free_sum": r1["final_answer_correct"] + r2["final_answer_correct"],
                    "free_both": int(r1["final_answer_correct"] == 1 and r2["final_answer_correct"] == 1),
                    "caps": int(r1["hit_cap"]) + int(r2["hit_cap"]),
                    "k1_switch": int(psw["k1"]["switched_both_directions"]),
                    "k1_tie": int(psw["k1"]["has_tie"]),
                    "k1_D_diff": psw["k1"]["D_diff_q1_minus_q2"],
                    "k2_switch": int(psw["k2"]["switched_both_directions"]),
                    "k2_tie": int(psw["k2"]["has_tie"]),
                    "k2_D_diff": psw["k2"]["D_diff_q1_minus_q2"],
                    "k5_switch": int(psw["k5"]["switched_both_directions"]),
                    "k5_tie": int(psw["k5"]["has_tie"]),
                    "k5_D_diff": psw["k5"]["D_diff_q1_minus_q2"],
                    "all_switch": int(psw["all"]["switched_both_directions"]),
                    "all_tie": int(psw["all"]["has_tie"]),
                    "all_D_diff": psw["all"]["D_diff_q1_minus_q2"],
                    "mean_out_tokens": round(0.5 * (r1["output_tokens"] + r2["output_tokens"]), 1),
                    "mean_gen_s": round(0.5 * (r1["gen_seconds"] + r2["gen_seconds"]), 2),
                }
            )

    by_cell: dict[str, dict[str, Any]] = {}
    for cond, arm in PHASE2C1_STAGE2_CELLS:
        ckey = f"{cond}__{arm}"
        sub = [r for r in scored_rows if r["condition"] == cond and r["arm"] == arm]
        tsub = [r for r in table_rows if r["cell_key"] == ckey]
        prefix_sum = {}
        for k_lbl in ("k1", "k2", "k5", "all"):
            diffs = [r[f"{k_lbl}_D_diff"] for r in tsub]
            prefix_sum[k_lbl] = {
                "prompts_correct_pref": sum(r[f"pref_correct_{k_lbl}"] for r in sub),
                "prompts_tie": sum(r[f"pref_tie_{k_lbl}"] for r in sub),
                "tables_switched_both": sum(r[f"{k_lbl}_switch"] for r in tsub),
                "tables_with_tie": sum(r[f"{k_lbl}_tie"] for r in tsub),
                "median_table_D_diff": round(statistics.median(diffs), 4),
                "mean_table_D_diff": round(statistics.mean(diffs), 4),
            }
        by_cell[ckey] = {
            "condition": cond,
            "arm": arm,
            "n_items": len(sub),
            "n_masked_lines": sub[0]["n_masked_lines"],
            "free_correct": sum(r["final_answer_correct"] for r in sub),
            "free_rate_pct": round(100.0 * sum(r["final_answer_correct"] for r in sub) / len(sub), 2),
            "free_both_tables": sum(r["free_both"] for r in tsub),
            "cap_hits": sum(1 for r in sub if r["hit_cap"]),
            "structured_nonhex_copy_errors": sum(1 for r in sub if r["structured_nonhex_copy_error"]),
            "first_value_errors": sum(1 for r in sub if r["first_value_error"]),
            "alternate_value_errors": sum(1 for r in sub if r["alternate_value_error"]),
            "key_echo_errors": sum(1 for r in sub if r["key_echo_error"]),
            "gold_mention_then_explicit_wrong": sum(1 for r in sub if r["gold_mention_then_explicit_wrong"]),
            "gold_mention_then_cap": sum(1 for r in sub if r["gold_mention_then_cap"]),
            "gold_mention_then_absent_final": sum(1 for r in sub if r["gold_mention_then_absent_final"]),
            "response_modes": dict(Counter(r["response_mode"] for r in sub)),
            "source_kinds": dict(Counter(r["source_kind"] for r in sub)),
            "mean_output_tokens": round(statistics.mean(r["output_tokens"] for r in sub), 1),
            "median_output_tokens": round(statistics.median(r["output_tokens"] for r in sub), 1),
            "mean_gen_seconds": round(statistics.mean(r["gen_seconds"] for r in sub), 2),
            "mean_cand_seconds": round(statistics.mean(r["cand_seconds"] for r in sub), 2),
            "prefix_gaps": prefix_sum,
        }

    contrasts = {
        "primary_mid1118_mask_all_minus_base": _paired_cell_contrast(
            scored_by_tcaq, tables, ("mid_1118", "mask_all_1118"), ("mid_1118", "baseline_unhooked")
        ),
        "secondary_structured_mask_all_minus_base": _paired_cell_contrast(
            scored_by_tcaq, tables, ("mid_structured", "mask_all_1118"), ("mid_structured", "baseline_unhooked")
        ),
        "secondary_mid1118_mask558_minus_base": _paired_cell_contrast(
            scored_by_tcaq, tables, ("mid_1118", "mask_558_keep_560"), ("mid_1118", "baseline_unhooked")
        ),
        "secondary_mid1118_mask_all_minus_mask558": _paired_cell_contrast(
            scored_by_tcaq, tables, ("mid_1118", "mask_all_1118"), ("mid_1118", "mask_558_keep_560")
        ),
    }

    # Historical Phase 2B.1 Layer-14 cross-run verification:
    # Always evaluate the original unamended same-GPU gate; when an owner-authorized cross-GPU
    # reconciliation addendum is bound to Stage 2, ALSO evaluate and report the retrospective
    # cross-GPU reconciliation criteria alongside the preserved original gate outcome.
    orig_invalid_reasons: list[str] = []
    amended_invalid_reasons: list[str] = []
    hist_l14_check: dict[str, Any] | None = None
    hist_l14_amended: dict[str, Any] | None = None
    if phase2b1_probe_jsonl is not None:
        if not phase2b1_probe_jsonl.is_file():
            msg = f"Missing Phase 2B.1 historical Layer-14 probe file: {phase2b1_probe_jsonl}"
            orig_invalid_reasons.append(msg)
            amended_invalid_reasons.append(msg)
        else:
            p2b1_rows = [json.loads(l) for l in phase2b1_probe_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
            hist_l14_check = compare_phase2c_with_phase2b1_layer14(
                phase2c_probe_rows=probe_rows, phase2b1_probe_rows=p2b1_rows
            )
            if not hist_l14_check["passed"]:
                orig_invalid_reasons.append(
                    f"Original same-GPU Layer-14 gate failed: matched={hist_l14_check['n_matched']}/32, "
                    f"mass_diff={hist_l14_check['max_per_head_mass_diff']}, "
                    f"margin_diff={hist_l14_check['max_per_head_margin_diff']}, "
                    f"rank_mismatches={hist_l14_check['target_token_rank_mismatches']}"
                )
                if addendum_path is None:
                    amended_invalid_reasons.extend(orig_invalid_reasons)
                else:
                    if not addendum_path.is_file():
                        amended_invalid_reasons.append(f"Missing addendum file: {addendum_path}")
                    else:
                        add_sha = sha256_file(addendum_path)
                        bound_add_sha = (op_sum.get("binding") or {}).get("addendum_sha256")
                        if bound_add_sha != add_sha:
                            amended_invalid_reasons.append(
                                f"Stage-2 bound addendum_sha256 mismatch: {bound_add_sha} != {add_sha}"
                            )
                        # Verify reproducible same-hardware A10 probe equivalence receipt
                        same_hw_ok = False
                        same_hw_doc = None
                        if same_hw_equiv_json is not None and same_hw_equiv_json.is_file():
                            same_hw_doc = json.loads(same_hw_equiv_json.read_text(encoding="utf-8"))
                            same_hw_ok = bool(same_hw_doc.get("passed") and same_hw_doc.get("max_abs_diff") == 0.0)
                        if not same_hw_ok:
                            amended_invalid_reasons.append("Missing or failed same-hardware A10 probe equivalence receipt")

                        # Independently compute retrospective cross-GPU metrics across all 1,024 heads
                        old_by_id = {r["item_id"]: r for r in p2b1_rows}
                        om, nm, oa, na, oc, nc = [], [], [], [], [], []
                        mass_abs = []
                        comp_changes = 0
                        hex_flips = 0
                        for nr in probe_rows:
                            orr = old_by_id.get(nr["item_id"])
                            if orr is None:
                                continue
                            for pn, po in (("last_question", "all_heads_last_question"), ("last_prompt", "all_heads_last_prompt")):
                                for nh, oh in zip(nr["by_layer_all_heads"]["14"][pn], orr[po]):
                                    om.append(float(oh["req_val_mass"])); nm.append(float(nh["req_val_mass"]))
                                    oa.append(float(oh["req_minus_alt_val"]["total"])); na.append(float(nh["req_minus_alt_val"]["total"]))
                                    oc.append(float(oh["req_minus_max_comp_val"]["total"])); nc.append(float(nh["req_minus_max_comp_val"]["total"]))
                                    mass_abs.append(abs(float(nh["req_val_mass"]) - float(oh["req_val_mass"])))
                                    if int(nh["req_minus_max_comp_val"]["competitor_record_index"]) != int(oh["req_minus_max_comp_val"]["competitor_record_index"]):
                                        comp_changes += 1
                                        if bool(nh["req_minus_max_comp_val"]["competitor_is_valid_hex"]) != bool(oh["req_minus_max_comp_val"]["competitor_is_valid_hex"]):
                                            hex_flips += 1
                        r_mass = round(float(np.corrcoef(om, nm)[0, 1]), 6)
                        r_alt = round(float(np.corrcoef(oa, na)[0, 1]), 6)
                        r_comp = round(float(np.corrcoef(oc, nc)[0, 1]), 6)
                        med_mass_d = round(statistics.median(mass_abs), 8)
                        rec_ok = bool(
                            hist_l14_check["n_matched"] == len(probe_rows)
                            and not hist_l14_check["missing_ids"]
                            and not hist_l14_check["meta_mismatches"]
                            and same_hw_ok
                            and r_mass >= 0.999
                            and r_alt >= 0.999
                            and r_comp >= 0.999
                            and med_mass_d <= 1e-4
                            and hex_flips == 0
                            and bound_add_sha == add_sha
                        )
                        if not rec_ok:
                            amended_invalid_reasons.append("Retrospective cross-GPU Layer-14 reconciliation criteria not met")
                        hist_l14_amended = {
                            "criteria_type": "retrospective_cross_gpu_reconciliation",
                            "addendum_path": addendum_path.name,
                            "addendum_sha256": add_sha,
                            "original_same_gpu_gate_passed": False,
                            "same_hardware_a10_equiv_passed": same_hw_ok,
                            "same_hardware_a10_equiv_sha256": sha256_file(same_hw_equiv_json) if (same_hw_equiv_json and same_hw_equiv_json.is_file()) else None,
                            "n_matched": hist_l14_check["n_matched"],
                            "pearson_r_req_val_mass": r_mass,
                            "pearson_r_req_minus_alt": r_alt,
                            "pearson_r_req_minus_max_comp": r_comp,
                            "median_abs_req_val_mass_diff": med_mass_d,
                            "target_token_rank_mismatches": hist_l14_check["target_token_rank_mismatches"],
                            "competitor_record_changes": comp_changes,
                            "competitor_hex_validity_changes": hex_flips,
                            "passed": rec_ok,
                        }

    decision_original_gate = evaluate_phase2c1_decision(
        valid_and_complete=(len(orig_invalid_reasons) == 0),
        invalid_reasons=orig_invalid_reasons,
        mid1118_net_gain=contrasts["primary_mid1118_mask_all_minus_base"]["net_gain"],
        mid1118_tables_improved=contrasts["primary_mid1118_mask_all_minus_base"]["tables_improved"],
        mid1118_mask_k1_switches=by_cell["mid_1118__mask_all_1118"]["prefix_gaps"]["k1"]["tables_switched_both"],
        structured_net_gain=contrasts["secondary_structured_mask_all_minus_base"]["net_gain"],
        structured_tables_improved=contrasts["secondary_structured_mask_all_minus_base"]["tables_improved"],
        structured_mask_k1_switches=by_cell["mid_structured__mask_all_1118"]["prefix_gaps"]["k1"]["tables_switched_both"],
    )
    decision = evaluate_phase2c1_decision(
        valid_and_complete=(len(amended_invalid_reasons) == 0),
        invalid_reasons=amended_invalid_reasons,
        mid1118_net_gain=contrasts["primary_mid1118_mask_all_minus_base"]["net_gain"],
        mid1118_tables_improved=contrasts["primary_mid1118_mask_all_minus_base"]["tables_improved"],
        mid1118_mask_k1_switches=by_cell["mid_1118__mask_all_1118"]["prefix_gaps"]["k1"]["tables_switched_both"],
        structured_net_gain=contrasts["secondary_structured_mask_all_minus_base"]["net_gain"],
        structured_tables_improved=contrasts["secondary_structured_mask_all_minus_base"]["tables_improved"],
        structured_mask_k1_switches=by_cell["mid_structured__mask_all_1118"]["prefix_gaps"]["k1"]["tables_switched_both"],
    )

    # --- Stage 1 Six-Layer Observational Aggregation (all 16 heads declared + historical 6 L14 separate) ---
    six_layer_flat: list[dict[str, Any]] = []
    for pr in sorted(
        probe_rows,
        key=lambda x: (x["table_index"], PHASE2C1_STAGE1_CONDITIONS.index(x["condition"]), x["query_tag"]),
    ):
        for l_idx in GLOBAL_LAYERS:
            ls = pr["by_layer_summary"][str(l_idx)]
            lq = ls["last_question"]
            lp = ls["last_prompt"]
            row_l = {
                "item_id": pr["item_id"],
                "table_id": pr["table_id"],
                "condition": pr["condition"],
                "query_tag": pr["query_tag"],
                "layer": int(l_idx),
                "n_records": int(pr["n_records"]),
                "lq_all16_req_val_mass": lq["req_val_mass"],
                "lq_all16_req_minus_alt": lq["req_minus_alt_val_total"],
                "lq_all16_req_minus_maxc": lq["req_minus_max_comp_val_total"],
                "lq_all16_token_rank": lq["median_target_token_rank_all_vals"],
                "lq_all16_gate_med": lq["gate_val_median"],
                "lp_all16_req_val_mass": lp["req_val_mass"],
                "lp_all16_comp_pool": lp["comp_val_pool_mass"],
                "lp_all16_bos_mass": lp["bos_header_mass"],
                "lp_all16_req_minus_alt": lp["req_minus_alt_val_total"],
                "lp_all16_req_minus_maxc": lp["req_minus_max_comp_val_total"],
                "lp_all16_token_rank": lp["median_target_token_rank_all_vals"],
                "lp_all16_gate_med": lp["gate_val_median"],
                "lp_hist6_l14_req_val_mass": (lp.get("historical_l14_six_heads") or {}).get("req_val_mass"),
                "lp_hist6_l14_req_minus_alt": (lp.get("historical_l14_six_heads") or {}).get("req_minus_alt_val_total"),
                "lp_hist6_l14_req_minus_maxc": (lp.get("historical_l14_six_heads") or {}).get("req_minus_max_comp_val_total"),
                "lp_hist6_l14_gate_med": (lp.get("historical_l14_six_heads") or {}).get("gate_val_median"),
            }
            six_layer_flat.append(row_l)

    six_layer_by_cl: dict[str, dict[str, Any]] = {}
    for cond in PHASE2C1_STAGE1_CONDITIONS:
        six_layer_by_cl[cond] = {}
        for l_idx in GLOBAL_LAYERS:
            sub = [r for r in six_layer_flat if r["condition"] == cond and r["layer"] == l_idx]
            entry: dict[str, Any] = {
                "lq_all16_med_req_val_mass": round(statistics.median(r["lq_all16_req_val_mass"] for r in sub), 6),
                "lq_all16_med_req_minus_alt": round(statistics.median(r["lq_all16_req_minus_alt"] for r in sub), 4),
                "lq_all16_med_req_minus_maxc": round(statistics.median(r["lq_all16_req_minus_maxc"] for r in sub), 4),
                "lq_all16_med_gate": round(statistics.median(r["lq_all16_gate_med"] for r in sub), 4),
                "lp_all16_med_req_val_mass": round(statistics.median(r["lp_all16_req_val_mass"] for r in sub), 6),
                "lp_all16_med_comp_pool": round(statistics.median(r["lp_all16_comp_pool"] for r in sub), 5),
                "lp_all16_med_bos_mass": round(statistics.median(r["lp_all16_bos_mass"] for r in sub), 5),
                "lp_all16_med_req_minus_alt": round(statistics.median(r["lp_all16_req_minus_alt"] for r in sub), 4),
                "lp_all16_pos_req_minus_alt": sum(1 for r in sub if r["lp_all16_req_minus_alt"] > 0),
                "lp_all16_med_req_minus_maxc": round(statistics.median(r["lp_all16_req_minus_maxc"] for r in sub), 4),
                "lp_all16_med_token_rank": round(statistics.median(r["lp_all16_token_rank"] for r in sub), 2),
                "lp_all16_med_gate": round(statistics.median(r["lp_all16_gate_med"] for r in sub), 4),
            }
            if l_idx == 14 and all(r["lp_hist6_l14_req_minus_alt"] is not None for r in sub):
                entry["lp_hist6_l14_med_req_val_mass"] = round(
                    statistics.median(r["lp_hist6_l14_req_val_mass"] for r in sub), 6
                )
                entry["lp_hist6_l14_med_req_minus_alt"] = round(
                    statistics.median(r["lp_hist6_l14_req_minus_alt"] for r in sub), 4
                )
                entry["lp_hist6_l14_med_req_minus_maxc"] = round(
                    statistics.median(r["lp_hist6_l14_req_minus_maxc"] for r in sub), 4
                )
                entry["lp_hist6_l14_med_gate"] = round(
                    statistics.median(r["lp_hist6_l14_gate_med"] for r in sub), 4
                )
            six_layer_by_cl[cond][str(l_idx)] = entry

    # Save CSVs
    reports_dir.mkdir(parents=True, exist_ok=True)
    items_csv = reports_dir / "phase2c1_items.csv"
    tables_csv = reports_dir / "phase2c1_tables.csv"
    layers_csv = reports_dir / "phase2c1_six_layers.csv"
    for p_csv, rows_data in (
        (items_csv, scored_rows),
        (tables_csv, table_rows),
        (layers_csv, six_layer_flat),
    ):
        with p_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_data[0].keys()))
            w.writeheader()
            w.writerows(rows_data)

    # Render clean 4-panel figure (2x2) with guaranteed non-overlapping legends
    fig_p = reports_dir / "figures/phase2c1_oracle_and_six_layers.png"
    fig_p.parent.mkdir(parents=True, exist_ok=True)
    fig, axes_2d = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=180)
    axes = [axes_2d[0, 0], axes_2d[0, 1], axes_2d[1, 0], axes_2d[1, 1]]
    fig.suptitle(
        "LFM3-1.7B Phase 2C-1: Oracle Global-Attention Line Masking & Six-Layer Read-Only Replay (n=4 Tables, 8 Items/Cell)",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Free accuracy vs All-tok preference across the 5 paired Stage-2 cells
    ax = axes[0]
    ckeys = [f"{c}__{a}" for c, a in PHASE2C1_STAGE2_CELLS]
    xlbl = [
        f"mid_1118\nbase\n(c={by_cell[ckeys[0]]['cap_hits']})",
        f"mid_1118\nmask_558\n(c={by_cell[ckeys[2]]['cap_hits']})",
        f"mid_1118\nmask_1118\n(c={by_cell[ckeys[1]]['cap_hits']})",
        f"mid_struct\nbase\n(c={by_cell[ckeys[3]]['cap_hits']})",
        f"mid_struct\nmask_1118\n(c={by_cell[ckeys[4]]['cap_hits']})",
    ]
    # Order bars cleanly: mid_1118 base -> mask_558 -> mask_all_1118 | mid_struct base -> mask_all_1118
    ord_keys = [ckeys[0], ckeys[2], ckeys[1], ckeys[3], ckeys[4]]
    bar_cols = ["#d62728", "#ff7f0e", "#2ca02c", "#9467bd", "#1f77b4"]
    x = np.arange(len(ord_keys))
    w = 0.35
    fr = [by_cell[k]["free_rate_pct"] for k in ord_keys]
    k1_sw = [100.0 * by_cell[k]["prefix_gaps"]["k1"]["tables_switched_both"] / 4.0 for k in ord_keys]
    ax.bar(x - w / 2, fr, width=w, color=bar_cols, edgecolor="black", linewidth=0.5)
    ax.bar(x + w / 2, k1_sw, width=w, color=bar_cols, alpha=0.40, hatch="//", edgecolor="black", linewidth=0.5)
    for i, k in enumerate(ord_keys):
        ax.text(x[i] - w / 2, fr[i] + 2.5, f"{by_cell[k]['free_correct']}/8", ha="center", fontsize=8.0, fontweight="bold")
        ax.text(x[i] + w / 2, k1_sw[i] + 2.5, f"{by_cell[k]['prefix_gaps']['k1']['tables_switched_both']}/4", ha="center", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(xlbl, fontsize=8.0)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Free Accuracy / k=1 Switch Rate (%)")
    ax.set_title("A. Stage-2 Oracle Masking vs. Fresh Baselines (c=caps)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(
        handles=[
            Patch(facecolor="#555555", edgecolor="black", linewidth=0.5, label="Free accuracy (/8)"),
            Patch(facecolor="#555555", alpha=0.40, hatch="//", edgecolor="black", linewidth=0.5, label="k=1 two-way switches (/4)"),
        ],
        fontsize=7.8,
        loc="upper center",
        ncol=2,
        framealpha=0.92,
    )

    # Panel B: Directional candidate separation D_k(q1) - D_k(q2) across k=1,2,5,all
    ax = axes[1]
    k_keys = ["k1", "k2", "k5", "all"]
    k_xs = np.arange(4)
    lbl_map = {
        ckeys[0]: "mid_1118 base",
        ckeys[2]: "mid_1118 mask_558",
        ckeys[1]: "mid_1118 mask_1118",
        ckeys[3]: "mid_struct base",
        ckeys[4]: "mid_struct mask_1118",
    }
    b_styles = ["-", "-", "-", "--", "--"]
    b_markers = ["o", "s", "^", "D", "v"]
    for i, k in enumerate(ord_keys):
        ys = [by_cell[k]["prefix_gaps"][kk]["median_table_D_diff"] for kk in k_keys]
        ax.plot(k_xs, ys, marker=b_markers[i], linestyle=b_styles[i], linewidth=2.0, color=bar_cols[i], label=lbl_map[k])
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xticks(k_xs)
    ax.set_xticklabels(["1 tok", "2 tok", "5 tok", "All tok"], fontsize=8.5)
    ax.set_ylabel("Median Table D_k(q1) − D_k(q2) (nats)")
    ax.set_title("B. Stage-2 Multi-Prefix Candidate Separation")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.6, loc="best")

    # Panel C: Stage-1 All-16-Head LP Req-Alt & Req-MaxComp across the 6 Global Layers
    ax = axes[2]
    lx = np.arange(len(GLOBAL_LAYERS))
    c_cols = {"mid_0": "#2ca02c", "mid_560": "#ff7f0e", "mid_1118": "#d62728", "mid_structured": "#9467bd"}
    c_styles = {"mid_0": "-", "mid_560": "-", "mid_1118": "-", "mid_structured": "--"}
    c_marks = {"mid_0": "o", "mid_560": "s", "mid_1118": "^", "mid_structured": "D"}
    for c in PHASE2C1_STAGE1_CONDITIONS:
        ys_alt = [six_layer_by_cl[c][str(l)]["lp_all16_med_req_minus_alt"] for l in GLOBAL_LAYERS]
        ax.plot(lx, ys_alt, marker=c_marks[c], linestyle=c_styles[c], linewidth=2.0, color=c_cols[c], label=f"{c} (LP req−alt)")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xticks(lx)
    ax.set_xticklabels([f"L{l}" for l in GLOBAL_LAYERS], fontsize=8.5)
    ax.set_ylabel("All-16-Head Median LP Req−Alt Logit Margin")
    ax.set_title("C. Stage-1 Six-Layer LP Req−Alt Margin (All 16 Heads, Obs.)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.6, loc="best")

    # Panel D: Stage-1 All-16-Head LP Gate Value across 6 Global Layers
    ax = axes[3]
    for c in PHASE2C1_STAGE1_CONDITIONS:
        ys_g = [six_layer_by_cl[c][str(l)]["lp_all16_med_gate"] for l in GLOBAL_LAYERS]
        ax.plot(lx, ys_g, marker=c_marks[c], linestyle=c_styles[c], linewidth=2.0, color=c_cols[c], label=f"{c} gate_proj (LP)")
    ax.set_xticks(lx)
    ax.set_xticklabels([f"L{l}" for l in GLOBAL_LAYERS], fontsize=8.5)
    ax.set_ylim(0.0, 1.15)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("All-16-Head Median Sigmoid Gate Value (LP)")
    ax.set_title("D. Stage-1 Six-Layer Sigmoid gate_proj at LP (Obs.)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.6, loc="best", ncol=2, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.015, 1, 0.945])
    plt.savefig(fig_p, dpi=180)
    plt.close(fig)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root),
        "run_dir": str(run_dir),
        "device": op_sum["binding"]["device"],
        "protocol_sha256": op_sum["binding"]["protocol_sha256"],
        "stage1_binding_sha256": s1_bsha,
        "stage2_binding_sha256": s2_bsha,
        "addendum_path": op_sum["binding"].get("addendum_path"),
        "addendum_sha256": op_sum["binding"].get("addendum_sha256"),
        "six_layer_probe_jsonl_sha256": op_sum["six_layer_probe_jsonl_sha256"],
        "responses_jsonl_sha256": op_sum["responses_jsonl_sha256"],
        "candidate_scores_jsonl_sha256": op_sum["candidate_scores_jsonl_sha256"],
        "n_stage1_probes": len(probe_rows),
        "n_stage2_cells": len(scored_rows),
        "by_cell": by_cell,
        "contrasts": contrasts,
        "historical_layer14_join_check": hist_l14_check,
        "historical_layer14_original_gate": hist_l14_check,
        "historical_layer14_amended_reconciliation": hist_l14_amended,
        "decision_under_original_unamended_gate": decision_original_gate,
        "decision": decision,
        "six_layer_observational": {
            "declared_summary": "all_16_heads_median_per_layer",
            "historical_l14_heads_reported_separately": [15, 12, 9, 2, 5, 14],
            "by_condition_and_layer": six_layer_by_cl,
        },
        "artifacts": {
            "items_csv": str(items_csv),
            "tables_csv": str(tables_csv),
            "six_layers_csv": str(layers_csv),
            "figure_png": str(fig_p),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Phase 2C-1 analysis -> {out_json}", flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2C-1 offline analyzer and 4-panel plotter.")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/retrieval_v3/phase2b1")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--reports-dir", type=Path, default=ROOT / "reports/retrieval_v3/phase2c1")
    p.add_argument("--out-json", type=Path, default=ROOT / "results/retrieval_v3/phase2c1/analysis_summary.json")
    p.add_argument(
        "--phase2b1-probe-jsonl",
        type=Path,
        default=ROOT / "results/retrieval_v3/phase2b1/probe_cuda/raw/layer14_probe.jsonl",
    )
    p.add_argument("--addendum", type=Path, default=None)
    p.add_argument("--same-hw-equiv-json", type=Path, default=None)
    p.add_argument("--skip-historical-l14-join", action="store_true")
    args = p.parse_args()

    analyze_phase2c1_run(
        data_root=args.data_root if args.data_root.is_absolute() else (ROOT / args.data_root),
        run_dir=args.run_dir if args.run_dir.is_absolute() else (ROOT / args.run_dir),
        reports_dir=args.reports_dir if args.reports_dir.is_absolute() else (ROOT / args.reports_dir),
        out_json=args.out_json if args.out_json.is_absolute() else (ROOT / args.out_json),
        phase2b1_probe_jsonl=(
            None
            if args.skip_historical_l14_join
            else (
                args.phase2b1_probe_jsonl
                if args.phase2b1_probe_jsonl.is_absolute()
                else (ROOT / args.phase2b1_probe_jsonl)
            )
        ),
        addendum_path=None if args.addendum is None else (args.addendum if args.addendum.is_absolute() else (ROOT / args.addendum)),
        same_hw_equiv_json=(
            None
            if args.same_hw_equiv_json is None
            else (args.same_hw_equiv_json if args.same_hw_equiv_json.is_absolute() else (ROOT / args.same_hw_equiv_json))
        ),
    )


if __name__ == "__main__":
    main()

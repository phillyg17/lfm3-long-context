#!/usr/bin/env python3
"""
Offline statistical & mechanistic analysis for Retrieval v3 Phase 1
(todo_retrieval_followup.md §Phase 1, protocols/retrieval_v3_phase1_20261215.md,
and protocols/retrieval_v3_phase1_probe_v2.md).

Strict scientific invariants:
  - Keeps 16K (Apple M1 Max MPS) and 128K (Modal NVIDIA L4 CUDA) completely separate.
  - Verifies every saved shard/batch via SHA256, checkpoint fingerprint, cap, and hook counts.
  - Grades strictly offline via frozen `final_answer_correct_v1` (reference-blind extraction).
  - Computes separate derived `cap=1024` prefix censoring diagnostics without altering primary 4096 grades.
  - Exports a blinded raw-generation audit JSONL (opaque ID only — no arm, variant, or gold UUID).
  - Uses 10,000 paired group-clustered bootstrap draws (seed=42) + exact McNemar + Tango 1998 score CI.
  - Evaluates both legacy and supplemental UUID-only Probe v2 margins on frozen Layer-14 heads
    (15, 12, 9, 2, 5, 14) at `last_question_pos` (and separately `first_answer_pred_pos`),
    explicitly flagging any disagreement.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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

from lfm3_lc.cap_views import slice_generated_token_ids_for_cap
from lfm3_lc.provenance import sha256_file, sha256_json, write_new_json
from lfm3_lc.retrieval_v3 import (
    FROZEN_LAYER14_HEADS,
    grade_phase1_item_offline,
    load_phase1_dataset,
    verify_saved_v3_shard,
)
from lfm3_lc.runner import GLOBAL_LAYERS
from lfm3_lc.stats import (
    exact_mcnemar_pvalue,
    paired_stratified_bootstrap_ci,
    tango_paired_score_ci,
)

EXPECTED_FP = "877972c76376710f377f06b5"
FORBIDDEN_LIVE_SCORE_KEYS = {
    "final_answer_correct",
    "official_score",
    "strict_completion_score",
    "accuracy",
}


def check_operational_summary_no_scores(summary_path: Path) -> dict[str, Any]:
    """Verify operational summary.json contains no live score keys."""
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    found: list[str] = []

    def _walk(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                kp = f"{prefix}.{k}" if prefix else str(k)
                if k in FORBIDDEN_LIVE_SCORE_KEYS:
                    found.append(kp)
                _walk(v, kp)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _walk(v, f"{prefix}[{i}]")

    _walk(data)
    if found:
        raise ValueError(f"Live score leakage detected in {summary_path}: {found}")
    return data


def load_verified_local_16k(
    dataset_dir: Path,
    batch_dirs: list[Path],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, str], dict[str, Any], dict[str, Any]]:
    items, prompts, meta = load_phase1_dataset(dataset_dir)
    items_by_id = {it["item_id"]: it for it in items}
    all_rows: list[dict[str, Any]] = []
    batch_summaries: list[dict[str, Any]] = []

    for bdir in batch_dirs:
        sum_p = bdir / "summary.json"
        if not sum_p.is_file():
            raise FileNotFoundError(f"Missing batch summary: {sum_p}")
        sdata = check_operational_summary_no_scores(sum_p)
        raw_ids = {
            json.loads(ln)["item_id"]
            for ln in (bdir / "raw/responses.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        sel_ids = [it["item_id"] for it in items if it["item_id"] in raw_ids]
        if sha256_json(sel_ids) != sdata["binding"]["selected_item_ids_sha256"]:
            raise ValueError(f"selected_item_ids_sha256 mismatch in {bdir}")
        expected_hashes = {iid: items_by_id[iid]["prompt_sha256"] for iid in sel_ids}
        rows = verify_saved_v3_shard(
            bdir,
            expected_hashes=expected_hashes,
            expected_cap=4096,
            expected_fingerprint=EXPECTED_FP,
        )
        if sdata["binding"]["device"] != "mps" or sdata["binding"]["dtype"] != "bfloat16":
            raise ValueError(f"Unexpected device/dtype in {bdir}: {sdata['binding']['device']}/{sdata['binding']['dtype']}")
        if sdata["binding"]["items_manifest_sha256"] != meta["items_manifest_sha256"]:
            raise ValueError(f"Dataset manifest SHA256 mismatch in {bdir}")
        all_rows.extend(rows)
        batch_summaries.append(
            {
                "batch_dir": str(bdir),
                "n_pairs": sdata["n_pairs"],
                "n_requests": sdata["n_requests"],
                "binding_sha256": sdata["binding_sha256"],
                "responses_jsonl_sha256": sdata["responses_jsonl_sha256"],
                "operational_by_arm": sdata["operational_by_arm"],
            }
        )

    expected_keys = {(it["item_id"], arm) for it in items for arm in ("baseline", "scaled")}
    actual_keys = {(r["item_id"], r["arm"]) for r in all_rows}
    if expected_keys != actual_keys or len(all_rows) != len(expected_keys):
        raise ValueError(f"Merged 16K coverage mismatch: got {len(all_rows)} rows, expected {len(expected_keys)}")
    return all_rows, items_by_id, prompts, meta, {"batches": batch_summaries, "n_groups_completed": meta["n_groups"], "n_groups_planned": meta["n_groups"], "omitted_shards": []}


def load_verified_l4_128k(
    dataset_dir: Path,
    shards_root: Path,
    results_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, str], dict[str, Any], dict[str, Any]]:
    items, prompts, meta = load_phase1_dataset(dataset_dir)
    items_by_id = {it["item_id"]: it for it in items}
    shards_manifest = json.loads((shards_root / "shards_manifest.json").read_text(encoding="utf-8"))

    all_rows: list[dict[str, Any]] = []
    completed_shards: list[dict[str, Any]] = []
    omitted_shards: list[str] = []

    for sh in shards_manifest["shards"]:
        sid = sh["shard_id"]
        dest = results_root / sid
        if not (dest / "summary.json").is_file():
            omitted_shards.append(sid)
            continue
        sdata = check_operational_summary_no_scores(dest / "summary.json")
        sh_items = [
            json.loads(ln)
            for ln in (shards_root / sid / "items_manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        expected_hashes = {it["item_id"]: it["prompt_sha256"] for it in sh_items}
        rows = verify_saved_v3_shard(
            dest,
            expected_hashes=expected_hashes,
            expected_cap=4096,
            expected_fingerprint=EXPECTED_FP,
        )
        if sdata["binding"]["device"] != "cuda" or sdata["binding"]["dtype"] != "bfloat16":
            raise ValueError(f"Unexpected device/dtype in {dest}")
        all_rows.extend(rows)
        completed_shards.append(
            {
                "shard_id": sid,
                "shard_dir": str(dest),
                "n_pairs": sdata["n_pairs"],
                "n_requests": sdata["n_requests"],
                "binding_sha256": sdata["binding_sha256"],
                "responses_jsonl_sha256": sdata["responses_jsonl_sha256"],
                "operational_by_arm": sdata["operational_by_arm"],
            }
        )

    completed_groups = sorted({items_by_id[r["item_id"]]["base_group_id"] for r in all_rows})
    return (
        all_rows,
        items_by_id,
        prompts,
        meta,
        {
            "shards": completed_shards,
            "completed_group_ids": completed_groups,
            "n_groups_completed": len(completed_groups),
            "n_groups_planned": int(meta["n_groups"]),
            "omitted_shards": omitted_shards,
        },
    )


def grade_split_rows(
    *,
    raw_rows: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
    prompts: dict[str, str],
    tokenizer: Any,
    split_label: str,
    device_label: str,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for r in sorted(raw_rows, key=lambda x: (x["item_id"], x["arm"])):
        it = items_by_id[r["item_id"]]
        prompt_text = prompts[r["item_id"]]
        gen_ids = r.get("generated_token_ids") or []
        g4096 = grade_phase1_item_offline(
            raw_generation=r["raw_generation"],
            hit_cap=bool(r["hit_cap"]),
            stop_reason=str(r["stop_reason"]),
            item_meta=it,
            prompt_text=prompt_text,
            generated_token_ids=gen_ids,
            tokenizer=tokenizer,
        )
        # Derived 1024-token prefix censoring diagnostic (kept completely separate!)
        sl1024 = slice_generated_token_ids_for_cap(
            generated_token_ids=gen_ids,
            source_stop_reason=str(r["stop_reason"]),
            target_cap=1024,
            tokenizer=tokenizer,
        )
        g1024 = grade_phase1_item_offline(
            raw_generation=sl1024["raw_generation"],
            hit_cap=bool(sl1024["hit_cap"]),
            stop_reason=str(sl1024["stop_reason"]),
            item_meta=it,
            prompt_text=prompt_text,
            generated_token_ids=sl1024["generated_token_ids"],
            tokenizer=tokenizer,
        )
        mem = r.get("memory_measurements") or {}
        scored.append(
            {
                "split": split_label,
                "device": device_label,
                "item_id": r["item_id"],
                "base_group_id": it["base_group_id"],
                "group_index": int(it["group_index"]),
                "variant": it["variant"],
                "arm": r["arm"],
                "arm_order": "/".join(it["arm_order"]),
                "sampling_seed": int(r["seed_used"]),
                "n_rows": int(it["n_rows"]),
                "input_tokens": int(r["input_tokens"]),
                "token_offset_vs_A": int(it["token_offset_vs_A"]),
                "target_row_1based": int(it["target_row_1based"]),
                "distance_target_to_query_tokens": int(it["spans"]["distance_target_to_query_tokens"]),
                "output_tokens": int(r["output_tokens"]),
                "hit_cap": bool(r["hit_cap"]),
                "stop_reason": str(r["stop_reason"]),
                "prefill_seconds": round(float(r["prefill_seconds"]), 4),
                "decode_seconds": round(float(r["decode_seconds"]), 4),
                "total_seconds": round(float(r["total_seconds"]), 4),
                "decode_tok_per_s": round(float(r["decode_tok_per_s"]), 2),
                "peak_cuda_allocated_mb": mem.get("peak_cuda_allocated_mb"),
                "peak_cuda_reserved_mb": mem.get("peak_cuda_reserved_mb"),
                "mps_current_allocated_mb": mem.get("mps_current_allocated_mb"),
                "final_answer_correct": int(g4096["final_answer_correct"]),
                "official_score": float(g4096["official_score"]),
                "strict_completion_score": float(g4096["strict_completion_score"]),
                "scorer_reason": g4096["scorer_reason"],
                "response_mode": g4096["response_mode"],
                "has_clarification_cue": bool(g4096["has_clarification_cue"]),
                "has_refusal_cue": bool(g4096["has_refusal_cue"]),
                "has_explicit_answer_marker": bool(g4096["has_explicit_answer_marker"]),
                "n_uuids_mentioned": int(g4096["n_uuids_mentioned"]),
                "unique_uuids_mentioned": int(g4096["unique_uuids_mentioned"]),
                "extracted_uuid": g4096["extracted_uuid"],
                "uuid_source_kind": g4096["uuid_source_kind"],
                "uuid_source_row_1based": g4096["uuid_source_row_1based"],
                "uuid_base_identity": g4096["uuid_base_identity"],
                "matches_current_first_value": bool(g4096["matches_current_first_value"]),
                "matches_current_row75_value": bool(g4096["matches_current_row75_value"]),
                "has_repetition": bool(g4096["has_repetition"]),
                "first_answer_token_id": g4096["first_answer_token_id"],
                "first_answer_token_str": g4096["first_answer_token_str"],
                # Derived 1024-token censoring diagnostics
                "cap1024_hit_cap": bool(sl1024["hit_cap"]),
                "cap1024_output_tokens": int(sl1024["output_tokens"]),
                "cap1024_final_answer_correct": int(g1024["final_answer_correct"]),
                "cap1024_matches_current_first_value": bool(g1024["matches_current_first_value"]),
                "cap1024_response_mode": g1024["response_mode"],
                "cap1024_uuid_source_kind": g1024["uuid_source_kind"],
                # Raw text kept in memory for blinded audit export (omitted from CSV)
                "_raw_generation": r["raw_generation"],
                "_orig_row1_value": str(it["orig_row1_value"]).lower(),
                "_orig_row75_value": str(it["orig_row75_value"]).lower(),
                "_target_value": str(it["references"][0]).lower(),
            }
        )
    return scored


def paired_binary_contrast(
    groups: list[str],
    vals_a: dict[str, int],
    vals_b: dict[str, int],
    *,
    seed: int = 42,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Paired binary contrast (B - A) across independent base groups."""
    pairs = [
        {"stratum": "all", "group": g, "baseline": int(vals_a[g]), "candidate": int(vals_b[g])}
        for g in groups
    ]
    n = len(groups)
    a_sum = sum(int(vals_a[g]) for g in groups)
    b_sum = sum(int(vals_b[g]) for g in groups)
    wins_b = sum(1 for g in groups if int(vals_b[g]) == 1 and int(vals_a[g]) == 0)
    losses_b = sum(1 for g in groups if int(vals_b[g]) == 0 and int(vals_a[g]) == 1)
    both_1 = sum(1 for g in groups if int(vals_b[g]) == 1 and int(vals_a[g]) == 1)
    both_0 = sum(1 for g in groups if int(vals_b[g]) == 0 and int(vals_a[g]) == 0)
    boot = paired_stratified_bootstrap_ci(
        pairs,
        baseline_key="baseline",
        candidate_key="candidate",
        stratum_key="stratum",
        cluster_key="group",
        macro_over_strata=False,
        n_boot=n_boot,
        seed=seed,
    )
    tango = tango_paired_score_ci(improved_b=wins_b, regressed_c=losses_b, n_pairs=n)
    return {
        "n_groups": n,
        "a_count": a_sum,
        "b_count": b_sum,
        "a_rate_pct": round(100.0 * a_sum / n, 2),
        "b_rate_pct": round(100.0 * b_sum / n, 2),
        "net_b_minus_a": b_sum - a_sum,
        "wins_b": wins_b,
        "losses_b": losses_b,
        "both_1": both_1,
        "both_0": both_0,
        "diff_pp": boot["diff_pp"],
        "boot_ci95_pp": boot["ci_two_sided_pp"],
        "tango_ci95_pp": tango["ci_two_sided_pp"],
        "exact_mcnemar_p": round(exact_mcnemar_pvalue(wins_b, losses_b), 6),
    }


def analyze_ab_counterfactual(
    scored_rows: list[dict[str, Any]],
    *,
    arm: str,
    explicit_only: bool = False,
) -> dict[str, Any]:
    """
    Core Phase 1 A vs. B counterfactual position-bias analysis within one arm.
    Counts pairs returning current first value in both layouts and switching identity
    when it moves vs. following the 75% row vs. returning the same UUID twice, plus
    censoring lower/upper bounds.
    """
    by_gv: dict[tuple[str, str], dict[str, Any]] = {
        (r["base_group_id"], r["variant"]): r
        for r in scored_rows
        if r["arm"] == arm and r["variant"] in ("A", "B")
    }
    groups = sorted({g for g, _ in by_gv})
    n = len(groups)

    def _u(row: dict[str, Any]) -> str | None:
        if explicit_only and row["response_mode"] != "explicit_answer":
            return None
        return row["extracted_uuid"]

    follow_first_switch: list[str] = []
    follow_row75_switch: list[str] = []
    same_uuid_orig_row1: list[str] = []
    same_uuid_orig_row75: list[str] = []
    same_uuid_target: list[str] = []
    same_uuid_other: list[str] = []
    unresolved_could_switch_first: list[str] = []
    unresolved_any_cap: list[str] = []

    cap_a = 0
    cap_b = 0
    cap1024_a = 0
    cap1024_b = 0
    per_group_detail: list[dict[str, Any]] = []

    for g in groups:
        ra = by_gv[(g, "A")]
        rb = by_gv[(g, "B")]
        ua = _u(ra)
        ub = _u(rb)
        r1_orig = ra["_orig_row1_value"]
        r75_orig = ra["_orig_row75_value"]
        tgt = ra["_target_value"]

        if ra["hit_cap"]:
            cap_a += 1
        if rb["hit_cap"]:
            cap_b += 1
        if ra["cap1024_hit_cap"]:
            cap1024_a += 1
        if rb["cap1024_hit_cap"]:
            cap1024_b += 1

        # In A: current row 1 = orig_row1, current row 75 = orig_row75
        # In B: current row 1 = orig_row75, current row 75 = orig_row1
        is_first_switch = (ua == r1_orig) and (ub == r75_orig)
        is_row75_switch = (ua == r75_orig) and (ub == r1_orig)
        is_same_r1 = (ua is not None) and (ua == ub == r1_orig)
        is_same_r75 = (ua is not None) and (ua == ub == r75_orig)
        is_same_tgt = (ua is not None) and (ua == ub == tgt)
        is_same_other = (ua is not None) and (ua == ub) and (ua not in {r1_orig, r75_orig, tgt})

        if is_first_switch:
            follow_first_switch.append(g)
        if is_row75_switch:
            follow_row75_switch.append(g)
        if is_same_r1:
            same_uuid_orig_row1.append(g)
        if is_same_r75:
            same_uuid_orig_row75.append(g)
        if is_same_tgt:
            same_uuid_target.append(g)
        if is_same_other:
            same_uuid_other.append(g)

        any_cap = bool(ra["hit_cap"] or rb["hit_cap"])
        if any_cap:
            unresolved_any_cap.append(g)
            # Tight censoring upper bound: could this pair have switched to first value if uncapped?
            a_compat = bool(ra["hit_cap"]) or (ua == r1_orig)
            b_compat = bool(rb["hit_cap"]) or (ub == r75_orig)
            if (not is_first_switch) and a_compat and b_compat:
                unresolved_could_switch_first.append(g)

        per_group_detail.append(
            {
                "base_group_id": g,
                "A_source_kind": ra["uuid_source_kind"],
                "A_base_identity": ra["uuid_base_identity"],
                "A_mode": ra["response_mode"],
                "A_hit_cap": bool(ra["hit_cap"]),
                "A_correct": int(ra["final_answer_correct"]),
                "B_source_kind": rb["uuid_source_kind"],
                "B_base_identity": rb["uuid_base_identity"],
                "B_mode": rb["response_mode"],
                "B_hit_cap": bool(rb["hit_cap"]),
                "B_correct": int(rb["final_answer_correct"]),
                "followed_current_first_and_switched": is_first_switch,
                "followed_current_row75_and_switched": is_row75_switch,
                "same_uuid_twice": (ua is not None and ua == ub),
            }
        )

    ab_cap_rate = (cap_a + cap_b) / max(2 * n, 1)
    ab_cap1024_rate = (cap1024_a + cap1024_b) / max(2 * n, 1)
    n_obs = len(follow_first_switch)
    n_upper_compat = n_obs + len(unresolved_could_switch_first)
    n_upper_all_unresolved = n_obs + sum(1 for g in unresolved_any_cap if g not in follow_first_switch)

    # Paired bootstrap & exact McNemar comparing first-value switches vs. 75%-row switches
    switch_vs_ctrl = paired_binary_contrast(
        groups,
        {g: int(g in follow_row75_switch) for g in groups},
        {g: int(g in follow_first_switch) for g in groups},
    )
    # Paired contrast: first-value switch vs. same-orig-row1 identity retention
    switch_vs_identity = paired_binary_contrast(
        groups,
        {g: int(g in same_uuid_orig_row1) for g in groups},
        {g: int(g in follow_first_switch) for g in groups},
    )

    return {
        "arm": arm,
        "explicit_only": explicit_only,
        "n_groups": n,
        "follow_current_first_and_switched": {
            "count": n_obs,
            "rate_pct": round(100.0 * n_obs / max(n, 1), 2),
            "groups": follow_first_switch,
        },
        "follow_current_row75_and_switched_control": {
            "count": len(follow_row75_switch),
            "rate_pct": round(100.0 * len(follow_row75_switch) / max(n, 1), 2),
            "groups": follow_row75_switch,
        },
        "same_uuid_twice": {
            "total": len(same_uuid_orig_row1) + len(same_uuid_orig_row75) + len(same_uuid_target) + len(same_uuid_other),
            "orig_row1_val": len(same_uuid_orig_row1),
            "orig_row75_val": len(same_uuid_orig_row75),
            "target_val": len(same_uuid_target),
            "other_val": len(same_uuid_other),
        },
        "censoring": {
            "cap4096_A": cap_a,
            "cap4096_B": cap_b,
            "ab_cap4096_rate_pct": round(100.0 * ab_cap_rate, 2),
            "exceeds_25pct_cap_threshold": bool(ab_cap_rate > 0.25),
            "lower_bound_observed_switches": n_obs,
            "upper_bound_compatible_unresolved": n_upper_compat,
            "upper_bound_all_unresolved_pairs": n_upper_all_unresolved,
            "cap1024_derived_A": cap1024_a,
            "cap1024_derived_B": cap1024_b,
            "ab_cap1024_derived_rate_pct": round(100.0 * ab_cap1024_rate, 2),
        },
        "first_switch_vs_row75_control": switch_vs_ctrl,
        "first_switch_vs_orig_row1_identity": switch_vs_identity,
        "per_group": per_group_detail,
    }


def summarize_behavioral_split(
    scored_rows: list[dict[str, Any]],
    *,
    variants: list[str],
    split_name: str,
) -> dict[str, Any]:
    groups = sorted({r["base_group_id"] for r in scored_rows})
    n_groups = len(groups)

    by_arm_variant: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in ("baseline", "scaled"):
        by_arm_variant[arm] = {}
        for v in variants:
            sub = [r for r in scored_rows if r["arm"] == arm and r["variant"] == v]
            n = len(sub)
            if n == 0:
                continue
            by_arm_variant[arm][v] = {
                "n": n,
                "final_answer_correct": sum(r["final_answer_correct"] for r in sub),
                "final_answer_correct_pct": round(100.0 * sum(r["final_answer_correct"] for r in sub) / n, 2),
                "official_score_pct": round(100.0 * sum(r["official_score"] for r in sub) / n, 2),
                "strict_completion_pct": round(100.0 * sum(r["strict_completion_score"] for r in sub) / n, 2),
                "matches_current_first_value": sum(1 for r in sub if r["matches_current_first_value"]),
                "matches_current_first_value_pct": round(100.0 * sum(1 for r in sub if r["matches_current_first_value"]) / n, 2),
                "explicit_matches_current_first_value": sum(
                    1 for r in sub if r["matches_current_first_value"] and r["response_mode"] == "explicit_answer"
                ),
                "matches_current_row75_value": sum(1 for r in sub if r["matches_current_row75_value"]),
                "explicit_answer_count": sum(1 for r in sub if r["response_mode"] == "explicit_answer"),
                "explicit_wrong_count": sum(
                    1 for r in sub if r["response_mode"] == "explicit_answer" and r["final_answer_correct"] == 0
                ),
                "explicit_wrong_value_count": sum(
                    1
                    for r in sub
                    if r["response_mode"] == "explicit_answer"
                    and r["final_answer_correct"] == 0
                    and r["uuid_source_kind"] in ("first_value", "swap75_value", "other_value")
                ),
                "clarification_count": sum(1 for r in sub if r["response_mode"] == "clarification_request"),
                "refusal_count": sum(1 for r in sub if r["response_mode"] == "refusal"),
                "cap_hits": sum(1 for r in sub if r["hit_cap"]),
                "cap_hit_pct": round(100.0 * sum(1 for r in sub if r["hit_cap"]) / n, 2),
                "cap1024_derived_hits": sum(1 for r in sub if r["cap1024_hit_cap"]),
                "cap1024_derived_correct": sum(r["cap1024_final_answer_correct"] for r in sub),
                "cap1024_derived_first_value": sum(1 for r in sub if r["cap1024_matches_current_first_value"]),
                "mean_input_tokens": round(sum(r["input_tokens"] for r in sub) / n, 1),
                "token_offset_vs_A_mean": round(sum(r["token_offset_vs_A"] for r in sub) / n, 2),
                "mean_output_tokens": round(sum(r["output_tokens"] for r in sub) / n, 1),
                "mean_total_seconds": round(sum(r["total_seconds"] for r in sub) / n, 2),
                "response_modes": dict(Counter(r["response_mode"] for r in sub)),
                "uuid_source_kinds": dict(Counter(r["uuid_source_kind"] for r in sub)),
            }

    # A vs B counterfactuals per arm (all extracted + explicit_answer only)
    ab_analysis = {
        arm: {
            "all_extracted": analyze_ab_counterfactual(scored_rows, arm=arm, explicit_only=False),
            "explicit_answer_only": analyze_ab_counterfactual(scored_rows, arm=arm, explicit_only=True),
        }
        for arm in ("baseline", "scaled")
    }

    # Predeclared within-arm variant contrasts (X - A, plus D - C)
    variant_contrasts: dict[str, dict[str, Any]] = {"baseline": {}, "scaled": {}}
    lookup = {(r["base_group_id"], r["variant"], r["arm"]): r for r in scored_rows}
    for arm in ("baseline", "scaled"):
        pair_specs = [(v, "A") for v in variants if v != "A"]
        if "C" in variants and "D" in variants:
            pair_specs.append(("D", "C"))
        for v_cand, v_base in pair_specs:
            key = f"{v_cand}_minus_{v_base}"
            variant_contrasts[arm][key] = {
                "final_answer_correct": paired_binary_contrast(
                    groups,
                    {g: lookup[(g, v_base, arm)]["final_answer_correct"] for g in groups},
                    {g: lookup[(g, v_cand, arm)]["final_answer_correct"] for g in groups},
                ),
                "matches_current_first_value": paired_binary_contrast(
                    groups,
                    {g: int(lookup[(g, v_base, arm)]["matches_current_first_value"]) for g in groups},
                    {g: int(lookup[(g, v_cand, arm)]["matches_current_first_value"]) for g in groups},
                ),
                "explicit_answer": paired_binary_contrast(
                    groups,
                    {g: int(lookup[(g, v_base, arm)]["response_mode"] == "explicit_answer") for g in groups},
                    {g: int(lookup[(g, v_cand, arm)]["response_mode"] == "explicit_answer") for g in groups},
                ),
                "cap_hit": paired_binary_contrast(
                    groups,
                    {g: int(lookup[(g, v_base, arm)]["hit_cap"]) for g in groups},
                    {g: int(lookup[(g, v_cand, arm)]["hit_cap"]) for g in groups},
                ),
            }

    # Scaled minus Baseline per variant + group-clustered pooled
    arm_contrasts: dict[str, Any] = {}
    for v in variants:
        arm_contrasts[v] = {
            "final_answer_correct": paired_binary_contrast(
                groups,
                {g: lookup[(g, v, "baseline")]["final_answer_correct"] for g in groups},
                {g: lookup[(g, v, "scaled")]["final_answer_correct"] for g in groups},
            ),
            "matches_current_first_value": paired_binary_contrast(
                groups,
                {g: int(lookup[(g, v, "baseline")]["matches_current_first_value"]) for g in groups},
                {g: int(lookup[(g, v, "scaled")]["matches_current_first_value"]) for g in groups},
            ),
            "explicit_answer": paired_binary_contrast(
                groups,
                {g: int(lookup[(g, v, "baseline")]["response_mode"] == "explicit_answer") for g in groups},
                {g: int(lookup[(g, v, "scaled")]["response_mode"] == "explicit_answer") for g in groups},
            ),
            "cap_hit": paired_binary_contrast(
                groups,
                {g: int(lookup[(g, v, "baseline")]["hit_cap"]) for g in groups},
                {g: int(lookup[(g, v, "scaled")]["hit_cap"]) for g in groups},
            ),
        }

    # Group-clustered pooled Scaled - Baseline across all variants
    pooled_pairs_acc = [
        {
            "stratum": "all",
            "group": g,
            "baseline": lookup[(g, v, "baseline")]["final_answer_correct"],
            "candidate": lookup[(g, v, "scaled")]["final_answer_correct"],
        }
        for g in groups
        for v in variants
    ]
    pooled_pairs_first = [
        {
            "stratum": "all",
            "group": g,
            "baseline": int(lookup[(g, v, "baseline")]["matches_current_first_value"]),
            "candidate": int(lookup[(g, v, "scaled")]["matches_current_first_value"]),
        }
        for g in groups
        for v in variants
    ]
    arm_contrasts["pooled_all_variants_group_clustered"] = {
        "final_answer_correct": paired_stratified_bootstrap_ci(
            pooled_pairs_acc, cluster_key="group", macro_over_strata=False, n_boot=10_000, seed=42
        ),
        "matches_current_first_value": paired_stratified_bootstrap_ci(
            pooled_pairs_first, cluster_key="group", macro_over_strata=False, n_boot=10_000, seed=42
        ),
    }

    # Independent group counts of explicit wrong values (for Phase 1 ranking trigger)
    explicit_wrong_groups: dict[str, dict[str, Any]] = {}
    for arm in ("baseline", "scaled"):
        any_wrong_any_var = sorted(
            {
                r["base_group_id"]
                for r in scored_rows
                if r["arm"] == arm and r["response_mode"] == "explicit_answer" and r["final_answer_correct"] == 0
            }
        )
        any_wrong_ab = sorted(
            {
                r["base_group_id"]
                for r in scored_rows
                if r["arm"] == arm
                and r["variant"] in ("A", "B")
                and r["response_mode"] == "explicit_answer"
                and r["final_answer_correct"] == 0
            }
        )
        any_wrong_val_ab = sorted(
            {
                r["base_group_id"]
                for r in scored_rows
                if r["arm"] == arm
                and r["variant"] in ("A", "B")
                and r["response_mode"] == "explicit_answer"
                and r["final_answer_correct"] == 0
                and r["uuid_source_kind"] in ("first_value", "swap75_value", "other_value")
            }
        )
        explicit_wrong_groups[arm] = {
            "groups_with_explicit_wrong_any_variant": any_wrong_any_var,
            "count_any_variant": len(any_wrong_any_var),
            "groups_with_explicit_wrong_AB": any_wrong_ab,
            "count_AB": len(any_wrong_ab),
            "groups_with_explicit_wrong_value_row_AB": any_wrong_val_ab,
            "count_wrong_value_row_AB": len(any_wrong_val_ab),
        }

    return {
        "split": split_name,
        "n_groups": n_groups,
        "variants": variants,
        "by_arm_variant": by_arm_variant,
        "ab_counterfactual": ab_analysis,
        "within_arm_variant_contrasts": variant_contrasts,
        "scaled_minus_baseline": arm_contrasts,
        "explicit_wrong_group_counts": explicit_wrong_groups,
    }


def analyze_probe_v2(
    probe_root: Path,
    scored_local_16k: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Analyze Probe v2 outputs (pilot + local) keeping `last_question_pos` and
    `first_answer_pred_pos` strictly separate, reporting legacy AND supplemental
    UUID-only margins, rot/nope decompositions, BOS/header vs. physical row 1 vs.
    physical row 75 vs. original identities, and joining with offline 16K error labels.
    """
    pilot_dir = probe_root / "pilot"
    local_dir = probe_root / "local"
    pilot_summary = json.loads((pilot_dir / "probe_summary.json").read_text(encoding="utf-8"))
    local_summary = json.loads((local_dir / "probe_summary.json").read_text(encoding="utf-8"))
    local_manifest = json.loads((local_dir / "probe_manifest.json").read_text(encoding="utf-8"))

    for label, s in (("pilot", pilot_summary), ("local", local_summary)):
        for arm in ("baseline", "scaled"):
            if not s["logit_parity"][arm]["passed"]:
                raise ValueError(f"Probe v2 logit parity FAILED on {label}/{arm}")

    records_p = local_dir / "probe_records.jsonl"
    if sha256_file(records_p) != local_summary["records_sha256"]:
        raise ValueError("Probe v2 local probe_records.jsonl SHA256 mismatch")

    records = [json.loads(ln) for ln in records_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    behav_by_key = {(r["item_id"], r["arm"]): r for r in scored_local_16k}

    # Verify layer14_medians.csv integrity
    medians_p = local_dir / "layer14_medians.csv"
    if sha256_file(medians_p) != local_summary["medians_sha256"]:
        raise ValueError("Probe v2 layer14_medians.csv SHA256 mismatch")
    with medians_p.open(encoding="utf-8") as fh:
        medians_rows = list(csv.DictReader(fh))

    roles = ("last_question_pos", "first_answer_pred_pos")
    per_role_layer_summary: dict[str, dict[str, Any]] = {}
    frozen_l14_per_pass: list[dict[str, Any]] = []
    frozen_l14_head_table: dict[str, dict[str, Any]] = {}

    for role in roles:
        per_role_layer_summary[role] = {}
        frozen_l14_head_table[role] = {}
        for arm in ("baseline", "scaled"):
            per_role_layer_summary[role][arm] = {}
            for variant in ("A", "B"):
                sub_recs = [r for r in records if r["arm"] == arm and r["variant"] == variant]
                if not sub_recs:
                    continue
                layer_stats: dict[str, Any] = {}
                for layer in GLOBAL_LAYERS:
                    lstr = str(layer)
                    head_subsets = {"all16": list(range(16))}
                    if layer == 14:
                        head_subsets["frozen_l14_6"] = list(FROZEN_LAYER14_HEADS)
                    layer_stats[lstr] = {}
                    for sub_name, hlist in head_subsets.items():
                        # Aggregate across passes (taking per-pass median over heads, then mean/median over passes)
                        pass_metrics: dict[str, list[float]] = defaultdict(list)
                        for rec in sub_recs:
                            heads_data = rec["telemetry_by_role"][role][lstr]
                            pass_metrics["legacy_margin_total"].append(
                                float(np.median([heads_data[h]["legacy"]["margin_target_vs_strongest_comp"]["total"] for h in hlist]))
                            )
                            pass_metrics["legacy_margin_rot"].append(
                                float(np.median([heads_data[h]["legacy"]["margin_target_vs_strongest_comp"]["rot"] for h in hlist]))
                            )
                            pass_metrics["legacy_margin_nope"].append(
                                float(np.median([heads_data[h]["legacy"]["margin_target_vs_strongest_comp"]["nope"] for h in hlist]))
                            )
                            pass_metrics["bos_header_mass"].append(
                                float(np.mean([heads_data[h]["legacy"]["masses"]["bos_header"] for h in hlist]))
                            )
                            for pool in ("any", "key", "value"):
                                pass_metrics[f"uuid_{pool}_margin_total"].append(
                                    float(np.median([heads_data[h]["uuid"]["comparisons"][pool]["margin"]["total"] for h in hlist]))
                                )
                                pass_metrics[f"uuid_{pool}_margin_rot"].append(
                                    float(np.median([heads_data[h]["uuid"]["comparisons"][pool]["margin"]["rot"] for h in hlist]))
                                )
                                pass_metrics[f"uuid_{pool}_margin_nope"].append(
                                    float(np.median([heads_data[h]["uuid"]["comparisons"][pool]["margin"]["nope"] for h in hlist]))
                                )
                                pass_metrics[f"uuid_{pool}_target_rank"].append(
                                    float(np.median([heads_data[h]["uuid"]["comparisons"][pool]["target_rank"] for h in hlist]))
                                )
                                pass_metrics[f"uuid_{pool}_target_mass"].append(
                                    float(np.mean([heads_data[h]["uuid"]["comparisons"][pool]["target_mass"] for h in hlist]))
                                )
                            for lm in ("target", "first", "position75", "original_first", "original75"):
                                for fld in ("key", "value"):
                                    pass_metrics[f"lm_{lm}_{fld}_mass"].append(
                                        float(np.mean([heads_data[h]["uuid"]["landmarks"][lm][fld]["mass"] for h in hlist]))
                                    )
                                    pass_metrics[f"lm_{lm}_{fld}_rank"].append(
                                        float(np.median([heads_data[h]["uuid"]["landmarks"][lm][fld]["rank"] for h in hlist]))
                                    )
                        layer_stats[lstr][sub_name] = {
                            k: {
                                "mean": round(float(np.mean(v)), 5),
                                "median": round(float(np.median(v)), 5),
                            }
                            for k, v in pass_metrics.items()
                        }
                per_role_layer_summary[role][arm][variant] = layer_stats

            # Per-head Layer 14 breakdown (all 16 heads, flagging frozen 6)
            arm_recs = [r for r in records if r["arm"] == arm]
            head_rows: list[dict[str, Any]] = []
            for h in range(16):
                def _vals(fn):
                    return [fn(rec["telemetry_by_role"][role]["14"][h]) for rec in arm_recs]

                head_rows.append(
                    {
                        "head": h,
                        "is_frozen_l14": h in FROZEN_LAYER14_HEADS,
                        "bos_header_mass_mean": round(float(np.mean(_vals(lambda d: d["legacy"]["masses"]["bos_header"]))), 5),
                        "legacy_margin_total_median": round(float(np.median(_vals(lambda d: d["legacy"]["margin_target_vs_strongest_comp"]["total"]))), 4),
                        "uuid_any_margin_total_median": round(float(np.median(_vals(lambda d: d["uuid"]["comparisons"]["any"]["margin"]["total"]))), 4),
                        "uuid_any_margin_rot_median": round(float(np.median(_vals(lambda d: d["uuid"]["comparisons"]["any"]["margin"]["rot"]))), 4),
                        "uuid_any_margin_nope_median": round(float(np.median(_vals(lambda d: d["uuid"]["comparisons"]["any"]["margin"]["nope"]))), 4),
                        "uuid_key_margin_total_median": round(float(np.median(_vals(lambda d: d["uuid"]["comparisons"]["key"]["margin"]["total"]))), 4),
                        "uuid_value_margin_total_median": round(float(np.median(_vals(lambda d: d["uuid"]["comparisons"]["value"]["margin"]["total"]))), 4),
                        "uuid_any_target_rank_median": round(float(np.median(_vals(lambda d: d["uuid"]["comparisons"]["any"]["target_rank"]))), 2),
                        "target_val_mass_mean": round(float(np.mean(_vals(lambda d: d["uuid"]["landmarks"]["target"]["value"]["mass"]))), 5),
                        "first_val_mass_mean": round(float(np.mean(_vals(lambda d: d["uuid"]["landmarks"]["first"]["value"]["mass"]))), 5),
                        "pos75_val_mass_mean": round(float(np.mean(_vals(lambda d: d["uuid"]["landmarks"]["position75"]["value"]["mass"]))), 5),
                    }
                )
            frozen_l14_head_table[role][arm] = head_rows

    # Per-pass frozen Layer-14 table joined with offline behavioral grades
    sign_disagreements: dict[str, int] = Counter()
    for rec in records:
        beh = behav_by_key.get((rec["item_id"], rec["arm"]))
        for role in roles:
            l14 = rec["telemetry_by_role"][role]["14"]
            fh = [l14[h] for h in FROZEN_LAYER14_HEADS]
            leg_tot = float(np.median([x["legacy"]["margin_target_vs_strongest_comp"]["total"] for x in fh]))
            leg_rot = float(np.median([x["legacy"]["margin_target_vs_strongest_comp"]["rot"] for x in fh]))
            leg_nope = float(np.median([x["legacy"]["margin_target_vs_strongest_comp"]["nope"] for x in fh]))
            u_any_tot = float(np.median([x["uuid"]["comparisons"]["any"]["margin"]["total"] for x in fh]))
            u_any_rot = float(np.median([x["uuid"]["comparisons"]["any"]["margin"]["rot"] for x in fh]))
            u_any_nope = float(np.median([x["uuid"]["comparisons"]["any"]["margin"]["nope"] for x in fh]))
            u_key_tot = float(np.median([x["uuid"]["comparisons"]["key"]["margin"]["total"] for x in fh]))
            u_val_tot = float(np.median([x["uuid"]["comparisons"]["value"]["margin"]["total"] for x in fh]))
            u_any_rank = float(np.median([x["uuid"]["comparisons"]["any"]["target_rank"] for x in fh]))
            bos_mass = float(np.mean([x["legacy"]["masses"]["bos_header"] for x in fh]))
            first_v_mass = float(np.mean([x["uuid"]["landmarks"]["first"]["value"]["mass"] for x in fh]))
            pos75_v_mass = float(np.mean([x["uuid"]["landmarks"]["position75"]["value"]["mass"] for x in fh]))
            tgt_v_mass = float(np.mean([x["uuid"]["landmarks"]["target"]["value"]["mass"] for x in fh]))

            disagree = (leg_tot <= 0.0) != (u_any_tot <= 0.0)
            if disagree:
                sign_disagreements[f"{role}:{rec['arm']}"] += 1

            frozen_l14_per_pass.append(
                {
                    "item_id": rec["item_id"],
                    "base_group_id": rec["base_group_id"],
                    "group_index": int(rec["group_index"]),
                    "variant": rec["variant"],
                    "arm": rec["arm"],
                    "role": role,
                    "legacy_margin_total": round(leg_tot, 4),
                    "legacy_margin_rot": round(leg_rot, 4),
                    "legacy_margin_nope": round(leg_nope, 4),
                    "uuid_any_margin_total": round(u_any_tot, 4),
                    "uuid_any_margin_rot": round(u_any_rot, 4),
                    "uuid_any_margin_nope": round(u_any_nope, 4),
                    "uuid_key_margin_total": round(u_key_tot, 4),
                    "uuid_value_margin_total": round(u_val_tot, 4),
                    "uuid_any_target_rank_median": round(u_any_rank, 2),
                    "bos_header_mass_mean": round(bos_mass, 5),
                    "target_val_mass_mean": round(tgt_v_mass, 5),
                    "first_val_mass_mean": round(first_v_mass, 5),
                    "pos75_val_mass_mean": round(pos75_v_mass, 5),
                    "legacy_vs_uuid_any_sign_disagreement": disagree,
                    # Behavioral join
                    "final_answer_correct": beh["final_answer_correct"] if beh else None,
                    "response_mode": beh["response_mode"] if beh else None,
                    "uuid_source_kind": beh["uuid_source_kind"] if beh else None,
                    "hit_cap": beh["hit_cap"] if beh else None,
                }
            )

    # Evaluate Ranking-Signal Trigger at `last_question_pos` on probed passes
    ranking_eval: dict[str, Any] = {}
    for arm in ("baseline", "scaled"):
        arm_q = [x for x in frozen_l14_per_pass if x["arm"] == arm and x["role"] == "last_question_pos"]
        explicit_err = [
            x for x in arm_q if x["response_mode"] == "explicit_answer" and x["final_answer_correct"] == 0
        ]
        explicit_err_groups = sorted({x["base_group_id"] for x in explicit_err})
        correct_cases = [x for x in arm_q if x["final_answer_correct"] == 1]

        def _nonpos_summary(rows_sub: list[dict[str, Any]]) -> dict[str, Any]:
            n_sub = len(rows_sub)
            if n_sub == 0:
                return {"n_passes": 0, "n_groups": 0}
            by_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows_sub:
                by_g[r["base_group_id"]].append(r)
            out = {"n_passes": n_sub, "n_groups": len(by_g)}
            for metric in ("legacy_margin_total", "uuid_any_margin_total", "uuid_key_margin_total", "uuid_value_margin_total"):
                n_np_pass = sum(1 for r in rows_sub if r[metric] <= 0.0)
                # Group-level: group's median across its error passes
                g_vals = [float(np.median([r[metric] for r in gl])) for gl in by_g.values()]
                n_np_grp = sum(1 for v in g_vals if v <= 0.0)
                out[metric] = {
                    "nonpos_passes": n_np_pass,
                    "nonpos_pass_frac": round(n_np_pass / n_sub, 4),
                    "nonpos_groups": n_np_grp,
                    "nonpos_group_frac": round(n_np_grp / len(by_g), 4),
                    "median_value": round(float(np.median([r[metric] for r in rows_sub])), 4),
                }
            return out

        ranking_eval[arm] = {
            "n_probed_passes": len(arm_q),
            "n_probed_groups": len({x["base_group_id"] for x in arm_q}),
            "explicit_wrong_errors": _nonpos_summary(explicit_err),
            "explicit_wrong_error_groups": explicit_err_groups,
            "correct_passes": _nonpos_summary(correct_cases),
            "all_probed_passes": _nonpos_summary(arm_q),
        }

    return {
        "probe_root": str(probe_root),
        "pilot_summary": pilot_summary,
        "local_summary": local_summary,
        "local_binding_sha256": local_manifest["binding_sha256"],
        "n_local_passes": len(records),
        "n_local_groups_probed": len({r["base_group_id"] for r in records}),
        "n_medians_csv_rows": len(medians_rows),
        "frozen_layer14_heads": list(FROZEN_LAYER14_HEADS),
        "legacy_vs_uuid_any_sign_disagreements": dict(sign_disagreements),
        "per_role_layer_summary": per_role_layer_summary,
        "layer14_per_head_table": frozen_l14_head_table,
        "frozen_l14_per_pass": frozen_l14_per_pass,
        "ranking_trigger_evaluation": ranking_eval,
    }


def write_source_rows_csv(rows: list[dict[str, Any]], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split",
        "device",
        "item_id",
        "base_group_id",
        "group_index",
        "variant",
        "arm",
        "arm_order",
        "sampling_seed",
        "n_rows",
        "input_tokens",
        "token_offset_vs_A",
        "target_row_1based",
        "distance_target_to_query_tokens",
        "output_tokens",
        "hit_cap",
        "stop_reason",
        "prefill_seconds",
        "decode_seconds",
        "total_seconds",
        "decode_tok_per_s",
        "peak_cuda_allocated_mb",
        "peak_cuda_reserved_mb",
        "mps_current_allocated_mb",
        "final_answer_correct",
        "official_score",
        "strict_completion_score",
        "scorer_reason",
        "response_mode",
        "has_clarification_cue",
        "has_refusal_cue",
        "has_explicit_answer_marker",
        "n_uuids_mentioned",
        "unique_uuids_mentioned",
        "extracted_uuid",
        "uuid_source_kind",
        "uuid_source_row_1based",
        "uuid_base_identity",
        "matches_current_first_value",
        "matches_current_row75_value",
        "has_repetition",
        "first_answer_token_id",
        "first_answer_token_str",
        "cap1024_hit_cap",
        "cap1024_output_tokens",
        "cap1024_final_answer_correct",
        "cap1024_matches_current_first_value",
        "cap1024_response_mode",
        "cap1024_uuid_source_kind",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})
    return sha256_file(out_path)


def write_blinded_audit(rows: list[dict[str, Any]], out_path: Path) -> str:
    """Export strictly blinded raw outputs (opaque ID only; no arm, variant, or gold info)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = []
    for r in rows:
        opaque_id = hashlib.sha256(f"blind42::{r['split']}::{r['item_id']}::{r['arm']}".encode("utf-8")).hexdigest()[:12]
        items.append(
            {
                "audit_id": opaque_id,
                "output_tokens": r["output_tokens"],
                "hit_cap": r["hit_cap"],
                "stop_reason": r["stop_reason"],
                "extracted_uuid": r["extracted_uuid"],
                "scorer_reason": r["scorer_reason"],
                "auto_response_mode": r["response_mode"],
                "n_uuids_mentioned": r["n_uuids_mentioned"],
                "raw_generation": r["_raw_generation"],
            }
        )
    items.sort(key=lambda x: x["audit_id"])
    with out_path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    return sha256_file(out_path)


def make_phase1_figure(
    summary_16k: dict[str, Any],
    summary_128k: dict[str, Any],
    probe_diag: dict[str, Any],
    out_path: Path,
) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    plt.rcParams.update({"font.size": 9})

    # Panel A: Local 16K (n=16 groups) accuracy & first-value rate across variants A-F
    ax = axes[0]
    variants = ["A", "B", "C", "D", "E", "F"]
    x = np.arange(len(variants))
    w = 0.2
    b_acc = [summary_16k["by_arm_variant"]["baseline"][v]["final_answer_correct_pct"] for v in variants]
    s_acc = [summary_16k["by_arm_variant"]["scaled"][v]["final_answer_correct_pct"] for v in variants]
    b_fv = [summary_16k["by_arm_variant"]["baseline"][v]["matches_current_first_value_pct"] for v in variants]
    s_fv = [summary_16k["by_arm_variant"]["scaled"][v]["matches_current_first_value_pct"] for v in variants]

    ax.bar(x - 1.5 * w, b_acc, w, label="Baseline Correct", color="#1f77b4")
    ax.bar(x - 0.5 * w, s_acc, w, label="Scaled Correct", color="#aec7e8")
    ax.bar(x + 0.5 * w, b_fv, w, label="Baseline 1st-Val", color="#d62728")
    ax.bar(x + 1.5 * w, s_fv, w, label="Scaled 1st-Val", color="#ff9896")
    ax.set_xticks(x)
    ax.set_xticklabels(["A\n(50%)", "B\n(Swap 1/75)", "C\n(10%)", "D\n(90%)", "E\n(Shuf)", "F\n(+Instr)"])
    ax.set_ylabel("Rate (% of 16 groups)")
    ax.set_ylim(0, 105)
    ax.set_title("A. Local 16K (MPS, n=16 groups): Accuracy vs. First-Value")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel B: A vs. B Counterfactual Outcomes (16K MPS vs. 128K CUDA transfer)
    ax = axes[1]
    cats = ["Follow 1st\n(Switched)", "Follow 75%\n(Control)", "Same Orig\nRow-1 ID", "Same\nTarget", "A/B Cap\nRate (%)"]
    xb = np.arange(len(cats))
    wb = 0.2

    def _ab_vec(summ: dict[str, Any], arm: str) -> list[float]:
        ab = summ["ab_counterfactual"][arm]["all_extracted"]
        n = max(ab["n_groups"], 1)
        return [
            ab["follow_current_first_and_switched"]["rate_pct"],
            ab["follow_current_row75_and_switched_control"]["rate_pct"],
            round(100.0 * ab["same_uuid_twice"]["orig_row1_val"] / n, 1),
            round(100.0 * ab["same_uuid_twice"]["target_val"] / n, 1),
            ab["censoring"]["ab_cap4096_rate_pct"],
        ]

    n128 = summary_128k["n_groups"]
    ax.bar(xb - 1.5 * wb, _ab_vec(summary_16k, "baseline"), wb, label="16K Base (n=16)", color="#1f77b4")
    ax.bar(xb - 0.5 * wb, _ab_vec(summary_16k, "scaled"), wb, label="16K Scaled (n=16)", color="#aec7e8")
    ax.bar(xb + 0.5 * wb, _ab_vec(summary_128k, "baseline"), wb, label=f"128K Base (n={n128})", color="#ff7f0e")
    ax.bar(xb + 1.5 * wb, _ab_vec(summary_128k, "scaled"), wb, label=f"128K Scaled (n={n128})", color="#ffbb78")
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("Percent of Groups / A-B Pairs (%)")
    ax.set_ylim(0, 105)
    ax.set_title("B. A vs. B Counterfactual (16K MPS & 128K CUDA Separate)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel C: Frozen Layer-14 Q·K Margins (last_question_pos): Legacy vs. Supplemental UUID-only
    ax = axes[2]
    q_rows = [r for r in probe_diag["frozen_l14_per_pass"] if r["role"] == "last_question_pos"]
    labels_c = ["Legacy\n(All Body)", "UUID Any\n(Supp.)", "UUID Key\n(Supp.)", "UUID Val\n(Supp.)"]
    xc = np.arange(len(labels_c))
    wc = 0.35
    for idx_arm, (arm, col) in enumerate((("baseline", "#2ca02c"), ("scaled", "#98df8a"))):
        sub = [r for r in q_rows if r["arm"] == arm]
        meds = [
            float(np.median([r["legacy_margin_total"] for r in sub])),
            float(np.median([r["uuid_any_margin_total"] for r in sub])),
            float(np.median([r["uuid_key_margin_total"] for r in sub])),
            float(np.median([r["uuid_value_margin_total"] for r in sub])),
        ]
        q25 = [
            float(np.percentile([r["legacy_margin_total"] for r in sub], 25)),
            float(np.percentile([r["uuid_any_margin_total"] for r in sub], 25)),
            float(np.percentile([r["uuid_key_margin_total"] for r in sub], 25)),
            float(np.percentile([r["uuid_value_margin_total"] for r in sub], 25)),
        ]
        q75 = [
            float(np.percentile([r["legacy_margin_total"] for r in sub], 75)),
            float(np.percentile([r["uuid_any_margin_total"] for r in sub], 75)),
            float(np.percentile([r["uuid_key_margin_total"] for r in sub], 75)),
            float(np.percentile([r["uuid_value_margin_total"] for r in sub], 75)),
        ]
        yerr = [
            [max(0.0, m - lo) for m, lo in zip(meds, q25)],
            [max(0.0, hi - m) for m, hi in zip(meds, q75)],
        ]
        ax.bar(
            xc + (-0.5 + idx_arm) * wc,
            meds,
            wc,
            yerr=yerr,
            capsize=3,
            label=f"{arm.title()} (median ± IQR)",
            color=col,
        )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c, fontsize=8)
    ax.set_ylabel("Q·K Margin (Target − Competitor, logits)")
    ax.set_title(
        f"C. Frozen L14 Heads @ last_question_pos (n={probe_diag['n_local_groups_probed']}g)"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="best")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return sha256_file(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local-batches",
        nargs="+",
        type=Path,
        default=[
            ROOT / "results/retrieval_v3/phase1_local_16k/batch_00_g00_07",
            ROOT / "results/retrieval_v3/phase1_local_16k/batch_01_g08_15_attempt02",
        ],
    )
    parser.add_argument(
        "--l4-results-dir",
        type=Path,
        default=ROOT / "results/retrieval_v3/phase1_l4_128k/modal_l4/cap4096",
    )
    parser.add_argument(
        "--probe-v2-dir",
        type=Path,
        default=ROOT / "results/retrieval_v3/phase1_probe_v2",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=ROOT / "models/LFM3-1.7B",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)

    # 1. Load & verify 16K MPS behavioral runs
    rows_16k, items_16k, prompts_16k, meta_16k, prov_16k = load_verified_local_16k(
        ROOT / "data/retrieval_v3/phase1_local_16k",
        args.local_batches,
    )
    scored_16k = grade_split_rows(
        raw_rows=rows_16k,
        items_by_id=items_16k,
        prompts=prompts_16k,
        tokenizer=tokenizer,
        split_label="phase1_local_16k",
        device_label="mps",
    )

    # 2. Load & verify L4 128K CUDA behavioral runs (completely separate!)
    rows_128k, items_128k, prompts_128k, meta_128k, prov_128k = load_verified_l4_128k(
        ROOT / "data/retrieval_v3/phase1_l4_128k",
        ROOT / "data/retrieval_v3/shards_l4_128k",
        args.l4_results_dir,
    )
    scored_128k = grade_split_rows(
        raw_rows=rows_128k,
        items_by_id=items_128k,
        prompts=prompts_128k,
        tokenizer=tokenizer,
        split_label="phase1_l4_128k",
        device_label="cuda",
    )

    # 3. Behavioral summaries (16K and 128K strictly separate)
    summary_16k = summarize_behavioral_split(scored_16k, variants=["A", "B", "C", "D", "E", "F"], split_name="phase1_local_16k")
    summary_128k = summarize_behavioral_split(scored_128k, variants=["A", "B", "F"], split_name="phase1_l4_128k")

    # 4. Probe v2 mechanistic analysis + behavioral join
    probe_diag = analyze_probe_v2(args.probe_v2_dir, scored_16k)

    # 5. Evaluate Phase 1 predeclared decision triggers
    pos_trigger = {}
    for arm in ("baseline", "scaled"):
        loc_ab = summary_16k["ab_counterfactual"][arm]["all_extracted"]
        l4_ab = summary_128k["ab_counterfactual"][arm]["all_extracted"]
        loc_obs = loc_ab["follow_current_first_and_switched"]["count"]
        loc_ctrl = loc_ab["follow_current_row75_and_switched_control"]["count"]
        l4_obs = l4_ab["follow_current_first_and_switched"]["count"]
        l4_ctrl = l4_ab["follow_current_row75_and_switched_control"]["count"]
        pos_trigger[arm] = {
            "local_16k_observed_first_switches": loc_obs,
            "local_16k_row75_control_switches": loc_ctrl,
            "local_16k_meets_ge4_and_gt_ctrl": bool(loc_obs >= 4 and loc_obs > loc_ctrl),
            "l4_128k_completed_groups": l4_ab["n_groups"],
            "l4_128k_observed_first_switches": l4_obs,
            "l4_128k_row75_control_switches": l4_ctrl,
            "l4_128k_meets_ge2_and_gt_ctrl": bool(l4_obs >= 2 and l4_obs > l4_ctrl),
            "combined_position_trigger_met": bool(
                loc_obs >= 4 and loc_obs > loc_ctrl and l4_obs >= 2 and l4_obs > l4_ctrl
            ),
        }

    f_l4_base = summary_128k["within_arm_variant_contrasts"]["baseline"]["F_minus_A"]["final_answer_correct"]
    f_16k_base = summary_16k["within_arm_variant_contrasts"]["baseline"]["F_minus_A"]["final_answer_correct"]
    prompt_f_trigger = {
        "l4_128k_completed_groups": prov_128k["n_groups_completed"],
        "l4_128k_planned_groups": prov_128k["n_groups_planned"],
        "l4_128k_baseline_F_minus_A_net_correct": f_l4_base["net_b_minus_a"],
        "l4_128k_meets_ge2_net_correct": bool(f_l4_base["net_b_minus_a"] >= 2),
        "local_16k_baseline_F_minus_A_net_correct": f_16k_base["net_b_minus_a"],
    }

    # Check if more local probe groups are needed for the ranking trigger
    need_more_probes = {}
    for arm in ("baseline", "scaled"):
        total_err_ab = summary_16k["explicit_wrong_group_counts"][arm]["count_AB"]
        probed_err = probe_diag["ranking_trigger_evaluation"][arm]["explicit_wrong_errors"]["n_groups"]
        need_more_probes[arm] = {
            "total_16k_groups_with_explicit_wrong_AB": total_err_ab,
            "probed_groups_with_explicit_wrong_AB": probed_err,
            "additional_unprobed_error_groups": max(0, total_err_ab - probed_err),
            "recommend_probing_remaining_groups": bool(total_err_ab >= 4 and probed_err < total_err_ab and probe_diag["n_local_groups_probed"] < 16),
        }

    # 6. Write outputs
    csv_path = ROOT / "reports/retrieval_v3/phase1_source_rows.csv"
    audit_path = ROOT / "results/retrieval_v3/phase1_blinded_raw_audit.jsonl"
    mech_path = ROOT / "results/retrieval_v3/phase1_mechanistic_diagnostics.json"
    sum_path = ROOT / "results/retrieval_v3/phase1_analysis_summary.json"
    fig_path = ROOT / "reports/retrieval_v3/figures/phase1_positions.png"

    all_scored = scored_16k + scored_128k
    csv_sha = write_source_rows_csv(all_scored, csv_path)
    audit_sha = write_blinded_audit(all_scored, audit_path)
    fig_sha = make_phase1_figure(summary_16k, summary_128k, probe_diag, fig_path)

    for p in (mech_path, sum_path):
        if p.exists() and args.overwrite:
            p.unlink()

    write_new_json(mech_path, probe_diag)
    mech_sha = sha256_file(mech_path)

    span_audit_p = ROOT / "reports/retrieval_v3/probe_v2_span_audit.json"
    span_audit = json.loads(span_audit_p.read_text(encoding="utf-8")) if span_audit_p.is_file() else None

    final_summary = {
        "schema_version": "retrieval_v3_phase1_analysis_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "local_16k": prov_16k,
            "l4_128k": prov_128k,
            "probe_v2_local_binding_sha256": probe_diag["local_binding_sha256"],
            "span_audit_sha256": sha256_file(span_audit_p) if span_audit_p.is_file() else None,
            "outputs_sha256": {
                "phase1_source_rows_csv": csv_sha,
                "phase1_blinded_raw_audit_jsonl": audit_sha,
                "phase1_mechanistic_diagnostics_json": mech_sha,
                "phase1_positions_png": fig_sha,
            },
        },
        "span_audit_summary": {
            "original_pilot_competitor_classes": (span_audit or {}).get("original_pilot", {}).get("competitor_classes"),
            "local_16k_target_key_shift_range": {
                v: [min(vals), max(vals)]
                for v, vals in ((span_audit or {}).get("splits", {}).get("phase1_local_16k", {}).get("target_key_shift_tokens_vs_A", {})).items()
            },
            "l4_128k_target_key_shift_range": {
                v: [min(vals), max(vals)]
                for v, vals in ((span_audit or {}).get("splits", {}).get("phase1_l4_128k", {}).get("target_key_shift_tokens_vs_A", {})).items()
            },
        },
        "local_16k_mps": summary_16k,
        "l4_128k_cuda": summary_128k,
        "trigger_evaluation": {
            "position_specific_trigger": pos_trigger,
            "prompt_F_remedy_trigger": prompt_f_trigger,
            "ranking_trigger_probed": probe_diag["ranking_trigger_evaluation"],
            "additional_probe_check": need_more_probes,
        },
    }
    write_new_json(sum_path, final_summary)

    print(json.dumps({
        "status": "ok",
        "local_16k_groups": summary_16k["n_groups"],
        "l4_128k_groups_completed": summary_128k["n_groups"],
        "l4_128k_omitted_shards": prov_128k["omitted_shards"],
        "probe_v2_groups": probe_diag["n_local_groups_probed"],
        "position_trigger": pos_trigger,
        "prompt_f_trigger": prompt_f_trigger,
        "additional_probe_check": need_more_probes,
        "outputs": final_summary["provenance"]["outputs_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()

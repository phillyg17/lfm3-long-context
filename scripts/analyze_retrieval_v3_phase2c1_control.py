#!/usr/bin/env python3
"""
Phase 2C-1 Matched Prose Control Offline Analyzer & Plotter (`todo_retrieval_phase2c1_control.md` §§3–5):
  - Strictly offline. Preserves all prior Phase 2C-1 files untouched; writes only into the
    specified `reports/retrieval_v3/phase2c1_control/` and `results/retrieval_v3/phase2c1_control/`
    directories (or temporary directories during testing).
  - Verifies parent §4 data hashes, score-blind operational summary, raw JSONL SHA256 hashes,
    protocol & pilot bindings, budget journal stop flags,
    mask alignment hashes (`q1 == q2` and exact parent §5 hashes), and complete 16/16 schedule.
  - Independently regrades all 16 answers using frozen `final_answer_correct_v1`
    (`grade_phase2b1_item_offline`) against the original `mid_0` prose prompt and references,
    counting every cap hit, malformed output, and clarification in the denominator.
  - Independently recomputes all 64 prefix gaps (`16 items x {k1, k2, k5, all}`) and verifies
    agreement with stored candidate scores.
  - Computes primary masked-minus-baseline contrast (all 8 pairs, all 4 table-level differences,
    wins/losses/ties, descriptive whole-table bootstrap 95% CI with 10,000 draws, seed 42) and
    applies the exact predeclared five-outcome decision rule.
  - Computes all secondary outcomes (2-way switching at k=1,2,5,all; signed candidate gaps;
    conditional suffix log probabilities; output lengths; cap hits; exact key mentions separated
    from scorer `query_key` labels and answers; latency; memory; labeled manual missing-text
    judgments if supplied; historical Phase 2C-1 summary strictly as labeled context only).
  - On any failed provenance/mask/cache/parity/coverage check or budget stop, assigns
    `INVALID_OR_INCOMPLETE` while retaining all partial records.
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
from lfm3_lc.phase2b import (  # noqa: E402
    compute_candidate_prefix_gaps,
    evaluate_phase2b_table_prefixes,
    load_phase2b_dataset,
)
from lfm3_lc.phase2b1 import grade_phase2b1_item_offline  # noqa: E402
from lfm3_lc.phase2c1_control import (  # noqa: E402
    CONTROL_ARMS,
    CONTROL_CONDITION,
    EXPECTED_HISTORICAL_CONTEXT_HASHES,
    PARENT_PHASE2C1_EXPECTED_MASKS,
    build_phase2c1_control_schedule,
    compute_conditional_suffix_logps,
    compute_control_journal_spend,
    check_control_pilot_receipt,
    verify_control_completion,
    evaluate_phase2c1_control_decision,
    verify_phase2c1_control_input_hashes,
)
from lfm3_lc.provenance import sha256_file, sha256_json  # noqa: E402
from run_retrieval_v3_phase2c1_control_eval import verify_phase2c1_control_eval_rows  # noqa: E402


def _load_historical_context(summary_path: Path | None) -> dict[str, Any]:
    """Load reviewed Phase 2C-1 summary strictly as labeled historical context only."""
    if summary_path is None or not summary_path.is_file():
        return {
            "available": False,
            "context_only_never_paired_with_fresh_control_arms": True,
            "note": "Historical Phase 2C-1 summary not provided.",
        }
    actual_sha = sha256_file(summary_path)
    expected_sha = EXPECTED_HISTORICAL_CONTEXT_HASHES["results/retrieval_v3/phase2c1/analysis_summary.json"]
    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    dense_full = (doc.get("by_cell") or {}).get("mid_1118__mask_all_1118") or {}
    dense_base = (doc.get("by_cell") or {}).get("mid_1118__baseline_unhooked") or {}
    return {
        "available": True,
        "context_only_never_paired_with_fresh_control_arms": True,
        "source_path": str(summary_path),
        "source_sha256": actual_sha,
        "matches_reviewed_sha256": bool(actual_sha == expected_sha),
        "parent_protocol_status": (doc.get("decision") or {}).get("decision"),
        "parent_behavioral_descriptive_outcome": (doc.get("behavioral_outcome") or {}).get("decision"),
        "dense_mid1118_mask_all_1118_context": {
            "free_correct": dense_full.get("free_correct"),
            "n_items": dense_full.get("n_items"),
            "mean_output_tokens": dense_full.get("mean_output_tokens"),
            "k1_switches": ((dense_full.get("prefix_gaps") or {}).get("k1") or {}).get("tables_switched_both"),
            "all_switches": ((dense_full.get("prefix_gaps") or {}).get("all") or {}).get("tables_switched_both"),
        },
        "dense_mid1118_baseline_context": {
            "free_correct": dense_base.get("free_correct"),
            "n_items": dense_base.get("n_items"),
            "mean_output_tokens": dense_base.get("mean_output_tokens"),
        },
        "historical_phase2b1_mid0_rtx4500_context": {
            "free_correct": 8,
            "n_items": 8,
            "mean_output_tokens": 23.25,
            "note": "Historical Phase 2B.1 unmasked prose on RTX PRO 4500 (different GPU; context only).",
        },
    }


def _validate_manual_annotations(
    manual_annotations_path: Path | None,
    valid_cell_ids: set[str],
    valid_item_ids: set[str],
) -> dict[str, Any]:
    """Validate optional manual missing-text judgments; explicitly labeled as diagnostic only."""
    base = {
        "is_manual_diagnostic": True,
        "overrides_primary_interpretation": False,
        "source_path": str(manual_annotations_path) if manual_annotations_path else None,
        "n_judgments": 0,
        "judgments": [],
    }
    if manual_annotations_path is None:
        return base
    if not manual_annotations_path.is_file():
        raise FileNotFoundError(f"Manual annotations file not found: {manual_annotations_path}")
    raw = json.loads(manual_annotations_path.read_text(encoding="utf-8"))
    entries = raw.get("judgments", raw) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ValueError("Manual annotations JSON must contain a list of judgment entries")
    cleaned: list[dict[str, Any]] = []
    for idx, ent in enumerate(entries):
        if not isinstance(ent, dict):
            raise ValueError(f"Manual judgment entry {idx} must be a dict")
        cid = str(ent.get("cell_id", "")).strip()
        iid = str(ent.get("item_id", "")).strip()
        arm = str(ent.get("arm", "")).strip()
        lbl = str(ent.get("judgment_label", "")).strip()
        if not cid or not iid or not arm or not lbl:
            raise ValueError(f"Manual judgment entry {idx} missing required field (cell_id, item_id, arm, judgment_label)")
        if cid not in valid_cell_ids or iid not in valid_item_ids:
            raise ValueError(f"Manual judgment entry {idx} references unknown cell_id={cid!r} or item_id={iid!r}")
        cleaned.append(
            {
                "cell_id": cid,
                "item_id": iid,
                "arm": arm,
                "judgment_label": lbl,
                "manual_note": str(ent.get("manual_note", "")),
                "is_manual_judgment": True,
            }
        )
    base["n_judgments"] = len(cleaned)
    base["judgments"] = cleaned
    return base


def _render_summary_figure(
    *,
    fig_path: Path,
    by_arm: dict[str, dict[str, Any]],
    decision: dict[str, Any],
) -> None:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=180)
    status_tag = decision["decision"]
    fig.suptitle(
        f"LFM3-1.7B Phase 2C-1 Matched Prose Control (mid_0, n=4 Tables / 8 Prompts per Arm) — {status_tag}",
        fontsize=11.0,
        fontweight="bold",
        y=0.98,
    )

    arms = list(CONTROL_ARMS)
    labels = ["baseline_unhooked\n(0 hooks)", "mask_prose_keep_two\n(dense full-mask pos)"]
    colors = ["#2ca02c", "#1f77b4"]
    x = np.arange(len(arms))

    # Panel A: Free accuracy (/8) & k=1 two-way switches (/4)
    ax = axes[0]
    w = 0.34
    free_rates = [by_arm[a]["free_rate_pct"] if a in by_arm else 0.0 for a in arms]
    k1_rates = [
        (100.0 * by_arm[a]["prefix_gaps"]["k1"]["tables_switched_both"] / 4.0)
        if (a in by_arm and by_arm[a]["prefix_gaps"]["k1"]["tables_switched_both"] is not None)
        else 0.0
        for a in arms
    ]
    ax.bar(x - w / 2, free_rates, width=w, color=colors, edgecolor="black", linewidth=0.6)
    ax.bar(x + w / 2, k1_rates, width=w, color=colors, alpha=0.38, hatch="//", edgecolor="black", linewidth=0.6)
    for i, a in enumerate(arms):
        if a in by_arm:
            ax.text(
                x[i] - w / 2,
                free_rates[i] + 3.0,
                f"{by_arm[a]['free_correct']}/{by_arm[a]['n_items']}",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )
            sw = by_arm[a]["prefix_gaps"]["k1"]["tables_switched_both"]
            if sw is not None:
                ax.text(x[i] + w / 2, k1_rates[i] + 3.0, f"{sw}/4", ha="center", fontsize=8.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 126)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Free Accuracy / k=1 Switch Rate (%)")
    ax.set_title("A. Primary Retrieval & k=1 Switching")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(
        handles=[
            Patch(facecolor="#555555", edgecolor="black", linewidth=0.6, label="Free correct (/8)"),
            Patch(facecolor="#555555", alpha=0.38, hatch="//", edgecolor="black", linewidth=0.6, label="k=1 switches (/4)"),
        ],
        fontsize=7.8,
        loc="upper center",
        ncol=2,
        framealpha=0.92,
    )

    # Panel B: Median table D_k(q1) - D_k(q2) across k=1,2,5,all
    ax = axes[1]
    k_keys = ["k1", "k2", "k5", "all"]
    k_xs = np.arange(len(k_keys))
    markers = ["o", "s"]
    for i, a in enumerate(arms):
        if a in by_arm and all(by_arm[a]["prefix_gaps"][kk]["median_table_D_diff"] is not None for kk in k_keys):
            ys = [by_arm[a]["prefix_gaps"][kk]["median_table_D_diff"] for kk in k_keys]
            ax.plot(k_xs, ys, marker=markers[i], linewidth=2.0, color=colors[i], label=a)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xticks(k_xs)
    ax.set_xticklabels(["1 tok", "2 tok", "5 tok", "All tok"], fontsize=8.5)
    ax.set_ylabel("Median Table D_k(q1) - D_k(q2) (nats)")
    ax.set_title("B. Multi-Prefix Candidate Separation")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.0, loc="best")

    # Panel C: Mean Output Length & Key Mentions / Scorer query_key
    ax = axes[2]
    out_means = [by_arm[a]["output_tokens"]["mean"] if a in by_arm else 0.0 for a in arms]
    bars = ax.bar(x, out_means, width=0.45, color=colors, edgecolor="black", linewidth=0.6)
    for bar, a in zip(bars, arms):
        if a in by_arm:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + max(out_means + [10.0]) * 0.03,
                f"{h:.1f} tok\ncaps={by_arm[a]['cap_hits']}\nkey_m={by_arm[a]['exact_key_mentions']}/{by_arm[a]['n_items']}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, max(out_means + [50.0]) * 1.32)
    ax.set_ylabel("Mean Output Tokens")
    ax.set_title("C. Output Length, Caps & Exact Key Mentions")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0.01, 1, 0.92])
    plt.savefig(fig_path, dpi=180)
    plt.close(fig)


def analyze_phase2c1_control_run(
    *,
    data_root: Path,
    run_dir: Path,
    reports_dir: Path,
    out_json: Path,
    protocol_path: Path | None = None,
    pilot_report_path: Path | None = None,
    journal_path: Path | None = None,
    historical_phase2c1_summary: Path | None = None,
    manual_annotations_path: Path | None = None,
    verify_historical_context_files: bool = True,
) -> dict[str, Any]:
    """
    Independently verify provenance, masks, pilot/budget receipts, 16-cell schedule, 64 prefix
    gaps, and offline grades for a Phase 2C-1 matched prose control run, writing item/table CSVs,
    summary figure, and `analysis_summary.json`.

    Never discards partial records: if any provenance, mask, cache, parity, coverage, or budget
    stop check fails, assigns `INVALID_OR_INCOMPLETE` and retains all partial graded records.
    """
    invalid_reasons: list[str] = []

    # 1. Input dataset hash verification
    try:
        verify_phase2c1_control_input_hashes(
            data_root,
            repo_root=ROOT,
            verify_historical_context_files=verify_historical_context_files,
        )
    except Exception as exc:  # noqa: BLE001
        invalid_reasons.append(f"Input dataset provenance check failed: {exc}")

    dev_items, dev_prompts, _ = load_phase2b_dataset(data_root / "dev_64k")
    schedule = build_phase2c1_control_schedule(dev_items)
    tables = [tid for tid, _ in schedule]
    flat_cells = [c for _, grp in schedule for c in grp]
    flat_ids = [c["cell_id"] for c in flat_cells]
    cells_by_id = {c["cell_id"]: c for c in flat_cells}
    items_by_id = {c["item_id"]: c["item_meta"] for c in flat_cells}

    # 2. Load operational summary, manifest, and raw JSONLs (retaining partial records on failure!)
    sum_p = run_dir / "summary.json"
    man_p = run_dir / "run_manifest.json"
    resp_p = run_dir / "raw/responses.jsonl"
    cand_p = run_dir / "raw/candidate_scores.jsonl"

    op_sum: dict[str, Any] | None = None
    run_man: dict[str, Any] | None = None
    if sum_p.is_file():
        try:
            op_sum = p1_an.check_operational_summary_no_scores(sum_p)
        except Exception as exc:  # noqa: BLE001
            invalid_reasons.append(f"Operational summary score-blindness check failed: {exc}")
            op_sum = json.loads(sum_p.read_text(encoding="utf-8"))
    else:
        invalid_reasons.append(f"Missing completed operational summary.json in {run_dir}")

    if man_p.is_file():
        run_man = json.loads(man_p.read_text(encoding="utf-8"))
    else:
        invalid_reasons.append(f"Missing run_manifest.json in {run_dir}")

    # Load raw rows from assembled raw/ or fall back to partial shards/ so partial records are retained
    gen_rows: list[dict[str, Any]] = []
    cand_rows: list[dict[str, Any]] = []
    if resp_p.is_file():
        gen_rows = [json.loads(l) for l in resp_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if cand_p.is_file():
        cand_rows = [json.loads(l) for l in cand_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not gen_rows and (run_dir / "shards").is_dir():
        for sh_name in ("shard_0", "shard_1"):
            sr = run_dir / "shards" / sh_name / "raw/responses.jsonl"
            sc = run_dir / "shards" / sh_name / "raw/candidate_scores.jsonl"
            if sr.is_file():
                gen_rows.extend(json.loads(l) for l in sr.read_text(encoding="utf-8").splitlines() if l.strip())
            if sc.is_file():
                cand_rows.extend(json.loads(l) for l in sc.read_text(encoding="utf-8").splitlines() if l.strip())
        if gen_rows:
            invalid_reasons.append("Loaded partial shard records directly; assembled raw files missing")

    if op_sum is not None:
        if resp_p.is_file() and sha256_file(resp_p) != op_sum.get("responses_jsonl_sha256"):
            invalid_reasons.append("responses.jsonl SHA256 mismatch vs summary.json")
        if cand_p.is_file() and sha256_file(cand_p) != op_sum.get("candidate_scores_jsonl_sha256"):
            invalid_reasons.append("candidate_scores.jsonl SHA256 mismatch vs summary.json")

    binding = (op_sum or run_man or {}).get("binding") or {}
    binding_sha = (op_sum or run_man or {}).get("binding_sha256")

    if not binding or sha256_json(binding) != binding_sha or (run_man or {}).get("binding") != binding or (run_man or {}).get("binding_sha256") != binding_sha:
        invalid_reasons.append("Manifest and summary bindings must match their recomputed SHA256")
    if not (run_man or {}).get("mask_summary"):
        invalid_reasons.append("Missing mask summary")
    for key, path in (("protocol", protocol_path), ("pilot report", pilot_report_path), ("budget journal", journal_path)):
        if path is None:
            invalid_reasons.append(f"Missing required {key}")

    # 3. Protocol binding check
    if protocol_path is not None:
        if not protocol_path.is_file():
            invalid_reasons.append(f"Missing protocol file: {protocol_path}")
        else:
            if "DRAFT" in protocol_path.name.upper():
                invalid_reasons.append(f"Scored run bound to DRAFT protocol: {protocol_path.name}")
            p_sha = sha256_file(protocol_path)
            if binding.get("protocol_sha256") != p_sha:
                invalid_reasons.append(
                    f"Protocol SHA256 mismatch: binding={binding.get('protocol_sha256')} != file={p_sha}"
                )

    # 4. Pilot parity/cache receipt check
    pilot_check_info: dict[str, Any] | None = None
    if pilot_report_path is not None:
        p_ok, p_reasons, pilot_check_info = check_control_pilot_receipt(
            pilot_report_path, binding.get("pilot_report_sha256")
        )
        if not p_ok:
            invalid_reasons.extend(p_reasons)

    # 5. Persistent budget journal & stop-flag check
    budget_reconciliation: dict[str, Any] | None = None
    if journal_path is not None:
        if not journal_path.is_file():
            invalid_reasons.append(f"Missing budget journal: {journal_path}")
        else:
            j_doc = json.loads(journal_path.read_text(encoding="utf-8"))
            spend = compute_control_journal_spend(j_doc)
            try:
                verify_control_completion(j_doc, run_dir, op_sum or {}, protocol_path)
            except (KeyError, TypeError, ValueError, OSError) as exc:
                invalid_reasons.append(f"Unverified control receipts: {exc}")
            if j_doc.get("stop_flag"):
                invalid_reasons.append(
                    f"Budget stop recorded in journal ({journal_path.name}): "
                    f"{(j_doc.get('stop_event') or {}).get('refusal_reasons')}"
                )
            budget_reconciliation = {
                "journal_path": str(journal_path),
                "journal_sha256": sha256_file(journal_path),
                "run_id": j_doc.get("run_id"),
                "policy_sha256": j_doc.get("policy_sha256"),
                "stop_flag": bool(j_doc.get("stop_flag")),
                "stop_event": j_doc.get("stop_event"),
                "spend_summary": spend,
                "n_entries": len(j_doc.get("entries", [])),
                "n_reconciliations": len(j_doc.get("billing_reconciliations", [])),
            }

    # 6. Verify expected mask hashes (q1 == q2 and exact match to parent §5) + full row validation
    expected_mask_sha_by_cell = {cid: cells_by_id[cid]["expected_mask_sha256"] for cid in flat_ids}
    expected_n_visible_by_cell = {cid: cells_by_id[cid]["expected_visible_prompt_tokens"] for cid in flat_ids}
    if run_man is not None and isinstance(run_man.get("mask_summary"), dict):
        msum = run_man["mask_summary"]
        for tid in tables:
            c1 = f"{tid}_mid_0_q1__mask_prose_keep_two"
            c2 = f"{tid}_mid_0_q2__mask_prose_keep_two"
            h1 = (msum.get(c1) or {}).get("mask_sha256")
            h2 = (msum.get(c2) or {}).get("mask_sha256")
            exp_h = PARENT_PHASE2C1_EXPECTED_MASKS[("dev_64k", tid)]["mask_sha256"]
            if h1 != h2 or h1 != exp_h:
                invalid_reasons.append(f"Saved manifest mask hash mismatch on {tid}: q1={h1}, q2={h2}, expected={exp_h}")

    if binding_sha and binding.get("device"):
        try:
            verify_phase2c1_control_eval_rows(
                gen_rows=gen_rows,
                cand_rows=cand_rows,
                cells_by_id=cells_by_id,
                expected_cell_ids=flat_ids,
                expected_mask_sha_by_cell=expected_mask_sha_by_cell,
                expected_binding_sha=str(binding_sha),
                expected_device="cuda",
                expected_cap=4096,
                expected_n_visible_by_cell=expected_n_visible_by_cell,
            )
        except Exception as exc:  # noqa: BLE001
            invalid_reasons.append(f"Row/coverage verification failed: {exc}")
    else:
        invalid_reasons.append("Missing binding_sha256 or device in run manifest/summary")

    # 7. Independently regrade all available responses & recompute all prefix gaps (up to 64 gaps)
    cand_by_cid: dict[str, dict[str, Any]] = {}
    for rc in cand_rows:
        cid = rc.get("cell_id")
        if cid and cid not in cand_by_cid:
            cand_by_cid[cid] = rc

    scored_rows: list[dict[str, Any]] = []
    recomputed_prefix_gap_count = 0
    prefix_gap_mismatches = 0
    arm_rank = {arm: idx for idx, arm in enumerate(CONTROL_ARMS)}

    # Sort deterministically by table, arm, query (keeping first occurrence if corrupt duplicates exist)
    seen_scored: set[str] = set()
    valid_gen_rows = [r for r in gen_rows if r.get("cell_id") in cells_by_id]
    for r in sorted(
        valid_gen_rows,
        key=lambda x: (
            int(cells_by_id[x["cell_id"]]["table_index"]),
            arm_rank.get(x.get("arm", ""), 99),
            cells_by_id[x["cell_id"]]["query_tag"],
        ),
    ):
        cid = r["cell_id"]
        if cid in seen_scored:
            continue
        seen_scored.add(cid)
        cell = cells_by_id[cid]
        iid = cell["item_id"]
        it = items_by_id[iid]

        # Independent offline grading using frozen final_answer_correct_v1 on original mid_0 prose prompt
        g = grade_phase2b1_item_offline(
            raw_generation=str(r["raw_generation"]),
            hit_cap=bool(r["hit_cap"]),
            stop_reason=str(r["stop_reason"]),
            item_meta=it,
            prompt_text=dev_prompts[iid],
        )

        rc = cand_by_cid.get(cid)
        sign = 1.0 if it["query_tag"] == "q1" else -1.0
        pg_recomp: dict[str, Any] = {}
        suffix_lp: dict[str, Any] = {}
        cand_sec = None
        if rc is not None and "v1" in rc and "v2" in rc:
            v1_lps = [float(x) for x in rc["v1"]["token_logps"]]
            v2_lps = [float(x) for x in rc["v2"]["token_logps"]]
            pg_recomp = compute_candidate_prefix_gaps(v1_token_logps=v1_lps, v2_token_logps=v2_lps)
            stored_pg = rc.get("prefix_gaps") or {}
            for k_lbl in ("k1", "k2", "k5", "all"):
                recomputed_prefix_gap_count += 1
                st_val = (stored_pg.get(k_lbl) or {}).get("D_v1_minus_v2")
                rc_val = pg_recomp[k_lbl]["D_v1_minus_v2"]
                if st_val is None or not np.isfinite(rc_val) or st_val != rc_val:
                    prefix_gap_mismatches += 1
            suffix_lp = compute_conditional_suffix_logps(
                v1_token_logps=v1_lps, v2_token_logps=v2_lps, query_tag=it["query_tag"]
            )
            cand_sec = float(rc["total_cand_seconds"])

        mem = r.get("memory_measurements") or {}
        row_out: dict[str, Any] = {
            "cell_id": cid,
            "item_id": iid,
            "reference_dense_item_id": cell["reference_dense_item_id"],
            "table_id": it["table_id"],
            "table_index": int(it["table_index"]),
            "condition": CONTROL_CONDITION,
            "arm": cell["arm"],
            "query_tag": it["query_tag"],
            "input_tokens": int(r["input_tokens"]),
            "n_masked_tokens": int(r.get("n_masked_tokens", 0)),
            "n_visible_prompt_tokens": int(r.get("n_visible_prompt_tokens", r["input_tokens"])),
            "mask_sha256": r.get("mask_sha256"),
            "output_tokens": int(r["output_tokens"]),
            "hit_cap": bool(r["hit_cap"]),
            "stop_reason": str(r["stop_reason"]),
            "prefill_seconds": float(r.get("prefill_seconds", 0.0)),
            "decode_seconds": float(r.get("decode_seconds", 0.0)),
            "gen_seconds": float(r["total_seconds"]),
            "cand_seconds": cand_sec,
            "cuda_peak_allocated_mb": mem.get("cuda_peak_allocated_mb"),
            "cuda_peak_reserved_mb": mem.get("cuda_peak_reserved_mb"),
            "process_peak_rss_mb": mem.get("process_peak_rss_mb"),
            **g,
        }
        for k_lbl in ("k1", "k2", "k5", "all"):
            d_val = pg_recomp[k_lbl]["D_v1_minus_v2"] if k_lbl in pg_recomp else None
            row_out[f"D_{k_lbl}_v1_minus_v2"] = d_val
            row_out[f"signed_D_{k_lbl}_target_minus_alt"] = (
                round(sign * float(d_val), 8) if d_val is not None else None
            )
            row_out[f"pref_correct_{k_lbl}"] = int(sign * float(d_val) > 0) if d_val is not None else None
            row_out[f"pref_tie_{k_lbl}"] = int(float(d_val) == 0.0) if d_val is not None else None
        for sk in (
            "n_candidate_tokens",
            "k1_target_logp",
            "k1_alt_logp",
            "k1_target_minus_alt",
            "suffix_tok1_end_target_logp",
            "suffix_tok1_end_alt_logp",
            "suffix_tok2_end_target_logp",
            "suffix_tok2_end_alt_logp",
            "all_target_logp",
            "all_alt_logp",
            "all_target_minus_alt",
        ):
            row_out[sk] = suffix_lp.get(sk)
        scored_rows.append(row_out)

    if prefix_gap_mismatches > 0:
        invalid_reasons.append(f"{prefix_gap_mismatches} stored prefix gap(s) disagreed with recomputed token_logps")
    if len(scored_rows) == 16 and recomputed_prefix_gap_count != 64:
        invalid_reasons.append(f"Expected 64 recomputed prefix gaps, got {recomputed_prefix_gap_count}")

    scored_by_taq = {(r["table_id"], r["arm"], r["query_tag"]): r for r in scored_rows}

    # 8. Table-level arm rows (`phase2c1_control_tables.csv`)
    table_rows: list[dict[str, Any]] = []
    for arm in CONTROL_ARMS:
        for t in tables:
            r1 = scored_by_taq.get((t, arm, "q1"))
            r2 = scored_by_taq.get((t, arm, "q2"))
            if r1 is None or r2 is None:
                continue
            c1 = cand_by_cid.get(r1["cell_id"])
            c2 = cand_by_cid.get(r2["cell_id"])
            psw = None
            if c1 is not None and c2 is not None:
                psw = evaluate_phase2b_table_prefixes(
                    q1_v1_logps=c1["v1"]["token_logps"],
                    q1_v2_logps=c1["v2"]["token_logps"],
                    q2_v1_logps=c2["v1"]["token_logps"],
                    q2_v2_logps=c2["v2"]["token_logps"],
                )
            t_row: dict[str, Any] = {
                "table_id": t,
                "condition": CONTROL_CONDITION,
                "arm": arm,
                "n_masked_tokens": r1["n_masked_tokens"],
                "n_visible_prompt_tokens": r1["n_visible_prompt_tokens"],
                "free_q1": r1["final_answer_correct"],
                "free_q2": r2["final_answer_correct"],
                "free_sum": r1["final_answer_correct"] + r2["final_answer_correct"],
                "free_both": int(r1["final_answer_correct"] == 1 and r2["final_answer_correct"] == 1),
                "caps": int(r1["hit_cap"]) + int(r2["hit_cap"]),
                "exact_key_mentions": int(r1["mentions_gold_key"]) + int(r2["mentions_gold_key"]),
                "scorer_query_key_labels": int(r1["key_echo_error"]) + int(r2["key_echo_error"]),
                "mean_out_tokens": round(0.5 * (r1["output_tokens"] + r2["output_tokens"]), 2),
                "mean_gen_s": round(0.5 * (r1["gen_seconds"] + r2["gen_seconds"]), 2),
                "mean_cand_s": (
                    round(0.5 * (r1["cand_seconds"] + r2["cand_seconds"]), 2)
                    if (r1["cand_seconds"] is not None and r2["cand_seconds"] is not None)
                    else None
                ),
            }
            for k_lbl in ("k1", "k2", "k5", "all"):
                t_row[f"{k_lbl}_switch"] = int(psw[k_lbl]["switched_both_directions"]) if psw else None
                t_row[f"{k_lbl}_tie"] = int(psw[k_lbl]["has_tie"]) if psw else None
                t_row[f"{k_lbl}_D_diff"] = psw[k_lbl]["D_diff_q1_minus_q2"] if psw else None
            table_rows.append(t_row)

    # 9. Per-arm summaries (all secondary outcomes)
    by_arm: dict[str, dict[str, Any]] = {}
    for arm in CONTROL_ARMS:
        sub = [r for r in scored_rows if r["arm"] == arm]
        tsub = [r for r in table_rows if r["arm"] == arm]
        if not sub:
            continue
        prefix_sum: dict[str, Any] = {}
        for k_lbl in ("k1", "k2", "k5", "all"):
            diffs = [r[f"{k_lbl}_D_diff"] for r in tsub if r.get(f"{k_lbl}_D_diff") is not None]
            signed_ds = [r[f"signed_D_{k_lbl}_target_minus_alt"] for r in sub if r.get(f"signed_D_{k_lbl}_target_minus_alt") is not None]
            sws = [r[f"{k_lbl}_switch"] for r in tsub if r.get(f"{k_lbl}_switch") is not None]
            ties_t = [r[f"{k_lbl}_tie"] for r in tsub if r.get(f"{k_lbl}_tie") is not None]
            prefs = [r[f"pref_correct_{k_lbl}"] for r in sub if r.get(f"pref_correct_{k_lbl}") is not None]
            ties_p = [r[f"pref_tie_{k_lbl}"] for r in sub if r.get(f"pref_tie_{k_lbl}") is not None]
            prefix_sum[k_lbl] = {
                "prompts_correct_pref": sum(prefs) if prefs else None,
                "prompts_tie": sum(ties_p) if ties_p else None,
                "tables_switched_both": sum(sws) if len(sws) == len(tsub) and tsub else None,
                "tables_with_tie": sum(ties_t) if ties_t else None,
                "median_table_D_diff": round(statistics.median(diffs), 4) if diffs else None,
                "mean_table_D_diff": round(statistics.mean(diffs), 4) if diffs else None,
                "mean_signed_D_target_minus_alt": round(statistics.mean(signed_ds), 4) if signed_ds else None,
            }

        def _mean_opt(key: str, digits: int = 6) -> float | None:
            vals = [float(r[key]) for r in sub if r.get(key) is not None]
            return round(statistics.mean(vals), digits) if vals else None

        def _max_opt(key: str, digits: int = 1) -> float | None:
            vals = [float(r[key]) for r in sub if r.get(key) is not None]
            return round(max(vals), digits) if vals else None

        outs = [int(r["output_tokens"]) for r in sub]
        gen_ts = [float(r["gen_seconds"]) for r in sub]
        cand_ts = [float(r["cand_seconds"]) for r in sub if r.get("cand_seconds") is not None]
        by_arm[arm] = {
            "condition": CONTROL_CONDITION,
            "arm": arm,
            "n_items": len(sub),
            "n_tables_complete": len(tsub),
            "free_correct": sum(int(r["final_answer_correct"]) for r in sub),
            "free_rate_pct": round(100.0 * sum(int(r["final_answer_correct"]) for r in sub) / len(sub), 2),
            "free_both_tables": sum(int(r["free_both"]) for r in tsub),
            "cap_hits": sum(1 for r in sub if r["hit_cap"]),
            "exact_key_mentions": sum(1 for r in sub if r["mentions_gold_key"]),
            "scorer_query_key_labels": sum(1 for r in sub if r["key_echo_error"]),
            "mentions_gold_val": sum(1 for r in sub if r["mentions_gold_val"]),
            "mentions_alt_val": sum(1 for r in sub if r["mentions_alt_val"]),
            "first_value_errors": sum(1 for r in sub if r["first_value_error"]),
            "alternate_value_errors": sum(1 for r in sub if r["alternate_value_error"]),
            "gold_mention_then_explicit_wrong": sum(1 for r in sub if r["gold_mention_then_explicit_wrong"]),
            "gold_mention_then_cap": sum(1 for r in sub if r["gold_mention_then_cap"]),
            "gold_mention_then_absent_final": sum(1 for r in sub if r["gold_mention_then_absent_final"]),
            "response_modes": dict(Counter(r["response_mode"] for r in sub)),
            "source_kinds": dict(Counter(r["source_kind"] for r in sub)),
            "output_tokens": {
                "mean": round(statistics.mean(outs), 2),
                "median": round(statistics.median(outs), 2),
                "min": min(outs),
                "max": max(outs),
                "total": sum(outs),
            },
            "latency_seconds": {
                "mean_gen": round(statistics.mean(gen_ts), 2),
                "median_gen": round(statistics.median(gen_ts), 2),
                "total_gen": round(sum(gen_ts), 2),
                "mean_cand": round(statistics.mean(cand_ts), 2) if cand_ts else None,
                "total_cand": round(sum(cand_ts), 2) if cand_ts else None,
            },
            "memory_mb": {
                "peak_cuda_allocated_mb": _max_opt("cuda_peak_allocated_mb", 1),
                "peak_cuda_reserved_mb": _max_opt("cuda_peak_reserved_mb", 1),
                "process_peak_rss_mb": _max_opt("process_peak_rss_mb", 1),
            },
            "prefix_gaps": prefix_sum,
            "conditional_suffix_logps_mean": {
                "k1_target": _mean_opt("k1_target_logp", 6),
                "k1_alt": _mean_opt("k1_alt_logp", 6),
                "k1_target_minus_alt": _mean_opt("k1_target_minus_alt", 6),
                "tok1_end_target": _mean_opt("suffix_tok1_end_target_logp", 6),
                "tok1_end_alt": _mean_opt("suffix_tok1_end_alt_logp", 6),
                "tok2_end_target": _mean_opt("suffix_tok2_end_target_logp", 6),
                "tok2_end_alt": _mean_opt("suffix_tok2_end_alt_logp", 6),
                "all_target": _mean_opt("all_target_logp", 6),
                "all_alt": _mean_opt("all_alt_logp", 6),
                "all_target_minus_alt": _mean_opt("all_target_minus_alt", 6),
            },
        }

    # 10. Primary paired contrast (`mask_prose_keep_two - baseline_unhooked`)
    pair_details: list[dict[str, Any]] = []
    per_table_contrast: dict[str, dict[str, Any]] = {}
    table_deltas: list[float] = []
    base_sum = mask_sum = wins = losses = both1 = both0 = 0
    t_imp = t_dec = t_tie = 0

    for t in tables:
        t_complete = all((t, arm, q) in scored_by_taq for arm in CONTROL_ARMS for q in ("q1", "q2"))
        if t_complete:
            tb = sum(int(scored_by_taq[(t, "baseline_unhooked", q)]["final_answer_correct"]) for q in ("q1", "q2"))
            tm = sum(int(scored_by_taq[(t, "mask_prose_keep_two", q)]["final_answer_correct"]) for q in ("q1", "q2"))
            t_net = tm - tb
            table_deltas.append(t_net / 2.0)
            if t_net > 0:
                t_imp += 1
                direction = "improved"
            elif t_net < 0:
                t_dec += 1
                direction = "declined"
            else:
                t_tie += 1
                direction = "tied"
            per_table_contrast[t] = {
                "baseline_correct": tb,
                "masked_correct": tm,
                "net_diff": t_net,
                "direction": direction,
                "complete": True,
            }
        else:
            per_table_contrast[t] = {
                "baseline_correct": None,
                "masked_correct": None,
                "net_diff": None,
                "direction": "incomplete",
                "complete": False,
            }

        for q in ("q1", "q2"):
            rb = scored_by_taq.get((t, "baseline_unhooked", q))
            rm = scored_by_taq.get((t, "mask_prose_keep_two", q))
            if rb is not None and rm is not None:
                vb = int(rb["final_answer_correct"])
                vm = int(rm["final_answer_correct"])
                base_sum += vb
                mask_sum += vm
                if vm == 1 and vb == 0:
                    wins += 1
                    p_out = "win"
                elif vm == 0 and vb == 1:
                    losses += 1
                    p_out = "loss"
                elif vm == 1 and vb == 1:
                    both1 += 1
                    p_out = "both_1"
                else:
                    both0 += 1
                    p_out = "both_0"
                pair_details.append(
                    {
                        "item_id": rb["item_id"],
                        "table_id": t,
                        "query_tag": q,
                        "baseline_correct": vb,
                        "masked_correct": vm,
                        "net_diff": vm - vb,
                        "pair_outcome": p_out,
                        "baseline_output_tokens": rb["output_tokens"],
                        "masked_output_tokens": rm["output_tokens"],
                        "baseline_hit_cap": rb["hit_cap"],
                        "masked_hit_cap": rm["hit_cap"],
                        "baseline_mentions_key": rb["mentions_gold_key"],
                        "masked_mentions_key": rm["mentions_gold_key"],
                        "baseline_scorer_query_key": rb["key_echo_error"],
                        "masked_scorer_query_key": rm["key_echo_error"],
                    }
                )

    boot = (
        _whole_table_bootstrap_diff(table_deltas, n_boot=10_000, seed=42)
        if len(table_deltas) == 4
        else {"diff_pp": None, "boot_ci95_pp": None, "n_tables": len(table_deltas), "n_boot": 10_000, "seed": 42}
    )

    valid_and_complete = bool(
        len(invalid_reasons) == 0
        and len(scored_rows) == 16
        and len(pair_details) == 8
        and len(table_deltas) == 4
    )
    if not valid_and_complete and not invalid_reasons:
        invalid_reasons.append(f"Incomplete schedule: scored_rows={len(scored_rows)}/16, pairs={len(pair_details)}/8")

    decision = evaluate_phase2c1_control_decision(
        valid_and_complete=valid_and_complete,
        invalid_reasons=invalid_reasons,
        baseline_correct=base_sum,
        masked_correct=mask_sum,
        item_wins=wins,
        item_losses=losses,
        item_both_1=both1,
        item_both_0=both0,
        tables_improved=t_imp,
        tables_declined=t_dec,
        tables_tied=t_tie,
    )

    manual_judgments = _validate_manual_annotations(
        manual_annotations_path,
        valid_cell_ids=set(flat_ids),
        valid_item_ids=set(items_by_id.keys()),
    )
    hist_ctx = _load_historical_context(historical_phase2c1_summary)

    # 11. Export CSVs and figure
    reports_dir.mkdir(parents=True, exist_ok=True)
    items_csv = reports_dir / "phase2c1_control_items.csv"
    tables_csv = reports_dir / "phase2c1_control_tables.csv"
    fig_p = reports_dir / "figures/phase2c1_control_summary.png"

    if scored_rows:
        with items_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(scored_rows[0].keys()))
            w.writeheader()
            w.writerows(scored_rows)
    if table_rows:
        with tables_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table_rows[0].keys()))
            w.writeheader()
            w.writerows(table_rows)

    _render_summary_figure(fig_path=fig_p, by_arm=by_arm, decision=decision)

    payload = {
        "schema_version": "retrieval_v3_phase2c1_control_analysis_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root),
        "run_dir": str(run_dir),
        "device": binding.get("device"),
        "protocol_sha256": binding.get("protocol_sha256"),
        "pilot_report_sha256": binding.get("pilot_report_sha256"),
        "binding_sha256": binding_sha,
        "responses_jsonl_sha256": op_sum.get("responses_jsonl_sha256") if op_sum else None,
        "candidate_scores_jsonl_sha256": op_sum.get("candidate_scores_jsonl_sha256") if op_sum else None,
        "n_expected_cells": 16,
        "n_scored_cells": len(scored_rows),
        "n_complete_pairs": len(pair_details),
        "n_recomputed_prefix_gaps": recomputed_prefix_gap_count,
        "prefix_gap_mismatches": prefix_gap_mismatches,
        "partial_records_retained": True,
        "pilot_verification": pilot_check_info,
        "budget_reconciliation": budget_reconciliation,
        "by_arm": by_arm,
        "primary_contrast_masked_minus_baseline": {
            "contrast": "mask_prose_keep_two - baseline_unhooked",
            "baseline_correct": base_sum,
            "masked_correct": mask_sum,
            "n_pairs": len(pair_details),
            "net_diff": mask_sum - base_sum,
            "item_wins": wins,
            "item_losses": losses,
            "item_both_1": both1,
            "item_both_0": both0,
            "tables_improved": t_imp,
            "tables_declined": t_dec,
            "tables_tied": t_tie,
            "per_table": per_table_contrast,
            "per_pair": pair_details,
            **boot,
        },
        "decision": decision,
        "manual_missing_text_judgments": manual_judgments,
        "historical_context_only": hist_ctx,
        "artifacts": {
            "items_csv": str(items_csv) if scored_rows else None,
            "tables_csv": str(tables_csv) if table_rows else None,
            "figure_png": str(fig_p),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Phase 2C-1 control analysis ({decision['decision']}) -> {out_json}", flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2C-1 matched prose control offline analyzer.")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/retrieval_v3/phase2b1")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--reports-dir", type=Path, default=ROOT / "reports/retrieval_v3/phase2c1_control")
    p.add_argument("--out-json", type=Path, default=ROOT / "results/retrieval_v3/phase2c1_control/analysis_summary.json")
    p.add_argument("--protocol", type=Path, default=None)
    p.add_argument("--pilot-report", type=Path, default=None)
    p.add_argument("--journal-path", type=Path, default=None)
    p.add_argument(
        "--historical-phase2c1-summary",
        type=Path,
        default=ROOT / "results/retrieval_v3/phase2c1/analysis_summary.json",
    )
    p.add_argument("--manual-annotations-json", type=Path, default=None)
    args = p.parse_args()

    def _abs(path: Path | None) -> Path | None:
        if path is None:
            return None
        return path if path.is_absolute() else (ROOT / path)

    analyze_phase2c1_control_run(
        data_root=_abs(args.data_root) or (ROOT / "data/retrieval_v3/phase2b1"),
        run_dir=_abs(args.run_dir) or args.run_dir,
        reports_dir=_abs(args.reports_dir) or (ROOT / "reports/retrieval_v3/phase2c1_control"),
        out_json=_abs(args.out_json) or (ROOT / "results/retrieval_v3/phase2c1_control/analysis_summary.json"),
        protocol_path=_abs(args.protocol),
        pilot_report_path=_abs(args.pilot_report),
        journal_path=_abs(args.journal_path),
        historical_phase2c1_summary=_abs(args.historical_phase2c1_summary),
        manual_annotations_path=_abs(args.manual_annotations_json),
    )


if __name__ == "__main__":
    main()

"""
Reproducible Mac-5 final statistical analysis, per-task CSV, canonical paired JSON,
raw-generation discordance export, and figure generation for Validation v2 13x20 screen.
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.final_answer_scorer import FINAL_ANSWER_SCORER_VERSION, score_final_answer_item  # noqa: E402
from lfm3_lc.modal_budget import record_billing_reconciliation  # noqa: E402
from lfm3_lc.provenance import sha256_file, write_new_json  # noqa: E402
from scripts.analyze_validation_v2 import (  # noqa: E402
    HARD_5_TASKS,
    paired_three_metric_analysis,
    plot_accuracy_vs_resources,
    plot_task_deltas,
    write_per_task_csv,
)

OTHER_8_TASKS = [
    "fwe",
    "niah_multikey_1",
    "niah_multiquery",
    "niah_multivalue",
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "vt",
]


def _load_map(path: Path) -> dict[str, dict[str, Any]]:
    return {r["item_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def main() -> None:
    # 1. Reconcile final live Modal billing snapshot (2026-12-15T16:37Z)
    lp = ROOT / "results/validation_v2/modal_ledger.json"
    apps = {
        "lfm3-gpu-check": 0.00563201,
        "lfm3-ruler-pilot": 0.30258309,
        "lfm3-validation-v2_modal1_cap4096": 0.23690654,
        "lfm3-validation-v2_modal1_cap512": 0.14950652,
        "lfm3-validation-v2_modal1_cap2048": 0.19097074,
        "lfm3-validation-v2_modal2_run1_day1": 0.71606700,
        "lfm3-validation-v2_modal2_run1_day2": 1.24068445,
        "lfm3-validation-v2_modal2_run2": 0.41766615,
        "lfm3-validation-v2_screen_wave1": 1.88563266,
        "lfm3-validation-v2_screen_wave2": 2.20221693,
        "lfm3-validation-v2_screen_wave3": 2.06222756,
        "lfm3-validation-v2_screen_wave4": 1.86851369,
    }
    monthly = round(sum(apps.values()), 4)
    v2_billed = round(monthly - 0.00563201 - 0.30258309, 4)
    screen_billed = round(1.88563266 + 2.20221693 + 2.06222756 + 1.86851369, 4)
    rem_promo = round(30.0 - monthly, 4)

    ledger_now = json.loads(lp.read_text(encoding="utf-8"))
    if not any(r.get("stage") == "after_screen_complete" for r in ledger_now.get("billing_reconciliations", [])):
        record_billing_reconciliation(
            lp,
            stage="after_screen_complete",
            monthly_total_billed_usd=monthly,
            v2_billed_usd=v2_billed,
            verified_remaining_promo_usd=rem_promo,
            apps=apps,
        )

    # 2. Load v2_screen_128k prompts & source_groups
    prompts: dict[str, str] = {}
    with gzip.open(ROOT / "data/validation_v2/v2_screen_128k/prompts.jsonl.gz", "rt", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                r = json.loads(ln)
                prompts[r["item_id"]] = r["prompt"]

    source_groups: dict[str, str] = {}
    for ln in (ROOT / "data/validation_v2/v2_screen_128k/items_manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            source_groups[r["item_id"]] = r.get("source_group") or r["item_id"]

    screen_root = ROOT / "results/validation_v2/modal_screen_13x20"
    merged_dir = screen_root / "merged_cap4096"

    # 3. Score both merged arms with final_answer_correct_v1
    scored_paths: dict[str, Path] = {}
    arm_total_sec: dict[str, float] = {}
    for arm in ("baseline", "scaled"):
        adir = merged_dir / arm
        resps = _load_map(adir / "raw/responses.jsonl")
        grads = _load_map(adir / "raw/graded.jsonl")
        arm_total_sec[arm] = sum(float(r["total_seconds"]) for r in resps.values())
        out_p = adir / "final_answer_scored.jsonl"
        rows = []
        for iid in sorted(resps):
            r = resps[iid]
            g = grads[iid]
            sc = score_final_answer_item(
                raw_generation=r["raw_generation"],
                task=g["task"],
                references=g["references"],
                thinking_requested=False,
                template_opened_think=False,
                hit_cap=bool(r["hit_cap"]),
                prompt_text=prompts.get(iid),
            )
            rows.append(
                {
                    "item_id": iid,
                    "arm": arm,
                    "seed": r.get("seed_used"),
                    "cap": 4096,
                    "is_derived_cap_view": False,
                    "task": g["task"],
                    "source_group": source_groups.get(iid, iid),
                    "prompt_sha256": r.get("prompt_sha256"),
                    "references": g["references"],
                    "hit_cap": bool(r["hit_cap"]),
                    "stop_reason": r["stop_reason"],
                    "output_tokens": int(r["output_tokens"]),
                    "has_repetition": bool(g.get("has_repetition", False)),
                    "opened_think": bool(g.get("opened_think", False)),
                    "closed_think": bool(g.get("closed_think", True)),
                    "extracted_span": sc["extracted_span"],
                    "normalized_answer": sc["normalized_answer"],
                    "reason": sc["reason"],
                    "official_score": sc["official_score"],
                    "strict_completion_score": sc["strict_completion_score"],
                    "final_answer_correct": int(sc["final_answer_correct"]),
                    "scorer_version": FINAL_ANSWER_SCORER_VERSION,
                }
            )
        out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
        scored_paths[arm] = out_p

    # Allocate actual billed screen USD proportionally by arm total compute seconds
    tot_arm_s = arm_total_sec["baseline"] + arm_total_sec["scaled"]
    usd_base = screen_billed * (arm_total_sec["baseline"] / tot_arm_s)
    usd_scal = screen_billed * (arm_total_sec["scaled"] / tot_arm_s)

    br = merged_dir / "baseline/raw/responses.jsonl"
    sr = merged_dir / "scaled/raw/responses.jsonl"

    all_13 = paired_three_metric_analysis(
        base_scored_jsonl=scored_paths["baseline"],
        cand_scored_jsonl=scored_paths["scaled"],
        base_responses_jsonl=br,
        cand_responses_jsonl=sr,
        tasks_filter=None,
        n_boot=10000,
        seed=42,
        cost_usd_base=usd_base,
        cost_usd_cand=usd_scal,
    )
    hard_5 = paired_three_metric_analysis(
        base_scored_jsonl=scored_paths["baseline"],
        cand_scored_jsonl=scored_paths["scaled"],
        base_responses_jsonl=br,
        cand_responses_jsonl=sr,
        tasks_filter=HARD_5_TASKS,
        n_boot=10000,
        seed=42,
    )
    other_8 = paired_three_metric_analysis(
        base_scored_jsonl=scored_paths["baseline"],
        cand_scored_jsonl=scored_paths["scaled"],
        base_responses_jsonl=br,
        cand_responses_jsonl=sr,
        tasks_filter=OTHER_8_TASKS,
        n_boot=10000,
        seed=42,
    )

    # 4. Save canonical CSV & figures
    csv_path = ROOT / "reports/validation_v2/screen_per_task.csv"
    write_per_task_csv(all_13, csv_path)
    fig2 = ROOT / "reports/validation_v2/figures/fig2_screen_task_deltas.png"
    fig3 = ROOT / "reports/validation_v2/figures/fig3_accuracy_vs_resources.png"
    plot_task_deltas(all_13, fig2, title="13-Task Paired 128K Screen Deltas (cap=4096, Modal L4)")
    plot_accuracy_vs_resources(all_13, fig3, title="128K Screen: Final-Answer Accuracy vs. Latency & VRAM")

    # 5. Collect discordant items (FAC and Strict) + error taxonomy
    b_sc = _load_map(scored_paths["baseline"])
    s_sc = _load_map(scored_paths["scaled"])
    b_rw = _load_map(br)
    s_rw = _load_map(sr)

    fac_discordant = []
    str_discordant = []
    for iid in sorted(b_sc):
        b, s = b_sc[iid], s_sc[iid]
        if b["final_answer_correct"] != s["final_answer_correct"]:
            fac_discordant.append(
                {
                    "item_id": iid,
                    "task": b["task"],
                    "source_group": b["source_group"],
                    "direction": "scaled_win" if s["final_answer_correct"] > b["final_answer_correct"] else "baseline_win",
                    "references": b["references"],
                    "base": {
                        "out": b["output_tokens"],
                        "cap": b["hit_cap"],
                        "off": b["official_score"],
                        "str": b["strict_completion_score"],
                        "fac": b["final_answer_correct"],
                        "reason": b["reason"],
                        "ext": b["extracted_span"],
                        "raw": b_rw[iid]["raw_generation"][:400],
                    },
                    "scaled": {
                        "out": s["output_tokens"],
                        "cap": s["hit_cap"],
                        "off": s["official_score"],
                        "str": s["strict_completion_score"],
                        "fac": s["final_answer_correct"],
                        "reason": s["reason"],
                        "ext": s["extracted_span"],
                        "raw": s_rw[iid]["raw_generation"][:400],
                    },
                }
            )
        if abs(b["strict_completion_score"] - s["strict_completion_score"]) > 1e-9:
            str_discordant.append(
                {
                    "item_id": iid,
                    "task": b["task"],
                    "diff_strict": round(s["strict_completion_score"] - b["strict_completion_score"], 4),
                    "base_str": b["strict_completion_score"],
                    "scaled_str": s["strict_completion_score"],
                    "base_cap": b["hit_cap"],
                    "scaled_cap": s["hit_cap"],
                }
            )

    # Error reason taxonomy across all 260 items
    base_reasons = Counter(r["reason"] for r in b_sc.values())
    scal_reasons = Counter(r["reason"] for r in s_sc.values())

    # Cap hit & repetition totals
    base_caps = sum(1 for r in b_sc.values() if r["hit_cap"])
    scal_caps = sum(1 for r in s_sc.values() if r["hit_cap"])
    base_reps = sum(1 for r in b_sc.values() if r["has_repetition"])
    scal_reps = sum(1 for r in s_sc.values() if r["has_repetition"])

    # Evaluate predeclared screen criteria (protocols/benchmark_validation_v2.md §4)
    str_bt = all_13["metrics"]["strict_completion_score"]["bootstrap"]
    fac_bt = all_13["metrics"]["final_answer_correct"]["bootstrap"]
    primary_passes_3pp_and_ci = (str_bt["diff_pp"] >= 3.0) and (str_bt["ci_two_sided_pp"][0] > 0.0)
    primary_ci_above_zero = str_bt["ci_two_sided_pp"][0] > 0.0
    secondary_ci_above_zero = fac_bt["ci_two_sided_pp"][0] > 0.0

    payload = {
        "schema_version": "validation_v2_screen_analysis_v1",
        "protocol_path": "protocols/benchmark_validation_v2.md",
        "protocol_sha256": sha256_file(ROOT / "protocols/benchmark_validation_v2.md"),
        "billing": {
            "monthly_total_billed_usd": monthly,
            "v2_total_billed_usd": v2_billed,
            "screen_billed_usd": screen_billed,
            "screen_allocated_baseline_usd": round(usd_base, 4),
            "screen_allocated_scaled_usd": round(usd_scal, 4),
            "verified_remaining_promo_usd": rem_promo,
            "runpod_spent_usd": 0.0,
            "apps": apps,
        },
        "predeclared_screen_checks": {
            "primary_strict_diff_pp": str_bt["diff_pp"],
            "primary_strict_ci_pp": str_bt["ci_two_sided_pp"],
            "primary_meets_3pp_and_ci_gt_0": primary_passes_3pp_and_ci,
            "primary_ci_gt_0": primary_ci_above_zero,
            "secondary_fac_diff_pp": fac_bt["diff_pp"],
            "secondary_fac_ci_pp": fac_bt["ci_two_sided_pp"],
            "secondary_fac_ci_gt_0": secondary_ci_above_zero,
            "sequential_gate_passed": primary_passes_3pp_and_ci and secondary_ci_above_zero,
        },
        "all_13": all_13,
        "hard_5": hard_5,
        "other_8": other_8,
        "global_error_taxonomy": {
            "baseline_reasons": dict(sorted(base_reasons.items())),
            "scaled_reasons": dict(sorted(scal_reasons.items())),
            "baseline_cap_hits": base_caps,
            "scaled_cap_hits": scal_caps,
            "baseline_repetition_count": base_reps,
            "scaled_repetition_count": scal_reps,
        },
        "fac_discordant_items": fac_discordant,
        "strict_discordant_summary": {
            "n_discordant": len(str_discordant),
            "scaled_better": sum(1 for x in str_discordant if x["diff_strict"] > 0),
            "baseline_better": sum(1 for x in str_discordant if x["diff_strict"] < 0),
        },
        "artifacts": {
            "per_task_csv": str(csv_path),
            "fig2_task_deltas": str(fig2),
            "fig3_accuracy_vs_resources": str(fig3),
        },
    }
    out_json = screen_root / "screen_paired_analysis.json"
    if out_json.exists():
        out_json.unlink()
    write_new_json(out_json, payload)

    print("=== FINAL BILLING ===")
    print(json.dumps(payload["billing"], indent=2))
    print("\n=== PREDECLARED SCREEN CHECKS (13 TASKS, n=260, cap=4096) ===")
    print(json.dumps(payload["predeclared_screen_checks"], indent=2))
    for name, block in (("ALL 13 (n=260)", all_13), ("HARD 5 (n=100)", hard_5), ("OTHER 8 (n=160)", other_8)):
        print(f"\n=== {name} MACRO BOOTSTRAP ===")
        for mk in ("official_score", "strict_completion_score", "final_answer_correct"):
            m = block["metrics"][mk]
            bt = m["bootstrap"]
            print(
                f"  {mk:24s}: base={100*bt['baseline_mean']:5.2f}% cand={100*bt['candidate_mean']:5.2f}% "
                f"diff={bt['diff_pp']:+6.2f}pp 95%CI=[{bt['ci_two_sided_pp'][0]:+6.2f}, {bt['ci_two_sided_pp'][1]:+6.2f}] "
                f"W/L={m['wins']}/{m['losses']} mcn_p={m['exact_mcnemar_p']}"
            )
    print("\n=== PER-TASK TABLE (13 TASKS × 20, cap=4096) ===")
    for t, v in all_13["per_task"].items():
        print(
            f"  {t:16s} | Off: {v['base_official_pct']:5.1f}->{v['cand_official_pct']:5.1f} ({v['diff_official_pp']:+5.1f}) "
            f"| Str: {v['base_strict_pct']:5.1f}->{v['cand_strict_pct']:5.1f} ({v['diff_strict_pp']:+5.1f}) "
            f"| FAC: {v['base_fac_pct']:5.1f}->{v['cand_fac_pct']:5.1f} ({v['diff_fac_pp']:+5.1f}) "
            f"| caps: {v['base_cap_hits']:2d}->{v['cand_cap_hits']:2d} | FAC W/L: {v['fac_wins']}/{v['fac_losses']}"
        )
    print("\n=== RESOURCES & LATENCY ===")
    print(json.dumps(all_13["resources"], indent=2))
    print("\n=== GLOBAL ERROR TAXONOMY ===")
    print(json.dumps(payload["global_error_taxonomy"], indent=2))


if __name__ == "__main__":
    main()

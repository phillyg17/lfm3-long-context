"""
Analysis, cap-selection evaluation, paired stratified/source-clustered bootstrap,
error taxonomy, and figure/CSV generation for LFM3 Validation v2 (Modal-2, Mac-3, Mac-5).

Zero ML dependencies (pure stdlib + numpy + matplotlib).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_lfm3")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.stats import exact_mcnemar_pvalue, paired_stratified_bootstrap_ci, tango_paired_score_ci  # noqa: E402

HARD_5_TASKS = ["cwe", "niah_multikey_2", "niah_multikey_3", "qa_1", "qa_2"]
CTRL_2_TASKS = ["niah_single_1", "niah_multivalue"]


def _load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        out[r["item_id"]] = r
    return out


def paired_three_metric_analysis(
    *,
    base_scored_jsonl: Path,
    cand_scored_jsonl: Path,
    base_responses_jsonl: Path | None = None,
    cand_responses_jsonl: Path | None = None,
    tasks_filter: list[str] | None = None,
    n_boot: int = 10_000,
    seed: int = 42,
    cost_usd_base: float | None = None,
    cost_usd_cand: float | None = None,
) -> dict[str, Any]:
    """
    Compute paired task-stratified (and source-group clustered when source_group exists)
    bootstrap CIs across all three metrics (`strict_completion_score`, `final_answer_correct`,
    `official_score`), plus per-task breakdown, wins/losses, latency/memory, and error taxonomy.
    """
    b_map = _load_jsonl_map(base_scored_jsonl)
    c_map = _load_jsonl_map(cand_scored_jsonl)
    if set(b_map) != set(c_map):
        raise ValueError("Item ID mismatch between baseline and scaled scored JSONLs")

    b_resp = _load_jsonl_map(base_responses_jsonl) if base_responses_jsonl and base_responses_jsonl.exists() else {}
    c_resp = _load_jsonl_map(cand_responses_jsonl) if cand_responses_jsonl and cand_responses_jsonl.exists() else {}

    t_set = set(tasks_filter) if tasks_filter else None
    item_ids = sorted(iid for iid in b_map if (t_set is None or b_map[iid]["task"] in t_set))
    if not item_ids:
        raise ValueError("No items matched tasks_filter")

    # Verify strict pairing invariants
    for iid in item_ids:
        if b_map[iid]["task"] != c_map[iid]["task"]:
            raise ValueError(f"Task mismatch on {iid}")
        if b_map[iid].get("prompt_sha256") and c_map[iid].get("prompt_sha256"):
            if b_map[iid]["prompt_sha256"] != c_map[iid]["prompt_sha256"]:
                raise ValueError(f"prompt_sha256 mismatch on {iid}")

    metrics_out: dict[str, Any] = {}
    for mk in ("strict_completion_score", "final_answer_correct", "official_score"):
        pairs = []
        for iid in item_ids:
            sg = b_map[iid].get("source_group") or iid
            pairs.append(
                {
                    "stratum": b_map[iid]["task"],
                    "cluster": str(sg),
                    "item_id": iid,
                    "baseline": float(b_map[iid][mk]),
                    "candidate": float(c_map[iid][mk]),
                }
            )
        bt = paired_stratified_bootstrap_ci(
            pairs,
            stratum_key="stratum",
            cluster_key="cluster",
            macro_over_strata=True,
            n_boot=n_boot,
            seed=seed,
        )
        wins = sum(1 for p in pairs if p["candidate"] > p["baseline"])
        losses = sum(1 for p in pairs if p["baseline"] > p["candidate"])
        ties = len(pairs) - wins - losses
        mcn_p = exact_mcnemar_pvalue(wins, losses) if mk == "final_answer_correct" else None
        tango = tango_paired_score_ci(improved_b=wins, regressed_c=losses, n_pairs=len(pairs)) if mk == "final_answer_correct" else None
        metrics_out[mk] = {
            "bootstrap": bt,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "exact_mcnemar_p": mcn_p,
            "tango_binary": tango,
        }

    # Per-task table
    tasks = sorted({b_map[i]["task"] for i in item_ids})
    per_task: dict[str, Any] = {}
    for t in tasks:
        t_ids = [i for i in item_ids if b_map[i]["task"] == t]
        nt = len(t_ids)
        b_reasons = Counter(b_map[i]["reason"] for i in t_ids)
        c_reasons = Counter(c_map[i]["reason"] for i in t_ids)
        per_task[t] = {
            "n": nt,
            "n_source_groups": len({b_map[i].get("source_group") or i for i in t_ids}),
            "base_official_pct": round(100.0 * sum(b_map[i]["official_score"] for i in t_ids) / nt, 2),
            "cand_official_pct": round(100.0 * sum(c_map[i]["official_score"] for i in t_ids) / nt, 2),
            "diff_official_pp": round(100.0 * sum(c_map[i]["official_score"] - b_map[i]["official_score"] for i in t_ids) / nt, 2),
            "base_strict_pct": round(100.0 * sum(b_map[i]["strict_completion_score"] for i in t_ids) / nt, 2),
            "cand_strict_pct": round(100.0 * sum(c_map[i]["strict_completion_score"] for i in t_ids) / nt, 2),
            "diff_strict_pp": round(100.0 * sum(c_map[i]["strict_completion_score"] - b_map[i]["strict_completion_score"] for i in t_ids) / nt, 2),
            "base_fac_pct": round(100.0 * sum(b_map[i]["final_answer_correct"] for i in t_ids) / nt, 2),
            "cand_fac_pct": round(100.0 * sum(c_map[i]["final_answer_correct"] for i in t_ids) / nt, 2),
            "diff_fac_pp": round(100.0 * sum(c_map[i]["final_answer_correct"] - b_map[i]["final_answer_correct"] for i in t_ids) / nt, 2),
            "base_cap_hits": sum(1 for i in t_ids if b_map[i]["hit_cap"]),
            "cand_cap_hits": sum(1 for i in t_ids if c_map[i]["hit_cap"]),
            "fac_wins": sum(1 for i in t_ids if c_map[i]["final_answer_correct"] > b_map[i]["final_answer_correct"]),
            "fac_losses": sum(1 for i in t_ids if b_map[i]["final_answer_correct"] > c_map[i]["final_answer_correct"]),
            "base_reasons": dict(sorted(b_reasons.items())),
            "cand_reasons": dict(sorted(c_reasons.items())),
        }

    # Resource & latency telemetry (when direct responses available)
    def _res_stats(rmap: dict[str, dict[str, Any]], smap: dict[str, dict[str, Any]], usd: float | None) -> dict[str, Any] | None:
        if not rmap:
            return None
        rows = [rmap[i] for i in item_ids if i in rmap]
        if not rows:
            return None
        tots = [float(r["total_seconds"]) for r in rows]
        pres = [float(r["prefill_seconds"]) for r in rows]
        decs = [float(r["decode_tok_per_s"]) for r in rows]
        outs = [int(r["output_tokens"]) for r in rows]
        allocs = [float(r["memory_measurements"]["cuda_peak_allocated_mb"]) for r in rows if r.get("memory_measurements", {}).get("cuda_peak_allocated_mb") is not None]
        resvs = [float(r["memory_measurements"]["cuda_peak_reserved_mb"]) for r in rows if r.get("memory_measurements", {}).get("cuda_peak_reserved_mb") is not None]
        n_fac = int(sum(smap[i]["final_answer_correct"] for i in item_ids))
        return {
            "n_requests": len(rows),
            "mean_total_seconds": round(float(np.mean(tots)), 3),
            "p95_total_seconds": round(float(np.percentile(tots, 95)), 3),
            "mean_prefill_seconds": round(float(np.mean(pres)), 3),
            "p95_prefill_seconds": round(float(np.percentile(pres, 95)), 3),
            "mean_decode_tok_per_s": round(float(np.mean(decs)), 2),
            "mean_output_tokens": round(float(np.mean(outs)), 1),
            "p95_output_tokens": round(float(np.percentile(outs, 95)), 1),
            "peak_cuda_allocated_mb": round(max(allocs), 1) if allocs else None,
            "peak_cuda_reserved_mb": round(max(resvs), 1) if resvs else None,
            "final_answer_correct_count": n_fac,
            "total_usd": round(usd, 4) if usd is not None else None,
            "usd_per_completed_correct_answer": round(usd / n_fac, 4) if (usd is not None and n_fac > 0) else None,
        }

    return {
        "schema_version": "validation_v2_paired_analysis_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_pairs": len(item_ids),
        "n_tasks": len(tasks),
        "tasks": tasks,
        "metrics": metrics_out,
        "per_task": per_task,
        "resources": {
            "baseline": _res_stats(b_resp, b_map, cost_usd_base),
            "scaled": _res_stats(c_resp, c_map, cost_usd_cand),
        },
        "error_taxonomy": {
            "baseline": dict(sorted(Counter(b_map[i]["reason"] for i in item_ids).items())),
            "scaled": dict(sorted(Counter(c_map[i]["reason"] for i in item_ids).items())),
        },
    }


def evaluate_cap_selection_rule(
    cap_summaries: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """
    Apply predeclared `protocols/output_budget_v2.md` §4 common-cap rule on the 50 difficult prompts:
      Choose smallest cap in {512, 2048, 4096} where EACH arm has:
        - <= 2 cap hits across its 50 hard items (<= 4% / <= 5%)
        - macro strict_completion_score within 2.0 pp of its own 4096 value
        - macro final_answer_correct within 2.0 pp of its own 4096 value
      Otherwise select 4096 and flag residual truncation.
    """
    ref_4096 = cap_summaries[4096]
    b_str_4096 = ref_4096["metrics"]["strict_completion_score"]["bootstrap"]["baseline_mean"] * 100.0
    c_str_4096 = ref_4096["metrics"]["strict_completion_score"]["bootstrap"]["candidate_mean"] * 100.0
    b_fac_4096 = ref_4096["metrics"]["final_answer_correct"]["bootstrap"]["baseline_mean"] * 100.0
    c_fac_4096 = ref_4096["metrics"]["final_answer_correct"]["bootstrap"]["candidate_mean"] * 100.0

    evaluations: dict[int, dict[str, Any]] = {}
    selected_cap = 4096
    for cap in (512, 2048, 4096):
        s = cap_summaries[cap]
        b_caps = sum(v["base_cap_hits"] for v in s["per_task"].values())
        c_caps = sum(v["cand_cap_hits"] for v in s["per_task"].values())
        b_str = s["metrics"]["strict_completion_score"]["bootstrap"]["baseline_mean"] * 100.0
        c_str = s["metrics"]["strict_completion_score"]["bootstrap"]["candidate_mean"] * 100.0
        b_fac = s["metrics"]["final_answer_correct"]["bootstrap"]["baseline_mean"] * 100.0
        c_fac = s["metrics"]["final_answer_correct"]["bootstrap"]["candidate_mean"] * 100.0

        b_str_gap = abs(b_str - b_str_4096)
        c_str_gap = abs(c_str - c_str_4096)
        b_fac_gap = abs(b_fac - b_fac_4096)
        c_fac_gap = abs(c_fac - c_fac_4096)

        passes = (
            b_caps <= 2
            and c_caps <= 2
            and b_str_gap <= 2.0
            and c_str_gap <= 2.0
            and b_fac_gap <= 2.0
            and c_fac_gap <= 2.0
        )
        evaluations[cap] = {
            "base_cap_hits": b_caps,
            "cand_cap_hits": c_caps,
            "base_strict_pct": round(b_str, 2),
            "cand_strict_pct": round(c_str, 2),
            "base_fac_pct": round(b_fac, 2),
            "cand_fac_pct": round(c_fac, 2),
            "base_strict_gap_vs_4096_pp": round(b_str_gap, 2),
            "cand_strict_gap_vs_4096_pp": round(c_str_gap, 2),
            "base_fac_gap_vs_4096_pp": round(b_fac_gap, 2),
            "cand_fac_gap_vs_4096_pp": round(c_fac_gap, 2),
            "meets_rule": passes,
        }
        if passes and selected_cap == 4096 and cap < 4096:
            selected_cap = cap

    residual_truncation = (
        evaluations[selected_cap]["base_cap_hits"] > 2 or evaluations[selected_cap]["cand_cap_hits"] > 2
    )
    return {
        "selected_common_cap": selected_cap,
        "residual_truncation_flagged": residual_truncation,
        "per_cap_checks": evaluations,
    }


def write_per_task_csv(analysis: dict[str, Any], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "task",
        "n",
        "n_source_groups",
        "base_official_pct",
        "cand_official_pct",
        "diff_official_pp",
        "base_strict_pct",
        "cand_strict_pct",
        "diff_strict_pp",
        "base_fac_pct",
        "cand_fac_pct",
        "diff_fac_pp",
        "base_cap_hits",
        "cand_cap_hits",
        "fac_wins",
        "fac_losses",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for t, row in analysis["per_task"].items():
            w.writerow({"task": t, **{k: row[k] for k in fieldnames if k != "task"}})


def plot_cap_sensitivity(cap_summaries: dict[int, dict[str, Any]], out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    caps = [512, 2048, 4096]
    x = np.arange(len(caps))
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), sharey=True)
    specs = [
        ("official_score", "Official RULER (%)"),
        ("strict_completion_score", "Strict Completion (%)"),
        ("final_answer_correct", "Final-Answer Correct (%)"),
    ]
    for ax, (mk, title) in zip(axes, specs):
        b_vals = [cap_summaries[c]["metrics"][mk]["bootstrap"]["baseline_mean"] * 100.0 for c in caps]
        c_vals = [cap_summaries[c]["metrics"][mk]["bootstrap"]["candidate_mean"] * 100.0 for c in caps]
        ax.plot(x, b_vals, marker="o", linewidth=2.2, color="#4C78A8", label="Baseline (none)")
        ax.plot(x, c_vals, marker="s", linewidth=2.2, color="#E45756", label="Scaled (c=0.10, L0=8192)")
        for i in range(len(caps)):
            ax.annotate(f"{b_vals[i]:.1f}%", (x[i], b_vals[i]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#2B547E")
            ax.annotate(f"{c_vals[i]:.1f}%", (x[i], c_vals[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#9E1F1F")
        ax.set_xticks(x)
        ax.set_xticklabels([str(c) for c in caps])
        ax.set_xlabel("Max Output Tokens (Cap)")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Macro Score on 5 Difficult Tasks (n=50)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Output-Budget Sensitivity at 128K (50 Hard Dev Prompts, Seed 42)", fontweight="bold", fontsize=11.5)
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def plot_task_deltas(analysis: dict[str, Any], out_png: Path, title: str = "13-Task Paired 128K Screen Deltas") -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tasks = list(analysis["per_task"].keys())
    y = np.arange(len(tasks))
    h = 0.26
    d_off = [analysis["per_task"][t]["diff_official_pp"] for t in tasks]
    d_str = [analysis["per_task"][t]["diff_strict_pp"] for t in tasks]
    d_fac = [analysis["per_task"][t]["diff_fac_pp"] for t in tasks]

    fig, ax = plt.subplots(figsize=(11.2, max(5.2, 0.48 * len(tasks) + 1.8)))
    ax.barh(y + h, d_off, height=h, color="#A0CBE8", label="Official RULER Δ (pp)")
    ax.barh(y, d_str, height=h, color="#4C78A8", label="Strict Completion Δ (pp)")
    ax.barh(y - h, d_fac, height=h, color="#2E7D32", label="Final-Answer Correct Δ (pp)")
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(tasks, fontsize=9)
    ax.set_xlabel("Paired Delta: Scaled (c=0.10) − Baseline (pp)")
    m_str = analysis["metrics"]["strict_completion_score"]["bootstrap"]
    m_fac = analysis["metrics"]["final_answer_correct"]["bootstrap"]
    ax.set_title(
        f"{title} (n={analysis['n_pairs']})\n"
        f"Macro Strict: {m_str['diff_pp']:+.2f} pp [{m_str['ci_two_sided_pp'][0]:+.2f}, {m_str['ci_two_sided_pp'][1]:+.2f}] | "
        f"Macro FAC: {m_fac['diff_pp']:+.2f} pp [{m_fac['ci_two_sided_pp'][0]:+.2f}, {m_fac['ci_two_sided_pp'][1]:+.2f}]",
        fontweight="bold",
        fontsize=10.2,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def plot_accuracy_vs_resources(analysis: dict[str, Any], out_png: Path, title: str = "Final-Answer Accuracy vs. Latency & Peak VRAM") -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    rb = analysis["resources"]["baseline"]
    rc = analysis["resources"]["scaled"]
    if not (rb and rc):
        return
    fac_b = analysis["metrics"]["final_answer_correct"]["bootstrap"]["baseline_mean"] * 100.0
    fac_c = analysis["metrics"]["final_answer_correct"]["bootstrap"]["candidate_mean"] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    arms = ["Baseline\n(none)", "Scaled\n(c=0.10, L0=8192)"]
    colors = ["#4C78A8", "#E45756"]

    ax1.scatter([rb["mean_total_seconds"], rc["mean_total_seconds"]], [fac_b, fac_c], s=140, c=colors, zorder=3)
    ax1.annotate(f"Baseline\n{fac_b:.1f}%, {rb['mean_total_seconds']:.1f}s", (rb["mean_total_seconds"], fac_b), xytext=(8, -10), textcoords="offset points", fontsize=8.5)
    ax1.annotate(f"Scaled\n{fac_c:.1f}%, {rc['mean_total_seconds']:.1f}s", (rc["mean_total_seconds"], fac_c), xytext=(8, 6), textcoords="offset points", fontsize=8.5)
    ax1.set_xlabel("Mean End-to-End Request Latency (seconds)")
    ax1.set_ylabel("Macro Final-Answer Correct (%)")
    ax1.set_title("A. Accuracy vs. Mean Latency", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)

    x = np.arange(2)
    w = 0.34
    alloc_vals = [rb["peak_cuda_allocated_mb"] or 0.0, rc["peak_cuda_allocated_mb"] or 0.0]
    resv_vals = [rb["peak_cuda_reserved_mb"] or 0.0, rc["peak_cuda_reserved_mb"] or 0.0]
    ax2.bar(x - w / 2, alloc_vals, width=w, color="#54A24B", label="Peak Allocated (MiB)")
    ax2.bar(x + w / 2, resv_vals, width=w, color="#F58518", label="Peak Reserved (MiB)")
    for i in range(2):
        ax2.text(x[i] - w / 2, alloc_vals[i] + 250, f"{alloc_vals[i]:.0f}", ha="center", fontsize=8)
        ax2.text(x[i] + w / 2, resv_vals[i] + 250, f"{resv_vals[i]:.0f}", ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(arms)
    ax2.set_ylabel("Peak GPU Memory (MiB)")
    ax2.set_ylim(0, max(resv_vals + [1000]) * 1.18)
    ax2.set_title("B. Peak GPU Memory Footprint", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(title, fontweight="bold", fontsize=11.0)
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Paired 3-metric Validation v2 analyzer.")
    p.add_argument("--base-scored", type=Path, required=True)
    p.add_argument("--cand-scored", type=Path, required=True)
    p.add_argument("--base-responses", type=Path, default=None)
    p.add_argument("--cand-responses", type=Path, default=None)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-csv", type=Path, default=None)
    args = p.parse_args()
    res = paired_three_metric_analysis(
        base_scored_jsonl=args.base_scored,
        cand_scored_jsonl=args.cand_scored,
        base_responses_jsonl=args.base_responses,
        cand_responses_jsonl=args.cand_responses,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if args.out_csv:
        write_per_task_csv(res, args.out_csv)
    print(json.dumps({"n_pairs": res["n_pairs"], "strict_diff_pp": res["metrics"]["strict_completion_score"]["bootstrap"]["diff_pp"], "fac_diff_pp": res["metrics"]["final_answer_correct"]["bootstrap"]["diff_pp"]}, indent=2))

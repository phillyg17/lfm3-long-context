#!/usr/bin/env python3
"""
Cosmetic figure renderer for Phase 2A (`reports/retrieval_v3/phase2a/figures/phase2a_accuracy_latency.png`).

Reads the frozen-analyzer outputs (`results/retrieval_v3/phase2a/analysis/phase2a_summary.json`
and `reports/retrieval_v3/phase2a/phase2a_tables.csv`) without modifying any numerical data or
altering `scripts/analyze_retrieval_v3_phase2a.py`, placing cap-hit annotations cleanly inside
the x-axis tick labels so zero text overlaps occur.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    summary = json.loads(
        (ROOT / "results/retrieval_v3/phase2a/analysis/phase2a_summary.json").read_text(encoding="utf-8")
    )
    with (ROOT / "reports/retrieval_v3/phase2a/phase2a_tables.csv").open(encoding="utf-8") as fh:
        table_rows = list(csv.DictReader(fh))

    by_arm = summary["by_arm"]
    tables = [r["table_id"] for r in table_rows]
    arms = ["A", "B", "C", "D"]
    arm_labels_plain = [
        "A: Sample\n(empty)",
        "B: Greedy\n(empty)",
        "C: Sample\n(Answer:)",
        "D: Greedy\n(Answer:)",
    ]
    arm_labels_with_caps = [
        f"{lbl}\n(caps={by_arm[a]['cap_hits']})" for lbl, a in zip(arm_labels_plain, arms)
    ]
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), dpi=180)
    dev_lbl = "CUDA BF16" if summary["device"] == "cuda" else "MPS BF16"
    fig.suptitle(
        f"LFM3-1.7B Phase 2A Paired 2×2 Screen at 32K (4 Tables × 2 Queries = 8 Items/Arm, {dev_lbl})",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(4)

    # Panel A: Accuracy (Continuation-only vs Displayed sensitivity) + Cap hits in x-axis labels
    ax = axes[0]
    w = 0.34
    cont_rates = [by_arm[a]["final_answer_rate_pct"] for a in arms]
    disp_rates = [by_arm[a]["displayed_rate_pct"] for a in arms]
    ax.bar(
        x - w / 2, cont_rates, width=w, color=colors, edgecolor="black", linewidth=0.6, label="Primary (continuation)"
    )
    ax.bar(
        x + w / 2,
        disp_rates,
        width=w,
        color=colors,
        alpha=0.45,
        hatch="//",
        edgecolor="black",
        linewidth=0.6,
        label="Displayed (prefix+cont.)",
    )
    for i, a in enumerate(arms):
        ax.text(
            x[i] - w / 2,
            cont_rates[i] + 2.8,
            f"{by_arm[a]['final_answer_correct']}/8",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
        ax.text(
            x[i] + w / 2,
            disp_rates[i] + 2.8,
            f"{by_arm[a]['displayed_final_answer_correct']}/8",
            ha="center",
            fontsize=8.0,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels_with_caps, fontsize=8.3)
    ax.set_ylim(0, 115)
    ax.set_ylabel("final_answer_correct_v1 (%)")
    ax.set_title("A. Accuracy & Cap Hits by Arm")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel B: Paired per-table accuracy trajectories
    ax = axes[1]
    t_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for ti, t in enumerate(tables):
        row = next(r for r in table_rows if r["table_id"] == t)
        ys = [int(row[f"{a}_sum"]) for a in arms]
        jitter = (ti - 1.5) * 0.045
        ax.plot(
            x + jitter,
            [y + jitter * 0.55 for y in ys],
            marker="o",
            linewidth=2.0,
            color=t_colors[ti],
            label=t[-4:],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels_plain, fontsize=8.5)
    ax.set_yticks([0, 1, 2])
    ax.set_ylim(-0.25, 2.35)
    ax.set_ylabel("Correct Queries per Table (out of 2)")
    ax.set_title("B. Paired Table-Level Correct Counts")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper left", ncol=2)

    # Panel C: Latency & Output Length Trade-off
    ax = axes[2]
    med_lats = [by_arm[a]["median_latency_s"] for a in arms]
    mean_lats = [by_arm[a]["mean_latency_s"] for a in arms]
    ax.bar(
        x - 0.18, med_lats, width=0.34, color=colors, edgecolor="black", linewidth=0.6, label="Median latency (s)"
    )
    ax.bar(
        x + 0.18,
        mean_lats,
        width=0.34,
        color=colors,
        alpha=0.45,
        edgecolor="black",
        linewidth=0.6,
        label="Mean latency (s)",
    )
    top_y = max(mean_lats + med_lats)
    for i, a in enumerate(arms):
        ax.text(x[i] - 0.18, med_lats[i] + top_y * 0.025, f"{med_lats[i]:.1f}s", ha="center", fontsize=7.6)
        ax.text(
            x[i] + 0.18,
            mean_lats[i] + top_y * 0.025,
            f"{round(by_arm[a]['mean_output_tokens'])}t",
            ha="center",
            fontsize=7.6,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels_plain, fontsize=8.5)
    ax.set_ylim(0, top_y * 1.24 + 2.0)
    ax.set_ylabel("Seconds / Request (Labels: med s, mean tok)")
    ax.set_title("C. Latency & Output Length by Arm")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper right")

    fig_p = ROOT / "reports/retrieval_v3/phase2a/figures/phase2a_accuracy_latency.png"
    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    plt.savefig(fig_p, dpi=180)
    plt.close(fig)
    print(f"[DONE] Rendered clean figure -> {fig_p}")


if __name__ == "__main__":
    main()

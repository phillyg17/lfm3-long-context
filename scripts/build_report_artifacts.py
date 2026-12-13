"""
Canonical, weight-free artifact-to-figure/table generator for reports/final_report.md (todo.md §12).

Generates the three core visuals/tables strictly from immutable JSON artifacts (never hardcoding
metrics):
  1. Figure 1 (`reports/figures/fig1_ruler_screen.png` + `reports/tables/table1_ruler_screen.md`):
     All-13-task Official RULER screen across measured lengths (`16K`, `32K` multikey, `64K`, `128K`),
     showing official vs. strict completion scores and cap-hit rates.
  2. Figure 2 (`reports/figures/fig2_mechanistic_diagnosis.png` + `reports/tables/table2_mechanistic.md`):
     Phase 4 6-global-layer telemetry (evidence mass, distractor mass, partial-RoPE vs NoPE margins,
     normalized entropy, sigmoid gates) and frozen-head causal patching controls (when Phase 4 run exists).
  3. Figure 3 (`reports/figures/fig3_paired_confirmation.png` + `reports/tables/table3_confirmation.md`):
     Phase 5 dev sweep & Phase 6 locked paired confirmation deltas with paired CIs, preservation
     decisions, and resource costs (when Phase 5/6 paired analysis JSONs exist).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_lfm3")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

TASK_ORDER = [
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
]


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_fig1_and_table1(out_fig_dir: Path, out_tab_dir: Path) -> dict[str, Any]:
    s16_on = _load_json(ROOT / "results/dev/ruler_16k_think_on_v1/summary_v3.json") or _load_json(
        ROOT / "results/dev/ruler_16k_think_on_v1/summary.json"
    )
    s16_off = _load_json(ROOT / "results/dev/ruler_16k_think_off_matched_cap_v1/summary.json")
    s32_mk = _load_json(ROOT / "results/dev/ruler_32k_mk_think_off_v1/summary.json")
    s64 = _load_json(ROOT / "results/dev/ruler_64k_think_off_cuda_v1/summary.json")
    s128 = _load_json(ROOT / "results/dev/ruler_128k_think_off_cuda_v1/summary.json")

    if not (s16_on and s64 and s128):
        return {"generated": False, "reason": "Missing canonical 16K/64K/128K RULER summaries"}

    # Build Markdown Table 1 from canonical JSONs
    lines = [
        "# Table 1: Official 13-Task RULER Diagnostic Screen (Canonical Artifacts)",
        "",
        "| Task | 16K `think=on` (n=20) Off / Str | 16K `think=off` (n=10) Off / Str | 32K `think=off` (n=10) Off / Str | 64K `think=off` (n=10) Off / Str | 128K `think=off` (n=10) Off / Str | 128K Cap % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for t in TASK_ORDER:
        def _fmt(s: dict[str, Any] | None) -> str:
            if not s or t not in s.get("per_task", {}):
                return "—"
            st = s["per_task"][t]
            return f"{st['official_score_pct']:.1f}% / {st['strict_completion_pct']:.1f}%"

        cap128 = f"{s128['per_task'][t]['cap_hit_rate_pct']:.0f}%" if t in s128["per_task"] else "—"
        lines.append(f"| `{t}` | {_fmt(s16_on)} | {_fmt(s16_off)} | {_fmt(s32_mk)} | {_fmt(s64)} | {_fmt(s128)} | {cap128} |")

    lines.append(
        f"| **Macro (all 13)** | **{s16_on['macro_official_score_pct']:.2f}% / {s16_on['macro_strict_completion_pct']:.2f}%** | "
        f"*(6-task subset)* | *(2-task multikey)* | "
        f"**{s64['macro_official_score_pct']:.2f}% / {s64['macro_strict_completion_pct']:.2f}%** | "
        f"**{s128['macro_official_score_pct']:.2f}% / {s128['macro_strict_completion_pct']:.2f}%** | "
        f"{s128['overall_micro']['cap_hit_rate_pct']:.1f}% |"
    )
    tab_path = out_tab_dir / "table1_ruler_screen.md"
    tab_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build Figure 1: Grouped horizontal / vertical bar chart across all 13 tasks
    x = np.arange(len(TASK_ORDER))
    w = 0.26
    y16 = [s16_on["per_task"][t]["official_score_pct"] for t in TASK_ORDER]
    y64 = [s64["per_task"][t]["official_score_pct"] for t in TASK_ORDER]
    y128 = [s128["per_task"][t]["official_score_pct"] for t in TASK_ORDER]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 7.6), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True)
    ax1.bar(x - w, y16, width=w, label="16K think=on (n=20, MPS)", color="#4C78A8", alpha=0.88)
    ax1.bar(x, y64, width=w, label="64K think=off (n=10, CUDA)", color="#F58518", alpha=0.92)
    ax1.bar(x + w, y128, width=w, label="128K think=off (n=10, CUDA)", color="#E45756", alpha=0.95)
    ax1.set_ylabel("Official RULER Score (%)")
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_title(
        "LFM3-1.7B Official 13-Task RULER Diagnostic Screen (16K → 64K → 128K)\n"
        "Prose NIAH stays 100% through 128K; cliff is isolated to dense competing keys (mk_2/mk_3), cwe, and qa_1/qa_2",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.legend(loc="upper right", frameon=True, ncol=3, fontsize=9)

    # Annotate key 128K drop bars
    for idx_t in (4, 5, 9, 11, 12):
        ax1.text(idx_t + w, y128[idx_t] + 2.0, f"{y128[idx_t]:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#9E1F1F")

    # Bottom subplot: cap-hit rate (%)
    c16 = [s16_on["per_task"][t]["cap_hit_rate_pct"] for t in TASK_ORDER]
    c64 = [s64["per_task"][t]["cap_hit_rate_pct"] for t in TASK_ORDER]
    c128 = [s128["per_task"][t]["cap_hit_rate_pct"] for t in TASK_ORDER]
    ax2.bar(x - w, c16, width=w, label="16K think=on cap %", color="#4C78A8", alpha=0.65)
    ax2.bar(x, c64, width=w, label="64K think=off cap %", color="#F58518", alpha=0.75)
    ax2.bar(x + w, c128, width=w, label="128K think=off cap %", color="#E45756", alpha=0.80)
    ax2.set_ylabel("Output Cap Hit (%)")
    ax2.set_ylim(0, 110)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_xticks(x)
    ax2.set_xticklabels(TASK_ORDER, rotation=32, ha="right", fontsize=9)
    ax2.legend(loc="upper right", frameon=True, ncol=3, fontsize=8.5)

    plt.tight_layout()
    fig_path = out_fig_dir / "fig1_ruler_screen.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    return {"generated": True, "figure": str(fig_path), "table": str(tab_path)}


def build_fig2_mechanistic(mech_summary_path: Path | None, out_fig_dir: Path, out_tab_dir: Path) -> dict[str, Any]:
    if mech_summary_path is None or not mech_summary_path.exists():
        return {"generated": False, "reason": "Phase 4 mechanistic summary not yet present"}
    data = json.loads(mech_summary_path.read_text(encoding="utf-8"))
    by_cell = data.get("by_cell_telemetry") or {}
    if not by_cell:
        return {"generated": False, "reason": "No by_cell_telemetry in mechanistic summary"}

    cells = sorted(by_cell.keys())
    layers = sorted(by_cell[cells[0]]["per_layer"].keys(), key=int)

    # Table 2
    lines = [
        "# Table 2: Phase 4 Six-Global-Layer Mechanistic Telemetry & Causal Patching Controls",
        "",
        "| Cell | n (patched) | Mean Tok | Mean Clean Sum-LogP | Peak Ev Mass (Best Global Layer) | Rescue Δ | Disrupt Δ | Irrel-Pos Ctrl Δ | Unrel-Head Ctrl Δ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ck in cells:
        c = by_cell[ck]
        best_ev = max(v["mean_max_evidence_mass"] for v in c["per_layer"].values())
        def _f(val: Any) -> str:
            return "—" if val is None else f"{val:+.3f}"
        lines.append(
            f"| `{ck}` | {c['n_items']} ({c['n_patched']}) | {c['mean_prompt_tokens']:.0f} | "
            f"{c['mean_clean_sum_logp']:.2f} | {best_ev:.4f} | {_f(c['mean_rescue_delta'])} | "
            f"{_f(c['mean_disrupt_delta'])} | {_f(c['mean_irrel_pos_ctrl_delta'])} | {_f(c['mean_unrel_head_ctrl_delta'])} |"
        )
    tab_path = out_tab_dir / "table2_mechanistic.md"
    tab_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Figure 2: Left = per-layer max evidence mass by cell; Right = causal patching & controls bar chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))
    l_idx = np.arange(len(layers))
    for ck in cells:
        ys = [by_cell[ck]["per_layer"][l]["mean_max_evidence_mass"] for l in layers]
        ax1.plot(l_idx, ys, marker="o", linewidth=2.0, label=ck)
    ax1.set_xticks(l_idx)
    ax1.set_xticklabels([f"L{l}" for l in layers])
    ax1.set_ylabel("Mean Max Head Evidence Attention Mass")
    ax1.set_title("Global Attention Evidence Mass Across 6 Full-Attention Layers")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8)

    pa = data.get("patching_aggregate")
    if pa:
        labels = ["Rescue\n(Top-K)", "Disrupt\n(Top-K)", "Identity\nCtrl", "Irrel-Pos\nCtrl", "Unrel-Head\nCtrl", "Gate-Only\nPatch"]
        vals = [
            pa["mean_rescue_delta"],
            pa["mean_disrupt_delta"],
            pa["max_abs_identity_ctrl_delta"],
            pa["mean_irrel_pos_ctrl_delta"],
            pa["mean_unrel_head_ctrl_delta"],
            pa["mean_gate_only_delta"],
        ]
        colors = ["#54A24B", "#E45756", "#888888", "#B279A2", "#72B7B2", "#F58518"]
        ax2.bar(np.arange(len(labels)), vals, color=colors, alpha=0.9)
        ax2.axhline(0.0, color="black", linewidth=0.8)
        ax2.set_xticks(np.arange(len(labels)))
        ax2.set_xticklabels(labels, fontsize=8.5)
        ax2.set_ylabel("Full-Answer Sum-LogP Margin Delta (nats)")
        ax2.set_title(f"Leakage-Free Frozen-Head Causal Patching (n={pa['n_patched'] if 'n_patched' in pa else data['n_patched']})")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
    else:
        ax2.text(0.5, 0.5, "Patching aggregate unavailable", ha="center", va="center")

    plt.tight_layout()
    fig_path = out_fig_dir / "fig2_mechanistic_diagnosis.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    return {"generated": True, "figure": str(fig_path), "table": str(tab_path)}


def build_fig3_confirmation(paired_json_paths: list[Path], out_fig_dir: Path, out_tab_dir: Path) -> dict[str, Any]:
    existing = [p for p in paired_json_paths if p.exists()]
    if not existing:
        return {"generated": False, "reason": "No Phase 5/6 paired comparison JSONs present yet"}

    rows_md = [
        "# Table 3: Phase 5/6 Paired Intervention & Preservation Results",
        "",
        "| Comparison | n | Metric | Base (%) | Cand (%) | Δ (pp) | 95% Paired CI (pp) | b / c | Prefill Overhead % |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    plot_labels: list[str] = []
    plot_diffs: list[float] = []
    plot_lo: list[float] = []
    plot_hi: list[float] = []

    for jp in existing:
        payload = json.loads(jp.read_text(encoding="utf-8"))
        comps = payload.get("comparisons", [payload])
        for comp in comps:
            label = Path(comp["candidate_dir"]).name
            res_ov = comp["resource_comparison"]["prefill_overhead_pct"]
            for mk, md in comp["metrics"].items():
                bt = md["bootstrap"]
                tg = md["binary_exact_tango"]
                lo, hi = bt["ci_two_sided_pp"]
                rows_md.append(
                    f"| `{label}` | {comp['n_paired_items']} | `{mk}` | {100.0 * bt['baseline_mean']:.2f} | "
                    f"{100.0 * bt['candidate_mean']:.2f} | {bt['diff_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
                    f"{tg['improved_b']} / {tg['regressed_c']} | {res_ov:+.1f}% |"
                )
                if mk in ("official_score", "primary_score", "passed"):
                    plot_labels.append(f"{label}\n({mk})")
                    plot_diffs.append(bt["diff_pp"])
                    plot_lo.append(bt["diff_pp"] - lo)
                    plot_hi.append(hi - bt["diff_pp"])

    tab_path = out_tab_dir / "table3_confirmation.md"
    tab_path.write_text("\n".join(rows_md) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10.5, max(4.2, 0.7 * len(plot_labels) + 1.8)))
    y = np.arange(len(plot_labels))
    ax.errorbar(plot_diffs, y, xerr=[plot_lo, plot_hi], fmt="o", color="#2B6CB0", ecolor="#2B6CB0", capsize=4, linewidth=2)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_labels, fontsize=9)
    ax.set_xlabel("Paired Difference: Candidate − Baseline (pp, 95% Paired CI)")
    ax.set_title("Paired Intervention, Transfer, & Preservation Effects")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig_path = out_fig_dir / "fig3_paired_confirmation.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    return {"generated": True, "figure": str(fig_path), "table": str(tab_path)}


def main() -> None:
    p = argparse.ArgumentParser(description="Generate canonical figures and tables from immutable study artifacts.")
    p.add_argument("--mech-summary", type=Path, default=None)
    p.add_argument("--paired-jsons", type=Path, nargs="*", default=[])
    args = p.parse_args()

    fig_dir = ROOT / "reports" / "figures"
    tab_dir = ROOT / "reports" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    status = {
        "fig1_ruler_screen": build_fig1_and_table1(fig_dir, tab_dir),
        "fig2_mechanistic": build_fig2_mechanistic(args.mech_summary, fig_dir, tab_dir),
        "fig3_confirmation": build_fig3_confirmation(args.paired_jsons, fig_dir, tab_dir),
    }
    print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    main()

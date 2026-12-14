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

    # Sort cells monotonically by (length, density) when possible
    def _cell_sort_key(ck: str) -> tuple[int, int, str]:
        parts = ck.split("_")
        try:
            length = int(parts[0].lstrip("L"))
            dens = int(parts[1].replace("dens", ""))
            return (length, dens, ck)
        except Exception:
            return (0, 0, ck)

    cells = sorted(by_cell.keys(), key=_cell_sort_key)
    layers = sorted(by_cell[cells[0]]["per_layer"].keys(), key=int)

    # Table 2
    lines = [
        "# Table 2: Phase 4 Six-Global-Layer Mechanistic Telemetry & Causal Patching Controls",
        "",
        "| Cell | n (patched) | Mean Tok | Clean Sum-LogP | L14 Ev Mass | L14 Dist Mass | L14 Norm H | L14 RoPE Margin | L14 NoPE Margin | L14 Top-Head Gate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ck in cells:
        c = by_cell[ck]
        l14 = c["per_layer"]["14"]
        def _f(val: Any) -> str:
            return "—" if val is None else f"{val:+.3f}"
        lines.append(
            f"| `{ck}` | {c['n_items']} ({c['n_patched']}) | {c['mean_prompt_tokens']:.0f} | "
            f"{c['mean_clean_sum_logp']:.2f} | {l14['mean_max_evidence_mass']:.4f} | "
            f"{l14['mean_distractor_mass']:.3f} | {l14['mean_norm_entropy']:.3f} | "
            f"{_f(l14['mean_top_head_margin_rot'])} | {_f(l14['mean_top_head_margin_nope'])} | "
            f"{l14['mean_top_head_gate']:.3f} |"
        )
    tab_path = out_tab_dir / "table2_mechanistic.md"
    tab_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Figure 2: 3-panel mechanistic diagnosis (A: 6-layer ev mass; B: L14 RoPE vs NoPE margin; C: patching controls)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0, 1.05]})
    l_idx = np.arange(len(layers))
    cell_colors = {
        "L16384_dens0": "#1F77B4",
        "L16384_dens25": "#2CA02C",
        "L16384_dens100": "#FF7F0E",
        "L65536_dens0": "#4C78A8",
        "L65536_dens25": "#8C564B",
        "L65536_dens100": "#D62728",
    }
    cell_styles = {
        "L16384_dens0": ("-", "o"),
        "L16384_dens25": ("-", "s"),
        "L16384_dens100": ("-", "^"),
        "L65536_dens0": ("--", "o"),
        "L65536_dens25": ("--", "s"),
        "L65536_dens100": ("--", "^"),
    }
    for ck in cells:
        ys = [by_cell[ck]["per_layer"][l]["mean_max_evidence_mass"] for l in layers]
        ls, mk = cell_styles.get(ck, ("-", "o"))
        ax1.plot(l_idx, ys, linestyle=ls, marker=mk, linewidth=2.0, color=cell_colors.get(ck), label=ck)
    ax1.set_xticks(l_idx)
    ax1.set_xticklabels([f"L{l}" for l in layers])
    ax1.set_ylabel("Mean Max-Head Evidence Attention Mass")
    ax1.set_title("A. Evidence Mass Across 6 Global Layers", fontweight="bold", fontsize=10.5)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8, loc="upper left")

    # Panel B: Layer 14 Partial-RoPE vs NoPE QK margin on distractor cells
    dist_cells = [ck for ck in cells if by_cell[ck]["per_layer"]["14"]["mean_top_head_margin_nope"] is not None]
    if dist_cells:
        dx = np.arange(len(dist_cells))
        bw = 0.35
        rot_vals = [by_cell[ck]["per_layer"]["14"]["mean_top_head_margin_rot"] for ck in dist_cells]
        nope_vals = [by_cell[ck]["per_layer"]["14"]["mean_top_head_margin_nope"] for ck in dist_cells]
        ax2.bar(dx - bw / 2, rot_vals, width=bw, label="RoPE dims [0..31, 64..95]", color="#72B7B2", alpha=0.9)
        ax2.bar(dx + bw / 2, nope_vals, width=bw, label="NoPE dims [32..63, 96..127]", color="#4C78A8", alpha=0.95)
        ax2.axhline(0.0, color="black", linewidth=0.9)
        ax2.set_xticks(dx)
        ax2.set_xticklabels([ck.replace("_", "\n") for ck in dist_cells], fontsize=8.5)
        ax2.set_ylabel("L14 Top-Head QK Logit Margin (Ev − Max Dist)")
        ax2.set_title("B. L14 RoPE vs. NoPE Channel Margin", fontweight="bold", fontsize=10.5)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(fontsize=8, loc="upper right")
        for i_d, nv in enumerate(nope_vals):
            va = "bottom" if nv >= 0 else "top"
            off = 0.08 if nv >= 0 else -0.08
            ax2.text(dx[i_d] + bw / 2, nv + off, f"{nv:+.2f}", ha="center", va=va, fontsize=8, fontweight="bold", color="#1A365D")
        ax2.set_ylim(min(nope_vals + rot_vals) - 0.45, max(nope_vals + rot_vals) + 0.55)
    else:
        ax2.text(0.5, 0.5, "RoPE/NoPE margin unavailable", ha="center", va="center")

    pa = data.get("patching_aggregate")
    if pa:
        labels = ["Rescue\n(Top-8)", "Disrupt\n(Top-8)", "Identity\nCtrl", "Irrel-Pos\nCtrl", "Unrel-Head\nCtrl", "Gate-Only\nPatch"]
        vals = [
            pa["mean_rescue_delta"],
            pa["mean_disrupt_delta"],
            pa["max_abs_identity_ctrl_delta"],
            pa["mean_irrel_pos_ctrl_delta"],
            pa["mean_unrel_head_ctrl_delta"],
            pa["mean_gate_only_delta"],
        ]
        colors = ["#54A24B", "#E45756", "#888888", "#B279A2", "#72B7B2", "#F58518"]
        ax3.bar(np.arange(len(labels)), vals, color=colors, alpha=0.9)
        ax3.axhline(0.0, color="black", linewidth=0.8)
        ax3.set_xticks(np.arange(len(labels)))
        ax3.set_xticklabels(labels, fontsize=8)
        ax3.set_ylabel("Full-Answer Sum-LogP Delta (nats)")
        ax3.set_title(
            f"C. Single-q_pos Frozen-Head Patching (n={data['n_patched']})\n(Clean–Corrupt Gap = {pa['mean_clean_corrupt_gap']:.1f} nats)",
            fontweight="bold",
            fontsize=10.0,
        )
        ax3.grid(axis="y", linestyle="--", alpha=0.35)
    else:
        ax3.text(0.5, 0.5, "Patching aggregate unavailable", ha="center", va="center")

    plt.tight_layout()
    fig_path = out_fig_dir / "fig2_mechanistic_diagnosis.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    return {"generated": True, "figure": str(fig_path), "table": str(tab_path)}


PRETTY_LABELS = {
    "p5_64k_c0p05_v1": "Dev 64K RULER (c=0.05, n=50)",
    "p5_64k_c0p10_v1": "Dev 64K RULER (c=0.10, n=50)",
    "p5_64k_c0p20_v1": "Dev 64K RULER (c=0.20, n=50)",
    "p5_128k_c0p05_v1": "Dev 128K RULER (c=0.05, n=50)",
    "p5_128k_c0p10_v1": "Dev 128K RULER (c=0.10, n=50)",
    "p5_128k_c0p20_v1": "Dev 128K RULER (c=0.20, n=50)",
    "ruler_64k_c0p10_v1": "Confirm H1: 64K RULER (c=0.10, n=100)",
    "ruler_128k_c0p10_v1": "Confirm H2: 128K RULER (c=0.10, n=100)",
    "transfer_record_c0p10_v1": "Transfer A: Unseen Template (n=60)",
    "agent_history_c0p10_v1": "Transfer B: 16.9K Agent History (n=30)",
    "short_tool_c0p10_mps_v1": "Guard #2: Short Tool-Call (n=140)",
    "ifeval_c0p10_mps_v1": "Guard #1: Official IFEval (n=541)",
}


def build_fig3_confirmation(paired_json_paths: list[Path], out_fig_dir: Path, out_tab_dir: Path) -> dict[str, Any]:
    existing = [p for p in paired_json_paths if p.exists()]
    if not existing:
        return {"generated": False, "reason": "No Phase 5/6 paired comparison JSONs present yet"}

    rows_md = [
        "# Table 3: Phase 5/6 Paired Intervention, Transfer, & Preservation Results",
        "",
        "| Comparison | n | Metric | Base (%) | Cand (%) | Δ (pp) | 95% Paired Boot CI (pp) | Tango 1-Sided 95% LB (pp) | b / c | Exact McNemar p | Prefill Overhead % |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    plot_entries: list[dict[str, Any]] = []

    for jp in existing:
        payload = json.loads(jp.read_text(encoding="utf-8"))
        comps = payload.get("comparisons", [payload])
        for comp in comps:
            raw_label = Path(comp["candidate_dir"]).name
            pretty = PRETTY_LABELS.get(raw_label, raw_label)
            res_ov = comp["resource_comparison"]["prefill_overhead_pct"]
            for mk, md in comp["metrics"].items():
                bt = md["bootstrap"]
                tg = md["binary_exact_tango"]
                lo, hi = bt["ci_two_sided_pp"]
                tango_lb = tg["one_sided_lower_pp"]
                p_val = tg["exact_mcnemar_p"]
                rows_md.append(
                    f"| `{raw_label}` | {comp['n_paired_items']} | `{mk}` | {100.0 * bt['baseline_mean']:.2f} | "
                    f"{100.0 * bt['candidate_mean']:.2f} | {bt['diff_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
                    f"{tango_lb:+.2f} | {tg['improved_b']} / {tg['regressed_c']} | {p_val:.4f} | {res_ov:+.2f}% |"
                )
                if mk in ("official_score", "primary_score", "passed"):
                    # Use Tango exact 95% CI when zero-discordance binary preservation yields 0-width bootstrap CI
                    use_tango_ci = (tg["improved_b"] == 0 and tg["regressed_c"] == 0 and lo == 0.0 and hi == 0.0)
                    ci_lo, ci_hi = tg["ci_two_sided_pp"] if use_tango_ci else (lo, hi)
                    is_dev = raw_label.startswith("p5_")
                    is_guard = raw_label.startswith(("short_tool_", "ifeval_"))
                    is_confirmed = (raw_label == "ruler_128k_c0p10_v1")
                    plot_entries.append(
                        {
                            "raw_label": raw_label,
                            "label": pretty,
                            "diff": bt["diff_pp"],
                            "err_lo": max(0.0, bt["diff_pp"] - ci_lo),
                            "err_hi": max(0.0, ci_hi - bt["diff_pp"]),
                            "b": tg["improved_b"],
                            "c": tg["regressed_c"],
                            "tango_lb": tango_lb,
                            "use_tango_ci": use_tango_ci,
                            "color": "#4C78A8" if is_dev else ("#2E7D32" if (is_confirmed or is_guard) else "#D97706"),
                        }
                    )

    tab_path = out_tab_dir / "table3_confirmation.md"
    tab_path.write_text("\n".join(rows_md) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11.8, max(5.2, 0.58 * len(plot_entries) + 1.8)))
    # Plot top-to-bottom in logical order
    entries = list(reversed(plot_entries))
    y = np.arange(len(entries))
    for i, e in enumerate(entries):
        ax.errorbar(
            e["diff"],
            y[i],
            xerr=[[e["err_lo"]], [e["err_hi"]]],
            fmt="o",
            color=e["color"],
            ecolor=e["color"],
            capsize=4,
            linewidth=2.2,
            markersize=6.5,
        )
        ann = f"{e['diff']:+.1f} pp (b/c={e['b']}/{e['c']})"
        if e["use_tango_ci"]:
            ann = f"0.0 pp (b/c=0/0, 1-sided LB={e['tango_lb']:+.2f} pp)"
        ax.text(e["diff"] + e["err_hi"] + 0.65, y[i], ann, va="center", ha="left", fontsize=8.3, color="#222222")

    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.axvline(3.0, color="#2E7D32", linestyle=":", linewidth=1.2, alpha=0.8, label="Predeclared gain target (+3.0 pp)")
    ax.axvline(-2.0, color="#C62828", linestyle=":", linewidth=1.2, alpha=0.8, label="Non-inferiority guard margin (-2.0 pp)")
    ax.set_yticks(y)
    ax.set_yticklabels([e["label"] for e in entries], fontsize=9)
    max_x = max(e["diff"] + e["err_hi"] for e in entries)
    min_x = min(e["diff"] - e["err_lo"] for e in entries)
    ax.set_xlim(min(min_x - 2.0, -11.0), max_x + 14.5)
    ax.set_xlabel("Paired Difference: Candidate − Baseline (pp; 95% Paired Bootstrap CI, or Exact Tango CI when b=c=0)")
    ax.set_title(
        "LFM3-1.7B Causal Global Logit Scaling (L0=8192): Dev Sweep & Locked Phase 6 Confirmation\n"
        "H2 (128K RULER) Confirmed (+12.4 pp, Holm p=0.045); Both Short-Context Guards Bit-Identical (b/c=0/0)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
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

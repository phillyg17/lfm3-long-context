"""Render the audited comparison with Matplotlib after verifying the scored data."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from verify import ROOT, main

main()
summary = json.loads((ROOT / "analysis_summary.json").read_text())
with (ROOT / "holdout_128k_per_task.csv").open() as stream:
    tasks = sorted(csv.DictReader(stream), key=lambda t: -int(t["fac_net"]))

ink, blue, rust, gray = "#122c43", "#006c72", "#ae421d", "#50667a"
plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.spines.bottom": False, "xtick.color": gray, "ytick.color": ink})
fig = plt.figure(figsize=(12.5, 6.8))
macro = summary["macro_13task"]
fac = macro["fac"]
fig.text(.04, .925, f"128K final-answer accuracy rose from {fac['baseline_pct']:.2f}% to {fac['lora_pct']:.2f}% with LoRA",
         fontsize=20, weight="bold")
fig.text(.04, .863, f"LFM3-1.7B   ·   RULER   ·   {summary['n_pairs']} paired prompts   ·   {len(tasks)} tasks   ·   "
         f"{macro['fac_wins']} wins and {macro['fac_losses']} losses",
         color=gray, fontsize=13)
fig.text(.04, .76, "Mean score change", weight="bold", fontsize=14)
fig.text(.04, .715, "Percentage points with paired 95% bootstrap intervals", color=gray)
a = fig.add_axes([.058, .255, .365, .38])
a.set(xlim=(-3, 14), ylim=(-.7, 2.9), yticks=[])
for y, (k, label) in enumerate([("official", "RULER matching"), ("strict", "Strict completion"),
                                ("fac", "Final-answer correctness")]):
    row = summary["macro_13task"][k]
    lo, pt, hi = [row[x] for x in ("ci95_low_pp", "diff_pp", "ci95_high_pp")]
    a.plot([lo, hi], [y, y], lw=3, color=blue)
    a.scatter(pt, y, s=80, color=blue, zorder=3)
    a.text(-2.85, y+.28, label, fontsize=11, bbox=dict(fc="white", ec="none", pad=1))
    a.text(13.9, y+.28, f"{pt:+.2f}", ha="right", weight="bold")
a.xaxis.set_major_locator(MultipleLocator(3))
timing = summary["resources"]
fig.text(.04, .15, f"Mean request time fell {100 * (1 - timing['latency_ratio']):.1f}%.", weight="bold")
fig.text(.04, .108, f"{timing['baseline_mean_elapsed_s']:.2f} s to {timing['lora_mean_elapsed_s']:.2f} s as responses shortened.", color=gray)
fig.text(.51, .76, "Change in correct final answers", weight="bold", fontsize=14)
fig.text(.51, .715, "Net wins per task out of 15 paired prompts", color=gray)
b = fig.add_axes([.668, .135, .301, .538])
b.set(xlim=(-4.3, 6.3), ylim=(12.65, -.65), yticks=range(13),
      yticklabels=[t["task"] for t in tasks], xticks=[])
for y, t in enumerate(tasks):
    v = int(t["fac_net"])
    col = blue if v > 0 else rust if v < 0 else gray
    b.barh(y, v, color=col, height=.58)
    b.text(v + (.2 if v >= 0 else -.2), y, f"{v:+}" if v else "0", va="center",
           color=col, ha="right" if v < 0 else "left", weight="bold")
for ax in [a, b]:
    ax.axvline(0, color="#a1acb6", lw=1, zorder=0)
    ax.tick_params(length=0)
output = ROOT / "figures" / "phase3_lora_128k_results.png"
output.parent.mkdir(exist_ok=True)
fig.savefig(output, dpi=160, facecolor="white")
Path(__file__).with_name("holdout.png").write_bytes(output.read_bytes())

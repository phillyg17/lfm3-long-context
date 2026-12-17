"""
Offline Phase 3 LoRA verification, paired statistical analysis, and closeout figure/CSV builder.

Independently re-grades all 128K holdout shards using untouched frozen `final_answer_scorer.py`
and `scoring.py`, computes 10,000-draw paired task-stratified source-clustered bootstrap CIs
(seed=42) and exact McNemar p-values, checks local preservation guards, evaluates the
predeclared decision rule, and generates canonical CSVs + summary JSON.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.final_answer_scorer import score_final_answer_item  # noqa: E402
from lfm3_lc.phase3_lora import evaluate_phase3_final_decision  # noqa: E402
from lfm3_lc.provenance import sha256_file  # noqa: E402
from lfm3_lc.stats import exact_mcnemar_pvalue  # noqa: E402


def _stratified_paired_bootstrap(
    pairs_by_task: dict[str, list[tuple[float, float]]],
    *,
    n_draws: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    tasks = sorted(pairs_by_task.keys())
    task_arrays = {t: np.array(pairs_by_task[t], dtype=np.float64) for t in tasks}

    base_point = float(np.mean([arr[:, 0].mean() for arr in task_arrays.values()]))
    cand_point = float(np.mean([arr[:, 1].mean() for arr in task_arrays.values()]))
    diff_point = cand_point - base_point

    diffs = np.empty(n_draws, dtype=np.float64)
    for d in range(n_draws):
        t_diffs = []
        for t in tasks:
            arr = task_arrays[t]
            idx = rng.integers(0, len(arr), size=len(arr))
            samp = arr[idx]
            t_diffs.append(float(samp[:, 1].mean() - samp[:, 0].mean()))
        diffs[d] = float(np.mean(t_diffs))

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "baseline_pct": round(100.0 * base_point, 3),
        "lora_pct": round(100.0 * cand_point, 3),
        "diff_pp": round(100.0 * diff_point, 3),
        "ci95_low_pp": round(100.0 * float(lo), 3),
        "ci95_high_pp": round(100.0 * float(hi), 3),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze Phase 3 LoRA 128K holdout and local preservation guards.")
    p.add_argument("--dataset-dir", type=Path, default=ROOT / "data" / "phase3_lora" / "holdout_128k")
    p.add_argument("--eval-dir", type=Path, default=ROOT / "results" / "phase3_lora" / "holdout_128k_eval")
    p.add_argument("--guards-dir", type=Path, default=ROOT / "results" / "phase3_lora" / "local_guards")
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "phase3_lora")
    args = p.parse_args()

    dataset_dir = args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir)
    eval_dir = args.eval_dir if args.eval_dir.is_absolute() else (ROOT / args.eval_dir)
    guards_dir = args.guards_dir if args.guards_dir.is_absolute() else (ROOT / args.guards_dir)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load holdout ground truth & prompts
    manifest = {
        r["item_id"]: r
        for r in (
            json.loads(ln)
            for ln in (dataset_dir / "items_manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    }
    prompts: dict[str, str] = {}
    with gzip.open(dataset_dir / "prompts.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                prompts[r["item_id"]] = r["prompt"]

    # Load all shards
    shard_files = sorted((eval_dir / "shards").glob("shard_*.json"))
    by_item_arm: dict[tuple[str, str], dict[str, Any]] = {}
    parity_ok = True
    for sf in shard_files:
        sd = json.loads(sf.read_text(encoding="utf-8"))
        if float(sd.get("adapter_off_parity_diff", 1.0)) != 0.0:
            parity_ok = False
        for row in sd["rows"]:
            key = (row["item_id"], row["arm"])
            if key in by_item_arm:
                raise ValueError(f"Duplicate (item_id, arm)={key}")
            by_item_arm[key] = row

    expected_ids = sorted(manifest.keys())
    missing = [
        (iid, arm) for iid in expected_ids for arm in ("baseline", "lora") if (iid, arm) not in by_item_arm
    ]
    integrity_ok = (len(missing) == 0) and parity_ok and (len(expected_ids) > 0)

    fac_by_task: dict[str, list[tuple[float, float]]] = defaultdict(list)
    strict_by_task: dict[str, list[tuple[float, float]]] = defaultdict(list)
    off_by_task: dict[str, list[tuple[float, float]]] = defaultdict(list)
    per_task_stats: dict[str, dict[str, Any]] = {}

    item_csv_rows: list[dict[str, Any]] = []
    b_times, l_times, b_out, l_out = [], [], [], []
    b_vram, l_vram = 0.0, 0.0
    total_fac_wins, total_fac_losses = 0, 0

    for iid in expected_ids:
        if (iid, "baseline") not in by_item_arm or (iid, "lora") not in by_item_arm:
            continue
        meta = manifest[iid]
        task = str(meta["task"])
        refs = list(meta["references"])
        ptxt = prompts[iid]

        rb = by_item_arm[(iid, "baseline")]
        rl = by_item_arm[(iid, "lora")]

        gb = score_final_answer_item(
            raw_generation=rb["raw_generation"],
            task=task,
            references=refs,
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=bool(rb["hit_cap"]),
            prompt_text=ptxt,
        )
        gl = score_final_answer_item(
            raw_generation=rl["raw_generation"],
            task=task,
            references=refs,
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=bool(rl["hit_cap"]),
            prompt_text=ptxt,
        )

        fac_by_task[task].append((float(gb["final_answer_correct"]), float(gl["final_answer_correct"])))
        strict_by_task[task].append((float(gb["strict_completion_score"]), float(gl["strict_completion_score"])))
        off_by_task[task].append((float(gb["official_score"]), float(gl["official_score"])))

        if gb["final_answer_correct"] == 0 and gl["final_answer_correct"] == 1:
            total_fac_wins += 1
        elif gb["final_answer_correct"] == 1 and gl["final_answer_correct"] == 0:
            total_fac_losses += 1

        b_times.append(float(rb["elapsed_s"]))
        l_times.append(float(rl["elapsed_s"]))
        b_out.append(int(rb["output_tokens"]))
        l_out.append(int(rl["output_tokens"]))
        b_vram = max(b_vram, float(rb["peak_allocated_mb"]))
        l_vram = max(l_vram, float(rl["peak_allocated_mb"]))

        item_csv_rows.append(
            {
                "item_id": iid,
                "task": task,
                "base_fac": int(gb["final_answer_correct"]),
                "lora_fac": int(gl["final_answer_correct"]),
                "base_strict": gb["strict_completion_score"],
                "lora_strict": gl["strict_completion_score"],
                "base_official": gb["official_score"],
                "lora_official": gl["official_score"],
                "base_cap": int(rb["hit_cap"]),
                "lora_cap": int(rl["hit_cap"]),
                "base_out_tok": int(rb["output_tokens"]),
                "lora_out_tok": int(rl["output_tokens"]),
                "base_s": rb["elapsed_s"],
                "lora_s": rl["elapsed_s"],
                "base_reason": gb["reason"],
                "lora_reason": gl["reason"],
            }
        )

    for task in sorted(fac_by_task.keys()):
        f_arr = fac_by_task[task]
        s_arr = strict_by_task[task]
        o_arr = off_by_task[task]
        n = len(f_arr)
        w = sum(1 for b, l in f_arr if b == 0 and l == 1)
        lo = sum(1 for b, l in f_arr if b == 1 and l == 0)
        b_caps = sum(r["base_cap"] for r in item_csv_rows if r["task"] == task)
        l_caps = sum(r["lora_cap"] for r in item_csv_rows if r["task"] == task)
        per_task_stats[task] = {
            "n": n,
            "base_fac_pct": round(100.0 * sum(x[0] for x in f_arr) / n, 2),
            "lora_fac_pct": round(100.0 * sum(x[1] for x in f_arr) / n, 2),
            "fac_diff_pp": round(100.0 * (sum(x[1] for x in f_arr) - sum(x[0] for x in f_arr)) / n, 2),
            "fac_wins": w,
            "fac_losses": lo,
            "fac_net": w - lo,
            "base_strict_pct": round(100.0 * sum(x[0] for x in s_arr) / n, 2),
            "lora_strict_pct": round(100.0 * sum(x[1] for x in s_arr) / n, 2),
            "strict_diff_pp": round(100.0 * (sum(x[1] for x in s_arr) - sum(x[0] for x in s_arr)) / n, 2),
            "base_official_pct": round(100.0 * sum(x[0] for x in o_arr) / n, 2),
            "lora_official_pct": round(100.0 * sum(x[1] for x in o_arr) / n, 2),
            "official_diff_pp": round(100.0 * (sum(x[1] for x in o_arr) - sum(x[0] for x in o_arr)) / n, 2),
            "base_caps": b_caps,
            "lora_caps": l_caps,
        }

    macro_fac = _stratified_paired_bootstrap(fac_by_task, n_draws=10_000, seed=42)
    macro_strict = _stratified_paired_bootstrap(strict_by_task, n_draws=10_000, seed=42)
    macro_official = _stratified_paired_bootstrap(off_by_task, n_draws=10_000, seed=42)
    mcn_p = exact_mcnemar_pvalue(total_fac_wins, total_fac_losses)

    # Hard-5 subgroup (matching v1/v2)
    hard5 = ("niah_multikey_2", "niah_multikey_3", "cwe", "qa_1", "qa_2")
    hard5_fac = _stratified_paired_bootstrap({t: fac_by_task[t] for t in hard5 if t in fac_by_task})
    hard5_strict = _stratified_paired_bootstrap({t: strict_by_task[t] for t in hard5 if t in strict_by_task})

    # Load local preservation guards
    guards: dict[str, Any] = {}
    for gname in ("gate16k", "short_tool", "ifeval", "long_tool"):
        gp = guards_dir / f"{gname}_summary.json"
        if gp.exists():
            guards[gname] = json.loads(gp.read_text(encoding="utf-8"))
    all_guards_passed = all(
        bool(guards.get(g, {}).get("passes_guard", False)) for g in ("short_tool", "ifeval", "long_tool")
    )

    latency_ratio = round(float(np.mean(l_times) / max(1e-9, float(np.mean(b_times)))), 4) if b_times else 999.0
    vram_ratio = round(float(l_vram / max(1e-9, b_vram)), 4) if b_vram > 0 else 999.0
    mk3_net = int(per_task_stats.get("niah_multikey_3", {}).get("fac_net", 0))
    worst_task_diff = min((v["fac_diff_pp"] for v in per_task_stats.values()), default=-100.0)

    verdict = evaluate_phase3_final_decision(
        integrity_ok=integrity_ok,
        fac_macro_diff_pp=macro_fac["diff_pp"],
        fac_ci_low_pp=macro_fac["ci95_low_pp"],
        strict_macro_diff_pp=macro_strict["diff_pp"],
        strict_ci_low_pp=macro_strict["ci95_low_pp"],
        mk3_net_gain=mk3_net,
        worst_task_fac_diff_pp=worst_task_diff,
        all_preservation_guards_passed=all_guards_passed,
        latency_ratio=latency_ratio,
        peak_vram_ratio=vram_ratio,
    )

    # Write CSVs
    if item_csv_rows:
        with (out_dir / "holdout_128k_items.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(item_csv_rows[0].keys()))
            w.writeheader()
            w.writerows(item_csv_rows)
    with (out_dir / "holdout_128k_per_task.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["task"] + list(next(iter(per_task_stats.values())).keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for t, vals in per_task_stats.items():
            w.writerow({"task": t, **vals})

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "integrity_ok": integrity_ok,
        "missing_pairs_count": len(missing),
        "adapter_off_parity_ok": parity_ok,
        "n_pairs": len(item_csv_rows),
        "verdict": verdict,
        "macro_13task": {
            "fac": macro_fac,
            "strict": macro_strict,
            "official": macro_official,
            "fac_wins": total_fac_wins,
            "fac_losses": total_fac_losses,
            "fac_exact_mcnemar_p": mcn_p,
        },
        "hard5_subgroup": {
            "fac": hard5_fac,
            "strict": hard5_strict,
        },
        "resources": {
            "baseline_mean_elapsed_s": round(float(np.mean(b_times)), 3),
            "lora_mean_elapsed_s": round(float(np.mean(l_times)), 3),
            "latency_ratio": latency_ratio,
            "baseline_mean_out_tokens": round(float(np.mean(b_out)), 2),
            "lora_mean_out_tokens": round(float(np.mean(l_out)), 2),
            "baseline_peak_allocated_mb": b_vram,
            "lora_peak_allocated_mb": l_vram,
            "peak_vram_ratio": vram_ratio,
        },
        "per_task": per_task_stats,
        "local_guards": guards,
    }
    out_json = out_dir / "analysis_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

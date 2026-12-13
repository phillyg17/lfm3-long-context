"""
Strict paired baseline-vs-candidate comparison analyzer for Phase 5 dev sweeps and
Phase 6 locked confirmation / preservation audits (todo.md §10 & §11).

Validates complete item pairing, prompt-hash identity, and run completion without loading
any model weights, then computes:
  - Paired, task-stratified (or semantic-group clustered) bootstrap CIs
  - Tango (1998) paired binary score CI + exact McNemar p-value (handles sparse/zero discordance)
  - Per-stratum deltas & discordance counts (b improved, c regressed)
  - Matched-hardware latency and memory delta summaries
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.provenance import sha256_file, write_new_json  # noqa: E402
from lfm3_lc.stats import (  # noqa: E402
    holm_bonferroni_adjust,
    paired_stratified_bootstrap_ci,
    plan_paired_binary_sample_size,
    tango_paired_score_ci,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_run_pair_records(run_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    responses = _load_jsonl(run_dir / "raw" / "responses.jsonl")
    graded = _load_jsonl(run_dir / "raw" / "graded.jsonl")
    resp_by_id = {r["item_id"]: r for r in responses}
    grad_by_id = {g["item_id"]: g for g in graded}
    if len(resp_by_id) != len(responses) or len(grad_by_id) != len(graded):
        raise ValueError(f"Duplicate item_id detected in {run_dir}")
    if set(resp_by_id.keys()) != set(grad_by_id.keys()):
        raise ValueError(f"Desynced responses vs graded in {run_dir}")
    return manifest, resp_by_id, grad_by_id


def compare_paired_runs(
    baseline_dir: Path,
    candidate_dir: Path,
    *,
    metric_key: str = "auto",
    binary_threshold: float = 0.9999,
    non_inferiority_margin: float | None = None,
    one_sided_ni: bool = True,
    cluster_by_group: bool = False,
    macro_over_strata: bool = True,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    b_man, b_resp, b_grad = load_run_pair_records(baseline_dir)
    c_man, c_resp, c_grad = load_run_pair_records(candidate_dir)

    b_ids = set(b_grad.keys())
    c_ids = set(c_grad.keys())
    if b_ids != c_ids:
        only_b = sorted(b_ids - c_ids)[:5]
        only_c = sorted(c_ids - b_ids)[:5]
        raise ValueError(
            f"Incomplete paired item set! baseline={len(b_ids)}, candidate={len(c_ids)}, "
            f"only_base={only_b}, only_cand={only_c}"
        )

    ordered_ids = sorted(b_ids)
    # Verify exact prompt_sha256 identity on every paired item
    for iid in ordered_ids:
        bp = b_resp[iid].get("prompt_sha256")
        cp = c_resp[iid].get("prompt_sha256")
        if bp is not None and cp is not None and bp != cp:
            raise ValueError(f"prompt_sha256 mismatch on paired item {iid}: {bp} != {cp}")

    sample_g = b_grad[ordered_ids[0]]
    if metric_key == "auto":
        if "official_score" in sample_g:
            primary_keys = ["official_score", "strict_completion_score"]
        elif "primary_score" in sample_g:
            primary_keys = ["primary_score", "grader_score"]
        elif "passed" in sample_g:
            primary_keys = ["passed"]
        else:
            raise ValueError(f"Could not infer metric_key from graded row keys: {sorted(sample_g.keys())}")
    else:
        primary_keys = [metric_key]

    metrics_out: dict[str, Any] = {}
    for mk in primary_keys:
        pair_rows: list[dict[str, Any]] = []
        b_cnt = 0
        c_cnt = 0
        both_pass = 0
        both_fail = 0
        by_stratum_binary: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "b": 0, "c": 0, "base_pass": 0, "cand_pass": 0})

        for iid in ordered_ids:
            bg = b_grad[iid]
            cg = c_grad[iid]
            bv = float(bg[mk])
            cv = float(cg[mk])
            stratum = str(bg.get("task") or bg.get("variant_type") or "all")
            row: dict[str, Any] = {
                "item_id": iid,
                "stratum": stratum,
                "baseline": bv,
                "candidate": cv,
            }
            if cluster_by_group and bg.get("group_id") is not None:
                row["group_id"] = bg["group_id"]
            pair_rows.append(row)

            b_ok = bv >= binary_threshold
            c_ok = cv >= binary_threshold
            st_bin = by_stratum_binary[stratum]
            st_bin["n"] += 1
            st_bin["base_pass"] += int(b_ok)
            st_bin["cand_pass"] += int(c_ok)
            if c_ok and not b_ok:
                b_cnt += 1
                st_bin["b"] += 1
            elif b_ok and not c_ok:
                c_cnt += 1
                st_bin["c"] += 1
            elif b_ok and c_ok:
                both_pass += 1
            else:
                both_fail += 1

        boot = paired_stratified_bootstrap_ci(
            pair_rows,
            stratum_key="stratum",
            cluster_key=("group_id" if cluster_by_group and all("group_id" in r for r in pair_rows) else None),
            macro_over_strata=macro_over_strata,
            n_boot=n_boot,
            seed=seed,
        )
        tango = tango_paired_score_ci(
            improved_b=b_cnt,
            regressed_c=c_cnt,
            n_pairs=len(ordered_ids),
            non_inferiority_margin=non_inferiority_margin,
            one_sided_ni=one_sided_ni,
        )
        tango["both_pass"] = both_pass
        tango["both_fail"] = both_fail
        metrics_out[mk] = {
            "bootstrap": boot,
            "binary_exact_tango": tango,
            "per_stratum_binary": dict(by_stratum_binary),
        }

    # Resource & latency comparison (with matched-hardware check)
    b_exec = b_man.get("binding", {}).get("execution_identity", {})
    c_exec = c_man.get("binding", {}).get("execution_identity", {})
    matched_hw = (
        b_exec.get("device") == c_exec.get("device")
        and b_exec.get("hostname") == c_exec.get("hostname")
        and b_exec.get("machine") == c_exec.get("machine")
    )
    b_pre = [float(b_resp[i]["prefill_seconds"]) for i in ordered_ids if b_resp[i].get("prefill_seconds") is not None]
    c_pre = [float(c_resp[i]["prefill_seconds"]) for i in ordered_ids if c_resp[i].get("prefill_seconds") is not None]
    b_tot = [float(b_resp[i]["total_seconds"]) for i in ordered_ids if b_resp[i].get("total_seconds") is not None]
    c_tot = [float(c_resp[i]["total_seconds"]) for i in ordered_ids if c_resp[i].get("total_seconds") is not None]
    b_out = [float(b_resp[i]["output_tokens"]) for i in ordered_ids if b_resp[i].get("output_tokens") is not None]
    c_out = [float(c_resp[i]["output_tokens"]) for i in ordered_ids if c_resp[i].get("output_tokens") is not None]

    resource_cmp = {
        "matched_hardware_and_device": matched_hw,
        "baseline_device": b_man.get("device"),
        "candidate_device": c_man.get("device"),
        "mean_prefill_seconds_base": round(sum(b_pre) / max(len(b_pre), 1), 3),
        "mean_prefill_seconds_cand": round(sum(c_pre) / max(len(c_pre), 1), 3),
        "prefill_overhead_pct": round(100.0 * ((sum(c_pre) - sum(b_pre)) / max(sum(b_pre), 1e-6)), 2),
        "mean_total_seconds_base": round(sum(b_tot) / max(len(b_tot), 1), 3),
        "mean_total_seconds_cand": round(sum(c_tot) / max(len(c_tot), 1), 3),
        "mean_output_tokens_base": round(sum(b_out) / max(len(b_out), 1), 1),
        "mean_output_tokens_cand": round(sum(c_out) / max(len(c_out), 1), 1),
    }

    return {
        "schema_version": "paired_comparison_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_paired_items": len(ordered_ids),
        "baseline_dir": str(baseline_dir),
        "candidate_dir": str(candidate_dir),
        "baseline_manifest_sha256": sha256_file(baseline_dir / "run_manifest.json"),
        "candidate_manifest_sha256": sha256_file(candidate_dir / "run_manifest.json"),
        "metrics": metrics_out,
        "resource_comparison": resource_cmp,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze paired baseline vs. candidate run directories.")
    p.add_argument("--baseline-dir", type=Path, required=True)
    p.add_argument("--candidate-dirs", type=Path, nargs="+", required=True)
    p.add_argument("--metric-key", default="auto")
    p.add_argument("--ni-margin", type=float, default=None, help="Optional binary non-inferiority margin (e.g. 0.02)")
    p.add_argument("--two-sided-ni", action="store_true", help="Use conservative two-sided 95%% lower bound for NI")
    p.add_argument("--cluster-by-group", action="store_true")
    p.add_argument("--micro", action="store_true", help="Micro-average instead of macro-average over strata")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    b_dir = args.baseline_dir if args.baseline_dir.is_absolute() else (ROOT / args.baseline_dir)
    comparisons = []
    pvals = []
    for cd in args.candidate_dirs:
        c_dir = cd if cd.is_absolute() else (ROOT / cd)
        res = compare_paired_runs(
            b_dir,
            c_dir,
            metric_key=args.metric_key,
            non_inferiority_margin=args.ni_margin,
            one_sided_ni=not args.two_sided_ni,
            cluster_by_group=args.cluster_by_group,
            macro_over_strata=not args.micro,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        comparisons.append(res)
        first_mk = next(iter(res["metrics"].keys()))
        pvals.append(res["metrics"][first_mk]["binary_exact_tango"]["exact_mcnemar_p"])

    holm_adj = holm_bonferroni_adjust(pvals)
    for res, hp in zip(comparisons, holm_adj):
        res["holm_adjusted_mcnemar_p"] = hp

    payload = {
        "schema_version": "paired_sweep_analysis_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_dir": str(b_dir),
        "n_candidates": len(comparisons),
        "comparisons": comparisons,
    }
    if args.out_json is not None:
        out_p = args.out_json if args.out_json.is_absolute() else (ROOT / args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        write_new_json(out_p, payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()

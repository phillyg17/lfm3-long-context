"""
Reproducible Modal-2 output-budget sensitivity & cap-selection analysis (512 / 2048 / 4096).

Scores merged direct `cap=4096` Modal-2 runs with `final_answer_correct_v1`, derives
labeled exact `512` and `2048` cap views (authorized by `cap_view_equivalence_report.json`),
evaluates the predeclared cap-selection rule strictly on the 5 difficult tasks (`n=50`) while
reporting the 2 control tasks (`n=20`) separately, tracks the exact fate of every `512`-capped
item through `2048` and `4096`, and saves `cap_selection_analysis.json` + `fig1_cap_sensitivity.png`.
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.cap_views import derive_cap_view_directory  # noqa: E402
from lfm3_lc.final_answer_scorer import FINAL_ANSWER_SCORER_VERSION, score_final_answer_item  # noqa: E402
from lfm3_lc.provenance import write_new_json  # noqa: E402
from scripts.analyze_validation_v2 import (  # noqa: E402
    CTRL_2_TASKS,
    HARD_5_TASKS,
    evaluate_cap_selection_rule,
    paired_three_metric_analysis,
    plot_cap_sensitivity,
)


def _load_map(path: Path) -> dict[str, dict[str, Any]]:
    return {r["item_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def main() -> None:
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), trust_remote_code=True)

    prompts: dict[str, str] = {}
    with gzip.open(ROOT / "data/validation_v2/v2_cap_dev_128k/prompts.jsonl.gz", "rt", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                r = json.loads(ln)
                prompts[r["item_id"]] = r["prompt"]

    source_groups: dict[str, str] = {}
    for ln in (ROOT / "data/validation_v2/v2_cap_dev_128k/items_manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            source_groups[r["item_id"]] = r.get("source_group") or r["item_id"]

    cap_dev_root = ROOT / "results/validation_v2/modal_cap_dev"
    merged_4096 = cap_dev_root / "merged_cap4096"

    scored_paths: dict[int, dict[str, Path]] = {4096: {}, 2048: {}, 512: {}}
    for arm in ("baseline", "scaled"):
        adir = merged_4096 / arm
        resps = _load_map(adir / "raw/responses.jsonl")
        grads = _load_map(adir / "raw/graded.jsonl")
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
        scored_paths[4096][arm] = out_p

    for cap in (512, 2048):
        for arm in ("baseline", "scaled"):
            vdir = cap_dev_root / f"derived_cap{cap}" / arm
            derive_cap_view_directory(
                long_run_dir=merged_4096 / arm,
                out_dir=vdir,
                target_cap=cap,
                tokenizer=tok,
                arm_label=arm,
                prompts_by_id=prompts,
                overwrite=True,
            )
            sp = vdir / "final_answer_scored.jsonl"
            fixed = []
            for ln in sp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    r["source_group"] = source_groups.get(r["item_id"], r["item_id"])
                    fixed.append(r)
            sp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in fixed) + "\n", encoding="utf-8")
            scored_paths[cap][arm] = sp

    analyses: dict[str, dict[str, Any]] = {"hard_5": {}, "ctrl_2": {}, "all_7": {}}
    for cap in (512, 2048, 4096):
        br = (merged_4096 / "baseline/raw/responses.jsonl") if cap == 4096 else None
        sr = (merged_4096 / "scaled/raw/responses.jsonl") if cap == 4096 else None
        analyses["hard_5"][str(cap)] = paired_three_metric_analysis(
            base_scored_jsonl=scored_paths[cap]["baseline"],
            cand_scored_jsonl=scored_paths[cap]["scaled"],
            base_responses_jsonl=br,
            cand_responses_jsonl=sr,
            tasks_filter=HARD_5_TASKS,
            n_boot=10000,
            seed=42,
        )
        analyses["ctrl_2"][str(cap)] = paired_three_metric_analysis(
            base_scored_jsonl=scored_paths[cap]["baseline"],
            cand_scored_jsonl=scored_paths[cap]["scaled"],
            base_responses_jsonl=br,
            cand_responses_jsonl=sr,
            tasks_filter=CTRL_2_TASKS,
            n_boot=10000,
            seed=42,
        )
        analyses["all_7"][str(cap)] = paired_three_metric_analysis(
            base_scored_jsonl=scored_paths[cap]["baseline"],
            cand_scored_jsonl=scored_paths[cap]["scaled"],
            base_responses_jsonl=br,
            cand_responses_jsonl=sr,
            tasks_filter=None,
            n_boot=10000,
            seed=42,
        )

    hard5_by_cap = {c: analyses["hard_5"][str(c)] for c in (512, 2048, 4096)}
    decision = evaluate_cap_selection_rule(hard5_by_cap)

    fate: dict[str, Any] = {}
    for arm in ("baseline", "scaled"):
        m512 = _load_map(scored_paths[512][arm])
        m2048 = _load_map(scored_paths[2048][arm])
        m4096 = _load_map(scored_paths[4096][arm])
        capped_512 = [iid for iid in sorted(m512) if m512[iid]["hit_cap"]]
        summary_counts: Counter[str] = Counter()
        details = []
        for iid in capped_512:
            r5, r2, r4 = m512[iid], m2048[iid], m4096[iid]
            if r4["hit_cap"]:
                cat = "continued_loop_to_4096" if r4["has_repetition"] else "still_capped_at_4096"
            elif r4["final_answer_correct"] == 1:
                cat = "resolved_to_correct_answer"
            elif r4["strict_completion_score"] > 0:
                cat = "resolved_to_partial_or_wrong_conclusion"
            else:
                cat = "resolved_to_wrong_conclusion"
            summary_counts[cat] += 1
            details.append(
                {
                    "item_id": iid,
                    "task": r4["task"],
                    "out_4096": r4["output_tokens"],
                    "hit_2048": r2["hit_cap"],
                    "hit_4096": r4["hit_cap"],
                    "rep_4096": r4["has_repetition"],
                    "off_512": r5["official_score"],
                    "off_4096": r4["official_score"],
                    "str_4096": r4["strict_completion_score"],
                    "fac_4096": r4["final_answer_correct"],
                    "reason_4096": r4["reason"],
                    "extracted_4096": r4["extracted_span"],
                    "references": r4["references"],
                    "fate": cat,
                }
            )
        fate[arm] = {
            "n_capped_at_512": len(capped_512),
            "fate_counts": dict(sorted(summary_counts.items())),
            "items": details,
        }

    fig_path = ROOT / "reports/validation_v2/figures/fig1_cap_sensitivity.png"
    plot_cap_sensitivity(hard5_by_cap, fig_path)

    full_out = {
        "schema_version": "modal_cap_dev_analysis_v1",
        "cap_selection_decision_hard_5": decision,
        "fate_of_512_capped_items": fate,
        "paired_analyses": analyses,
        "figure_path": str(fig_path),
    }
    out_json = cap_dev_root / "cap_selection_analysis.json"
    if out_json.exists():
        out_json.unlink()
    write_new_json(out_json, full_out)

    print("=== CAP SELECTION DECISION (5 HARD TASKS, n=50) ===")
    print(json.dumps(decision, indent=2))
    print("\n=== FATE OF 512-CAPPED ITEMS (ALL 70 ITEMS) ===")
    for arm in ("baseline", "scaled"):
        print(f"  {arm:8s}: n_capped_at_512={fate[arm]['n_capped_at_512']} -> {fate[arm]['fate_counts']}")
    for subset in ("hard_5", "ctrl_2"):
        print(f"\n=== {subset.upper()} PER-TASK AT 4096 ===")
        for t, v in analyses[subset]["4096"]["per_task"].items():
            print(
                f"  {t:16s} | Off: {v['base_official_pct']:5.1f}->{v['cand_official_pct']:5.1f} "
                f"| Str: {v['base_strict_pct']:5.1f}->{v['cand_strict_pct']:5.1f} "
                f"| FAC: {v['base_fac_pct']:5.1f}->{v['cand_fac_pct']:5.1f} "
                f"| caps: {v['base_cap_hits']}->{v['cand_cap_hits']}"
            )
    print("\n=== MACRO BOOTSTRAP SUMMARY (HARD 5, n=50) ===")
    for cap_str in ("512", "2048", "4096"):
        m = analyses["hard_5"][cap_str]["metrics"]
        print(f"  cap={cap_str}:")
        for mk in ("official_score", "strict_completion_score", "final_answer_correct"):
            bt = m[mk]["bootstrap"]
            print(
                f"    {mk:24s}: base={100*bt['baseline_mean']:5.2f}% cand={100*bt['candidate_mean']:5.2f}% "
                f"diff={bt['diff_pp']:+6.2f}pp CI=[{bt['ci_two_sided_pp'][0]:+6.2f}, {bt['ci_two_sided_pp'][1]:+6.2f}] "
                f"W/L={m[mk]['wins']}/{m[mk]['losses']}"
            )


if __name__ == "__main__":
    main()

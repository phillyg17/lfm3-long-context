#!/usr/bin/env python3
"""
Forensic cross-GPU audit comparing Phase 2C-1 Stage-1 Layer 14 (`NVIDIA A10`, sm_86)
against historical Phase 2B.1 Layer 14 (`NVIDIA RTX PRO 4500 Blackwell`, sm_120)
across all 32 prompts x 2 positions x 16 heads = 1,024 head observations.

Documents every single token-rank difference, every highest-competitor record change,
every numerical mass/margin/rot/nope discrepancy, condition-level medians, and
retrospective cross-GPU reconciliation statistics.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.phase2b1 import summarize_frozen_layer14_heads  # noqa: E402
from lfm3_lc.phase2c import compare_phase2c_with_phase2b1_layer14  # noqa: E402
from lfm3_lc.provenance import sha256_file  # noqa: E402


def run_cross_gpu_l14_audit(
    *,
    stage1_probe_jsonl: Path,
    phase2b1_probe_jsonl: Path,
    out_json: Path,
    out_rank_csv: Path,
    out_comp_csv: Path,
) -> dict[str, Any]:
    new_rows = [json.loads(l) for l in stage1_probe_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    old_rows = [json.loads(l) for l in phase2b1_probe_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    old_by_id = {r["item_id"]: r for r in old_rows}

    orig_gate = compare_phase2c_with_phase2b1_layer14(
        phase2c_probe_rows=new_rows, phase2b1_probe_rows=old_rows
    )

    rank_diffs: list[dict[str, Any]] = []
    comp_changes: list[dict[str, Any]] = []
    per_field_abs: dict[str, list[float]] = {
        "req_val_mass": [],
        "alt_val_mass": [],
        "req_key_mass": [],
        "alt_key_mass": [],
        "comp_val_pool_mass": [],
        "bos_header_mass": [],
        "final_question_mass": [],
        "query_key_mass": [],
        "req_minus_alt_total": [],
        "req_minus_alt_rot": [],
        "req_minus_alt_nope": [],
        "req_minus_max_comp_total": [],
        "req_minus_max_comp_rot": [],
        "req_minus_max_comp_nope": [],
    }
    vec_old: dict[str, list[float]] = {k: [] for k in ("req_val_mass", "comp_val_pool_mass", "bos_header_mass", "req_minus_alt_total", "req_minus_max_comp_total")}
    vec_new: dict[str, list[float]] = {k: [] for k in vec_old}

    for nr in new_rows:
        iid = nr["item_id"]
        orr = old_by_id[iid]
        cond = nr["condition"]
        l14 = nr["by_layer_all_heads"]["14"]
        for pos_lbl, h_key in (("last_question", "all_heads_last_question"), ("last_prompt", "all_heads_last_prompt")):
            for h_idx, (nh, oh) in enumerate(zip(l14[pos_lbl], orr[h_key])):
                for f in ("req_val_mass", "alt_val_mass", "req_key_mass", "alt_key_mass", "comp_val_pool_mass"):
                    per_field_abs[f].append(abs(float(nh[f]) - float(oh[f])))
                for rf in ("bos_header_mass", "final_question_mass", "query_key_mass"):
                    per_field_abs[rf].append(abs(float(nh["regions"][rf]) - float(oh["regions"][rf])))
                for c in ("total", "rot", "nope"):
                    per_field_abs[f"req_minus_alt_{c}"].append(
                        abs(float(nh["req_minus_alt_val"][c]) - float(oh["req_minus_alt_val"][c]))
                    )
                    per_field_abs[f"req_minus_max_comp_{c}"].append(
                        abs(float(nh["req_minus_max_comp_val"][c]) - float(oh["req_minus_max_comp_val"][c]))
                    )

                vec_old["req_val_mass"].append(float(oh["req_val_mass"]))
                vec_new["req_val_mass"].append(float(nh["req_val_mass"]))
                vec_old["comp_val_pool_mass"].append(float(oh["comp_val_pool_mass"]))
                vec_new["comp_val_pool_mass"].append(float(nh["comp_val_pool_mass"]))
                vec_old["bos_header_mass"].append(float(oh["regions"]["bos_header_mass"]))
                vec_new["bos_header_mass"].append(float(nh["regions"]["bos_header_mass"]))
                vec_old["req_minus_alt_total"].append(float(oh["req_minus_alt_val"]["total"]))
                vec_new["req_minus_alt_total"].append(float(nh["req_minus_alt_val"]["total"]))
                vec_old["req_minus_max_comp_total"].append(float(oh["req_minus_max_comp_val"]["total"]))
                vec_new["req_minus_max_comp_total"].append(float(nh["req_minus_max_comp_val"]["total"]))

                r_old = int(oh["req_minus_max_comp_val"]["target_rank_all_vals"])
                r_new = int(nh["req_minus_max_comp_val"]["target_rank_all_vals"])
                if r_old != r_new:
                    rank_diffs.append(
                        {
                            "item_id": iid,
                            "condition": cond,
                            "position": pos_lbl,
                            "head": h_idx,
                            "old_rank": r_old,
                            "new_rank": r_new,
                            "delta_rank": r_new - r_old,
                            "abs_delta_rank": abs(r_new - r_old),
                            "old_margin_max_comp": oh["req_minus_max_comp_val"]["total"],
                            "new_margin_max_comp": nh["req_minus_max_comp_val"]["total"],
                        }
                    )

                c_old = int(oh["req_minus_max_comp_val"]["competitor_record_index"])
                c_new = int(nh["req_minus_max_comp_val"]["competitor_record_index"])
                if c_old != c_new:
                    comp_changes.append(
                        {
                            "item_id": iid,
                            "condition": cond,
                            "position": pos_lbl,
                            "head": h_idx,
                            "old_comp_record_index": c_old,
                            "new_comp_record_index": c_new,
                            "old_comp_valid_hex": bool(oh["req_minus_max_comp_val"]["competitor_is_valid_hex"]),
                            "new_comp_valid_hex": bool(nh["req_minus_max_comp_val"]["competitor_is_valid_hex"]),
                            "hex_validity_changed": bool(
                                oh["req_minus_max_comp_val"]["competitor_is_valid_hex"]
                                != nh["req_minus_max_comp_val"]["competitor_is_valid_hex"]
                            ),
                            "old_margin_max_comp": oh["req_minus_max_comp_val"]["total"],
                            "new_margin_max_comp": nh["req_minus_max_comp_val"]["total"],
                            "margin_delta": round(
                                float(nh["req_minus_max_comp_val"]["total"])
                                - float(oh["req_minus_max_comp_val"]["total"]),
                                6,
                            ),
                        }
                    )

    def _dist(vals: list[float]) -> dict[str, float]:
        s = sorted(vals)
        n = len(s)
        return {
            "median": round(statistics.median(s), 8),
            "p95": round(s[int(0.95 * (n - 1))], 8),
            "p99": round(s[int(0.99 * (n - 1))], 8),
            "max": round(s[-1], 8),
        }

    field_summary = {k: _dist(v) for k, v in per_field_abs.items()}
    correlations = {
        k: round(float(np.corrcoef(vec_old[k], vec_new[k])[0, 1]), 6) for k in vec_old
    }

    # Condition-level historical 6-head summaries
    cond_table: dict[str, Any] = {}
    for cond in ("mid_0", "mid_560", "mid_1118", "mid_structured"):
        sub_new = [r for r in new_rows if r["condition"] == cond]
        cond_table[cond] = {}
        for pos_lbl, h_key in (("last_question", "all_heads_last_question"), ("last_prompt", "all_heads_last_prompt")):
            o_s = [summarize_frozen_layer14_heads(old_by_id[r["item_id"]][h_key]) for r in sub_new]
            n_s = [summarize_frozen_layer14_heads(r["by_layer_all_heads"]["14"][pos_lbl]) for r in sub_new]
            pos_dict = {}
            for fld in ("req_val_mass", "comp_val_pool_mass", "bos_header_mass", "req_minus_alt_val_total", "req_minus_max_comp_val_total"):
                om = statistics.median(x[fld] for x in o_s)
                nm = statistics.median(x[fld] for x in n_s)
                pos_dict[fld] = {
                    "old_rtx4500": round(om, 6),
                    "new_a10": round(nm, 6),
                    "delta": round(nm - om, 6),
                    "max_prompt_abs_delta": round(max(abs(x[fld] - y[fld]) for x, y in zip(o_s, n_s)), 6),
                }
            cond_table[cond][pos_lbl] = pos_dict

    abs_rd = sorted(d["abs_delta_rank"] for d in rank_diffs)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage1_probe_jsonl_sha256": sha256_file(stage1_probe_jsonl),
        "phase2b1_probe_jsonl_sha256": sha256_file(phase2b1_probe_jsonl),
        "n_total_head_observations": len(vec_old["req_val_mass"]),
        "original_frozen_gate_result": orig_gate,
        "correlations_1024_heads": correlations,
        "per_field_abs_delta_summary": field_summary,
        "token_rank_differences": {
            "count": len(rank_diffs),
            "by_condition": dict(Counter(d["condition"] for d in rank_diffs)),
            "by_position": dict(Counter(d["position"] for d in rank_diffs)),
            "abs_delta_rank_median": statistics.median(abs_rd) if abs_rd else 0,
            "abs_delta_rank_p95": abs_rd[int(0.95 * (len(abs_rd) - 1))] if abs_rd else 0,
            "abs_delta_rank_max": abs_rd[-1] if abs_rd else 0,
            "csv_path": str(out_rank_csv),
        },
        "competitor_record_changes": {
            "count": len(comp_changes),
            "by_condition": dict(Counter(d["condition"] for d in comp_changes)),
            "by_position": dict(Counter(d["position"] for d in comp_changes)),
            "hex_validity_changes_count": sum(1 for d in comp_changes if d["hex_validity_changed"]),
            "max_abs_margin_delta_among_changes": round(
                max((abs(d["margin_delta"]) for d in comp_changes), default=0.0), 6
            ),
            "csv_path": str(out_comp_csv),
        },
        "condition_level_hist6_summary": cond_table,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    for csv_p, rows_d in ((out_rank_csv, rank_diffs), (out_comp_csv, comp_changes)):
        if rows_d:
            with csv_p.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows_d[0].keys()))
                w.writeheader()
                w.writerows(rows_d)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    res = run_cross_gpu_l14_audit(
        stage1_probe_jsonl=ROOT / "results/retrieval_v3/phase2c1/eval_modal_a10/shards/stage1_probes/raw/six_layer_probe.jsonl",
        phase2b1_probe_jsonl=ROOT / "results/retrieval_v3/phase2b1/probe_cuda/raw/layer14_probe.jsonl",
        out_json=ROOT / "results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_cross_gpu_full_audit.json",
        out_rank_csv=ROOT / "results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_rank_diffs_619.csv",
        out_comp_csv=ROOT / "results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_comp_changes_67.csv",
    )
    print(
        json.dumps(
            {
                "n_heads": res["n_total_head_observations"],
                "correlations": res["correlations_1024_heads"],
                "token_rank_differences": res["token_rank_differences"],
                "competitor_record_changes": res["competitor_record_changes"],
                "worst_mass_fields": {
                    k: v["max"] for k, v in res["per_field_abs_delta_summary"].items() if "mass" in k
                },
                "worst_margin_fields": {
                    k: v["max"] for k, v in res["per_field_abs_delta_summary"].items() if "req_minus" in k
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

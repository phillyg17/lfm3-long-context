"""
Exact token-ID prefix truncation & equivalence verification for the Modal-2 cap-view cost option
(todo_compute_plan.md line 65).

Under `Lfm3LocalRunner.generate_one` (src/lfm3_lc/runner.py):
  - Loop runs `for step in range(max_new_tokens):`
  - If `next_tok in eos_ids`: `stop_reason = "eos"; break` BEFORE appending `next_tok`.
  - Otherwise appends `next_tok`; if `len(generated_ids) >= max_new_tokens`: `stop_reason = "length"; break`.
  - Therefore, a prefix of EXACTLY `cap` tokens counts as `hit_cap=True, stop_reason="length"`.
  - Only strictly fewer than `cap` tokens (`len < cap` and `source stop_reason == "eos"`) counts as `hit_cap=False, stop_reason="eos"`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lfm3_lc.final_answer_scorer import FINAL_ANSWER_SCORER_VERSION, score_final_answer_item
from lfm3_lc.provenance import sha256_file, write_new_json
from lfm3_lc.scoring import score_response


def slice_generated_token_ids_for_cap(
    *,
    generated_token_ids: list[int],
    source_stop_reason: str,
    target_cap: int,
    tokenizer: Any,
) -> dict[str, Any]:
    """
    Derive the exact `target_cap` view from a longer run's `generated_token_ids`.
    Matches `runner.py` stop semantics identically: a sequence of length >= target_cap
    is truncated to `[:target_cap]` with `hit_cap=True, stop_reason="length"`.
    """
    if len(generated_token_ids) >= target_cap:
        sliced = list(generated_token_ids[:target_cap])
        stop_reason = "length"
        hit_cap = True
    else:
        sliced = list(generated_token_ids)
        stop_reason = source_stop_reason
        hit_cap = source_stop_reason == "length"
    raw_text = tokenizer.decode(sliced, skip_special_tokens=False)
    return {
        "generated_token_ids": sliced,
        "output_tokens": len(sliced),
        "raw_generation": raw_text,
        "stop_reason": stop_reason,
        "hit_cap": hit_cap,
    }


def verify_cap_view_equivalence(
    *,
    long_run_dir: Path,
    direct_short_run_dir: Path,
    target_cap: int,
    tokenizer: Any,
    prompts_by_id: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Compare a derived `target_cap` view from `long_run_dir` (e.g., cap 4096) against an actual
    direct shorter run `direct_short_run_dir` (e.g., cap 512 or 2048).
    Requires 100% exact equality of:
      1. `generated_token_ids` prefix
      2. decoded `raw_generation` text
      3. `stop_reason` and `hit_cap` flags
      4. all three scores (`official_score`, `strict_completion_score`, `final_answer_correct`)
    """
    l_resps = {r["item_id"]: r for r in map(json.loads, (long_run_dir / "raw/responses.jsonl").read_text().splitlines()) if r}
    s_resps = {r["item_id"]: r for r in map(json.loads, (direct_short_run_dir / "raw/responses.jsonl").read_text().splitlines()) if r}
    s_grads = {g["item_id"]: g for g in map(json.loads, (direct_short_run_dir / "raw/graded.jsonl").read_text().splitlines()) if g}

    if set(l_resps) != set(s_resps):
        raise ValueError("Item ID mismatch between long and direct short runs")

    mismatches: list[dict[str, Any]] = []
    n_early_eos = 0
    n_truncated = 0

    for iid in sorted(s_resps):
        lr = l_resps[iid]
        sr = s_resps[iid]
        sg = s_grads[iid]
        if "generated_token_ids" not in lr or "generated_token_ids" not in sr:
            raise ValueError(f"Missing generated_token_ids on {iid}; re-run with --save-token-ids")

        derived = slice_generated_token_ids_for_cap(
            generated_token_ids=lr["generated_token_ids"],
            source_stop_reason=str(lr["stop_reason"]),
            target_cap=target_cap,
            tokenizer=tokenizer,
        )
        if derived["hit_cap"]:
            n_truncated += 1
        else:
            n_early_eos += 1

        prompt_text = (prompts_by_id or {}).get(iid)
        sc_der = score_final_answer_item(
            raw_generation=derived["raw_generation"],
            task=sg["task"],
            references=sg["references"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=derived["hit_cap"],
            prompt_text=prompt_text,
        )
        sc_dir = score_final_answer_item(
            raw_generation=sr["raw_generation"],
            task=sg["task"],
            references=sg["references"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=bool(sr["hit_cap"]),
            prompt_text=prompt_text,
        )

        tok_eq = derived["generated_token_ids"] == sr["generated_token_ids"]
        txt_eq = derived["raw_generation"] == sr["raw_generation"]
        stop_eq = (derived["stop_reason"] == sr["stop_reason"]) and (derived["hit_cap"] == bool(sr["hit_cap"]))
        scores_eq = (
            sc_der["official_score"] == sc_dir["official_score"]
            and sc_der["strict_completion_score"] == sc_dir["strict_completion_score"]
            and sc_der["final_answer_correct"] == sc_dir["final_answer_correct"]
        )
        if not (tok_eq and txt_eq and stop_eq and scores_eq):
            mismatches.append(
                {
                    "item_id": iid,
                    "tok_eq": tok_eq,
                    "txt_eq": txt_eq,
                    "stop_eq": stop_eq,
                    "scores_eq": scores_eq,
                    "derived_len": len(derived["generated_token_ids"]),
                    "direct_len": len(sr["generated_token_ids"]),
                    "derived_stop": derived["stop_reason"],
                    "direct_stop": sr["stop_reason"],
                }
            )

    missing_coverage: list[str] = []
    if n_early_eos < 1:
        missing_coverage.append(f"no_early_eos_items_below_cap_{target_cap}")
    if n_truncated < 1:
        missing_coverage.append(f"no_truncated_items_at_cap_{target_cap}")

    return {
        "target_cap": int(target_cap),
        "n_items": len(s_resps),
        "n_early_eos": n_early_eos,
        "n_truncated": n_truncated,
        "coverage_satisfied": len(missing_coverage) == 0,
        "missing_coverage": missing_coverage,
        "exact_equivalence_verified": (len(mismatches) == 0) and (len(missing_coverage) == 0),
        "mismatches": mismatches,
    }


def derive_cap_view_directory(
    *,
    long_run_dir: Path,
    out_dir: Path,
    target_cap: int,
    tokenizer: Any,
    arm_label: str,
    prompts_by_id: dict[str, str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Build a clearly labeled derived cap-view directory (`derived_cap_view = True`) from a direct
    4096-token run with `generated_token_ids`, computing all three scores identically.
    Never overwrites direct runs; preserves source SHA256 provenance.
    """
    resp_p = long_run_dir / "raw/responses.jsonl"
    grad_p = long_run_dir / "raw/graded.jsonl"
    sum_p = long_run_dir / "summary.json"
    src_summary = json.loads(sum_p.read_text(encoding="utf-8"))
    src_resp_sha = sha256_file(resp_p)
    src_grad_sha = sha256_file(grad_p)

    l_resps = {r["item_id"]: r for r in map(json.loads, resp_p.read_text().splitlines()) if r}
    l_grads = {g["item_id"]: g for g in map(json.loads, grad_p.read_text().splitlines()) if g}

    out_dir.mkdir(parents=True, exist_ok=True)
    scored_out = out_dir / "final_answer_scored.jsonl"
    sum_out = out_dir / "derived_cap_summary.json"
    if (scored_out.exists() or sum_out.exists()) and not overwrite:
        raise FileExistsError(f"Refusing to overwrite derived cap view: {out_dir}")

    rows_out: list[dict[str, Any]] = []
    per_task: dict[str, list[dict[str, Any]]] = {}
    for iid in sorted(l_resps):
        lr = l_resps[iid]
        lg = l_grads[iid]
        sl = slice_generated_token_ids_for_cap(
            generated_token_ids=lr["generated_token_ids"],
            source_stop_reason=str(lr["stop_reason"]),
            target_cap=target_cap,
            tokenizer=tokenizer,
        )
        sc = score_final_answer_item(
            raw_generation=sl["raw_generation"],
            task=lg["task"],
            references=lg["references"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=sl["hit_cap"],
            prompt_text=(prompts_by_id or {}).get(iid),
        )
        g_meta = score_response(
            sl["raw_generation"],
            task=lg["task"],
            references=lg["references"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=sl["hit_cap"],
            stop_reason=sl["stop_reason"],
            track="ruler",
        )
        row = {
            "item_id": iid,
            "arm": arm_label,
            "seed": lr.get("seed_used"),
            "cap": int(target_cap),
            "derived_from_cap": int((src_summary.get("binding") or {}).get("max_new_tokens", 4096)),
            "is_derived_cap_view": True,
            "task": lg["task"],
            "source_group": lg.get("source_group"),
            "prompt_sha256": lr.get("prompt_sha256"),
            "references": lg["references"],
            "hit_cap": sl["hit_cap"],
            "stop_reason": sl["stop_reason"],
            "output_tokens": sl["output_tokens"],
            "has_repetition": g_meta["repetition_flag"],
            "opened_think": g_meta["thinking_opened"],
            "closed_think": g_meta["thinking_closed"],
            "has_final_answer": g_meta["has_final_answer"],
            "extracted_span": sc["extracted_span"],
            "normalized_answer": sc["normalized_answer"],
            "reason": sc["reason"],
            "official_score": sc["official_score"],
            "strict_completion_score": sc["strict_completion_score"],
            "final_answer_correct": int(sc["final_answer_correct"]),
            "scorer_version": FINAL_ANSWER_SCORER_VERSION,
        }
        rows_out.append(row)
        per_task.setdefault(lg["task"], []).append(row)

    with scored_out.open("w", encoding="utf-8") as sf:
        for r in rows_out:
            sf.write(json.dumps(r, ensure_ascii=False) + "\n")

    per_task_sum = {}
    for t, rlist in sorted(per_task.items()):
        n = len(rlist)
        per_task_sum[t] = {
            "n": n,
            "official_score_pct": round(100.0 * sum(x["official_score"] for x in rlist) / n, 2),
            "strict_completion_pct": round(100.0 * sum(x["strict_completion_score"] for x in rlist) / n, 2),
            "final_answer_correct_pct": round(100.0 * sum(x["final_answer_correct"] for x in rlist) / n, 2),
            "cap_hits": sum(1 for x in rlist if x["hit_cap"]),
            "repetition_count": sum(1 for x in rlist if x["has_repetition"]),
            "empty_final_count": sum(1 for x in rlist if not x["has_final_answer"]),
            "mean_output_tokens": round(sum(x["output_tokens"] for x in rlist) / n, 1),
        }

    summary = {
        "schema_version": "derived_cap_view_v1",
        "is_derived_cap_view": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_long_run_dir": str(long_run_dir),
        "source_responses_jsonl_sha256": src_resp_sha,
        "source_graded_jsonl_sha256": src_grad_sha,
        "arm": arm_label,
        "target_cap": int(target_cap),
        "n_items": len(rows_out),
        "per_task": per_task_sum,
        "derived_scored_jsonl_sha256": sha256_file(scored_out),
    }
    if overwrite and sum_out.exists():
        sum_out.unlink()
    write_new_json(sum_out, summary)
    return summary

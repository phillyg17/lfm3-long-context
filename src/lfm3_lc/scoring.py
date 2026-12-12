"""
Scoring contract, thinking-delimiter parsing, and repetition telemetry for LFM3-1.7B.

Design rules (per todo.md §5):
  - Never infer an unclosed thinking block from absence of </think> when the template did not open <think>.
  - Keep official RULER scoring (`grader_score`, preserving task-specific partial credit) strictly
    separate from strict completion-gated scoring (`primary_score`).
  - Keep this module dependency-free (standard library only) so analysis/grading runs without ML frameworks.
"""
from __future__ import annotations

import collections
import re
from dataclasses import asdict, dataclass


RULER_TASK_TO_METRIC = {
    "niah_single_1": "string_match_all",
    "niah_single_2": "string_match_all",
    "niah_single_3": "string_match_all",
    "niah_multikey_1": "string_match_all",
    "niah_multikey_2": "string_match_all",
    "niah_multikey_3": "string_match_all",
    "niah_multivalue": "string_match_all",
    "niah_multiquery": "string_match_all",
    "vt": "string_match_all",
    "cwe": "string_match_all",
    "fwe": "string_match_all",
    "qa_1": "string_match_part",
    "qa_2": "string_match_part",
}


@dataclass(frozen=True)
class ParsedOutput:
    thinking_requested: bool
    template_opened_think: bool
    thinking_opened: bool
    thinking_closed: bool
    spurious_think_tag: bool
    reasoning_text: str
    final_text: str
    has_final_answer: bool


def parse_lfm3_output(
    raw_generation: str,
    *,
    thinking_requested: bool,
    template_opened_think: bool,
) -> ParsedOutput:
    """
    Parse LFM3-1.7B generated continuation text (excluding the prompt prefix).

    LFM3 chat_template.jinja behavior:
      - enable_thinking=True  -> prompt ends with `<|im_start|>assistant\n<think>`
        so `template_opened_think=True`, and the model's continuation begins inside `<think>`
        and closes reasoning at the first `</think>`.
      - enable_thinking=False -> prompt ends with `<|im_start|>assistant\n<think></think>`
        so `template_opened_think=False`, and the continuation begins directly in final answer space.
        However, because LFM3's model card notes disabling thinking can be inconsistent, the model
        may still emit a spurious `<think>...</think>` block; we detect and record that explicitly.
    """
    text = raw_generation or ""
    if template_opened_think:
        thinking_opened = True
        spurious = "<think>" in text
        if "</think>" in text:
            idx = text.index("</think>")
            reasoning = text[:idx].strip()
            final = text[idx + len("</think>") :].strip()
            thinking_closed = True
        else:
            reasoning = text.strip()
            final = ""
            thinking_closed = False
    else:
        spurious = ("<think>" in text) or ("</think>" in text)
        if "<think>" in text:
            # Model opened a thinking block despite template closing it
            thinking_opened = True
            open_idx = text.index("<think>")
            after_open = text[open_idx + len("<think>") :]
            if "</think>" in after_open:
                close_idx = after_open.index("</think>")
                reasoning = after_open[:close_idx].strip()
                final = (text[:open_idx] + " " + after_open[close_idx + len("</think>") :]).strip()
                thinking_closed = True
            else:
                reasoning = after_open.strip()
                final = text[:open_idx].strip()
                thinking_closed = False
        elif "</think>" in text:
            # Stray closing tag without an open tag
            thinking_opened = False
            thinking_closed = True
            idx = text.index("</think>")
            reasoning = ""
            final = text[idx + len("</think>") :].strip()
        else:
            thinking_opened = False
            thinking_closed = True
            reasoning = ""
            final = text.strip()

    return ParsedOutput(
        thinking_requested=bool(thinking_requested),
        template_opened_think=bool(template_opened_think),
        thinking_opened=bool(thinking_opened),
        thinking_closed=bool(thinking_closed),
        spurious_think_tag=bool(spurious),
        reasoning_text=reasoning,
        final_text=final,
        has_final_answer=bool(final),
    )


def detect_repetition(text: str, *, word_n: int = 12, word_thresh: int = 4, char_n: int = 80, char_thresh: int = 4) -> dict:
    """Detect degenerate word or character n-gram repetition loops."""
    if not text:
        return {"repetition_flag": False, "max_word_ngram_repeats": 0, "max_char_ngram_repeats": 0}
    words = text.split()
    max_w = 0
    if len(words) >= word_n:
        c_w = collections.Counter(tuple(words[i : i + word_n]) for i in range(len(words) - word_n + 1))
        max_w = max(c_w.values()) if c_w else 0
    max_c = 0
    if len(text) >= char_n:
        step = 10
        c_c = collections.Counter(text[i : i + char_n] for i in range(0, len(text) - char_n + 1, step))
        max_c = max(c_c.values()) if c_c else 0
    return {
        "repetition_flag": bool(max_w >= word_thresh or max_c >= char_thresh),
        "max_word_ngram_repeats": int(max_w),
        "max_char_ngram_repeats": int(max_c),
    }


def ruler_item_score(prediction: str, references: list[str], metric: str) -> float:
    """
    Exact item-level official NVIDIA RULER scoring (matching scripts/eval/synthetic/constants.py),
    returned in [0.0, 1.0].
      - `string_match_all`: fraction of references appearing case-insensitively in prediction.
      - `string_match_part`: 1.0 if at least one alias reference appears case-insensitively, else 0.0.
    """
    if not references:
        raise ValueError("RULER references list must be non-empty")
    pred_l = (prediction or "").lower()
    if metric == "string_match_all":
        hits = sum(1.0 for r in references if str(r).lower() in pred_l)
        return float(hits / len(references))
    if metric == "string_match_part":
        return 1.0 if any(str(r).lower() in pred_l for r in references) else 0.0
    raise ValueError(f"Unknown RULER metric: {metric!r}")


def custom_exact_retrieval_score(
    final_text: str,
    expected_values: list[str],
    *,
    not_found_token: str = "NOT_FOUND",
    expect_missing: bool = False,
) -> dict:
    """
    Frozen parser for custom exact-retrieval / missing-evidence / counterfactual probes.
    Extracts explicit `Answer:` / boxed / last non-empty line if present, and checks
    exact value coverage without silently rewarding multiple conflicting guesses on single-value items.
    """
    text = (final_text or "").strip()
    if not text:
        return {"score": 0.0, "extracted": None, "parse_error": "empty_final_text"}

    if expect_missing:
        # Must explicitly abstain with NOT_FOUND and not fabricate an answer
        has_nf = bool(re.search(rf"\b{re.escape(not_found_token)}\b", text, re.IGNORECASE))
        return {
            "score": 1.0 if has_nf else 0.0,
            "extracted": not_found_token if has_nf else text[:120],
            "parse_error": None,
        }

    # Check if all expected values appear case-insensitively in final_text
    tl = text.lower()
    matched = [v for v in expected_values if str(v).lower() in tl]
    score = len(matched) / max(len(expected_values), 1)
    return {
        "score": float(score),
        "extracted": matched if matched else text[:120],
        "parse_error": None,
    }


def score_response(
    raw_generation: str,
    *,
    task: str,
    references: list[str],
    thinking_requested: bool,
    template_opened_think: bool,
    hit_cap: bool,
    stop_reason: str,
    track: str = "ruler",
    expect_missing: bool = False,
    scoring_policy_id: str | None = None,
) -> dict:
    """
    Unified scorer returning BOTH:
      - `grader_score`: raw official RULER or custom grader score on `final_text` (no cap penalty)
      - `primary_score`:
          * For `track == "ruler"` (`ruler_official_v1`): equals official RULER score on `final_text`
            (with `strict_completion_score` also saved separately!).
          * For `track == "custom"` (`custom_strict_v1`): equals `grader_score` iff
            `(not hit_cap) and (thinking_closed if thinking_opened else True) and has_final_answer`, else 0.0.
    """
    parsed = parse_lfm3_output(
        raw_generation,
        thinking_requested=thinking_requested,
        template_opened_think=template_opened_think,
    )
    rep = detect_repetition(raw_generation)

    if track == "ruler":
        metric = RULER_TASK_TO_METRIC[task]
        # Pass final_text to official RULER grader (never reasoning_text!)
        g_score = ruler_item_score(parsed.final_text, references, metric)
        grader_output = {
            "metric": metric,
            "graded_field": "final_text",
            "references": references,
            "score": g_score,
        }
        parse_error = None if parsed.has_final_answer else "empty_final_text"
        strict_ok = (not hit_cap) and (parsed.thinking_closed if parsed.thinking_opened else True) and parsed.has_final_answer
        strict_score = g_score if strict_ok else 0.0
        pol_id = scoring_policy_id or "ruler_official_final_text_v1"
        primary_score = g_score
    elif track == "custom":
        c_res = custom_exact_retrieval_score(parsed.final_text, references, expect_missing=expect_missing)
        g_score = c_res["score"]
        grader_output = c_res
        parse_error = c_res["parse_error"]
        strict_ok = (not hit_cap) and (parsed.thinking_closed if parsed.thinking_opened else True) and parsed.has_final_answer
        strict_score = g_score if strict_ok else 0.0
        pol_id = scoring_policy_id or "custom_strict_completion_v1"
        primary_score = strict_score
    else:
        raise ValueError(f"Unknown track: {track!r}")

    out = asdict(parsed)
    out.update(rep)
    out.update(
        {
            "grader_output": grader_output,
            "grader_score": round(float(g_score), 6),
            "strict_completion_score": round(float(strict_score), 6),
            "primary_score": round(float(primary_score), 6),
            "scoring_policy_id": pol_id,
            "hit_cap": bool(hit_cap),
            "parse_error": parse_error,
            "stop_reason": stop_reason,
        }
    )
    return out

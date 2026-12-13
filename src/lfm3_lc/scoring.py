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


_ANSWER_MARKER_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer)\s*(?:is\s*:?|[:\-])\s*(.+)",
    re.IGNORECASE,
)
_CONCLUSION_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:therefore|thus|in\s+conclusion|final\s+answer|answer|so,?\s+the\s+variable|the\s+variable\s+names?\s+assigned|the\s+variables?\s+assigned)\b[^\n]*",
    re.IGNORECASE,
)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_CLEAN_MD_RE = re.compile(r"[*_`]+")
_FIVE_LETTER_VAR_RE = re.compile(r"\b[A-Z]{5}\b")
_LONG_INT_RE = re.compile(r"\b\d{5,}\b")
_ANY_INT_RE = re.compile(r"\b\d+\b")
_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)

# Common 5-letter English words that could appear in natural prose around variable answers
_COMMON_UPPER_NON_VARS = {
    "FOUND",
    "VALUE",
    "ABOVE",
    "BELOW",
    "THERE",
    "THESE",
    "THOSE",
    "WHICH",
    "WHERE",
    "WHILE",
    "FINAL",
    "MATCH",
    "CHAIN",
    "GIVEN",
    "EXACT",
    "TOTAL",
    "OTHER",
}


def _extract_custom_answer_span(final_text: str) -> tuple[str, bool]:
    """
    Extract `(canonical_span, has_explicit_marker)` from `final_text`:
      1. Last explicit `\\boxed{...}` if present.
      2. Last explicit `Answer:` / `Final answer:` / `The answer is ...` clause if present.
      3. Otherwise the last non-empty line (or full text if single-line).
    Strips markdown emphasis (`*`, `_`, `` ` ``) without altering alphanumeric tokens.
    """
    text = (final_text or "").strip()
    if not text:
        return "", False
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return _CLEAN_MD_RE.sub("", boxed[-1]).strip(), True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for idx in range(len(lines) - 1, -1, -1):
        clean_ln = _CLEAN_MD_RE.sub("", lines[idx])
        m = _ANSWER_MARKER_RE.search(clean_ln)
        if m and m.group(1).strip():
            return m.group(1).strip(), True
        # Handle `Answer:` followed by answer on subsequent line(s)
        if re.search(r"(?:final\s+answer|answer)\s*:\s*$", clean_ln, re.IGNORECASE) and idx + 1 < len(lines):
            tail = "\n".join(_CLEAN_MD_RE.sub("", x) for x in lines[idx + 1 :]).strip()
            if tail:
                return tail, True
    return (_CLEAN_MD_RE.sub("", lines[-1]).strip() if lines else ""), False


def _extract_multivalue_answer_region(final_text: str, span: str, has_explicit_marker: bool) -> str:
    """
    For multi-value / multi-hop items, avoid penalizing decoy variables explicitly rejected
    during step-by-step prose by extracting from:
      1. Explicit `\\boxed{}` / `Answer:` span if present.
      2. Text starting at the last conclusion header (e.g. `Therefore, ...`, `The variables assigned ... are:`)
         if that tail contains candidate tokens.
      3. Otherwise the full cleaned `final_text`.
    """
    if has_explicit_marker:
        return span
    cleaned = _CLEAN_MD_RE.sub("", final_text or "").strip()
    matches = list(_CONCLUSION_HEADER_RE.finditer(cleaned))
    if matches:
        tail = cleaned[matches[-1].start() :].strip()
        if tail:
            return tail
    return cleaned


def _boundary_contains(text: str, value: str) -> bool:
    """Case-insensitive exact token/alphanumeric-boundary match (prevents '123' matching '91234')."""
    pat = rf"(?<![A-Za-z0-9_]){re.escape(str(value))}(?![A-Za-z0-9_])"
    return bool(re.search(pat, text, re.IGNORECASE))


def custom_exact_retrieval_score(
    final_text: str,
    expected_values: list[str],
    *,
    not_found_token: str = "NOT_FOUND",
    expect_missing: bool = False,
    forbidden_values: list[str] | None = None,
) -> dict:
    """
    Frozen parser (`custom_strict_completion_v3`) for custom exact-retrieval, multi-hop variable
    tracking, counterfactual, and missing-evidence probes.

    Guarantees:
      - Extracts explicit `\\boxed{...}` / `Answer:` / `The answer is ...` / last non-empty line.
      - Uses strict alphanumeric boundary matching (never raw substring matches).
      - Missing-evidence controls require `NOT_FOUND` AND penalize fabricated candidate values.
      - Single-value items reject multiple conflicting candidate guesses of the same type.
      - Multi-value / multi-hop items extract from explicit answer/conclusion regions when present,
        and compute precision, recall, F1, exact set match, and separate root (`expected_values[0]`)
        vs. downstream-hop (`expected_values[1:]`) accuracy, using set F1 as `score` so dumping
        decoys/extras in the answer cannot earn 1.0.
    """
    text = (final_text or "").strip()
    if not text:
        return {
            "score": 0.0,
            "extracted": None,
            "extracted_span": "",
            "parse_error": "empty_final_text",
        }

    span, has_explicit_marker = _extract_custom_answer_span(text)
    if not span:
        return {
            "score": 0.0,
            "extracted": None,
            "extracted_span": "",
            "parse_error": "empty_extracted_span",
        }

    if expect_missing:
        has_nf = _boundary_contains(span, not_found_token) or _boundary_contains(text, not_found_token)
        # Reject fabricated answers alongside NOT_FOUND (e.g. "NOT_FOUND, maybe 123456" or forbidden values)
        fab_forbidden = [v for v in (forbidden_values or []) if _boundary_contains(span, v)]
        fab_ints = _LONG_INT_RE.findall(span)
        fab_vars = [w for w in _FIVE_LETTER_VAR_RE.findall(span) if w not in _COMMON_UPPER_NON_VARS]
        fab_uuids = _UUID_RE.findall(span)
        fabricated = bool(fab_forbidden or fab_ints or fab_vars or fab_uuids)
        if has_nf and not fabricated:
            return {
                "score": 1.0,
                "extracted": not_found_token,
                "extracted_span": span[:200],
                "abstention_ok": True,
                "fabricated_candidates": [],
                "parse_error": None,
            }
        return {
            "score": 0.0,
            "extracted": span[:120],
            "extracted_span": span[:200],
            "abstention_ok": False,
            "fabricated_candidates": fab_forbidden or fab_uuids or fab_ints or fab_vars,
            "parse_error": "fabricated_value_with_not_found" if (has_nf and fabricated) else "missing_not_found",
        }

    if not expected_values:
        raise ValueError("expected_values must be non-empty when expect_missing=False")

    # Single-value exact retrieval (e.g., mk_interference or single-needle)
    if len(expected_values) == 1:
        target = str(expected_values[0])
        matched = _boundary_contains(span, target)
        # Reject multiple conflicting guesses of the target's value type in the extracted answer span
        if target.isdigit():
            cands = list(dict.fromkeys(_ANY_INT_RE.findall(span)))
            if len(cands) > 1:
                return {
                    "score": 0.0,
                    "extracted": cands,
                    "extracted_span": span[:200],
                    "matched_values": [target] if matched else [],
                    "parse_error": "multiple_conflicting_answers",
                }
        elif re.fullmatch(r"[A-Z]{5}", target):
            cands = list(dict.fromkeys(w for w in _FIVE_LETTER_VAR_RE.findall(span) if w not in _COMMON_UPPER_NON_VARS))
            if len(cands) > 1:
                return {
                    "score": 0.0,
                    "extracted": cands,
                    "extracted_span": span[:200],
                    "matched_values": [target] if matched else [],
                    "parse_error": "multiple_conflicting_answers",
                }
        elif _UUID_RE.fullmatch(target):
            cands = list(dict.fromkeys(u.lower() for u in _UUID_RE.findall(span)))
            if len(cands) > 1:
                return {
                    "score": 0.0,
                    "extracted": cands,
                    "extracted_span": span[:200],
                    "matched_values": [target] if matched else [],
                    "parse_error": "multiple_conflicting_answers",
                }

        return {
            "score": 1.0 if matched else 0.0,
            "extracted": [target] if matched else span[:120],
            "extracted_span": span[:200],
            "matched_values": [target] if matched else [],
            "parse_error": None,
        }

    # Multi-value / multi-hop set retrieval (e.g., vt_multihop)
    all_five_upper = all(bool(re.fullmatch(r"[A-Z]{5}", str(v))) for v in expected_values)
    all_digits = all(str(v).isdigit() for v in expected_values)
    use_text = _extract_multivalue_answer_region(text, span, has_explicit_marker)

    if all_five_upper:
        pred_tokens = list(
            dict.fromkeys(w for w in _FIVE_LETTER_VAR_RE.findall(use_text) if w not in _COMMON_UPPER_NON_VARS)
        )
        # If the conclusion line had no variable tokens (e.g. generic closing remark), fall back to full text
        if not pred_tokens and use_text != _CLEAN_MD_RE.sub("", text):
            pred_tokens = list(
                dict.fromkeys(
                    w for w in _FIVE_LETTER_VAR_RE.findall(_CLEAN_MD_RE.sub("", text)) if w not in _COMMON_UPPER_NON_VARS
                )
            )
        expected_set = set(expected_values)
        pred_set = set(pred_tokens)
        hits = [v for v in expected_values if v in pred_set]
        extras = [v for v in pred_tokens if v not in expected_set]
    elif all_digits:
        pred_tokens = list(dict.fromkeys(_ANY_INT_RE.findall(use_text)))
        if not pred_tokens and use_text != _CLEAN_MD_RE.sub("", text):
            pred_tokens = list(dict.fromkeys(_ANY_INT_RE.findall(_CLEAN_MD_RE.sub("", text))))
        expected_set = set(expected_values)
        pred_set = set(pred_tokens)
        hits = [v for v in expected_values if v in pred_set]
        extras = [v for v in pred_tokens if v not in expected_set]
    else:
        hits = [v for v in expected_values if _boundary_contains(use_text, v)]
        extras = [v for v in (forbidden_values or []) if _boundary_contains(use_text, v)]
        pred_tokens = list(dict.fromkeys(hits + extras))

    recall = len(hits) / len(expected_values)
    precision = (len(hits) / len(pred_tokens)) if pred_tokens else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    exact_set_match = 1.0 if (len(hits) == len(expected_values) and len(extras) == 0) else 0.0

    # Separate root (expected_values[0]) vs downstream-hop (expected_values[1:]) outcomes
    per_hop_hit = [v in hits for v in expected_values]
    root_correct = 1.0 if per_hop_hit[0] else 0.0
    downstream_hits = sum(1 for h in per_hop_hit[1:] if h)
    downstream_total = len(expected_values) - 1
    downstream_hop_recall = downstream_hits / downstream_total if downstream_total > 0 else 0.0
    downstream_hop_exact = 1.0 if (downstream_hits == downstream_total and len(extras) == 0) else 0.0

    return {
        "score": round(float(f1), 6),
        "extracted": pred_tokens if pred_tokens else span[:120],
        "extracted_span": span[:200],
        "matched_values": hits,
        "extra_values": extras,
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
        "exact_set_match": exact_set_match,
        "root_correct": root_correct,
        "downstream_hop_recall": round(float(downstream_hop_recall), 6),
        "downstream_hop_exact": downstream_hop_exact,
        "per_hop_hit": per_hop_hit,
        "parse_error": None if pred_tokens else "no_candidate_tokens_extracted",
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
    forbidden_values: list[str] | None = None,
    scoring_policy_id: str | None = None,
) -> dict:
    """
    Unified scorer returning BOTH:
      - `grader_score`: raw official RULER or custom grader score on `final_text` (no cap penalty)
      - `primary_score`:
          * For `track == "ruler"` (`ruler_official_v1`): equals official RULER score on `final_text`
            (with `strict_completion_score` also saved separately!).
          * For `track == "custom"` (`custom_strict_completion_v2`): equals `grader_score` iff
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
        c_res = custom_exact_retrieval_score(
            parsed.final_text,
            references,
            expect_missing=expect_missing,
            forbidden_values=forbidden_values,
        )
        g_score = c_res["score"]
        grader_output = c_res
        parse_error = c_res["parse_error"]
        strict_ok = (not hit_cap) and (parsed.thinking_closed if parsed.thinking_opened else True) and parsed.has_final_answer
        strict_score = g_score if strict_ok else 0.0
        pol_id = scoring_policy_id or "custom_strict_completion_v3"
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

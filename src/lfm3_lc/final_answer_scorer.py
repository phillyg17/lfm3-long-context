"""
Reference-blind offline scorer for binary `final_answer_correct` across all 13 NVIDIA RULER tasks
(todo_benchmark_validation.md §1A & todo_compute_plan.md Mac-1).

Design invariants:
  - Pure standard library (zero ML dependencies).
  - Structural reference blindness: `extract_final_answer(final_text, task, prompt_text=None)` does
    not accept `references`, so changing references can never alter extracted answers.
  - Preserves `official_score` and `strict_completion_score` completely untouched (verifies exact
    reproducibility against saved `raw/graded.jsonl`).
  - Rejects cap hits, unclosed thinking, empty final answers, unresolved conflicts, copied QA
    paragraphs, incomplete `vt` assignment chains, wrong `niah_multiquery` key-value bindings,
    and omissions/extras on set tasks, recording an explicit machine-readable `reason` for every item.
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lfm3_lc.provenance import sha256_file, sha256_text, write_new_json
from lfm3_lc.scoring import RULER_TASK_TO_METRIC, parse_lfm3_output, ruler_item_score

FINAL_ANSWER_SCORER_VERSION = "final_answer_correct_v1"

SINGLE_INT_TASKS = {"niah_single_1", "niah_single_2", "niah_multikey_1", "niah_multikey_2"}
SINGLE_UUID_TASKS = {"niah_single_3", "niah_multikey_3"}
SET_INT_TASKS = {"niah_multivalue", "niah_multiquery"}
SET_WORD_TASKS = {"cwe", "fwe"}
VT_TASKS = {"vt"}
QA_TASKS = {"qa_1", "qa_2"}

_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
_STANDALONE_INT_RE = re.compile(r"(?<![A-Za-z0-9_\-.])\d+(?![A-Za-z0-9_\-]|\.\d)")
_VAR_ASSIGN_RE = re.compile(
    r"\bVAR\s+([A-Z]{2,8})\s*=\s*(?:VAR\s+([A-Z]{2,8})|(\d+))\b"
)
_UPPER_VAR_RE = re.compile(r"\b[A-Z]{3,8}\b")
_MD_STRIP_RE = re.compile(r"[*_`]+")

_COMMON_NON_VARS = {
    "VAR",
    "THE",
    "AND",
    "FOR",
    "ARE",
    "WAS",
    "WERE",
    "THAT",
    "THIS",
    "WITH",
    "FROM",
    "HAVE",
    "HAS",
    "NOT",
    "ALL",
    "ANY",
    "BUT",
    "CAN",
    "GET",
    "SET",
    "LET",
    "PUT",
    "YES",
    "NONE",
    "NULL",
    "TRUE",
    "FALSE",
    "FOUND",
    "VALUE",
    "VALUES",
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
    "TEXT",
    "LINE",
    "LINES",
    "LIST",
    "NOTE",
    "WAIT",
    "THUS",
    "HERE",
    "ALSO",
    "THEN",
    "ONLY",
    "EACH",
    "SAME",
    "BOTH",
    "SUCH",
    "INTO",
    "OVER",
    "WHEN",
    "WHAT",
    "ANSWER",
    "ASSIGNED",
    "VARIABLE",
    "VARIABLES",
    "NUMBER",
    "UUID",
    "DOCUMENT",
}

# Explicit conclusion / correction prefixes (case-insensitive)
_CONCLUSION_MARKER_RE = re.compile(
    r"(?:^|\n|\.\s+|;\s+)"
    r"(?:(?:the\s+)?final\s+answer(?:\s+is)?|"
    r"(?:the\s+)?correct\s+answer(?:\s+is)?|"
    r"(?:the\s+)?answer(?:\s+is)?|"
    r"correction|"
    r"actually|"
    r"in\s+conclusion|"
    r"to\s+conclude|"
    r"therefore|"
    r"thus|"
    r"hence|"
    r"so,\s*(?:the\s+(?:special\s+magic\s+)?(?:number|uuid|answer|variables?)|it)\b)"
    r"\s*[:,]?\s*",
    re.IGNORECASE,
)

# Direct single-target assignment patterns
_MAGIC_ASSIGN_RE = re.compile(
    r"(?:the\s+)?special\s+magic\s+(?:number|uuid)s?\s+"
    r"(?:mentioned\s+(?:in\s+the\s+text\s+)?)?"
    r"(?:for\s+([^\n:]+?)\s+)?"
    r"(?:mentioned\s+(?:in\s+the\s+text\s+)?)?"
    r"(?:is|are)\s*:?\s*([^\n]+)",
    re.IGNORECASE,
)

# Rejected alternative clauses (stripped before extracting target values)
_REJECTED_ALT_RE = re.compile(
    r"(?:"
    r"\(\s*(?:not\s+relevant|incorrect|wrong|distractor|rejected|not\s+that|not\s+this|ruled\s+out|earlier\s+wrong)[^)]*\)"
    r"|(?:,\s*|\s+\(?\s*)(?:not|rather\s+than|instead\s+of|not\s+to\s+be\s+confused\s+with|excluding|ruled\s+out|rejected|unlike)\s+"
    r"(?:the\s+(?:distractor|number|uuid|value|word|earlier|previous)\s+)?"
    r"(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|\d+|\"[^\"]+\"|'[^']+'|[A-Za-z0-9_\-]+)"
    r"\s*\)?"
    r")",
    re.IGNORECASE,
)

# Quoted evidence lines/spans (e.g. `"One of the special magic ..."` or `> ...`)
_QUOTED_EVIDENCE_RE = re.compile(
    r'(?:^|\n)\s*(?:>\s*[^\n]*|[-*]\s*`?One of the special magic[^\n]*|"One of the special magic[^"\n]*"?)',
    re.IGNORECASE,
)

# Prompt parsers for key-vs-value and multiquery binding verification
_PROMPT_SINGLE_UUID_KEY_RE = re.compile(
    r"What\s+is\s+the\s+special\s+magic\s+uuid\s+for\s+([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b",
    re.IGNORECASE,
)
_PROMPT_SINGLE_KEY_RE = re.compile(
    r"What\s+is\s+the\s+special\s+magic\s+(?:number|uuid)\s+for\s+([A-Za-z0-9_\-]+)\b",
    re.IGNORECASE,
)
_PROMPT_KV_BINDING_RE = re.compile(
    r"One\s+of\s+the\s+special\s+magic\s+numbers\s+for\s+([A-Za-z0-9_\-]+)\s+is:\s*(\d+)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractionResult:
    extracted_span: str
    normalized_answer: Any
    extraction_reason: str
    binding_status: str | None = None
    labeled_bindings: dict[str, str] | None = None


def _clean_md(text: str) -> str:
    return _MD_STRIP_RE.sub("", text or "")


def _find_boxed_spans(text: str) -> list[tuple[int, int, str]]:
    """Find all balanced `\\boxed{...}` spans with `(start, end, inner_content)`."""
    results: list[tuple[int, int, str]] = []
    idx = 0
    marker = r"\boxed{"
    while True:
        pos = text.find(marker, idx)
        if pos == -1:
            break
        depth = 1
        cur = pos + len(marker)
        while cur < len(text) and depth > 0:
            if text[cur] == "{":
                depth += 1
            elif text[cur] == "}":
                depth -= 1
            cur += 1
        if depth == 0:
            inner = text[pos + len(marker) : cur - 1].strip()
            results.append((pos, cur, inner))
            idx = cur
        else:
            break
    return results


def _strip_rejected_alternatives(text: str) -> str:
    """Remove explicitly rejected distractors/alternatives without altering accepted values."""
    cleaned = _REJECTED_ALT_RE.sub(" ", text)
    # Also handle clauses like "Previously I thought 12345, but the answer is 67890"
    m = re.search(r"\b(?:but|however|actually)\b[,:]?\s*(.+)$", cleaned, re.IGNORECASE | re.DOTALL)
    if m and re.search(r"\b(?:thought|assumed|mistakenly|incorrectly|wrongly|initially|earlier|not)\b", cleaned[: m.start()], re.IGNORECASE):
        tail = m.group(1).strip()
        if tail:
            return tail
    return cleaned


def _latest_conclusion_candidates(text: str) -> list[tuple[int, str, str]]:
    """
    Collect explicit conclusion/correction candidates as `(char_offset, kind, span_text)`
    sorted from LATEST to EARLIEST so a later correction supersedes an earlier box or statement.
    """
    cands: list[tuple[int, str, str]] = []
    for start, _end, inner in _find_boxed_spans(text):
        if inner.strip():
            cands.append((start, "boxed", _clean_md(inner).strip()))

    cleaned = _clean_md(text)
    for m in _CONCLUSION_MARKER_RE.finditer(cleaned):
        start = m.start()
        tail = cleaned[m.end() :].strip()
        if not tail:
            continue
        # Bound tail to current paragraph (up to blank line) or multiline list immediately following
        para = re.split(r"\n\s*\n", tail, maxsplit=1)[0].strip()
        if para:
            cands.append((start, "marker", para))

    # Sort descending by start offset (latest explicit conclusion/correction wins)
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands


def _extract_prompt_single_key(prompt_text: str | None) -> str | None:
    if not prompt_text:
        return None
    tail = prompt_text[-1000:]
    m = _PROMPT_SINGLE_UUID_KEY_RE.search(tail)
    if m:
        return m.group(1).lower()
    m2 = _PROMPT_SINGLE_KEY_RE.search(tail)
    if m2:
        return m2.group(1).lower()
    return None


def _extract_prompt_kv_bindings(prompt_text: str | None) -> dict[str, str]:
    if not prompt_text:
        return {}
    out: dict[str, str] = {}
    for m in _PROMPT_KV_BINDING_RE.finditer(prompt_text):
        out[m.group(1).lower()] = m.group(2)
    return out


def _extract_single_target(
    final_text: str,
    *,
    is_uuid: bool,
    prompt_text: str | None = None,
) -> ExtractionResult:
    raw = (final_text or "").strip()
    if not raw:
        return ExtractionResult("", None, "empty_final_answer")

    prompt_key = _extract_prompt_single_key(prompt_text)
    token_re = _UUID_RE if is_uuid else _STANDALONE_INT_RE

    def _norm_tok(tok: str) -> str:
        return tok.lower() if is_uuid else tok  # Preserve leading zeros for integers!

    def _extract_from_clause(clause: str) -> tuple[list[str], str]:
        """Extract candidate target values from a clause, excluding echoed question keys and rejected alts."""
        no_rej = _strip_rejected_alternatives(clause)
        # Check explicit "for <key> ... is[:]? <val>" assignment inside clause
        assign_matches = list(
            re.finditer(
                r"\bfor\s+([\"'`*]*[A-Za-z0-9_\-]+[\"'`*]*)\s*(?:mentioned\s+in\s+the\s+text\s+)?(?:is|are)\s*:?\s*([^\n.;]+)",
                no_rej,
                re.IGNORECASE,
            )
        )
        if assign_matches:
            last_m = assign_matches[-1]
            echoed_key = _clean_md(last_m.group(1)).strip("\"' ").lower()
            rhs = last_m.group(2)
            rhs_toks = list(dict.fromkeys(_norm_tok(t) for t in token_re.findall(rhs)))
            if len(rhs_toks) > 1 and echoed_key:
                rhs_toks = [t for t in rhs_toks if t != echoed_key]
            if rhs_toks:
                return rhs_toks, rhs.strip()

        toks = list(dict.fromkeys(_norm_tok(t) for t in token_re.findall(no_rej)))
        # Exclude queried key if echoed alongside a value
        if len(toks) > 1 and prompt_key:
            filtered = [t for t in toks if t != prompt_key]
            if filtered:
                toks = filtered
        # Exclude `for <tok>` echoed key when another token is present
        if len(toks) > 1:
            echoed_keys = {
                _norm_tok(m.group(1))
                for m in re.finditer(
                    r"\bfor\s+[\"'`*]*(" + token_re.pattern + r")[\"'`*]*(?:\s*\([^)]*\))?",
                    no_rej,
                    re.IGNORECASE,
                )
            }
            if echoed_keys:
                filtered = [t for t in toks if t not in echoed_keys]
                if filtered:
                    toks = filtered
        return toks, no_rej.strip()

    # 1. Check latest explicit conclusion / correction / boxed span
    for _offset, kind, cand_span in _latest_conclusion_candidates(raw):
        # For explicit conclusion markers, inspect the first sentence or single line if followed by unrelated prose
        toks, used_span = _extract_from_clause(cand_span)
        if len(toks) == 1:
            return ExtractionResult(used_span[:240], toks[0], f"extracted_{kind}")
        if len(toks) > 1:
            # Check if the last sentence/line inside the conclusion itself resolves to a single value
            lines = [ln.strip() for ln in cand_span.splitlines() if ln.strip()]
            if len(lines) > 1:
                last_toks, last_used = _extract_from_clause(lines[-1])
                if len(last_toks) == 1:
                    return ExtractionResult(last_used[:240], last_toks[0], f"extracted_{kind}_last_line")
            return ExtractionResult(used_span[:240], toks, "unresolved_conflict")

    # 2. Check explicit "special magic number/uuid for ... is ..." outside quoted evidence
    cleaned = _clean_md(raw)
    unquoted = _QUOTED_EVIDENCE_RE.sub("\n", cleaned)
    magic_matches = list(_MAGIC_ASSIGN_RE.finditer(unquoted))
    if magic_matches:
        last_m = magic_matches[-1]
        echoed_key = (last_m.group(1) or "").strip("\"' ").lower()
        rhs = _strip_rejected_alternatives(last_m.group(2))
        toks = list(dict.fromkeys(_norm_tok(t) for t in token_re.findall(rhs)))
        if len(toks) > 1 and echoed_key:
            toks = [t for t in toks if t != echoed_key]
        if len(toks) == 1:
            return ExtractionResult(rhs.strip()[:240], toks[0], "extracted_direct_assignment")
        if len(toks) > 1:
            return ExtractionResult(rhs.strip()[:240], toks, "unresolved_conflict")

    # 3. Bare response or single unambiguous value in cleaned text (ignoring quoted evidence & rejected alts)
    toks, used_span = _extract_from_clause(unquoted)
    if len(toks) == 1:
        # Reject if the model just dumped a long multi-paragraph document scan with a single incidental number
        # unless it's a UUID or concise response (<= 80 words)
        if is_uuid or len(cleaned.split()) <= 80:
            return ExtractionResult(used_span[:240], toks[0], "extracted_bare_single")
        return ExtractionResult(cleaned[:240], toks, "unparseable_verbose_prose")
    if len(toks) > 1:
        return ExtractionResult(used_span[:240], toks, "unresolved_conflict")

    # Fallback: check full cleaned text in case the entire bare answer was formatted with a leading dash/quote
    all_toks = list(dict.fromkeys(_norm_tok(t) for t in token_re.findall(_strip_rejected_alternatives(cleaned))))
    if len(all_toks) == 1 and (is_uuid or len(cleaned.split()) <= 40):
        return ExtractionResult(cleaned[:240], all_toks[0], "extracted_bare_single")
    if len(all_toks) > 1:
        return ExtractionResult(cleaned[:240], all_toks, "unresolved_conflict")
    return ExtractionResult(cleaned[:240], None, "unparseable_answer")


def _extract_last_list_block(text: str) -> list[str] | None:
    """Find the last contiguous numbered (`1. ...`) or bulleted (`- ...`, `* ...`) list block."""
    lines = text.splitlines()
    blocks: list[list[str]] = []
    cur: list[str] = []
    for ln in lines:
        s = ln.strip()
        if re.match(r"^(?:\d+[.)]|[-*•])\s+\S", s):
            cur.append(s)
        else:
            if cur:
                blocks.append(cur)
                cur = []
    if cur:
        blocks.append(cur)
    return blocks[-1] if blocks else None


def _strip_list_prefix(line: str) -> str:
    return re.sub(r"^\s*(?:\d+[.)]|[-*•])\s+", "", line).strip()


def _extract_set_int_task(
    final_text: str,
    *,
    is_multiquery: bool,
    prompt_text: str | None = None,
) -> ExtractionResult:
    raw = (final_text or "").strip()
    if not raw:
        return ExtractionResult("", None, "empty_final_answer")

    cleaned = _clean_md(raw)
    # 1. Prefer latest explicit conclusion / boxed span if it contains integers
    region = cleaned
    used_kind = "bare"
    for _offset, kind, cand_span in _latest_conclusion_candidates(raw):
        # Strip list prefixes before checking for integers
        stripped_lines = [_strip_list_prefix(ln) for ln in cand_span.splitlines() if ln.strip()]
        if any(_STANDALONE_INT_RE.search(ln) for ln in stripped_lines):
            region = cand_span
            used_kind = kind
            break

    # 2. If region has a numbered/bulleted list block, prefer the last list block inside region
    list_block = _extract_last_list_block(region)
    if list_block is None and region is not cleaned:
        # Check if list immediately follows the conclusion header on subsequent lines
        idx = cleaned.rfind(region)
        if idx != -1:
            after = cleaned[idx + len(region) :]
            lb = _extract_last_list_block(after[:1200])
            if lb:
                list_block = lb

    labeled_bindings: dict[str, str] = {}
    vals: list[str] = []

    if list_block is not None:
        span_text = "\n".join(list_block)
        for item_ln in list_block:
            body = _strip_rejected_alternatives(_strip_list_prefix(item_ln))
            if is_multiquery:
                # Pattern A: `key-word: 1234567` or `key-word = 1234567` or `key-word -> 1234567`
                m_kv = re.match(r'^["\']?([A-Za-z][A-Za-z0-9_\-]*(?:-[A-Za-z0-9_\-]+)+)["\']?\s*(?::|=|->|—|–|is)\s*(\d+)\b', body, re.IGNORECASE)
                # Pattern B: `1234567 (key-word)` or `1234567 - key-word` or `1234567 for key-word`
                m_vk = re.match(r'^(\d+)\s*(?:\(\s*["\']?([A-Za-z][A-Za-z0-9_\-]*(?:-[A-Za-z0-9_\-]+)+)["\']?\s*\)|(?:for|[-–—:])\s*["\']?([A-Za-z][A-Za-z0-9_\-]*(?:-[A-Za-z0-9_\-]+)+)["\']?)', body, re.IGNORECASE)
                if m_kv:
                    k, v = m_kv.group(1).lower(), m_kv.group(2)
                    labeled_bindings[k] = v
                    vals.append(v)
                    continue
                if m_vk:
                    v = m_vk.group(1)
                    k = (m_vk.group(2) or m_vk.group(3)).lower()
                    labeled_bindings[k] = v
                    vals.append(v)
                    continue
            line_nums = _STANDALONE_INT_RE.findall(body)
            vals.extend(line_nums)
    else:
        no_rej = _strip_rejected_alternatives(region)
        span_text = no_rej
        if is_multiquery:
            for m in re.finditer(r'([A-Za-z]+-[A-Za-z]+)\s*(?::|=|is)\s*(\d+)\b', no_rej, re.IGNORECASE):
                labeled_bindings[m.group(1).lower()] = m.group(2)
        vals = _STANDALONE_INT_RE.findall(no_rej)

    dedup_vals = list(dict.fromkeys(vals))
    if not dedup_vals:
        return ExtractionResult(span_text[:240], None, "unparseable_answer")

    binding_status: str | None = None
    if is_multiquery and labeled_bindings:
        prompt_kv = _extract_prompt_kv_bindings(prompt_text)
        if not prompt_kv:
            binding_status = "unverified_no_prompt"
        else:
            mismatches = [
                f"{k}:{v}!={prompt_kv.get(k)}"
                for k, v in labeled_bindings.items()
                if prompt_kv.get(k) != v
            ]
            if mismatches:
                return ExtractionResult(
                    span_text[:240],
                    sorted(dedup_vals),
                    "wrong_key_value_binding",
                    binding_status="mismatch:" + ",".join(mismatches[:4]),
                    labeled_bindings=labeled_bindings,
                )
            binding_status = "verified_exact"

    return ExtractionResult(
        span_text[:240],
        sorted(dedup_vals),
        f"extracted_{used_kind}_set",
        binding_status=binding_status,
        labeled_bindings=labeled_bindings or None,
    )


def _extract_vt_task(final_text: str) -> ExtractionResult:
    raw = (final_text or "").strip()
    if not raw:
        return ExtractionResult("", None, "empty_final_answer")

    cleaned = _clean_md(raw)

    # 1. Check for explicit non-assignment conclusion/boxed answer (e.g. `Answer: A, B, C` or `Thus, variables assigned ...: A, B, C`)
    for _offset, kind, cand_span in _latest_conclusion_candidates(raw):
        if _VAR_ASSIGN_RE.search(cand_span):
            continue
        no_rej = _strip_rejected_alternatives(cand_span)
        found = list(dict.fromkeys(w for w in _UPPER_VAR_RE.findall(no_rej) if w not in _COMMON_NON_VARS))
        if found:
            return ExtractionResult(no_rej[:240], sorted(found), f"extracted_{kind}_vt_set")

    # 2. Check if response consists of `VAR X = ...` assignment lines
    assigns = list(_VAR_ASSIGN_RE.finditer(cleaned))
    if assigns:
        # Execute assignments strictly in order to detect missing/broken links!
        env: dict[str, str] = {}
        unbound_refs: list[str] = []
        numeric_roots: set[str] = set()
        for m in assigns:
            lhs, rhs_var, rhs_num = m.group(1), m.group(2), m.group(3)
            if rhs_num is not None:
                env[lhs] = rhs_num
                numeric_roots.add(rhs_num)
            elif rhs_var is not None:
                if rhs_var in env:
                    env[lhs] = env[rhs_var]
                else:
                    unbound_refs.append(f"{lhs}=VAR {rhs_var}")
        if unbound_refs:
            return ExtractionResult(
                cleaned[:240],
                sorted(env.keys()),
                "incomplete_var_assignments",
            )
        if len(numeric_roots) > 1:
            return ExtractionResult(cleaned[:240], sorted(env.keys()), "unresolved_conflict")
        if env:
            return ExtractionResult(cleaned[:240], sorted(env.keys()), "extracted_complete_var_chain")

    # 3. Bare variable list (comma / space / newline / bullet separated)
    list_block = _extract_last_list_block(cleaned)
    region = "\n".join(_strip_list_prefix(ln) for ln in list_block) if list_block else _strip_rejected_alternatives(cleaned)
    found = list(dict.fromkeys(w for w in _UPPER_VAR_RE.findall(region) if w not in _COMMON_NON_VARS))
    if found and len(cleaned.split()) <= 100:
        return ExtractionResult(region[:240], sorted(found), "extracted_bare_vt_set")
    return ExtractionResult(cleaned[:240], None, "unparseable_answer")


def _extract_word_set_task(final_text: str) -> ExtractionResult:
    raw = (final_text or "").strip()
    if not raw:
        return ExtractionResult("", None, "empty_final_answer")

    cleaned = _clean_md(raw)
    region = cleaned
    used_kind = "bare"

    # Prefer latest explicit boxed or conclusion region if it contains a list or concise words
    for _offset, kind, cand_span in _latest_conclusion_candidates(raw):
        if kind == "boxed":
            region = cand_span
            used_kind = "boxed"
            break
        lb = _extract_last_list_block(cand_span)
        if lb:
            region = "\n".join(lb)
            used_kind = f"{kind}_list"
            break
        # Single-line comma/space list after `Answer:` or `top three are:`
        if len(cand_span.splitlines()) <= 2 and len(cand_span.split()) <= 25:
            region = cand_span
            used_kind = kind
            break

    # Extract from numbered/bulleted list block if present
    list_block = _extract_last_list_block(region)
    if list_block is None and used_kind == "bare":
        list_block = _extract_last_list_block(cleaned)
        if list_block is not None:
            used_kind = "last_list"

    words: list[str] = []
    if list_block is not None:
        span_text = "\n".join(list_block)
        for ln in list_block:
            body = _strip_list_prefix(ln)
            # Strip parenthetical notes like `(appears 49 times)` or `: 49 occurrences`
            body = re.sub(r"\([^)]*\)", " ", body)
            body = re.split(r"\s*[:\-–—]\s*", body, maxsplit=1)[0].strip()
            body = body.strip("\"'.,; ")
            # Take the word token(s) on this list item
            toks = re.findall(r"[A-Za-z][A-Za-z'\-]*", body)
            if len(toks) == 1:
                words.append(toks[0].lower())
            elif len(toks) > 1:
                # Multiple words on a single list item (e.g. `foo, bar`)
                if "," in body:
                    words.extend(t.lower() for t in toks)
                else:
                    # Take leading word before trailing prose
                    words.append(toks[0].lower())
    else:
        span_text = region
        # Concise bare list: comma, semicolon, newline, or space-separated words (e.g., `iwmgdv iwjdzq hltkip`)
        # Strip leading boilerplate like `The top 3 words are:`
        core = re.sub(
            r"^(?:the\s+)?(?:top\s+\d+|three|\d+)?\s*(?:most\s+)?(?:common|frequently\s+appeared|frequent)\s+(?:coded\s+)?words?(?:\s+in\s+the\s+(?:text|list))?\s*(?:are|is)?\s*:?\s*",
            "",
            region.strip(),
            flags=re.IGNORECASE,
        ).strip()
        core = re.sub(r"\([^)]*\)", " ", core)
        toks = re.findall(r"[A-Za-z][A-Za-z'\-]*", core)
        # Reject verbose prose paragraphs (> 25 words without a list)
        if not toks or len(toks) > 25:
            return ExtractionResult(span_text[:240], None, "unparseable_verbose_prose")
        words = [t.lower() for t in toks if t.lower() not in {"and", "or"}]

    dedup = sorted(dict.fromkeys(words))
    if not dedup:
        return ExtractionResult(span_text[:240], None, "unparseable_answer")
    return ExtractionResult(span_text[:240], dedup, f"extracted_{used_kind}_words")


def normalize_qa_text(text: str) -> str:
    """
    Normalize QA answer/alias: case, whitespace, and outer formatting/quote/terminal-period only.
    Explicitly preserves meaningful units, signs (`-`, `+`, `$`, `%`), dates, and internal punctuation.
    """
    s = _clean_md(text or "").strip()
    # Strip trailing parenthetical source citations like `(Document 30)` or `(Doc 5)`
    s = re.sub(r"\s*\(\s*Doc(?:ument)?\s*\d+[^)]*\)\s*$", "", s, flags=re.IGNORECASE).strip()
    # Strip outer quotes/brackets/parens symmetrically
    changed = True
    while changed and len(s) >= 2:
        changed = False
        for lo, hi in (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("(", ")"), ("[", "]")):
            if s.startswith(lo) and s.endswith(hi):
                s = s[1:-1].strip()
                changed = True
    # Strip trailing sentence-ending punctuation (period/exclamation/question/semicolon/colon)
    s = re.sub(r"[.!?;:]+\s*$", "", s).strip()
    # Normalize unicode dashes/spaces and collapse whitespace, lowercase
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def _has_unresolved_yes_no_conflict(text: str) -> bool:
    """Detect responses like 'No. ... which would be yes, both are American' without a clear correction."""
    low = text.lower()
    starts_no = bool(re.match(r"^\s*no\b", low))
    starts_yes = bool(re.match(r"^\s*yes\b", low))
    if starts_no and re.search(r"\b(?:would\s+be\s+yes|answer\s+is\s+yes|so\s+yes|actually\s+yes)\b", low):
        return True
    if starts_yes and re.search(r"\b(?:would\s+be\s+no|answer\s+is\s+no|so\s+no|actually\s+no)\b", low):
        return True
    return False


def _extract_qa_task(final_text: str) -> ExtractionResult:
    raw = (final_text or "").strip()
    if not raw:
        return ExtractionResult("", None, "empty_final_answer")

    cleaned = _clean_md(raw).strip()

    # 1. Check latest explicit boxed or Answer:/Final answer:/Correction: marker
    for _offset, kind, cand_span in _latest_conclusion_candidates(raw):
        # For explicit `Answer:` / `\boxed{}` / `The answer is` / `Correction:`, accept concise span
        # Take first line / first sentence if followed by trailing citation or explanation
        span = re.sub(r"\s*\(\s*Doc(?:ument)?\s*\d+[^)]*\)", "", cand_span, flags=re.IGNORECASE).strip()
        # Reject if the "conclusion" is actually a copied document quote
        if re.search(r"\bDocument\s+\d+\s*:", span, re.IGNORECASE):
            continue
        first_line = span.splitlines()[0].strip()
        # Strip leading "the answer is" if nested inside "Therefore, the answer is X"
        first_line = re.sub(
            r"^(?:the\s+(?:final\s+|correct\s+)?answer\s+is|it\s+is)\s*:?\s*",
            "",
            first_line,
            flags=re.IGNORECASE,
        ).strip()
        first_line = _strip_rejected_alternatives(first_line).strip()
        # Reject long prose sentences/paragraphs (> 18 words) as unextracted
        if first_line and len(first_line.split()) <= 18:
            norm = normalize_qa_text(first_line)
            if norm:
                return ExtractionResult(first_line[:240], norm, f"extracted_{kind}_qa")

    # 2. Check unresolved yes/no contradiction
    if _has_unresolved_yes_no_conflict(cleaned):
        return ExtractionResult(cleaned[:240], None, "unresolved_conflict")

    # 3. Reject copied document paragraphs or multi-sentence rambling explanations
    if re.search(r"\bDocument\s+\d+\s*:", cleaned, re.IGNORECASE):
        # Allow ONLY if there is a short direct answer BEFORE a parenthetical `(Document N...)` citation
        m_par = re.match(r"^([^(\n]+?)\s*\(\s*Doc(?:ument)?\s*\d+\b", cleaned, re.IGNORECASE)
        if m_par:
            pre_doc = m_par.group(1).strip()
            if pre_doc and len(pre_doc.split()) <= 10 and not re.search(r"\bDocument\s+\d+", pre_doc, re.IGNORECASE):
                norm = normalize_qa_text(pre_doc)
                if norm:
                    return ExtractionResult(pre_doc[:240], norm, "extracted_concise_before_citation")
        return ExtractionResult(cleaned[:240], None, "copied_paragraph_or_unextracted")

    # 4. Bare concise response (single line / <= 14 words, no multi-sentence essay)
    no_cit = re.sub(r"\s*\(\s*Doc(?:ument)?\s*\d+[^)]*\)\s*$", "", cleaned, flags=re.IGNORECASE).strip()
    lines = [ln.strip() for ln in no_cit.splitlines() if ln.strip()]
    if len(lines) == 1 and len(no_cit.split()) <= 14:
        # Check for obvious unresolved "A or B?" question-mark hedging
        if "?" in no_cit and re.search(r"\b(?:or|wait|maybe|unsure)\b", no_cit, re.IGNORECASE):
            return ExtractionResult(no_cit[:240], None, "unresolved_conflict")
        norm = normalize_qa_text(no_cit)
        if norm:
            return ExtractionResult(no_cit[:240], norm, "extracted_bare_qa")

    return ExtractionResult(cleaned[:240], None, "copied_paragraph_or_unextracted")


def extract_final_answer(
    final_text: str,
    task: str,
    prompt_text: str | None = None,
) -> ExtractionResult:
    """
    Reference-blind answer extractor for all 13 official RULER tasks.
    Note: Takes NO `references` parameter by design.
    """
    if task in SINGLE_INT_TASKS:
        return _extract_single_target(final_text, is_uuid=False, prompt_text=prompt_text)
    if task in SINGLE_UUID_TASKS:
        return _extract_single_target(final_text, is_uuid=True, prompt_text=prompt_text)
    if task == "niah_multivalue":
        return _extract_set_int_task(final_text, is_multiquery=False, prompt_text=prompt_text)
    if task == "niah_multiquery":
        return _extract_set_int_task(final_text, is_multiquery=True, prompt_text=prompt_text)
    if task in VT_TASKS:
        return _extract_vt_task(final_text)
    if task in SET_WORD_TASKS:
        return _extract_word_set_task(final_text)
    if task in QA_TASKS:
        return _extract_qa_task(final_text)
    raise ValueError(f"Unsupported task for final_answer_correct scorer: {task!r}")


def score_final_answer_item(
    *,
    raw_generation: str,
    task: str,
    references: list[str],
    thinking_requested: bool,
    template_opened_think: bool,
    hit_cap: bool,
    infra_status: str = "ok",
    prompt_text: str | None = None,
) -> dict[str, Any]:
    """
    Compute all three scores (`official_score`, `strict_completion_score`, `final_answer_correct`)
    with explicit failure reasons and diagnostic partial precision/recall for set tasks.
    """
    if not references:
        raise ValueError("references must be non-empty")

    parsed = parse_lfm3_output(
        raw_generation,
        thinking_requested=thinking_requested,
        template_opened_think=template_opened_think,
    )
    metric = RULER_TASK_TO_METRIC[task]
    official_score = round(float(ruler_item_score(parsed.final_text, references, metric)), 6)
    strict_ok = (not hit_cap) and (parsed.thinking_closed if parsed.thinking_opened else True) and parsed.has_final_answer
    strict_completion_score = round(float(official_score if strict_ok else 0.0), 6)

    # Completion & infrastructure gates BEFORE matching references
    if infra_status != "ok":
        return {
            "official_score": official_score,
            "strict_completion_score": strict_completion_score,
            "final_answer_correct": 0,
            "reason": f"infra_error:{infra_status}",
            "extracted_span": "",
            "normalized_answer": None,
            "binding_status": None,
            "partial_precision": None,
            "partial_recall": None,
        }

    if hit_cap:
        return {
            "official_score": official_score,
            "strict_completion_score": strict_completion_score,
            "final_answer_correct": 0,
            "reason": "cap_hit",
            "extracted_span": "",
            "normalized_answer": None,
            "binding_status": None,
            "partial_precision": None,
            "partial_recall": None,
        }

    if parsed.thinking_opened and not parsed.thinking_closed:
        return {
            "official_score": official_score,
            "strict_completion_score": strict_completion_score,
            "final_answer_correct": 0,
            "reason": "unclosed_thinking",
            "extracted_span": "",
            "normalized_answer": None,
            "binding_status": None,
            "partial_precision": None,
            "partial_recall": None,
        }

    if not parsed.has_final_answer:
        return {
            "official_score": official_score,
            "strict_completion_score": strict_completion_score,
            "final_answer_correct": 0,
            "reason": "empty_final_answer",
            "extracted_span": "",
            "normalized_answer": None,
            "binding_status": None,
            "partial_precision": None,
            "partial_recall": None,
        }

    # Reference-blind extraction BEFORE consulting references
    ext = extract_final_answer(parsed.final_text, task=task, prompt_text=prompt_text)

    if ext.extraction_reason in {
        "empty_final_answer",
        "unresolved_conflict",
        "unparseable_answer",
        "unparseable_verbose_prose",
        "copied_paragraph_or_unextracted",
        "incomplete_var_assignments",
        "wrong_key_value_binding",
    }:
        return {
            "official_score": official_score,
            "strict_completion_score": strict_completion_score,
            "final_answer_correct": 0,
            "reason": ext.extraction_reason,
            "extracted_span": ext.extracted_span,
            "normalized_answer": ext.normalized_answer,
            "binding_status": ext.binding_status,
            "partial_precision": None,
            "partial_recall": None,
        }

    # Match normalized extracted answer against references
    if task in SINGLE_INT_TASKS:
        ref_val = str(references[0]).strip()
        correct = 1 if (ext.normalized_answer == ref_val) else 0
        reason = "correct" if correct else "wrong_value"
        return {
            "official_score": official_score,
            "strict_completion_score": strict_completion_score,
            "final_answer_correct": correct,
            "reason": reason,
            "extracted_span": ext.extracted_span,
            "normalized_answer": ext.normalized_answer,
            "binding_status": ext.binding_status,
            "partial_precision": None,
            "partial_recall": None,
        }

    if task in SINGLE_UUID_TASKS:
        ref_val = str(references[0]).strip().lower()
        correct = 1 if (ext.normalized_answer == ref_val) else 0
        reason = "correct" if correct else "wrong_uuid"
        return {
            "official_score": official_score,
            "strict_completion_score": strict_completion_score,
            "final_answer_correct": correct,
            "reason": reason,
            "extracted_span": ext.extracted_span,
            "normalized_answer": ext.normalized_answer,
            "binding_status": ext.binding_status,
            "partial_precision": None,
            "partial_recall": None,
        }

    if task in SET_INT_TASKS or task in VT_TASKS or task in SET_WORD_TASKS:
        pred_set = set(ext.normalized_answer or [])
        if task in SET_WORD_TASKS:
            ref_set = {str(r).strip().lower() for r in references}
        elif task in VT_TASKS:
            ref_set = {str(r).strip().upper() for r in references}
        else:
            ref_set = {str(r).strip() for r in references}
        hits = pred_set & ref_set
        prec = round(len(hits) / len(pred_set), 6) if pred_set else 0.0
        rec = round(len(hits) / len(ref_set), 6) if ref_set else 0.0
        exact = 1 if (pred_set == ref_set) else 0
        if exact:
            reason = "correct"
        elif pred_set < ref_set:
            reason = "missing_set_items"
        elif pred_set > ref_set:
            reason = "extra_set_items"
        else:
            reason = "wrong_or_partial_set"
        return {
            "official_score": official_score,
            "strict_completion_score": strict_completion_score,
            "final_answer_correct": exact,
            "reason": reason,
            "extracted_span": ext.extracted_span,
            "normalized_answer": sorted(pred_set),
            "binding_status": ext.binding_status,
            "partial_precision": prec,
            "partial_recall": rec,
        }

    if task in QA_TASKS:
        norm_refs = {normalize_qa_text(str(r)) for r in references if normalize_qa_text(str(r))}
        correct = 1 if (ext.normalized_answer in norm_refs) else 0
        reason = "correct" if correct else "wrong_qa_answer"
        return {
            "official_score": official_score,
            "strict_completion_score": strict_completion_score,
            "final_answer_correct": correct,
            "reason": reason,
            "extracted_span": ext.extracted_span,
            "normalized_answer": ext.normalized_answer,
            "binding_status": ext.binding_status,
            "partial_precision": None,
            "partial_recall": None,
        }

    raise ValueError(f"Unhandled task: {task!r}")


def _load_prompts_optional(dataset_dir: Path | None) -> dict[str, str]:
    if dataset_dir is None:
        return {}
    prompts_gz = dataset_dir / "prompts.jsonl.gz"
    if not prompts_gz.exists():
        return {}
    out: dict[str, str] = {}
    with gzip.open(prompts_gz, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            row = json.loads(ln)
            out[row["item_id"]] = row["prompt"]
    return out


def rescore_run_directory(
    *,
    run_dir: Path,
    out_dir: Path,
    arm_label: str,
    dataset_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Offline rescore a completed run directory without modifying any existing file in `run_dir`.
    Verifies file SHA256 hashes, unique item joins, and exact reproducibility of `official_score`
    and `strict_completion_score`.
    """
    summary_path = run_dir / "summary.json"
    manifest_path = run_dir / "run_manifest.json"
    responses_path = run_dir / "raw" / "responses.jsonl"
    graded_path = run_dir / "raw" / "graded.jsonl"

    for p in (summary_path, manifest_path, responses_path, graded_path):
        if not p.exists():
            raise FileNotFoundError(f"Required artifact missing in {run_dir}: {p}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    resp_sha = sha256_file(responses_path)
    grad_sha = sha256_file(graded_path)
    if summary.get("responses_jsonl_sha256") != resp_sha:
        raise ValueError(f"responses.jsonl SHA256 mismatch in {run_dir}")
    if summary.get("graded_jsonl_sha256") != grad_sha:
        raise ValueError(f"graded.jsonl SHA256 mismatch in {run_dir}")

    resp_rows: dict[str, dict[str, Any]] = {}
    for ln in responses_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        iid = row["item_id"]
        if iid in resp_rows:
            raise ValueError(f"Duplicate item_id in responses.jsonl: {iid}")
        resp_rows[iid] = row

    grad_rows: dict[str, dict[str, Any]] = {}
    for ln in graded_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        iid = row["item_id"]
        if iid in grad_rows:
            raise ValueError(f"Duplicate item_id in graded.jsonl: {iid}")
        grad_rows[iid] = row

    if set(resp_rows) != set(grad_rows):
        missing_g = sorted(set(resp_rows) - set(grad_rows))
        missing_r = sorted(set(grad_rows) - set(resp_rows))
        raise ValueError(f"Mismatched item_ids between responses and graded: missing_graded={missing_g[:5]}, missing_resp={missing_r[:5]}")

    binding = summary.get("binding") or manifest.get("binding") or {}
    enable_thinking = bool(binding.get("enable_thinking", False))
    seed = binding.get("seed")
    cap = binding.get("max_new_tokens")

    prompts = _load_prompts_optional(dataset_dir)
    scorer_sha = sha256_file(Path(__file__).resolve())

    derived_rows: list[dict[str, Any]] = []
    per_task_acc: dict[str, list[dict[str, Any]]] = {}

    for iid in sorted(resp_rows):
        r = resp_rows[iid]
        g = grad_rows[iid]
        if r.get("task") != g.get("task"):
            raise ValueError(f"Task mismatch for {iid}: {r.get('task')} vs {g.get('task')}")
        if r.get("prompt_sha256") and g.get("prompt_sha256") and r["prompt_sha256"] != g["prompt_sha256"]:
            raise ValueError(f"prompt_sha256 mismatch for {iid}")

        t_req = bool(r.get("thinking_requested", enable_thinking))
        t_open = bool(r.get("template_opened_think", enable_thinking))
        scored = score_final_answer_item(
            raw_generation=str(r.get("raw_generation", "")),
            task=str(g["task"]),
            references=[str(x) for x in g["references"]],
            thinking_requested=t_req,
            template_opened_think=t_open,
            hit_cap=bool(r.get("hit_cap", False)),
            infra_status=str(r.get("infra_status", "ok")),
            prompt_text=prompts.get(iid),
        )

        # Verify exact reproducibility of legacy scores!
        if abs(scored["official_score"] - float(g["official_score"])) > 1e-6:
            raise ValueError(
                f"Legacy official_score drift on {iid}: recomputed={scored['official_score']} vs saved={g['official_score']}"
            )
        if abs(scored["strict_completion_score"] - float(g["strict_completion_score"])) > 1e-6:
            raise ValueError(
                f"Legacy strict_completion_score drift on {iid}: recomputed={scored['strict_completion_score']} vs saved={g['strict_completion_score']}"
            )

        out_row = {
            "item_id": iid,
            "arm": arm_label,
            "seed": r.get("seed_used", seed),
            "base_seed": seed,
            "cap": cap,
            "task": g["task"],
            "source_group": g.get("source_group"),
            "prompt_sha256": r.get("prompt_sha256"),
            "references": g["references"],
            "hit_cap": bool(r.get("hit_cap", False)),
            "output_tokens": r.get("output_tokens"),
            "extracted_span": scored["extracted_span"],
            "normalized_answer": scored["normalized_answer"],
            "reason": scored["reason"],
            "binding_status": scored["binding_status"],
            "partial_precision": scored["partial_precision"],
            "partial_recall": scored["partial_recall"],
            "official_score": scored["official_score"],
            "strict_completion_score": scored["strict_completion_score"],
            "final_answer_correct": int(scored["final_answer_correct"]),
            "scorer_version": FINAL_ANSWER_SCORER_VERSION,
            "scorer_sha256": scorer_sha,
            "responses_jsonl_sha256": resp_sha,
            "graded_jsonl_sha256": grad_sha,
        }
        derived_rows.append(out_row)
        per_task_acc.setdefault(g["task"], []).append(out_row)

    out_dir.mkdir(parents=True, exist_ok=True)
    scored_path = out_dir / "final_answer_scored.jsonl"
    out_summary_path = out_dir / "final_answer_summary.json"
    if (scored_path.exists() or out_summary_path.exists()) and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing derived scoring files in {out_dir}")

    with scored_path.open("w", encoding="utf-8") as sf:
        for row in derived_rows:
            sf.write(json.dumps(row, ensure_ascii=False) + "\n")

    per_task_summary: dict[str, Any] = {}
    for t in sorted(per_task_acc):
        rows_t = per_task_acc[t]
        n_t = len(rows_t)
        reasons_t: dict[str, int] = {}
        for x in rows_t:
            reasons_t[x["reason"]] = reasons_t.get(x["reason"], 0) + 1
        per_task_summary[t] = {
            "n": n_t,
            "official_score_pct": round(100.0 * sum(x["official_score"] for x in rows_t) / n_t, 2),
            "strict_completion_pct": round(100.0 * sum(x["strict_completion_score"] for x in rows_t) / n_t, 2),
            "final_answer_correct_pct": round(100.0 * sum(x["final_answer_correct"] for x in rows_t) / n_t, 2),
            "final_answer_correct_count": int(sum(x["final_answer_correct"] for x in rows_t)),
            "cap_hit_count": int(sum(1 for x in rows_t if x["hit_cap"])),
            "reasons": dict(sorted(reasons_t.items())),
        }

    n_tasks = len(per_task_summary)
    macro_off = round(sum(v["official_score_pct"] for v in per_task_summary.values()) / n_tasks, 2) if n_tasks else 0.0
    macro_str = round(sum(v["strict_completion_pct"] for v in per_task_summary.values()) / n_tasks, 2) if n_tasks else 0.0
    macro_fac = round(sum(v["final_answer_correct_pct"] for v in per_task_summary.values()) / n_tasks, 2) if n_tasks else 0.0

    res_summary = {
        "schema_version": "final_answer_audit_v1",
        "scorer_version": FINAL_ANSWER_SCORER_VERSION,
        "scorer_sha256": scorer_sha,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_dir": str(run_dir),
        "arm": arm_label,
        "seed": seed,
        "cap": cap,
        "n_items": len(derived_rows),
        "n_tasks": n_tasks,
        "macro_official_score_pct": macro_off,
        "macro_strict_completion_pct": macro_str,
        "macro_final_answer_correct_pct": macro_fac,
        "total_final_answer_correct": int(sum(x["final_answer_correct"] for x in derived_rows)),
        "total_cap_hits": int(sum(1 for x in derived_rows if x["hit_cap"])),
        "per_task": per_task_summary,
        "input_hashes": {
            "responses_jsonl_sha256": resp_sha,
            "graded_jsonl_sha256": grad_sha,
            "summary_json_sha256": sha256_file(summary_path),
            "run_manifest_json_sha256": sha256_file(manifest_path),
            "dataset_prompts_loaded": bool(prompts),
        },
        "derived_scored_jsonl_sha256": sha256_file(scored_path),
    }
    if overwrite and out_summary_path.exists():
        out_summary_path.unlink()
    write_new_json(out_summary_path, res_summary)
    return res_summary

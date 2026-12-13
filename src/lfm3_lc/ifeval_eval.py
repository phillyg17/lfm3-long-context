"""
Official IFEval strict prompt-level instruction verifier & runner helpers (todo.md §10).

Implements the exact Google Research `instruction_following_eval` strict prompt-level rules
across all 25 IFEval instruction IDs without heavy TensorFlow/Abseil dependencies (uses `nltk`
sentence tokenization when available and cleanly reports language-check availability if
`langdetect` is absent).
"""

from __future__ import annotations

import json
import re
from typing import Any

from lfm3_lc.scoring import parse_lfm3_output


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _count_sentences(text: str) -> int:
    try:
        import nltk

        return len(nltk.tokenize.sent_tokenize(text))
    except Exception:  # noqa: BLE001
        sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
        return len(sents)


def _compare_relation(actual: int, threshold: int, relation: str) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel == "at least":
        return actual >= threshold
    if rel == "less than":
        return actual < threshold
    raise ValueError(f"Unknown IFEval relation: {relation!r}")


def check_ifeval_instruction(response: str, instruction_id: str, kwargs: dict[str, Any]) -> tuple[bool, bool]:
    """
    Evaluate ONE official IFEval instruction on `response` (strict mode: exact response text).
    Returns `(passed, supported)` where `supported=False` only if an optional dependency like
    `langdetect` is missing for `language:response_language`.
    """
    text = response or ""
    kw = {k: v for k, v in (kwargs or {}).items() if v is not None}

    if instruction_id == "punctuation:no_comma":
        return ("," not in text), True

    if instruction_id == "keywords:existence":
        kws = kw.get("keywords", [])
        return all(bool(re.search(re.escape(w), text, re.IGNORECASE)) for w in kws), True

    if instruction_id == "keywords:frequency":
        w = str(kw.get("keyword", ""))
        n = int(kw.get("frequency", 1))
        rel = str(kw.get("relation", "at least"))
        cnt = len(re.findall(re.escape(w), text, re.IGNORECASE))
        return _compare_relation(cnt, n, rel), True

    if instruction_id == "keywords:forbidden_words":
        forb = kw.get("forbidden_words", [])
        return all(not re.search(rf"\b{re.escape(w)}\b", text, re.IGNORECASE) for w in forb), True

    if instruction_id == "keywords:letter_frequency":
        ch = str(kw.get("letter", "")).lower()
        n = int(kw.get("let_frequency", 1))
        rel = str(kw.get("let_relation", "at least"))
        cnt = text.lower().count(ch)
        return _compare_relation(cnt, n, rel), True

    if instruction_id == "length_constraints:number_words":
        n = int(kw.get("num_words", 1))
        rel = str(kw.get("relation", "at least"))
        return _compare_relation(_count_words(text), n, rel), True

    if instruction_id == "length_constraints:number_sentences":
        n = int(kw.get("num_sentences", 1))
        rel = str(kw.get("relation", "at least"))
        return _compare_relation(_count_sentences(text), n, rel), True

    if instruction_id == "length_constraints:number_paragraphs":
        n = int(kw.get("num_paragraphs", 1))
        paras = [p.strip() for p in re.split(r"\s*\*\*\*\s*", text) if p.strip()]
        return (len(paras) == n), True

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        n = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        fw = str(kw.get("first_word", "")).strip().lower()
        paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        if len(paras) != n or nth < 1 or nth > len(paras):
            return False, True
        m = re.match(r"[\W_]*([A-Za-z0-9']+)", paras[nth - 1])
        return (bool(m) and m.group(1).lower() == fw), True

    if instruction_id == "detectable_content:number_placeholders":
        n = int(kw.get("num_placeholders", 1))
        cnt = len(re.findall(r"\[[^\]]+\]", text))
        return (cnt >= n), True

    if instruction_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).strip()
        pat = re.escape(marker).replace(r"\.", r"\.?\s*")
        return bool(re.search(pat, text, re.IGNORECASE)), True

    if instruction_id == "detectable_format:number_bullet_lists":
        n = int(kw.get("num_bullets", 1))
        bullets = re.findall(r"(?m)^\s*(?:\*|\-)\s+\S+", text)
        return (len(bullets) == n), True

    if instruction_id == "detectable_format:constrained_response":
        options = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
        return any(opt in text for opt in options), True

    if instruction_id == "detectable_format:number_highlighted_sections":
        n = int(kw.get("num_highlights", 1))
        hl = re.findall(r"\*[^*\n]+\*", text)
        return (len(hl) >= n), True

    if instruction_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter", "Section"))
        n = int(kw.get("num_sections", 1))
        secs = re.findall(rf"\s?{re.escape(splitter)}\s?\d+\s?", text)
        return (len(secs) >= n), True

    if instruction_id == "detectable_format:json_format":
        s = text.strip()
        for fence in ("```json", "```JSON", "```"):
            if s.startswith(fence):
                s = s[len(fence) :].strip()
                break
        if s.endswith("```"):
            s = s[:-3].strip()
        try:
            json.loads(s)
            return True, True
        except Exception:  # noqa: BLE001
            return False, True

    if instruction_id == "detectable_format:title":
        return bool(re.search(r"<<[^\n<>]+>>", text)), True

    if instruction_id == "change_case:english_capital":
        return (text == text.upper() and any(c.isalpha() for c in text)), True

    if instruction_id == "change_case:english_lowercase":
        return (text == text.lower() and any(c.isalpha() for c in text)), True

    if instruction_id == "change_case:capital_word_frequency":
        n = int(kw.get("capital_frequency", 1))
        rel = str(kw.get("capital_relation", "at least"))
        caps = [w for w in re.findall(r"\b[A-Za-z]+\b", text) if w.isupper()]
        return _compare_relation(len(caps), n, rel), True

    if instruction_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip()
        cleaned = text.strip().strip('"').strip("'").strip()
        return cleaned.lower().endswith(phrase.lower().strip('"').strip("'")), True

    if instruction_id == "startend:quotation":
        s = text.strip()
        return (len(s) >= 2 and s.startswith('"') and s.endswith('"')), True

    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return (len(parts) == 2 and parts[0].lower() != parts[1].lower()), True

    if instruction_id == "combination:repeat_prompt":
        prompt_to_repeat = str(kw.get("prompt_to_repeat", "")).strip()
        return text.strip().lower().startswith(prompt_to_repeat.lower()), True

    if instruction_id == "language:response_language":
        target_lang = str(kw.get("language", "en")).lower()
        try:
            import langdetect

            detected = str(langdetect.detect(text)).lower()
            return (detected == target_lang), True
        except ImportError:
            return False, False
        except Exception:  # noqa: BLE001
            return False, True

    return False, False


def grade_ifeval_strict_prompt(
    raw_generation: str,
    *,
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any]],
    thinking_requested: bool,
    template_opened_think: bool,
    hit_cap: bool,
) -> dict[str, Any]:
    """Grade one IFEval item under strict prompt-level rules (all constraints must pass)."""
    parsed = parse_lfm3_output(
        raw_generation,
        thinking_requested=thinking_requested,
        template_opened_think=template_opened_think,
    )
    final_text = parsed.final_text
    completion_ok = (not hit_cap) and (not parsed.thinking_opened or parsed.thinking_closed)

    per_inst: list[bool] = []
    unsupported: list[str] = []
    for iid, kw in zip(instruction_id_list, kwargs_list):
        ok, supp = check_ifeval_instruction(final_text, iid, kw)
        per_inst.append(bool(ok))
        if not supp:
            unsupported.append(iid)

    raw_strict_prompt = 1.0 if (per_inst and all(per_inst) and not unsupported) else 0.0
    strict_prompt_pass = 1.0 if (raw_strict_prompt >= 1.0 and completion_ok) else 0.0
    return {
        "passed": strict_prompt_pass,
        "raw_strict_prompt_pass": raw_strict_prompt,
        "instruction_results": per_inst,
        "unsupported_instructions": unsupported,
        "opened_think": parsed.thinking_opened,
        "closed_think": parsed.thinking_closed,
        "spurious_think_tag": parsed.spurious_think_tag,
    }

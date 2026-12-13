"""
Phase 3 controlled custom probes with strict semantic-group isolation, exact token-span
metadata, preserved per-group background text across factor levels, short evidence-only controls,
counterfactual clean/corrupt pairs with early divergence, missing-evidence controls, and strict
hash-verified dataset loading (todo.md §4, §5, §7, §11).
"""

from __future__ import annotations

import bisect
import gzip
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lfm3_lc.provenance import sha256_file, sha256_text

PARTITION_SEED_OFFSET = {
    "pilot": 100_000,
    "dev": 200_000,
    "confirm": 500_000,
}

# Disjoint numeric value ranges per partition to guarantee zero value overlap across splits.
PARTITION_VALUE_RANGE = {
    "pilot": (100_000, 299_999),
    "dev": (300_000, 599_999),
    "confirm": (600_000, 899_999),
}

# Disjoint key prefix tags per partition to guarantee zero key overlap across splits.
PARTITION_KEY_PREFIX = {
    "pilot": "alpha",
    "dev": "delta",
    "confirm": "omega",
}

ADJECTIVES = [
    "amber", "brisk", "cobalt", "crisp", "daring", "eager", "faint", "gentle",
    "hollow", "ivory", "jolly", "keen", "lively", "mellow", "nimble", "olive",
    "placid", "quiet", "rustic", "silent", "tender", "urban", "vivid", "warm",
    "yellow", "zesty", "arctic", "bright", "copper", "dusted", "emerald", "frosty",
    "golden", "humble", "indigo", "jade", "kindly", "lunar", "misty", "noble",
]
NOUNS = [
    "acorn", "beacon", "cedar", "delta", "ember", "falcon", "glacier", "harbor",
    "island", "jasper", "kestrel", "lantern", "meadow", "nebula", "orchard", "pebble",
    "quartz", "river", "summit", "timber", "urchin", "valley", "willow", "zephyr",
    "anvil", "bridge", "canyon", "drift", "estuary", "fjord", "grove", "horizon",
    "inlet", "jungle", "kelp", "lagoon", "marsh", "nexus", "oasis", "prairie",
]


def _load_essay_sentences(repo_root: Path) -> list[str]:
    pg = repo_root / "third_party" / "RULER" / "scripts" / "data" / "synthetic" / "json" / "PaulGrahamEssays.json"
    if pg.exists():
        text = json.loads(pg.read_text(encoding="utf-8"))["text"]
        clean = re.sub(r"\s+", " ", text).strip()
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(s.strip()) >= 40]
        if len(sents) >= 500:
            return sents
    # Fallback synthetic prose sentences for hermetic unit tests without downloaded essays.
    base = [
        "The observatory kept detailed logs of barometric pressure across the northern ridge every autumn.",
        "Early builders favored simple timber joints that could expand smoothly through coastal winter storms.",
        "Cartographers compared tidal charts from three neighboring harbors before printing the seasonal atlas.",
        "Botanists cataloged alpine mosses along granite trails where meltwater gathered after late spring snows.",
        "Archivists indexed correspondence by municipal district so historians could trace regional trade routes.",
    ]
    return [f"Note {i}: {base[i % len(base)]}" for i in range(600)]


def _partition_essay_slice(sentences: list[str], partition: str) -> list[str]:
    """Strictly disjoint source essay slices across pilot / dev / confirm."""
    n = len(sentences)
    a = n // 10
    b = n // 2
    if partition == "pilot":
        return sentences[:a]
    if partition == "dev":
        return sentences[a:b]
    if partition == "confirm":
        return sentences[b:]
    raise ValueError(f"Unknown partition: {partition}")


def _tokenize_with_offsets(tokenizer: Any, full_text: str) -> tuple[list[int], list[tuple[int, int]] | None]:
    """Return (input_ids, offset_mapping) using exact fast-tokenizer offsets when available."""
    if getattr(tokenizer, "is_fast", False):
        enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
        return [int(x) for x in enc["input_ids"]], [(int(a), int(b)) for a, b in enc["offset_mapping"]]
    ids = [int(x) for x in tokenizer.encode(full_text, add_special_tokens=False)]
    return ids, None


def _find_token_span(
    tokenizer: Any,
    full_text: str,
    needle_substr: str,
    *,
    occurrence: int = 0,
    offset_mapping: list[tuple[int, int]] | None = None,
    offset_ends: list[int] | None = None,
) -> list[int]:
    """Find exact [start_tok, end_tok) token span of `needle_substr` inside `full_text`."""
    start_char = -1
    search_from = 0
    for _ in range(occurrence + 1):
        start_char = full_text.find(needle_substr, search_from)
        if start_char < 0:
            raise ValueError(f"Substring not found in text: {needle_substr!r}")
        search_from = start_char + 1
    end_char = start_char + len(needle_substr)

    if offset_mapping is not None:
        if offset_ends is not None:
            # O(log L) binary search: find first token with end_char_i > start_char
            lo_idx = bisect.bisect_right(offset_ends, start_char)
            matched_idxs: list[int] = []
            n_tok = len(offset_mapping)
            i = lo_idx
            while i < n_tok:
                a, b = offset_mapping[i]
                if a >= end_char and b > a:
                    break
                if b > start_char and a < end_char:
                    matched_idxs.append(i)
                i += 1
        else:
            matched_idxs = [
                i for i, (a, b) in enumerate(offset_mapping) if b > start_char and a < end_char
            ]
        if matched_idxs:
            return [int(matched_idxs[0]), int(matched_idxs[-1]) + 1]

    prefix_toks = len(tokenizer.encode(full_text[:start_char], add_special_tokens=False))
    upto_end_toks = len(tokenizer.encode(full_text[:end_char], add_special_tokens=False))
    return [int(prefix_toks), max(int(prefix_toks) + 1, int(upto_end_toks))]


def _first_diff_token_pos(ids_a: list[int], ids_b: list[int]) -> int:
    """Return the first token index where two equal-length token sequences differ."""
    if len(ids_a) != len(ids_b):
        raise ValueError(f"Token length mismatch: {len(ids_a)} != {len(ids_b)}")
    for idx, (a, b) in enumerate(zip(ids_a, ids_b)):
        if a != b:
            return idx
    raise ValueError("Clean and corrupt prompts tokenized identically (no counterfactual difference)!")


def _make_same_token_len_number(
    tokenizer: Any,
    rng: random.Random,
    lo: int,
    hi: int,
    avoid: set[str],
    target_tok_len: int,
) -> str:
    """Pick a random integer string not in `avoid` with exact same tokenizer length as clean value."""
    for _ in range(500):
        cand = str(rng.randint(lo, hi))
        if cand in avoid:
            continue
        if len(tokenizer.encode(cand, add_special_tokens=False)) == target_tok_len:
            return cand
    raise RuntimeError(f"Could not find same-token-length counterfactual integer (len={target_tok_len})")


def _build_base_sentences(
    tokenizer: Any,
    pool_sentences: list[str],
    start_idx: int,
    *,
    target_tokens: int,
    overhead_tokens: int,
) -> list[str]:
    """
    Deterministically extract a contiguous essay sentence sequence starting at `start_idx`
    sized to approximately `target_tokens - overhead_tokens`.

    Because `start_idx` depends ONLY on semantic group `g`, all factor variants at a given
    `(group, target_tokens)` share the EXACT same base essay sentences, and shorter lengths
    are a prefix of longer lengths.
    """
    budget = max(0, target_tokens - overhead_tokens)
    if budget <= 0:
        return []

    sample_slice = [pool_sentences[(start_idx + j) % len(pool_sentences)] for j in range(20)]
    avg_toks_per_sent = max(8, len(tokenizer.encode(" ".join(sample_slice), add_special_tokens=False)) // 20)
    est_n = max(12, int(budget / avg_toks_per_sent) + 2)
    chosen = [pool_sentences[(start_idx + j) % len(pool_sentences)] for j in range(est_n)]
    idx = start_idx + est_n

    cur_toks = len(tokenizer.encode(" ".join(chosen), add_special_tokens=False))
    while cur_toks < budget - 40:
        add_n = max(1, (budget - cur_toks) // max(avg_toks_per_sent, 1))
        for _ in range(add_n):
            chosen.append(pool_sentences[idx % len(pool_sentences)])
            idx += 1
        cur_toks = len(tokenizer.encode(" ".join(chosen), add_special_tokens=False))
    while cur_toks > budget + 30 and len(chosen) > 12:
        drop_n = max(1, (cur_toks - budget) // max(avg_toks_per_sent, 1))
        chosen = chosen[: max(12, len(chosen) - drop_n)]
        cur_toks = len(tokenizer.encode(" ".join(chosen), add_special_tokens=False))

    return chosen


def _assemble_with_fixed_slots(
    base_sentences: list[str],
    *,
    replacements: dict[int, str],
    insertions: list[tuple[int, str]],
    header: str,
    footer: str,
) -> str:
    """
    Assemble a document from `base_sentences` by:
      - replacing exact sentence slots `replacements[idx] = text` (keeps background prose and
        relative positions strictly preserved across factor levels), and
      - inserting any dedicated anchor sentences at `(sent_idx, text)`.
    Replaced sentences and inserted sentences are placed on their own lines so every needle has
    clean newline boundaries.
    """
    if not base_sentences:
        ordered_lines = [text for _, text in sorted(replacements.items(), key=lambda x: x[0])]
        ordered_lines.extend(text for _, text in sorted(insertions, key=lambda x: x[0]))
        return f"{header}\n" + "\n".join(ordered_lines) + f"\n{footer}"

    ins_by_pos: dict[int, list[str]] = {}
    for pos, text in insertions:
        clamped = max(0, min(len(base_sentences), int(pos)))
        ins_by_pos.setdefault(clamped, []).append(text)

    parts: list[str] = []
    prose_buf: list[str] = []

    def _flush_prose() -> None:
        if prose_buf:
            parts.append(" ".join(prose_buf))
            prose_buf.clear()

    for i, sent in enumerate(base_sentences):
        if i in ins_by_pos:
            _flush_prose()
            parts.extend(ins_by_pos[i])
        if i in replacements:
            _flush_prose()
            parts.append(replacements[i])
        else:
            prose_buf.append(sent)

    if len(base_sentences) in ins_by_pos:
        _flush_prose()
        parts.extend(ins_by_pos[len(base_sentences)])
    _flush_prose()

    body = "\n".join(p for p in parts if p)
    return f"{header}\n{body}\n{footer}"


def _pick_nested_slot_subset(all_slots: list[int], k: int) -> list[int]:
    """
    Deterministically select `k` slots from `all_slots` in a nested hierarchy where smaller
    levels (e.g., 8 out of 32) use a fixed strided subset of the exact same slot indices.
    """
    if k <= 0:
        return []
    if k >= len(all_slots):
        return list(all_slots[:k])
    step = len(all_slots) / float(k)
    chosen = [all_slots[min(len(all_slots) - 1, int(round((i + 0.5) * step)) - 1)] for i in range(k)]
    # Guarantee strict uniqueness if rounding collides on tiny slot counts
    uniq: list[int] = []
    seen: set[int] = set()
    for s in chosen:
        if s not in seen:
            uniq.append(s)
            seen.add(s)
    for s in all_slots:
        if len(uniq) >= k:
            break
        if s not in seen:
            uniq.append(s)
            seen.add(s)
    return sorted(uniq[:k])


def _compute_mk_distractor_slots(n_sents: int, max_dist: int, target_sent_idx: int) -> list[int]:
    """Choose `max_dist` distinct sentence indices in `base_sentences` avoiding `target_sent_idx`."""
    if max_dist <= 0:
        return []
    candidates = [i for i in range(max(1, int(0.04 * n_sents)), min(n_sents - 1, int(0.96 * n_sents))) if abs(i - target_sent_idx) >= 2]
    if len(candidates) < max_dist:
        candidates = [i for i in range(n_sents) if i != target_sent_idx]
    if len(candidates) < max_dist:
        raise ValueError(f"Base haystack too short ({n_sents} sents) for {max_dist} distinct distractor slots")
    step = len(candidates) / float(max_dist)
    slots: list[int] = []
    used: set[int] = set()
    for i in range(max_dist):
        idx = candidates[min(len(candidates) - 1, int((i + 0.5) * step))]
        while idx in used:
            idx = (idx + 1) % n_sents
            if idx == target_sent_idx:
                idx = (idx + 1) % n_sents
        used.add(idx)
        slots.append(idx)
    return sorted(slots)


def _compute_vt_chain_slots(n_sents: int, max_hops: int) -> tuple[list[int], list[int]]:
    """
    Compute fixed, non-overlapping sentence slot indices for gold chain `0..max_hops` and
    interleaved decoy chain `0..max_hops`, strictly ordered by hop depth.
    """
    n_stmts = max_hops + 1
    total_slots = 2 * n_stmts
    if n_sents < total_slots + 2:
        raise ValueError(f"Base haystack too short ({n_sents} sents) for {total_slots} VT chain slots")

    lo = max(1, int(round(0.08 * n_sents)))
    hi = min(n_sents - 2, int(round(0.88 * n_sents)))
    if hi - lo + 1 < total_slots:
        lo, hi = 0, n_sents - 1

    all_pos: list[int] = []
    span = hi - lo
    for k in range(total_slots):
        p = lo + int(round(span * (k / max(total_slots - 1, 1))))
        if all_pos and p <= all_pos[-1]:
            p = all_pos[-1] + 1
        all_pos.append(min(n_sents - 1, p))

    gold_slots = [all_pos[2 * h] for h in range(n_stmts)]
    decoy_slots = [all_pos[2 * h + 1] for h in range(n_stmts)]
    return gold_slots, decoy_slots


# Fixed neutral fillers preserve sentence slots, not token lengths.
# Total token count and evidence distance can vary; record and disclose both.
_MK_NEUTRAL_SLOT_TEMPLATES = (
    "A routine archive ledger entry for sector {slot_tag} recorded calm coastal winds today.",
    "The municipal weather office for district {slot_tag} logged steady barometric readings.",
    "An ordinary harbor dispatch from station {slot_tag} noted clear skies near the ridge.",
    "The seasonal library register for section {slot_tag} listed standard inventory checks.",
)
_VT_NEUTRAL_SLOT_TEMPLATES = (
    "Log entry {slot_tag} remained unchanged.",
    "Station note {slot_tag} stayed steady.",
    "Archive mark {slot_tag} was verified.",
    "Field record {slot_tag} held constant.",
)


def _neutral_slot_sentence(family: str, slot_idx: int) -> str:
    templates = _MK_NEUTRAL_SLOT_TEMPLATES if family == "mk_interference" else _VT_NEUTRAL_SLOT_TEMPLATES
    return templates[slot_idx % len(templates)].format(slot_tag=f"s{slot_idx:02d}")


def _build_unique_key_pool(partition: str, rng: random.Random, needed: int) -> list[str]:
    prefix = PARTITION_KEY_PREFIX[partition]
    combos = [f"{prefix}-{a}-{n}" for a in ADJECTIVES for n in NOUNS]
    rng.shuffle(combos)
    if needed > len(combos):
        raise ValueError(f"Requested {needed} unique keys, only {len(combos)} available")
    return combos[:needed]


def generate_mk_interference_probes(
    *,
    repo_root: Path,
    tokenizer: Any,
    partition: str,
    role: str,
    num_groups: int = 10,
    lengths: list[int] | tuple[int, ...] = (16384, 65536),
    distractor_levels: list[int] | tuple[int, ...] = (0, 8, 32),
    target_depth: float = 0.25,
    include_short_controls: bool = True,
    include_missing_controls: bool = True,
    include_counterfactuals: bool = True,
    enable_thinking_for_offsets: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Controlled multi-key distractor-interference probes (num_groups × len(distractor_levels)
    × len(lengths) factorial variants + short evidence-only, counterfactual, and missing-evidence controls).

    Isolation guarantees per semantic group `g` and length `L`:
      - Background essay text (`group_start_idx`) is held strictly constant across all `distractor_levels`
        and the missing-evidence control.
      - Target needle sentence slot is held fixed; distractor needles replace fixed essay sentence slots
        in a nested slot hierarchy (smaller `k_dist` slots & key-value pairs are an exact subset of larger `k_dist`).
      - Across lengths `L1 < L2`, the shorter essay is a prefix of the longer essay (and `design_controls`
        explicitly notes that increasing `L` at fixed `target_depth` jointly varies total length and
        absolute evidence-to-query distance).
    """
    seed = PARTITION_SEED_OFFSET[partition] + 101
    rng = random.Random(seed)
    lo, hi = PARTITION_VALUE_RANGE[partition]
    pool_sents = _partition_essay_slice(_load_essay_sentences(repo_root), partition)

    sorted_dist_levels = sorted(int(k) for k in distractor_levels)
    max_dist = max(sorted_dist_levels) if sorted_dist_levels else 0
    keys_needed = num_groups * (1 + max_dist + 2)
    key_pool = _build_unique_key_pool(partition, rng, keys_needed)
    used_vals: set[str] = set()

    def _next_val() -> str:
        while True:
            v = str(rng.randint(lo, hi))
            if v not in used_vals:
                used_vals.add(v)
                return v

    header = (
        "Some special magic numbers are hidden within the following text. "
        "Answer with ONLY the exact magic number, or NOT_FOUND if the requested key is absent."
    )

    manifest_rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []

    def _render_with_template(user_prompt: str) -> str:
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking_for_offsets,
            )
        return user_prompt

    def _emit_item(
        *,
        item_id: str,
        group_id: str,
        variant_type: str,
        target_length: int,
        num_distractors: int,
        background_start_idx: int | None,
        user_prompt: str,
        expected_values: list[str],
        expect_missing: bool,
        target_needle: str | None,
        distractor_needles: list[str],
        distractor_values: list[str],
        query_substr: str,
        corrupt_user_prompt: str | None = None,
        corrupt_values: list[str] | None = None,
    ) -> None:
        if not expect_missing:
            assert target_needle is not None
            occ = user_prompt.count(target_needle)
            if occ != 1:
                raise AssertionError(f"{item_id}: expected target_needle occurrence == 1, got {occ}")
            for v in expected_values:
                if user_prompt.count(v) != 1:
                    raise AssertionError(f"{item_id}: expected value {v!r} occurrence == 1, got {user_prompt.count(v)}")
                if v in query_substr:
                    raise AssertionError(f"{item_id}: answer leakage detected in query!")
        else:
            for v in expected_values:
                if v in user_prompt:
                    raise AssertionError(f"{item_id}: missing-evidence control unexpectedly contains {v!r}")
        for dn in distractor_needles:
            if user_prompt.count(dn) != 1:
                raise AssertionError(f"{item_id}: distractor needle occurrence != 1: {dn!r}")

        rendered = _render_with_template(user_prompt)
        clean_ids, offsets = _tokenize_with_offsets(tokenizer, rendered)
        total_toks = len(clean_ids)
        q_span = _find_token_span(tokenizer, rendered, query_substr, offset_mapping=offsets)
        ev_spans = (
            [_find_token_span(tokenizer, rendered, target_needle, offset_mapping=offsets)]
            if (target_needle and not expect_missing)
            else []
        )
        dist_spans = [_find_token_span(tokenizer, rendered, d, offset_mapping=offsets) for d in distractor_needles]
        ev_dist = int(q_span[0] - ev_spans[0][1]) if ev_spans else None

        corrupt_sha = None
        first_diff_pos = None
        if corrupt_user_prompt is not None:
            rendered_corrupt = _render_with_template(corrupt_user_prompt)
            corrupt_ids, _ = _tokenize_with_offsets(tokenizer, rendered_corrupt)
            if len(corrupt_ids) != total_toks:
                raise AssertionError(
                    f"{item_id}: counterfactual token-length mismatch ({len(corrupt_ids)} != {total_toks})"
                )
            first_diff_pos = _first_diff_token_pos(clean_ids, corrupt_ids)
            corrupt_sha = sha256_text(corrupt_user_prompt)

        p_sha = sha256_text(user_prompt)
        manifest_rows.append(
            {
                "item_id": item_id,
                "group_id": group_id,
                "partition": partition,
                "role": role,
                "suite": "custom_probes",
                "task": "mk_interference",
                "family": "mk_interference",
                "variant_type": variant_type,
                "target_length": int(target_length),
                "num_distractors": int(num_distractors),
                "target_depth": float(target_depth),
                "background_start_idx": background_start_idx,
                "references": [] if expect_missing else list(expected_values),
                "expect_missing": bool(expect_missing),
                "forbidden_values": list(expected_values) + list(distractor_values) if expect_missing else list(distractor_values),
                "corrupt_references": list(corrupt_values) if corrupt_values else None,
                "post_template_tokens": int(total_toks),
                "evidence_token_spans": ev_spans,
                "distractor_token_spans": dist_spans,
                "query_token_span": q_span,
                "evidence_distance_tokens": ev_dist,
                "first_diff_token_pos": first_diff_pos,
                "prompt_sha256": p_sha,
                "corrupt_prompt_sha256": corrupt_sha,
            }
        )
        prompt_rows.append(
            {
                "item_id": item_id,
                "prompt_sha256": p_sha,
                "prompt": user_prompt,
                "corrupt_prompt": corrupt_user_prompt,
                "corrupt_prompt_sha256": corrupt_sha,
            }
        )

    cursor = 0
    for g in range(num_groups):
        group_id = f"mk_{partition}_g{g:02d}"
        group_start_idx = rng.randint(0, len(pool_sents) - 1)
        target_key = key_pool[cursor]
        cursor += 1
        target_val = _next_val()
        target_tok_len = len(tokenizer.encode(target_val, add_special_tokens=False))
        corrupt_val = _make_same_token_len_number(tokenizer, rng, lo, hi, used_vals, target_tok_len)
        used_vals.add(corrupt_val)

        dist_pairs = []
        for _ in range(max_dist):
            dk = key_pool[cursor]
            cursor += 1
            dv = _next_val()
            dist_pairs.append((dk, dv))

        target_needle = f"One of the special magic numbers for {target_key} is: {target_val}."
        corrupt_needle = f"One of the special magic numbers for {target_key} is: {corrupt_val}."
        query_substr = f"What is the special magic number for {target_key} mentioned in the provided text?"
        overhead_toks = len(tokenizer.encode(header + "\n" + target_needle + "\n" + query_substr, add_special_tokens=False))

        # Precompute nested slot -> distractor-pair mapping so smaller k_dist uses an EXACT subset of pairs & slots
        base_by_length: dict[int, tuple[list[str], int, list[int]]] = {}
        for L in lengths:
            base_sents = _build_base_sentences(
                tokenizer,
                pool_sents,
                group_start_idx,
                target_tokens=int(L) - 128,
                overhead_tokens=overhead_toks,
            )
            target_sent_idx = max(1, min(len(base_sents) - 1, int(round(target_depth * len(base_sents)))))
            all_dist_slots = _compute_mk_distractor_slots(len(base_sents), max_dist, target_sent_idx)
            base_by_length[int(L)] = (base_sents, target_sent_idx, all_dist_slots)

        # Assign one fixed (dk, dv) pair to each position in `0..max_dist-1` so nested subsets preserve identity!
        # 1. Main factorial grid: lengths × distractor_levels
        for L in lengths:
            base_sents, target_sent_idx, all_dist_slots = base_by_length[int(L)]
            slot_to_pair = {slot: dist_pairs[i] for i, slot in enumerate(all_dist_slots)}

            for k_dist in sorted_dist_levels:
                active_slots = _pick_nested_slot_subset(all_dist_slots, k_dist)
                active_set = set(active_slots)
                replacements = {
                    s: (
                        f"One of the special magic numbers for {slot_to_pair[s][0]} is: {slot_to_pair[s][1]}."
                        if s in active_set
                        else _neutral_slot_sentence("mk_interference", i)
                    )
                    for i, s in enumerate(all_dist_slots)
                }
                dist_needles = [replacements[s] for s in active_slots]
                dist_vals = [slot_to_pair[s][1] for s in active_slots]

                prompt = _assemble_with_fixed_slots(
                    base_sents,
                    replacements=replacements,
                    insertions=[(target_sent_idx, target_needle)],
                    header=header,
                    footer=query_substr,
                )
                corrupt_prompt = prompt.replace(target_needle, corrupt_needle, 1) if include_counterfactuals else None

                _emit_item(
                    item_id=f"{group_id}_L{L}_d{k_dist}",
                    group_id=group_id,
                    variant_type="factorial",
                    target_length=int(L),
                    num_distractors=k_dist,
                    background_start_idx=group_start_idx,
                    user_prompt=prompt,
                    expected_values=[target_val],
                    expect_missing=False,
                    target_needle=target_needle,
                    distractor_needles=dist_needles,
                    distractor_values=dist_vals,
                    query_substr=query_substr,
                    corrupt_user_prompt=corrupt_prompt,
                    corrupt_values=[corrupt_val] if corrupt_prompt else None,
                )

        # 2. Short evidence-only control (max distractors, zero essay haystack)
        if include_short_controls:
            dist_needles = [f"One of the special magic numbers for {dk} is: {dv}." for dk, dv in dist_pairs[:max_dist]]
            dist_vals = [dv for _, dv in dist_pairs[:max_dist]]
            ins_idx = int(round(target_depth * len(dist_needles)))
            ordered = dist_needles[:ins_idx] + [target_needle] + dist_needles[ins_idx:]
            short_prompt = f"{header}\n" + "\n".join(ordered) + f"\n{query_substr}"
            _emit_item(
                item_id=f"{group_id}_short_ctrl",
                group_id=group_id,
                variant_type="short_evidence_control",
                target_length=0,
                num_distractors=max_dist,
                background_start_idx=None,
                user_prompt=short_prompt,
                expected_values=[target_val],
                expect_missing=False,
                target_needle=target_needle,
                distractor_needles=dist_needles,
                distractor_values=dist_vals,
                query_substr=query_substr,
            )

        # 3. Missing-evidence control at shortest main length (exact same base essay & distractors, target omitted)
        if include_missing_controls:
            L0 = min(int(x) for x in lengths)
            base_sents, _, all_dist_slots = base_by_length[L0]
            slot_to_pair = {slot: dist_pairs[i] for i, slot in enumerate(all_dist_slots)}
            k_miss = min(8, max_dist)
            active_slots = _pick_nested_slot_subset(all_dist_slots, k_miss)
            active_set = set(active_slots)
            replacements = {
                s: (
                    f"One of the special magic numbers for {slot_to_pair[s][0]} is: {slot_to_pair[s][1]}."
                    if s in active_set
                    else _neutral_slot_sentence("mk_interference", i)
                )
                for i, s in enumerate(all_dist_slots)
            }
            dist_needles = [replacements[s] for s in active_slots]
            dist_vals = [slot_to_pair[s][1] for s in active_slots]
            miss_prompt = _assemble_with_fixed_slots(
                base_sents,
                replacements=replacements,
                insertions=[],
                header=header,
                footer=query_substr,
            )
            _emit_item(
                item_id=f"{group_id}_L{L0}_missing_ctrl",
                group_id=group_id,
                variant_type="missing_evidence_control",
                target_length=L0,
                num_distractors=len(dist_needles),
                background_start_idx=group_start_idx,
                user_prompt=miss_prompt,
                expected_values=[target_val],
                expect_missing=True,
                target_needle=None,
                distractor_needles=dist_needles,
                distractor_values=dist_vals,
                query_substr=query_substr,
            )

    return manifest_rows, prompt_rows


def generate_vt_multihop_probes(
    *,
    repo_root: Path,
    tokenizer: Any,
    partition: str,
    role: str,
    num_groups: int = 10,
    lengths: list[int] | tuple[int, ...] = (16384, 65536),
    hop_levels: list[int] | tuple[int, ...] = (1, 2, 4),
    include_short_controls: bool = True,
    include_missing_controls: bool = True,
    include_counterfactuals: bool = True,
    enable_thinking_for_offsets: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Controlled multi-hop pointer-tracking probes (num_groups × len(hop_levels) × len(lengths)
    factorial variants + short controls, early-diverging counterfactual swaps, and missing-evidence controls).

    Key design fixes:
      - Preserves the exact same background essay (`group_start_idx`) and fixed hop slot positions
        across `hop_levels` at fixed `(group, L)`, so hop-1/hop-2 statements do not shift when adding hops.
      - Counterfactual `corrupt_prompt` keeps the EXACT same query (`root_val`) and swaps `root_val <-> decoy_val`
        in the two root assignment statements (`VAR V_0 = ...` and `VAR D_0 = ...`). Divergence therefore
        occurs EARLY (~10% depth) rather than only at the final query, making mid-document irrelevant-position
        patching a genuine negative control instead of a tautological identity!
      - Records exact post-template token spans for EVERY hop statement, separate `root_variable` /
        `hop_variables` / `terminal_variable` metadata, and `first_diff_token_pos`.
    """
    seed = PARTITION_SEED_OFFSET[partition] + 202
    rng = random.Random(seed)
    lo, hi = PARTITION_VALUE_RANGE[partition]
    pool_sents = _partition_essay_slice(_load_essay_sentences(repo_root), partition)

    first_letters = {"pilot": "ABCDEFGH", "dev": "IJKLMNOP", "confirm": "QRSTUVWXYZ"}[partition]
    used_vars: set[str] = set()
    used_vals: set[str] = set()

    def _next_var() -> str:
        while True:
            v = rng.choice(first_letters) + "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=4))
            if v not in used_vars:
                used_vars.add(v)
                return v

    def _next_val() -> str:
        while True:
            v = str(rng.randint(lo, hi))
            if v not in used_vals:
                used_vals.add(v)
                return v

    header = (
        "Memorize and track the chain of variable assignments hidden in the following text. "
        "List ONLY all variable names assigned the queried value (comma-separated), or NOT_FOUND if absent."
    )

    sorted_hops = sorted(int(h) for h in hop_levels)
    max_hops = max(sorted_hops)
    manifest_rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []

    def _render_with_template(user_prompt: str) -> str:
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking_for_offsets,
            )
        return user_prompt

    def _build_chain_stmts(vs: list[str], val: str, hops: int) -> list[str]:
        stmts = [f"VAR {vs[0]} = {val}."]
        for h in range(hops):
            stmts.append(f"VAR {vs[h + 1]} = VAR {vs[h]}.")
        return stmts

    def _emit_vt_item(
        *,
        item_id: str,
        group_id: str,
        variant_type: str,
        target_length: int,
        num_hops: int,
        background_start_idx: int | None,
        user_prompt: str,
        gold_vars: list[str],
        decoy_vars_sub: list[str],
        gold_stmts: list[str],
        decoy_stmts: list[str],
        query_substr: str,
        expect_missing: bool,
        absent_val: str | None = None,
        corrupt_user_prompt: str | None = None,
        corrupt_vars: list[str] | None = None,
    ) -> None:
        # Strict validation: survival, uniqueness, zero variable leakage into query
        for st in gold_stmts + decoy_stmts:
            if user_prompt.count(st) != 1:
                raise AssertionError(f"{item_id}: statement occurrence != 1: {st!r}")
        for v in gold_vars + decoy_vars_sub:
            if v in query_substr:
                raise AssertionError(f"{item_id}: variable {v!r} leaked into query!")
        if expect_missing and absent_val is not None:
            # Query contains absent_val once; haystack body must not contain it
            body_only = user_prompt.replace(query_substr, "")
            if absent_val in body_only:
                raise AssertionError(f"{item_id}: missing-evidence absent_val {absent_val!r} found in haystack!")

        rendered = _render_with_template(user_prompt)
        clean_ids, offsets = _tokenize_with_offsets(tokenizer, rendered)
        total_toks = len(clean_ids)
        q_span = _find_token_span(tokenizer, rendered, query_substr, offset_mapping=offsets)
        ev_spans = [_find_token_span(tokenizer, rendered, st, offset_mapping=offsets) for st in gold_stmts]
        dist_spans = [_find_token_span(tokenizer, rendered, st, offset_mapping=offsets) for st in decoy_stmts]
        hop_dists = [int(q_span[0] - sp[1]) for sp in ev_spans]
        ev_dist = hop_dists[0] if hop_dists else None

        corrupt_sha = None
        first_diff_pos = None
        if corrupt_user_prompt is not None:
            rendered_corrupt = _render_with_template(corrupt_user_prompt)
            corrupt_ids, _ = _tokenize_with_offsets(tokenizer, rendered_corrupt)
            if len(corrupt_ids) != total_toks:
                raise AssertionError(
                    f"{item_id}: counterfactual token-length mismatch ({len(corrupt_ids)} != {total_toks})"
                )
            first_diff_pos = _first_diff_token_pos(clean_ids, corrupt_ids)
            if first_diff_pos >= q_span[0]:
                raise AssertionError(
                    f"{item_id}: VT counterfactual diverged only at/after query ({first_diff_pos} >= {q_span[0]})!"
                )
            corrupt_sha = sha256_text(corrupt_user_prompt)

        p_sha = sha256_text(user_prompt)
        manifest_rows.append(
            {
                "item_id": item_id,
                "group_id": group_id,
                "partition": partition,
                "role": role,
                "suite": "custom_probes",
                "task": "vt_multihop",
                "family": "vt_multihop",
                "variant_type": variant_type,
                "target_length": int(target_length),
                "num_hops": int(num_hops),
                "background_start_idx": background_start_idx,
                "references": [] if expect_missing else list(gold_vars),
                "root_variable": None if expect_missing else gold_vars[0],
                "hop_variables": [] if expect_missing else list(gold_vars[1:]),
                "terminal_variable": None if expect_missing else gold_vars[-1],
                "expect_missing": bool(expect_missing),
                "forbidden_values": list(decoy_vars_sub),
                "corrupt_references": list(corrupt_vars) if corrupt_vars else None,
                "corrupt_root_variable": corrupt_vars[0] if corrupt_vars else None,
                "corrupt_hop_variables": list(corrupt_vars[1:]) if corrupt_vars else None,
                "post_template_tokens": int(total_toks),
                "evidence_token_spans": ev_spans,
                "distractor_token_spans": dist_spans,
                "query_token_span": q_span,
                "evidence_distance_tokens": ev_dist,
                "hop_distances_to_query": hop_dists,
                "first_diff_token_pos": first_diff_pos,
                "prompt_sha256": p_sha,
                "corrupt_prompt_sha256": corrupt_sha,
            }
        )
        prompt_rows.append(
            {
                "item_id": item_id,
                "prompt_sha256": p_sha,
                "prompt": user_prompt,
                "corrupt_prompt": corrupt_user_prompt,
                "corrupt_prompt_sha256": corrupt_sha,
            }
        )

    for g in range(num_groups):
        group_id = f"vt_{partition}_g{g:02d}"
        group_start_idx = rng.randint(0, len(pool_sents) - 1)
        chain_vars = [_next_var() for _ in range(max_hops + 1)]
        decoy_vars = [_next_var() for _ in range(max_hops + 1)]
        root_val = _next_val()
        decoy_val = _make_same_token_len_number(
            tokenizer, rng, lo, hi, used_vals, len(tokenizer.encode(root_val, add_special_tokens=False))
        )
        used_vals.add(decoy_val)
        absent_val = _next_val()

        query_substr = f"Question: Find all variables that are assigned the value {root_val} in the text above."
        overhead_toks = len(tokenizer.encode(header + "\n" + query_substr, add_special_tokens=False))

        base_by_length: dict[int, tuple[list[str], list[int], list[int]]] = {}
        for L in lengths:
            base_sents = _build_base_sentences(
                tokenizer,
                pool_sents,
                group_start_idx,
                target_tokens=int(L) - 128,
                overhead_tokens=overhead_toks,
            )
            gold_slots, decoy_slots = _compute_vt_chain_slots(len(base_sents), max_hops)
            base_by_length[int(L)] = (base_sents, gold_slots, decoy_slots)

        for L in lengths:
            base_sents, gold_slots, decoy_slots = base_by_length[int(L)]
            for hops in sorted_hops:
                gold_vars = chain_vars[: hops + 1]
                decoy_sub = decoy_vars[: hops + 1]
                gold_stmts = _build_chain_stmts(gold_vars, root_val, hops)
                decoy_stmts = _build_chain_stmts(decoy_sub, decoy_val, hops)

                replacements: dict[int, str] = {}
                for h_i in range(max_hops + 1):
                    if h_i <= hops:
                        replacements[gold_slots[h_i]] = gold_stmts[h_i]
                        replacements[decoy_slots[h_i]] = decoy_stmts[h_i]
                    else:
                        replacements[gold_slots[h_i]] = _neutral_slot_sentence("vt_multihop", 2 * h_i)
                        replacements[decoy_slots[h_i]] = _neutral_slot_sentence("vt_multihop", 2 * h_i + 1)

                prompt = _assemble_with_fixed_slots(
                    base_sents,
                    replacements=replacements,
                    insertions=[],
                    header=header,
                    footer=query_substr,
                )

                # Early-diverging counterfactual: swap root_val <-> decoy_val in the two root statements,
                # keeping the query and ALL pointer-hop statements identical!
                corrupt_prompt = None
                if include_counterfactuals:
                    corrupt_replacements = dict(replacements)
                    corrupt_replacements[gold_slots[0]] = f"VAR {gold_vars[0]} = {decoy_val}."
                    corrupt_replacements[decoy_slots[0]] = f"VAR {decoy_sub[0]} = {root_val}."
                    corrupt_prompt = _assemble_with_fixed_slots(
                        base_sents,
                        replacements=corrupt_replacements,
                        insertions=[],
                        header=header,
                        footer=query_substr,
                    )

                _emit_vt_item(
                    item_id=f"{group_id}_L{L}_h{hops}",
                    group_id=group_id,
                    variant_type="factorial",
                    target_length=int(L),
                    num_hops=hops,
                    background_start_idx=group_start_idx,
                    user_prompt=prompt,
                    gold_vars=gold_vars,
                    decoy_vars_sub=decoy_sub,
                    gold_stmts=gold_stmts,
                    decoy_stmts=decoy_stmts,
                    query_substr=query_substr,
                    expect_missing=False,
                    corrupt_user_prompt=corrupt_prompt,
                    corrupt_vars=decoy_sub if corrupt_prompt else None,
                )

        if include_short_controls:
            gold_vars = chain_vars[: max_hops + 1]
            decoy_sub = decoy_vars[: max_hops + 1]
            gold_stmts = _build_chain_stmts(gold_vars, root_val, max_hops)
            decoy_stmts = _build_chain_stmts(decoy_sub, decoy_val, max_hops)
            interleaved: list[str] = []
            for g_st, d_st in zip(gold_stmts, decoy_stmts):
                interleaved.append(g_st)
                interleaved.append(d_st)
            short_prompt = f"{header}\n" + "\n".join(interleaved) + f"\n{query_substr}"
            _emit_vt_item(
                item_id=f"{group_id}_short_ctrl",
                group_id=group_id,
                variant_type="short_evidence_control",
                target_length=0,
                num_hops=max_hops,
                background_start_idx=None,
                user_prompt=short_prompt,
                gold_vars=gold_vars,
                decoy_vars_sub=decoy_sub,
                gold_stmts=gold_stmts,
                decoy_stmts=decoy_stmts,
                query_substr=query_substr,
                expect_missing=False,
            )

        if include_missing_controls:
            L0 = min(int(x) for x in lengths)
            base_sents, _, decoy_slots = base_by_length[L0]
            miss_hops = min(2, max_hops)
            decoy_sub = decoy_vars[: miss_hops + 1]
            decoy_stmts = _build_chain_stmts(decoy_sub, decoy_val, miss_hops)
            replacements = {decoy_slots[h_i]: decoy_stmts[h_i] for h_i in range(miss_hops + 1)}
            miss_query = f"Question: Find all variables that are assigned the value {absent_val} in the text above."
            miss_prompt = _assemble_with_fixed_slots(
                base_sents,
                replacements=replacements,
                insertions=[],
                header=header,
                footer=miss_query,
            )
            _emit_vt_item(
                item_id=f"{group_id}_L{L0}_missing_ctrl",
                group_id=group_id,
                variant_type="missing_evidence_control",
                target_length=L0,
                num_hops=miss_hops,
                background_start_idx=group_start_idx,
                user_prompt=miss_prompt,
                gold_vars=[],
                decoy_vars_sub=decoy_sub,
                gold_stmts=[],
                decoy_stmts=decoy_stmts,
                query_substr=miss_query,
                expect_missing=True,
                absent_val=absent_val,
            )

    return manifest_rows, prompt_rows


_PARTITION_UUID_BYTE = {
    "pilot": ("a0", "a1"),
    "dev": ("d0", "d1"),
    "confirm": ("f0", "f1"),
}


def _make_partition_uuid(rng: random.Random, prefix_hex2: str) -> str:
    """Generate a deterministic RFC-4122-shaped hex UUID with a partition-exclusive first byte."""
    hx = f"{rng.getrandbits(120):030x}"
    full = prefix_hex2 + hx  # 32 hex chars
    return f"{full[0:8]}-{full[8:12]}-{full[12:16]}-{full[16:20]}-{full[20:32]}"


def _make_same_token_len_uuid(
    tokenizer: Any,
    rng: random.Random,
    prefix_hex2: str,
    avoid: set[str],
    target_tok_len: int,
) -> str:
    """Generate a partition-exclusive UUID not in `avoid` with exact same token length as target."""
    for _ in range(1000):
        cand = _make_partition_uuid(rng, prefix_hex2)
        if cand in avoid:
            continue
        if len(tokenizer.encode(cand, add_special_tokens=False)) == target_tok_len:
            return cand
    raise RuntimeError(f"Could not find same-token-length counterfactual UUID (len={target_tok_len})")


def _format_dense_kv_line(key_style: str, key: str, val: str) -> str:
    if key_style == "uuid":
        return f"One of the special magic uuids for {key} is: {val}."
    if key_style == "word_num":
        return f"One of the special magic numbers for {key} is: {val}."
    if key_style == "transfer_record":
        return f"ARCHIVE_ENTRY | key={key} | payload={val} | status=verified"
    raise ValueError(f"Unknown key_style: {key_style!r}")


def _format_dense_kv_header_and_query(key_style: str, target_key: str) -> tuple[str, str]:
    if key_style == "uuid":
        header = (
            "Some special magic uuids are hidden within the following text. Make sure to memorize them. "
            "Answer with ONLY the exact magic uuid, or NOT_FOUND if the requested key is absent."
        )
        query = f"What is the special magic uuid for {target_key} mentioned in the provided text?"
        return header, query
    if key_style == "word_num":
        header = (
            "Some special magic numbers are hidden within the following text. Make sure to memorize them. "
            "Answer with ONLY the exact magic number, or NOT_FOUND if the requested key is absent."
        )
        query = f"What is the special magic number for {target_key} mentioned in the provided text?"
        return header, query
    if key_style == "transfer_record":
        header = (
            "The ledger below contains archive entries interspersed with routine notes. "
            "Return ONLY the exact payload associated with the requested key, or NOT_FOUND if no such key exists."
        )
        query = f"Lookup request: return the exact payload for key={target_key}."
        return header, query
    raise ValueError(f"Unknown key_style: {key_style!r}")


def generate_dense_kv_interference_probes(
    *,
    repo_root: Path,
    tokenizer: Any,
    partition: str,
    role: str,
    num_groups: int = 10,
    lengths: list[int] | tuple[int, ...] = (16384, 65536),
    density_levels: list[int] | tuple[int, ...] = (0, 25, 100),
    key_style: str = "uuid",
    target_depth: float = 0.25,
    include_short_controls: bool = True,
    include_missing_controls: bool = True,
    include_counterfactuals: bool = True,
    enable_thinking_for_offsets: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Controlled dense competing-key interference probes directly isolating the 64K–128K
    `niah_multikey_2` / `niah_multikey_3` collapse from pure sequence-length / RoPE distance.

    Isolation guarantees per semantic group `g` and length `L`:
      - Total slot count `N_slots` is calibrated to hit `~L` tokens using token-matched neutral
        prose lines and competing KV lines, holding context length and target RoPE distance
        nearly constant while dialing competing-key density from `0% -> 25% -> 100%`!
      - Smaller `density` levels use an EXACT nested subset of distractor slot indices and
        `(key, value)` pairs from the `100%` level.
      - A dedicated 4-slot neutral prose anchor block around `depth = 0.65` (strictly after
        the target needle at `depth = 0.25` and before the query) is NEVER overwritten by
        distractors, guaranteeing a clean post-divergence irrelevant-position negative control
        even at `density = 100%`.
      - Counterfactual `corrupt_prompt` swaps ONLY the target needle's value with a same-token-length
        value at `depth = 0.25`, leaving all distractors, neutral lines, and the query identical.
    """
    if key_style not in {"uuid", "word_num", "transfer_record"}:
        raise ValueError(f"Unknown key_style: {key_style!r}")
    sorted_densities = sorted(int(d) for d in density_levels)
    if any(d < 0 or d > 100 for d in sorted_densities):
        raise ValueError(f"density_levels must be percentages in [0, 100], got {sorted_densities}")

    style_offset = {"uuid": 303, "word_num": 404, "transfer_record": 505}[key_style]
    seed = PARTITION_SEED_OFFSET[partition] + style_offset
    rng = random.Random(seed)
    lo, hi = PARTITION_VALUE_RANGE[partition]
    key_hex2, val_hex2 = _PARTITION_UUID_BYTE[partition]
    pool_sents = _partition_essay_slice(_load_essay_sentences(repo_root), partition)

    used_keys: set[str] = set()
    used_vals: set[str] = set()

    def _next_key() -> str:
        if key_style in {"uuid", "transfer_record"}:
            while True:
                k = _make_partition_uuid(rng, key_hex2)
                if k not in used_keys:
                    used_keys.add(k)
                    return k
        prefix = PARTITION_KEY_PREFIX[partition]
        while True:
            k = f"{prefix}-{rng.choice(ADJECTIVES)}-{rng.choice(NOUNS)}-{rng.randint(100, 999)}"
            if k not in used_keys:
                used_keys.add(k)
                return k

    def _next_val() -> str:
        if key_style in {"uuid", "transfer_record"}:
            while True:
                v = _make_partition_uuid(rng, val_hex2)
                if v not in used_vals:
                    used_vals.add(v)
                    return v
        while True:
            v = str(rng.randint(lo, hi))
            if v not in used_vals:
                used_vals.add(v)
                return v

    def _next_corrupt_val(target_val: str) -> str:
        t_len = len(tokenizer.encode(target_val, add_special_tokens=False))
        if key_style in {"uuid", "transfer_record"}:
            cv = _make_same_token_len_uuid(tokenizer, rng, val_hex2, used_vals, t_len)
            used_vals.add(cv)
            return cv
        cv = _make_same_token_len_number(tokenizer, rng, lo, hi, used_vals, t_len)
        used_vals.add(cv)
        return cv

    # Calibrate average KV line token length once for clean token-matched neutral slot sizing
    sample_kv = _format_dense_kv_line(key_style, _next_key(), _next_val())
    kv_line_toks = max(12, len(tokenizer.encode(sample_kv + "\n", add_special_tokens=False)))

    def _build_neutral_line(sent_cursor: int) -> tuple[str, int]:
        """Compose 1-3 prose sentences from partition-disjoint essays matching ~kv_line_toks."""
        parts = [pool_sents[sent_cursor % len(pool_sents)]]
        sent_cursor += 1
        while len(tokenizer.encode(" ".join(parts), add_special_tokens=False)) < kv_line_toks - 8:
            parts.append(pool_sents[sent_cursor % len(pool_sents)])
            sent_cursor += 1
        return " ".join(parts), sent_cursor

    def _render_with_template(user_prompt: str) -> str:
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking_for_offsets,
            )
        return user_prompt

    manifest_rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []

    def _emit_dense_item(
        *,
        item_id: str,
        group_id: str,
        variant_type: str,
        target_length: int,
        density_pct: int,
        background_start_idx: int | None,
        user_prompt: str,
        expected_values: list[str],
        expect_missing: bool,
        target_needle: str | None,
        distractor_needles: list[str],
        distractor_values: list[str],
        query_substr: str,
        corrupt_user_prompt: str | None = None,
        corrupt_values: list[str] | None = None,
    ) -> None:
        if not expect_missing:
            assert target_needle is not None
            if user_prompt.count(target_needle) != 1:
                raise AssertionError(f"{item_id}: target_needle occurrence != 1")
            for v in expected_values:
                if user_prompt.count(v) != 1:
                    raise AssertionError(f"{item_id}: expected value {v!r} occurrence != 1")
                if v in query_substr:
                    raise AssertionError(f"{item_id}: answer leakage in query!")
        else:
            for v in expected_values:
                if v in user_prompt:
                    raise AssertionError(f"{item_id}: missing-evidence control unexpectedly contains {v!r}")

        rendered = _render_with_template(user_prompt)
        clean_ids, offsets = _tokenize_with_offsets(tokenizer, rendered)
        offset_ends = [b for _a, b in offsets] if offsets is not None else None
        total_toks = len(clean_ids)
        q_span = _find_token_span(
            tokenizer, rendered, query_substr, offset_mapping=offsets, offset_ends=offset_ends
        )
        ev_spans = (
            [
                _find_token_span(
                    tokenizer, rendered, target_needle, offset_mapping=offsets, offset_ends=offset_ends
                )
            ]
            if (target_needle and not expect_missing)
            else []
        )
        # Compute exact spans for ALL distractor needles in O(M log L) via offset_ends bisect
        dist_spans = [
            _find_token_span(
                tokenizer, rendered, dn, offset_mapping=offsets, offset_ends=offset_ends
            )
            for dn in distractor_needles
        ]
        ev_dist = int(q_span[0] - ev_spans[0][1]) if ev_spans else None

        corrupt_sha = None
        first_diff_pos = None
        if corrupt_user_prompt is not None:
            rendered_corrupt = _render_with_template(corrupt_user_prompt)
            corrupt_ids, _ = _tokenize_with_offsets(tokenizer, rendered_corrupt)
            if len(corrupt_ids) != total_toks:
                raise AssertionError(
                    f"{item_id}: counterfactual token-length mismatch ({len(corrupt_ids)} != {total_toks})"
                )
            first_diff_pos = _first_diff_token_pos(clean_ids, corrupt_ids)
            if first_diff_pos >= q_span[0]:
                raise AssertionError(
                    f"{item_id}: dense_kv counterfactual diverged only at/after query ({first_diff_pos} >= {q_span[0]})"
                )
            corrupt_sha = sha256_text(corrupt_user_prompt)

        p_sha = sha256_text(user_prompt)
        # Keep forbidden_values bounded to at most 64 sample distractor values for compact manifests
        # (custom_exact_retrieval_score also rejects ANY fabricated UUID/number via regex).
        manifest_rows.append(
            {
                "item_id": item_id,
                "group_id": group_id,
                "partition": partition,
                "role": role,
                "suite": "custom_probes",
                "task": f"dense_kv_{key_style}",
                "family": "dense_kv_interference",
                "key_style": key_style,
                "variant_type": variant_type,
                "target_length": int(target_length),
                "distractor_density_pct": int(density_pct),
                "num_distractors": len(distractor_needles),
                "target_depth": float(target_depth),
                "background_start_idx": background_start_idx,
                "references": [] if expect_missing else list(expected_values),
                "expect_missing": bool(expect_missing),
                "forbidden_values": (list(expected_values) + list(distractor_values[:64])) if expect_missing else list(distractor_values[:64]),
                "corrupt_references": list(corrupt_values) if corrupt_values else None,
                "post_template_tokens": int(total_toks),
                "evidence_token_spans": ev_spans,
                "distractor_token_spans": dist_spans,
                "query_token_span": q_span,
                "evidence_distance_tokens": ev_dist,
                "first_diff_token_pos": first_diff_pos,
                "prompt_sha256": p_sha,
                "corrupt_prompt_sha256": corrupt_sha,
            }
        )
        prompt_rows.append(
            {
                "item_id": item_id,
                "prompt_sha256": p_sha,
                "prompt": user_prompt,
                "corrupt_prompt": corrupt_user_prompt,
                "corrupt_prompt_sha256": corrupt_sha,
            }
        )

    for g in range(num_groups):
        group_id = f"dkv_{key_style}_{partition}_g{g:02d}"
        group_start_idx = rng.randint(0, len(pool_sents) - 1)
        target_key = _next_key()
        target_val = _next_val()
        corrupt_val = _next_corrupt_val(target_val)
        header, query_substr = _format_dense_kv_header_and_query(key_style, target_key)
        target_needle = _format_dense_kv_line(key_style, target_key, target_val)
        corrupt_needle = _format_dense_kv_line(key_style, target_key, corrupt_val)
        overhead_toks = len(tokenizer.encode(header + "\n" + target_needle + "\n" + query_substr, add_special_tokens=False)) + 64

        # Build nested slot tables per length L
        max_L = max(int(x) for x in lengths)
        max_slots = max(24, int((max_L - overhead_toks) / kv_line_toks))
        # Pre-generate group-wide neutral lines & distractor KV lines so shorter L is a prefix!
        sent_cursor = group_start_idx
        neutral_lines_pool: list[str] = []
        dist_pairs_pool: list[tuple[str, str, str]] = []
        for _ in range(max_slots + 8):
            nl, sent_cursor = _build_neutral_line(sent_cursor)
            neutral_lines_pool.append(nl)
            dk = _next_key()
            dv = _next_val()
            dist_pairs_pool.append((dk, dv, _format_dense_kv_line(key_style, dk, dv)))

        slots_by_length: dict[int, tuple[int, int, set[int], list[int]]] = {}
        for L in lengths:
            n_slots = max(20, int((int(L) - overhead_toks) / kv_line_toks))
            target_slot = max(2, min(n_slots - 8, int(round(target_depth * n_slots))))
            # Dedicated 4-slot neutral control block around depth 0.65 (strictly after target_slot)
            anchor_start = max(target_slot + 3, min(n_slots - 5, int(round(0.65 * n_slots))))
            anchor_slots = set(range(anchor_start, min(n_slots - 1, anchor_start + 4)))
            eligible_dist_slots = [i for i in range(n_slots) if i != target_slot and i not in anchor_slots]
            slots_by_length[int(L)] = (n_slots, target_slot, anchor_slots, eligible_dist_slots)

        for L in lengths:
            n_slots, target_slot, _anchor_slots, eligible_dist_slots = slots_by_length[int(L)]
            for dens in sorted_densities:
                k_dist = int(round(len(eligible_dist_slots) * (dens / 100.0)))
                active_slots = _pick_nested_slot_subset(eligible_dist_slots, k_dist)
                active_set = set(active_slots)

                lines: list[str] = []
                dist_needles: list[str] = []
                dist_vals: list[str] = []
                for s in range(n_slots):
                    if s == target_slot:
                        lines.append(target_needle)
                    elif s in active_set:
                        _dk, dv, d_line = dist_pairs_pool[s]
                        lines.append(d_line)
                        dist_needles.append(d_line)
                        dist_vals.append(dv)
                    else:
                        lines.append(neutral_lines_pool[s])

                prompt = f"{header}\n" + "\n".join(lines) + f"\n{query_substr}"
                corrupt_prompt = prompt.replace(target_needle, corrupt_needle, 1) if include_counterfactuals else None

                _emit_dense_item(
                    item_id=f"{group_id}_L{L}_dens{dens}",
                    group_id=group_id,
                    variant_type="factorial",
                    target_length=int(L),
                    density_pct=dens,
                    background_start_idx=group_start_idx,
                    user_prompt=prompt,
                    expected_values=[target_val],
                    expect_missing=False,
                    target_needle=target_needle,
                    distractor_needles=dist_needles,
                    distractor_values=dist_vals,
                    query_substr=query_substr,
                    corrupt_user_prompt=corrupt_prompt,
                    corrupt_values=[corrupt_val] if corrupt_prompt else None,
                )

        if include_short_controls:
            k_short = 8
            short_dists = dist_pairs_pool[:k_short]
            d_needles = [x[2] for x in short_dists]
            d_vals = [x[1] for x in short_dists]
            ins = int(round(target_depth * len(d_needles)))
            ordered = d_needles[:ins] + [target_needle] + d_needles[ins:]
            short_prompt = f"{header}\n" + "\n".join(ordered) + f"\n{query_substr}"
            _emit_dense_item(
                item_id=f"{group_id}_short_ctrl",
                group_id=group_id,
                variant_type="short_evidence_control",
                target_length=0,
                density_pct=100,
                background_start_idx=None,
                user_prompt=short_prompt,
                expected_values=[target_val],
                expect_missing=False,
                target_needle=target_needle,
                distractor_needles=d_needles,
                distractor_values=d_vals,
                query_substr=query_substr,
            )

        if include_missing_controls:
            L0 = min(int(x) for x in lengths)
            n_slots, target_slot, _anchor_slots, eligible_dist_slots = slots_by_length[L0]
            k_miss = int(round(len(eligible_dist_slots) * 0.25))
            active_slots = _pick_nested_slot_subset(eligible_dist_slots, k_miss)
            active_set = set(active_slots)
            lines = []
            dist_needles = []
            dist_vals = []
            for s in range(n_slots):
                if s in active_set:
                    _dk, dv, d_line = dist_pairs_pool[s]
                    lines.append(d_line)
                    dist_needles.append(d_line)
                    dist_vals.append(dv)
                else:
                    lines.append(neutral_lines_pool[s])
            miss_prompt = f"{header}\n" + "\n".join(lines) + f"\n{query_substr}"
            _emit_dense_item(
                item_id=f"{group_id}_L{L0}_missing_ctrl",
                group_id=group_id,
                variant_type="missing_evidence_control",
                target_length=L0,
                density_pct=25,
                background_start_idx=group_start_idx,
                user_prompt=miss_prompt,
                expected_values=[target_val],
                expect_missing=True,
                target_needle=None,
                distractor_needles=dist_needles,
                distractor_values=dist_vals,
                query_substr=query_substr,
            )

    return manifest_rows, prompt_rows


def describe_design_controls(family: str) -> dict[str, Any]:
    """Explicitly document held-constant factors and residual/length confounds (todo.md §7)."""
    if family == "dense_kv_interference":
        return {
            "held_constant_across_density_at_fixed_L": [
                "total slot count N_slots and target needle slot index (depth ~ 0.25)",
                "target key, target value, same-token-length counterfactual value, and query wording",
                "nested distractor slot indices and key-value identities across density levels (0% -> 25% -> 100%)",
                "dedicated 4-slot neutral prose anchor block around depth ~ 0.65 for post-divergence irrelevant-position control",
            ],
            "residual_variation_across_density": (
                "Neutral prose slots are sized to match approximate KV-line token length, so total token count "
                "and absolute evidence distance are closely matched (not bit-identical) across densities; "
                "exact post_template_tokens and evidence_distance_tokens are logged per item."
            ),
            "confounds_across_lengths": (
                "Increasing target_length at fixed target_depth jointly increases total context length, "
                "absolute evidence-to-query RoPE distance, and (at non-zero density) total distractor count."
            ),
        }
    if family == "mk_interference":
        return {
            "held_constant_across_distractors_at_fixed_L": [
                "base essay text (fixed group_start_idx per semantic group)",
                "target key, target value, counterfactual value, and query wording",
                "target needle sentence slot index",
                "nested distractor sentence slots and key-value identities",
            ],
            "residual_variation_across_distractors": (
                "Replacing fixed neutral fillers with distractor needles changes total token count "
                "and evidence distance because the replacements are not token-length matched; "
                "exact post_template_tokens and evidence_distance_tokens are logged per item."
            ),
            "confounds_across_lengths": (
                "Increasing target_length at fixed target_depth jointly increases total context length "
                "and absolute evidence-to-query token distance."
            ),
        }
    return {
        "held_constant_across_hops_at_fixed_L": [
            "base essay text (fixed group_start_idx per semantic group)",
            "nested chain prefix variable names and fixed sentence slots for hops 0..h",
            "query wording (also identical between clean and counterfactual prompts)",
        ],
        "variation_across_hops": (
            "Increasing hop depth adds downstream gold and decoy assignment statements at later slots, "
            "increasing total target variables and bringing the terminal hop closer to the query. "
            "Neutral fillers are not token-length matched, so total tokens and distances also vary; "
            "exact hop_distances_to_query are logged per item."
        ),
        "confounds_across_lengths": (
            "Increasing target_length scales the absolute token spacing between consecutive hops and "
            "between each hop and the final query."
        ),
    }


def save_custom_probe_dataset(
    *,
    out_dir: Path,
    manifest_rows: list[dict[str, Any]],
    prompt_rows: list[dict[str, Any]],
    meta_extra: dict[str, Any],
    overwrite: bool = False,
) -> dict[str, Any]:
    manifest_path = out_dir / "items_manifest.jsonl"
    prompts_path = out_dir / "prompts.jsonl.gz"
    meta_path = out_dir / "dataset_meta.json"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing custom probes: {manifest_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_ids = set()
    for r in manifest_rows:
        if r["item_id"] in seen_ids:
            raise ValueError(f"Duplicate item_id: {r['item_id']}")
        seen_ids.add(r["item_id"])

    with manifest_path.open("w", encoding="utf-8") as mf:
        for r in manifest_rows:
            mf.write(json.dumps(r, ensure_ascii=False) + "\n")
    with gzip.open(prompts_path, "wt", encoding="utf-8") as pf:
        for r in prompt_rows:
            pf.write(json.dumps(r, ensure_ascii=False) + "\n")

    family = meta_extra.get("family", "mk_interference")
    meta = {
        "schema_version": "custom_probes_v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_items": len(manifest_rows),
        "items_manifest_sha256": sha256_file(manifest_path),
        "prompts_gz_sha256": sha256_file(prompts_path),
        "design_controls": describe_design_controls(family),
        **meta_extra,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_custom_probe_dataset(
    dataset_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """
    Load a custom probe dataset with strict file-level and row-level SHA256 integrity checks.
    Raises ValueError on any hash mismatch, missing prompt, duplicate ID, or corrupt counterfactual.
    """
    manifest_path = dataset_dir / "items_manifest.jsonl"
    prompts_path = dataset_dir / "prompts.jsonl.gz"
    meta_path = dataset_dir / "dataset_meta.json"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_manifest_sha = sha256_file(manifest_path)
    actual_prompts_sha = sha256_file(prompts_path)
    if meta.get("items_manifest_sha256") != actual_manifest_sha:
        raise ValueError(
            f"items_manifest.jsonl SHA256 mismatch: expected {meta.get('items_manifest_sha256')}, got {actual_manifest_sha}"
        )
    if meta.get("prompts_gz_sha256") != actual_prompts_sha:
        raise ValueError(
            f"prompts.jsonl.gz SHA256 mismatch: expected {meta.get('prompts_gz_sha256')}, got {actual_prompts_sha}"
        )

    items = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen_ids: set[str] = set()
    for it in items:
        iid = it["item_id"]
        if iid in seen_ids:
            raise ValueError(f"Duplicate item_id in items_manifest.jsonl: {iid}")
        seen_ids.add(iid)

    prompts: dict[str, dict[str, Any]] = {}
    with gzip.open(prompts_path, "rt", encoding="utf-8") as pf:
        for ln in pf:
            if not ln.strip():
                continue
            row = json.loads(ln)
            iid = row["item_id"]
            if iid in prompts:
                raise ValueError(f"Duplicate item_id in prompts.jsonl.gz: {iid}")
            if sha256_text(row["prompt"]) != row["prompt_sha256"]:
                raise ValueError(f"Corrupt prompt_sha256 in prompt store for {iid}")
            if row.get("corrupt_prompt") is not None:
                if sha256_text(row["corrupt_prompt"]) != row.get("corrupt_prompt_sha256"):
                    raise ValueError(f"Corrupt corrupt_prompt_sha256 in prompt store for {iid}")
            prompts[iid] = row

    for it in items:
        iid = it["item_id"]
        if iid not in prompts:
            raise ValueError(f"Missing prompt row for manifest item {iid}")
        if prompts[iid]["prompt_sha256"] != it["prompt_sha256"]:
            raise ValueError(f"prompt_sha256 mismatch between manifest and store for {iid}")
        if it.get("corrupt_prompt_sha256") != prompts[iid].get("corrupt_prompt_sha256"):
            raise ValueError(f"corrupt_prompt_sha256 mismatch between manifest and store for {iid}")

    return items, prompts, meta


def check_partition_disjointness(manifest_a: list[dict[str, Any]], manifest_b: list[dict[str, Any]]) -> dict[str, Any]:
    """Assert zero overlap in group_id, prompt_sha256, or gold references across partitions."""
    groups_a = {r["group_id"] for r in manifest_a}
    groups_b = {r["group_id"] for r in manifest_b}
    prompts_a = {r["prompt_sha256"] for r in manifest_a}
    prompts_b = {r["prompt_sha256"] for r in manifest_b}
    refs_a = {ref for r in manifest_a for ref in r.get("references", [])}
    refs_b = {ref for r in manifest_b for ref in r.get("references", [])}

    ov_g = groups_a & groups_b
    ov_p = prompts_a & prompts_b
    ov_r = refs_a & refs_b
    if ov_g or ov_p or ov_r:
        raise AssertionError(
            f"Partition overlap detected! groups={len(ov_g)}, prompts={len(ov_p)}, refs={len(ov_r)}"
        )
    return {"disjoint": True, "groups_checked": (len(groups_a), len(groups_b))}

"""
Phase 3 controlled custom probes with strict semantic-group isolation, exact token-span
metadata, short evidence-only controls, counterfactual clean/corrupt pairs, and missing-evidence
controls (todo.md §4 & §7).
"""

from __future__ import annotations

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


def _find_token_span(
    tokenizer: Any,
    full_text: str,
    needle_substr: str,
    *,
    occurrence: int = 0,
) -> list[int]:
    """Find exact [start_tok, end_tok) token span of needle_substr inside full_text."""
    start_char = -1
    search_from = 0
    for _ in range(occurrence + 1):
        start_char = full_text.find(needle_substr, search_from)
        if start_char < 0:
            raise ValueError(f"Substring not found in text: {needle_substr!r}")
        search_from = start_char + 1
    end_char = start_char + len(needle_substr)
    prefix_toks = len(tokenizer.encode(full_text[:start_char], add_special_tokens=False))
    upto_end_toks = len(tokenizer.encode(full_text[:end_char], add_special_tokens=False))
    return [int(prefix_toks), max(int(prefix_toks) + 1, int(upto_end_toks))]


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


def _pack_haystack_with_inserts(
    tokenizer: Any,
    pool_sentences: list[str],
    rng: random.Random,
    *,
    target_tokens: int,
    inserts: list[tuple[float, str]],
    header: str,
    footer: str,
) -> str:
    """
    Build a document of approximately `target_tokens` tokens by sampling essay sentences and
    inserting `(relative_depth, sentence)` items at exact fractional sentence offsets.
    """
    if target_tokens <= 0:
        ordered = [s for _, s in sorted(inserts, key=lambda x: x[0])]
        return f"{header}\n" + "\n".join(ordered) + f"\n{footer}"

    fixed_toks = len(tokenizer.encode(header + "\n" + footer + "\n" + "\n".join(s for _, s in inserts), add_special_tokens=False))
    budget = max(0, target_tokens - fixed_toks)

    # Sample a contiguous essay block (preserves natural prose coherence!) wrapping if needed.
    start_idx = rng.randint(0, len(pool_sentences) - 1)
    chosen: list[str] = []
    cur_toks = 0
    idx = start_idx
    # Batch token estimation for speed, then refine exact count
    avg_toks_per_sent = max(8, len(tokenizer.encode(" ".join(pool_sentences[start_idx : start_idx + 20]), add_special_tokens=False)) // 20)
    est_n = max(4, int(budget / avg_toks_per_sent) + 2)
    for _ in range(est_n):
        chosen.append(pool_sentences[idx % len(pool_sentences)])
        idx += 1

    # Refine exact length via binary/linear trim or append
    cur_toks = len(tokenizer.encode(" ".join(chosen), add_special_tokens=False))
    while cur_toks < budget - 40:
        add_n = max(1, (budget - cur_toks) // max(avg_toks_per_sent, 1))
        for _ in range(add_n):
            chosen.append(pool_sentences[idx % len(pool_sentences)])
            idx += 1
        cur_toks = len(tokenizer.encode(" ".join(chosen), add_special_tokens=False))
    while cur_toks > budget + 30 and len(chosen) > 4:
        drop_n = max(1, (cur_toks - budget) // max(avg_toks_per_sent, 1))
        chosen = chosen[: max(4, len(chosen) - drop_n)]
        cur_toks = len(tokenizer.encode(" ".join(chosen), add_special_tokens=False))

    # Insert evidence & distractor sentences at exact fractional depths
    n_sents = len(chosen)
    indexed_inserts = sorted(
        [(max(0, min(n_sents, int(round(depth * n_sents)))), text) for depth, text in inserts],
        key=lambda x: x[0],
    )
    out_parts: list[str] = []
    last_pos = 0
    for pos, text in indexed_inserts:
        if pos > last_pos:
            out_parts.append(" ".join(chosen[last_pos:pos]))
        out_parts.append(text)
        last_pos = pos
    if last_pos < n_sents:
        out_parts.append(" ".join(chosen[last_pos:]))

    body = "\n".join(p for p in out_parts if p)
    return f"{header}\n{body}\n{footer}"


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
    lengths: list[int] = (16384, 65536),
    distractor_levels: list[int] = (0, 8, 32),
    target_depth: float = 0.25,
    include_short_controls: bool = True,
    include_missing_controls: bool = True,
    include_counterfactuals: bool = True,
    enable_thinking_for_offsets: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Controlled multi-key distractor-interference probes (10 semantic groups × 3 distractor levels
    × 2 lengths = 60 main variants + short evidence-only, counterfactual, and missing-evidence controls).
    """
    seed = PARTITION_SEED_OFFSET[partition] + 101
    rng = random.Random(seed)
    lo, hi = PARTITION_VALUE_RANGE[partition]
    pool_sents = _partition_essay_slice(_load_essay_sentences(repo_root), partition)

    max_dist = max(distractor_levels)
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
        user_prompt: str,
        expected_values: list[str],
        expect_missing: bool,
        target_needle: str | None,
        distractor_needles: list[str],
        query_substr: str,
        corrupt_user_prompt: str | None = None,
        corrupt_values: list[str] | None = None,
    ) -> None:
        # Validation checks (todo.md §5 & §7): evidence survival, occurrence count, zero leakage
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

        rendered = _render_with_template(user_prompt)
        total_toks = len(tokenizer.encode(rendered, add_special_tokens=False))
        q_span = _find_token_span(tokenizer, rendered, query_substr)
        ev_spans = [_find_token_span(tokenizer, rendered, target_needle)] if (target_needle and not expect_missing) else []
        dist_spans = [_find_token_span(tokenizer, rendered, d) for d in distractor_needles]
        ev_dist = (q_span[0] - ev_spans[0][1]) if ev_spans else None

        corrupt_sha = None
        if corrupt_user_prompt is not None:
            rendered_corrupt = _render_with_template(corrupt_user_prompt)
            corrupt_toks = len(tokenizer.encode(rendered_corrupt, add_special_tokens=False))
            if corrupt_toks != total_toks:
                raise AssertionError(
                    f"{item_id}: counterfactual token-length mismatch ({corrupt_toks} != {total_toks})"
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
                "task": "mk_interference",
                "family": "mk_interference",
                "variant_type": variant_type,
                "target_length": int(target_length),
                "num_distractors": int(num_distractors),
                "target_depth": float(target_depth),
                "references": [] if expect_missing else list(expected_values),
                "expect_missing": bool(expect_missing),
                "corrupt_references": list(corrupt_values) if corrupt_values else None,
                "post_template_tokens": int(total_toks),
                "evidence_token_spans": ev_spans,
                "distractor_token_spans": dist_spans,
                "query_token_span": q_span,
                "evidence_distance_tokens": ev_dist,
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

        # 1. Main factorial grid: lengths × distractor_levels
        for L in lengths:
            for k_dist in distractor_levels:
                sub_dists = dist_pairs[:k_dist]
                dist_needles = [f"One of the special magic numbers for {dk} is: {dv}." for dk, dv in sub_dists]
                # Place distractors evenly across [0.05, 0.95], avoiding exact collision with target_depth
                inserts: list[tuple[float, str]] = [(target_depth, target_needle)]
                for i, dn in enumerate(dist_needles):
                    d_pos = 0.05 + 0.90 * ((i + 0.5) / max(k_dist, 1))
                    if abs(d_pos - target_depth) < 0.015:
                        d_pos = min(0.97, d_pos + 0.025)
                    inserts.append((d_pos, dn))

                sub_rng = random.Random(seed + g * 1000 + L + k_dist)
                prompt = _pack_haystack_with_inserts(
                    tokenizer,
                    pool_sents,
                    sub_rng,
                    target_tokens=L - 128,
                    inserts=inserts,
                    header=header,
                    footer=query_substr,
                )
                corrupt_prompt = None
                if include_counterfactuals:
                    corrupt_prompt = prompt.replace(target_needle, corrupt_needle, 1)

                _emit_item(
                    item_id=f"{group_id}_L{L}_d{k_dist}",
                    group_id=group_id,
                    variant_type="factorial",
                    target_length=L,
                    num_distractors=k_dist,
                    user_prompt=prompt,
                    expected_values=[target_val],
                    expect_missing=False,
                    target_needle=target_needle,
                    distractor_needles=dist_needles,
                    query_substr=query_substr,
                    corrupt_user_prompt=corrupt_prompt,
                    corrupt_values=[corrupt_val] if corrupt_prompt else None,
                )

        # 2. Short evidence-only control (max distractors, zero essay haystack)
        if include_short_controls:
            dist_needles = [f"One of the special magic numbers for {dk} is: {dv}." for dk, dv in dist_pairs[:max_dist]]
            inserts = [(target_depth, target_needle)] + [
                (0.05 + 0.90 * ((i + 0.5) / max(max_dist, 1)), dn) for i, dn in enumerate(dist_needles)
            ]
            short_prompt = _pack_haystack_with_inserts(
                tokenizer,
                pool_sents,
                random.Random(seed + g * 1000 + 7),
                target_tokens=0,
                inserts=inserts,
                header=header,
                footer=query_substr,
            )
            _emit_item(
                item_id=f"{group_id}_short_ctrl",
                group_id=group_id,
                variant_type="short_evidence_control",
                target_length=0,
                num_distractors=max_dist,
                user_prompt=short_prompt,
                expected_values=[target_val],
                expect_missing=False,
                target_needle=target_needle,
                distractor_needles=dist_needles,
                query_substr=query_substr,
            )

        # 3. Missing-evidence control at shortest main length (target needle omitted -> NOT_FOUND)
        if include_missing_controls:
            L0 = min(lengths)
            dist_needles = [f"One of the special magic numbers for {dk} is: {dv}." for dk, dv in dist_pairs[:8]]
            inserts = [(0.05 + 0.90 * ((i + 0.5) / max(len(dist_needles), 1)), dn) for i, dn in enumerate(dist_needles)]
            miss_prompt = _pack_haystack_with_inserts(
                tokenizer,
                pool_sents,
                random.Random(seed + g * 1000 + 13),
                target_tokens=L0 - 128,
                inserts=inserts,
                header=header,
                footer=query_substr,
            )
            _emit_item(
                item_id=f"{group_id}_L{L0}_missing_ctrl",
                group_id=group_id,
                variant_type="missing_evidence_control",
                target_length=L0,
                num_distractors=len(dist_needles),
                user_prompt=miss_prompt,
                expected_values=[target_val],
                expect_missing=True,
                target_needle=None,
                distractor_needles=dist_needles,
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
    lengths: list[int] = (16384, 65536),
    hop_levels: list[int] = (1, 2, 4),
    include_short_controls: bool = True,
    include_missing_controls: bool = True,
    include_counterfactuals: bool = True,
    enable_thinking_for_offsets: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Controlled multi-hop pointer-tracking probes (10 semantic groups × 3 hop depths {1,2,4}
    × 2 lengths = 60 main variants + short controls, counterfactual swaps, and missing-evidence).
    Records exact post-template token spans for EVERY hop statement independently!
    """
    seed = PARTITION_SEED_OFFSET[partition] + 202
    rng = random.Random(seed)
    lo, hi = PARTITION_VALUE_RANGE[partition]
    pool_sents = _partition_essay_slice(_load_essay_sentences(repo_root), partition)

    # Disjoint first-letter namespaces per partition for 5-letter uppercase variable names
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

    for g in range(num_groups):
        group_id = f"vt_{partition}_g{g:02d}"
        max_hops = max(hop_levels)
        chain_vars = [_next_var() for _ in range(max_hops + 1)]
        decoy_vars = [_next_var() for _ in range(max_hops + 1)]
        root_val = _next_val()
        decoy_val = _make_same_token_len_number(
            tokenizer, rng, lo, hi, used_vals, len(tokenizer.encode(root_val, add_special_tokens=False))
        )
        used_vals.add(decoy_val)
        absent_val = _next_val()

        def _build_chain_stmts(vs: list[str], val: str, hops: int) -> list[str]:
            stmts = [f"VAR {vs[0]} = {val}."]
            for h in range(hops):
                stmts.append(f"VAR {vs[h + 1]} = VAR {vs[h]}.")
            return stmts

        for L in lengths:
            for hops in hop_levels:
                gold_vars = chain_vars[: hops + 1]
                decoy_sub = decoy_vars[: hops + 1]
                gold_stmts = _build_chain_stmts(gold_vars, root_val, hops)
                decoy_stmts = _build_chain_stmts(decoy_sub, decoy_val, hops)

                # Spread gold chain & decoy chain interleaved across [0.10, 0.85]
                inserts: list[tuple[float, str]] = []
                n_s = len(gold_stmts)
                for idx_h in range(n_s):
                    base_d = 0.10 + 0.72 * (idx_h / max(n_s - 1, 1))
                    inserts.append((base_d, gold_stmts[idx_h]))
                    inserts.append((min(0.95, base_d + 0.05), decoy_stmts[idx_h]))

                query_substr = f"Question: Find all variables that are assigned the value {root_val} in the text above."
                corrupt_query = f"Question: Find all variables that are assigned the value {decoy_val} in the text above."

                prompt = _pack_haystack_with_inserts(
                    tokenizer,
                    pool_sents,
                    random.Random(seed + g * 1000 + L + hops),
                    target_tokens=L - 128,
                    inserts=inserts,
                    header=header,
                    footer=query_substr,
                )
                corrupt_prompt = prompt.replace(query_substr, corrupt_query, 1) if include_counterfactuals else None

                rendered = _render_with_template(prompt)
                total_toks = len(tokenizer.encode(rendered, add_special_tokens=False))
                q_span = _find_token_span(tokenizer, rendered, query_substr)
                ev_spans = [_find_token_span(tokenizer, rendered, st) for st in gold_stmts]
                dist_spans = [_find_token_span(tokenizer, rendered, st) for st in decoy_stmts]

                corrupt_sha = None
                if corrupt_prompt is not None:
                    rc = _render_with_template(corrupt_prompt)
                    if len(tokenizer.encode(rc, add_special_tokens=False)) != total_toks:
                        raise AssertionError(f"{group_id}: counterfactual token-length mismatch")
                    corrupt_sha = sha256_text(corrupt_prompt)

                item_id = f"{group_id}_L{L}_h{hops}"
                p_sha = sha256_text(prompt)
                manifest_rows.append(
                    {
                        "item_id": item_id,
                        "group_id": group_id,
                        "partition": partition,
                        "role": role,
                        "suite": "custom_probes",
                        "task": "vt_multihop",
                        "family": "vt_multihop",
                        "variant_type": "factorial",
                        "target_length": int(L),
                        "num_hops": int(hops),
                        "references": list(gold_vars),
                        "expect_missing": False,
                        "corrupt_references": list(decoy_sub) if corrupt_prompt else None,
                        "post_template_tokens": int(total_toks),
                        "evidence_token_spans": ev_spans,
                        "distractor_token_spans": dist_spans,
                        "query_token_span": q_span,
                        "evidence_distance_tokens": int(q_span[0] - ev_spans[0][1]),
                        "prompt_sha256": p_sha,
                        "corrupt_prompt_sha256": corrupt_sha,
                    }
                )
                prompt_rows.append(
                    {
                        "item_id": item_id,
                        "prompt_sha256": p_sha,
                        "prompt": prompt,
                        "corrupt_prompt": corrupt_prompt,
                        "corrupt_prompt_sha256": corrupt_sha,
                    }
                )

        if include_short_controls:
            gold_vars = chain_vars[: max_hops + 1]
            decoy_sub = decoy_vars[: max_hops + 1]
            gold_stmts = _build_chain_stmts(gold_vars, root_val, max_hops)
            decoy_stmts = _build_chain_stmts(decoy_sub, decoy_val, max_hops)
            inserts = [(i / max(len(gold_stmts), 1), s) for i, s in enumerate(gold_stmts)] + [
                ((i + 0.5) / max(len(decoy_stmts), 1), s) for i, s in enumerate(decoy_stmts)
            ]
            query_substr = f"Question: Find all variables that are assigned the value {root_val} in the text above."
            short_prompt = _pack_haystack_with_inserts(
                tokenizer,
                pool_sents,
                random.Random(seed + g * 1000 + 7),
                target_tokens=0,
                inserts=inserts,
                header=header,
                footer=query_substr,
            )
            rendered = _render_with_template(short_prompt)
            p_sha = sha256_text(short_prompt)
            item_id = f"{group_id}_short_ctrl"
            manifest_rows.append(
                {
                    "item_id": item_id,
                    "group_id": group_id,
                    "partition": partition,
                    "role": role,
                    "suite": "custom_probes",
                    "task": "vt_multihop",
                    "family": "vt_multihop",
                    "variant_type": "short_evidence_control",
                    "target_length": 0,
                    "num_hops": int(max_hops),
                    "references": list(gold_vars),
                    "expect_missing": False,
                    "corrupt_references": None,
                    "post_template_tokens": len(tokenizer.encode(rendered, add_special_tokens=False)),
                    "evidence_token_spans": [_find_token_span(tokenizer, rendered, st) for st in gold_stmts],
                    "distractor_token_spans": [_find_token_span(tokenizer, rendered, st) for st in decoy_stmts],
                    "query_token_span": _find_token_span(tokenizer, rendered, query_substr),
                    "evidence_distance_tokens": 0,
                    "prompt_sha256": p_sha,
                    "corrupt_prompt_sha256": None,
                }
            )
            prompt_rows.append(
                {
                    "item_id": item_id,
                    "prompt_sha256": p_sha,
                    "prompt": short_prompt,
                    "corrupt_prompt": None,
                    "corrupt_prompt_sha256": None,
                }
            )

        if include_missing_controls:
            L0 = min(lengths)
            decoy_stmts = _build_chain_stmts(decoy_vars[:3], decoy_val, 2)
            inserts = [(0.2 + 0.25 * i, st) for i, st in enumerate(decoy_stmts)]
            query_substr = f"Question: Find all variables that are assigned the value {absent_val} in the text above."
            miss_prompt = _pack_haystack_with_inserts(
                tokenizer,
                pool_sents,
                random.Random(seed + g * 1000 + 13),
                target_tokens=L0 - 128,
                inserts=inserts,
                header=header,
                footer=query_substr,
            )
            rendered = _render_with_template(miss_prompt)
            p_sha = sha256_text(miss_prompt)
            item_id = f"{group_id}_L{L0}_missing_ctrl"
            manifest_rows.append(
                {
                    "item_id": item_id,
                    "group_id": group_id,
                    "partition": partition,
                    "role": role,
                    "suite": "custom_probes",
                    "task": "vt_multihop",
                    "family": "vt_multihop",
                    "variant_type": "missing_evidence_control",
                    "target_length": int(L0),
                    "num_hops": 2,
                    "references": [],
                    "expect_missing": True,
                    "corrupt_references": None,
                    "post_template_tokens": len(tokenizer.encode(rendered, add_special_tokens=False)),
                    "evidence_token_spans": [],
                    "distractor_token_spans": [_find_token_span(tokenizer, rendered, st) for st in decoy_stmts],
                    "query_token_span": _find_token_span(tokenizer, rendered, query_substr),
                    "evidence_distance_tokens": None,
                    "prompt_sha256": p_sha,
                    "corrupt_prompt_sha256": None,
                }
            )
            prompt_rows.append(
                {
                    "item_id": item_id,
                    "prompt_sha256": p_sha,
                    "prompt": miss_prompt,
                    "corrupt_prompt": None,
                    "corrupt_prompt_sha256": None,
                }
            )

    return manifest_rows, prompt_rows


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

    meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_items": len(manifest_rows),
        "items_manifest_sha256": sha256_file(manifest_path),
        "prompts_gz_sha256": sha256_file(prompts_path),
        **meta_extra,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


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

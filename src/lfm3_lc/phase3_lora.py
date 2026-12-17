"""
Phase 3 LoRA closeout module: deterministic isolated dataset construction,
historical collision auditing, local control grading, and predeclared decision rules.

All training data is 100% synthetic (zero SQuAD, HotpotQA, Paul Graham essays,
RULER english_words.json, or IFEval prompts) with disjoint seeds 330000-331999.
"""

from __future__ import annotations

import gzip
import json
import random
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from lfm3_lc.final_answer_scorer import score_final_answer_item
from lfm3_lc.provenance import sha256_json, sha256_text
from lfm3_lc.tool_eval import (
    TOOL_DEFINITIONS,
    generate_long_agent_tool_history_items,
    generate_short_tool_preservation_items,
)

UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)

# Synthetic vocabulary completely disjoint from Paul Graham essays / SQuAD / HotpotQA
_SYLLABLES_A = [
    "bal", "cor", "del", "fen", "gal", "hal", "jor", "kel", "lum", "mar",
    "nor", "pal", "qui", "ren", "sol", "tal", "val", "wen", "xan", "zor",
    "brin", "cral", "drev", "flan", "gren", "kest", "lorn", "miv", "nax", "phel",
    "riv", "sarn", "tov", "vrek", "yul", "zav", "drim", "fost", "glin", "harn",
]
_SYLLABLES_B = [
    "ix", "or", "an", "en", "ul", "as", "et", "om", "ir", "un",
    "ek", "al", "os", "in", "ar", "el", "on", "is", "ur", "am",
    "oth", "eth", "ath", "ith", "usk", "esk", "ask", "ork", "ark", "ilk",
]

_PROSE_TOPICS = [
    "orbital telemetry relays", "coastal tide gauges", "alpine snowpack sensors",
    "subsea fiber repeaters", "geothermal steam turbines", "modular greenhouse vents",
    "regional freight timetables", "automated warehouse shuttles", "solar microgrid inverters",
    "hydrologic reservoir spillways", "acoustic wildlife buoys", "ceramic kiln controllers",
]
_PROSE_VERBS = [
    "recorded", "calibrated", "synchronized", "inspected", "verified",
    "logged", "monitored", "balanced", "scheduled", "archived",
]
_PROSE_OUTCOMES = [
    "within nominal drift margins across consecutive shift windows.",
    "before transferring summary packets to the regional storage cluster.",
    "after confirming thermal stability along the secondary conduit.",
    "while maintaining continuous uptime during routine maintenance.",
    "using redundant checksum passes to prevent packet truncation.",
    "prior to closing the quarterly calibration ledger.",
]

_KV_LINE_TEMPLATES = [
    "Record {k} maps directly to {v}.",
    "Registry entry for key {k}: assigned value is {v}.",
    "Archive mapping [{k}] => {v}.",
    "Session identifier {k} corresponds to token {v}.",
    "Manifest row: identifier {k} holds payload {v}.",
    "Catalog reference {k} is bound to {v}.",
    "Ledger binding: {k} -> {v}.",
    "For lookup code {k}, the stored secret is {v}.",
]

_KV_QUERY_TEMPLATES = [
    "What is the exact value assigned to key {k}? Reply with only the value.",
    "Look up identifier {k} in the records above and output only its mapped value.",
    "Provide only the exact stored value corresponding to {k}.",
    "Return the single value bound to {k} with no extra explanation.",
]


def _rand_uuid(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def _rand_hex_code(rng: random.Random) -> str:
    return f"{rng.getrandbits(32):08x}-{rng.getrandbits(16):04x}-{rng.getrandbits(32):08x}"


def _rand_alnum_code(rng: random.Random) -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    parts = ["".join(rng.choice(alphabet) for _ in range(n)) for n in (4, 5, 4)]
    return "-".join(parts)


def _rand_num_key(rng: random.Random) -> str:
    return f"ACCT-{rng.randint(1000000, 9999999)}"


def _rand_num_val(rng: random.Random) -> str:
    return str(rng.randint(1000000, 9999999))


def _rand_synthetic_word(rng: random.Random) -> str:
    return rng.choice(_SYLLABLES_A) + rng.choice(_SYLLABLES_B) + rng.choice(_SYLLABLES_B)


def _synthetic_prose_sentence(rng: random.Random, idx: int) -> str:
    site = f"Sector-{rng.randint(10, 99)}{rng.choice('ABCDEFGH')}"
    topic = rng.choice(_PROSE_TOPICS)
    verb = rng.choice(_PROSE_VERBS)
    outcome = rng.choice(_PROSE_OUTCOMES)
    return f"Log {idx:04d} at {site} {verb} {topic} {outcome}"


def _render_user_prompt(tokenizer: Any, user_prompt: str) -> str:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not rendered.endswith("<|im_start|>assistant\n<think></think>"):
        raise AssertionError(f"Unexpected LFM3 chat template suffix: {rendered[-60:]!r}")
    return rendered


def _format_native_tool_call(tool_name: str, args: dict[str, Any]) -> str:
    lines = ["<tool_call>", f"<function={tool_name}>"]
    for k, v in args.items():
        if isinstance(v, bool):
            s = "true" if v else "false"
        else:
            s = str(v)
        lines.append(f"<parameter={k}>\n{s}\n</parameter>")
    lines.append("</function>")
    lines.append("</tool_call>")
    return "\n".join(lines)


def _build_dense_kv_example(
    *,
    item_id: str,
    seed: int,
    target_tokens: int,
    kind: str,
    tokenizer: Any,
    used_ids: set[str],
    depth_frac: float,
    mix_prose: bool = False,
) -> dict[str, Any]:
    rng = random.Random(seed)
    line_tpl = rng.choice(_KV_LINE_TEMPLATES)
    query_tpl = rng.choice(_KV_QUERY_TEMPLATES)

    def _next_pair() -> tuple[str, str]:
        while True:
            if kind == "uuid":
                k, v = _rand_uuid(rng), _rand_uuid(rng)
            elif kind == "hex":
                k, v = _rand_hex_code(rng), _rand_hex_code(rng)
            elif kind == "alnum":
                k, v = _rand_alnum_code(rng), _rand_alnum_code(rng)
            elif kind == "numeric":
                k, v = _rand_num_key(rng), _rand_num_val(rng)
            else:
                raise ValueError(f"Unknown dense kv kind: {kind}")
            if k != v and k not in used_ids and v not in used_ids:
                used_ids.add(k)
                used_ids.add(v)
                return k, v

    # Estimate tokens per line once on a sample pair
    sample_k, sample_v = _next_pair()
    sample_line = line_tpl.format(k=sample_k, v=sample_v)
    sample_prose = _synthetic_prose_sentence(rng, 0)
    toks_per_kv = max(1, len(tokenizer.encode(sample_line + "\n", add_special_tokens=False)))
    toks_per_prose = max(1, len(tokenizer.encode(sample_prose + "\n", add_special_tokens=False)))

    # Reserve ~120 tokens for header + query + chat wrapper
    body_budget = max(512, target_tokens - 140)
    if mix_prose:
        est_rows = max(24, int(body_budget / (toks_per_kv + toks_per_prose)))
    else:
        est_rows = max(40, int(body_budget / toks_per_kv))

    pairs = [(sample_k, sample_v)] + [_next_pair() for _ in range(est_rows - 1)]
    target_idx = min(len(pairs) - 1, max(0, int(round(depth_frac * (len(pairs) - 1)))))
    target_k, target_v = pairs[target_idx]

    lines: list[str] = []
    for idx, (k, v) in enumerate(pairs):
        lines.append(line_tpl.format(k=k, v=v))
        if mix_prose and idx != target_idx:
            lines.append(_synthetic_prose_sentence(rng, idx))

    header = "Below is a list of key-value records. Find the exact value for the requested key."
    query = query_tpl.format(k=target_k)

    # Trim rows from farthest end if slightly above target_tokens
    def _assemble(cur_lines: list[str]) -> str:
        return header + "\n\n" + "\n".join(cur_lines) + "\n\n" + query

    # Map target_line_pos inside lines
    target_line = line_tpl.format(k=target_k, v=target_v)
    prompt = _assemble(lines)
    tok_len = len(tokenizer.encode(prompt, add_special_tokens=False))
    while tok_len > target_tokens and len(lines) > 20:
        # Remove from opposite end of target to preserve target_line
        if target_idx > len(lines) // 2:
            if lines[0] != target_line:
                lines.pop(0)
            else:
                lines.pop()
        else:
            if lines[-1] != target_line:
                lines.pop()
            else:
                lines.pop(0)
        prompt = _assemble(lines)
        tok_len = len(tokenizer.encode(prompt, add_special_tokens=False))

    assert target_line in prompt
    rendered = _render_user_prompt(tokenizer, prompt)
    return {
        "item_id": item_id,
        "family": f"dense_kv_{kind}",
        "seed": seed,
        "target_tokens": target_tokens,
        "actual_prompt_tokens": len(tokenizer.encode(rendered, add_special_tokens=False)),
        "num_rows": len(pairs),
        "target_row_index": target_idx,
        "depth_frac": round(depth_frac, 3),
        "user_prompt": prompt,
        "rendered_prompt": rendered,
        "gold_answer": target_v,
        "target_key": target_k,
        "prompt_sha256": sha256_text(prompt),
    }


def _build_multivalue_or_multiquery_example(
    *,
    item_id: str,
    seed: int,
    target_tokens: int,
    mode: str,
    tokenizer: Any,
    used_ids: set[str],
) -> dict[str, Any]:
    rng = random.Random(seed)
    n_targets = 3 if mode == "multivalue" else 2
    target_key = f"KEY-{_rand_alnum_code(rng)}"
    used_ids.add(target_key)

    if mode == "multivalue":
        gold_vals = [str(rng.randint(100000, 999999)) for _ in range(n_targets)]
        target_lines = [f"Assigned value for {target_key} is {v}." for v in gold_vals]
        query = f"List all {n_targets} values assigned to {target_key} in order, separated by commas. Reply with only the comma-separated values."
        gold_answer = ", ".join(gold_vals)
    else:
        keys = [f"KEY-{_rand_alnum_code(rng)}" for _ in range(n_targets)]
        vals = [str(rng.randint(100000, 999999)) for _ in range(n_targets)]
        for k in keys:
            used_ids.add(k)
        target_lines = [f"Assigned value for {k} is {v}." for k, v in zip(keys, vals)]
        query = (
            f"List the values assigned to {keys[0]} and {keys[1]} in that order, separated by a comma. "
            "Reply with only the comma-separated values."
        )
        gold_answer = ", ".join(vals)

    sample_prose = _synthetic_prose_sentence(rng, 0)
    toks_per_line = max(1, len(tokenizer.encode(sample_prose + "\n", add_special_tokens=False)))
    n_filler = max(30, int((target_tokens - 200) / toks_per_line))
    filler = [_synthetic_prose_sentence(rng, i) for i in range(n_filler)]

    # Insert distractor key lines and target lines at spread positions
    for d in range(min(40, n_filler // 3)):
        dk = f"KEY-{_rand_alnum_code(rng)}"
        dv = str(rng.randint(100000, 999999))
        pos = rng.randint(0, len(filler))
        filler.insert(pos, f"Assigned value for {dk} is {dv}.")

    positions = sorted(rng.sample(range(1, len(filler)), n_targets))
    for offset, (pos, tline) in enumerate(zip(positions, target_lines)):
        filler.insert(pos + offset, tline)

    header = "Read the operational log below carefully."
    prompt = header + "\n\n" + "\n".join(filler) + "\n\n" + query
    while len(tokenizer.encode(prompt, add_special_tokens=False)) > target_tokens and len(filler) > 20:
        for idx in range(len(filler) - 1, -1, -1):
            if filler[idx] not in target_lines:
                filler.pop(idx)
                break
        prompt = header + "\n\n" + "\n".join(filler) + "\n\n" + query

    rendered = _render_user_prompt(tokenizer, prompt)
    return {
        "item_id": item_id,
        "family": f"dense_{mode}",
        "seed": seed,
        "target_tokens": target_tokens,
        "actual_prompt_tokens": len(tokenizer.encode(rendered, add_special_tokens=False)),
        "user_prompt": prompt,
        "rendered_prompt": rendered,
        "gold_answer": gold_answer,
        "prompt_sha256": sha256_text(prompt),
    }


def _build_synthetic_qa_example(
    *,
    item_id: str,
    seed: int,
    target_tokens: int,
    two_hop: bool,
    tokenizer: Any,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n_docs = max(20, int((target_tokens - 160) / 55))

    def _entity_name() -> str:
        return _rand_synthetic_word(rng).capitalize() + " " + _rand_synthetic_word(rng).capitalize()

    docs: list[str] = []
    used_names: set[str] = set()

    def _unique_name() -> str:
        while True:
            nm = _entity_name()
            if nm not in used_names:
                used_names.add(nm)
                return nm

    # Construct gold document(s)
    if not two_hop:
        org = _unique_name()
        city = _rand_synthetic_word(rng).capitalize()
        director = _unique_name()
        year = rng.randint(1945, 2024)
        metric = rng.randint(120, 980)
        q_choice = rng.randint(0, 2)
        gold_doc = (
            f"The {org} Institute was established in {year} in the coastal town of {city}. "
            f"Its chief director is {director}, who oversees {metric} automated monitoring stations."
        )
        if q_choice == 0:
            query = f"Who is the chief director of the {org} Institute? Reply with only the name."
            gold_answer = director
        elif q_choice == 1:
            query = f"In what town was the {org} Institute established? Reply with only the town name."
            gold_answer = city
        else:
            query = f"In what year was the {org} Institute established? Reply with only the four-digit year."
            gold_answer = str(year)
        gold_docs = [gold_doc]
    else:
        project = _unique_name()
        lead = _unique_name()
        birth_city = _rand_synthetic_word(rng).capitalize()
        year = rng.randint(1960, 2023)
        doc_a = (
            f"Project {project} was launched in {year} to modernize regional telemetry grids. "
            f"The lead architect of Project {project} is {lead}."
        )
        doc_b = (
            f"{lead} studied civil engineering before joining the telemetry consortium. "
            f"{lead} was born in {birth_city} and published four manuals on sensor routing."
        )
        query = (
            f"In what city was the lead architect of Project {project} born? "
            "Reply with only the city name."
        )
        gold_answer = birth_city
        gold_docs = [doc_a, doc_b]

    # Distractor synthetic documents
    for _ in range(n_docs - len(gold_docs)):
        d_org = _unique_name()
        d_city = _rand_synthetic_word(rng).capitalize()
        d_person = _unique_name()
        d_year = rng.randint(1945, 2024)
        d_num = rng.randint(15, 950)
        docs.append(
            f"The {d_org} Bureau was organized in {d_year} near {d_city}. "
            f"Coordinator {d_person} manages {d_num} field units and prepares annual transit audits."
        )

    for gd in gold_docs:
        pos = rng.randint(0, len(docs))
        docs.insert(pos, gd)

    def _assemble(cur_docs: list[str]) -> str:
        body = "\n\n".join(f"Document {i + 1}:\n{d}" for i, d in enumerate(cur_docs))
        return (
            "Answer the question using only the documents below. Give a concise direct answer.\n\n"
            + body
            + "\n\nQuestion: "
            + query
        )

    prompt = _assemble(docs)
    while len(tokenizer.encode(prompt, add_special_tokens=False)) > target_tokens and len(docs) > len(gold_docs) + 5:
        for idx in range(len(docs) - 1, -1, -1):
            if docs[idx] not in gold_docs:
                docs.pop(idx)
                break
        prompt = _assemble(docs)

    rendered = _render_user_prompt(tokenizer, prompt)
    return {
        "item_id": item_id,
        "family": "synth_qa_2hop" if two_hop else "synth_qa_1hop",
        "seed": seed,
        "target_tokens": target_tokens,
        "actual_prompt_tokens": len(tokenizer.encode(rendered, add_special_tokens=False)),
        "user_prompt": prompt,
        "rendered_prompt": rendered,
        "gold_answer": gold_answer,
        "prompt_sha256": sha256_text(prompt),
    }


def _build_synthetic_freq_example(
    *,
    item_id: str,
    seed: int,
    target_tokens: int,
    tokenizer: Any,
    top_k: int = 3,
) -> dict[str, Any]:
    rng = random.Random(seed)
    vocab: list[str] = []
    seen: set[str] = set()
    while len(vocab) < 220:
        w = _rand_synthetic_word(rng)
        if w not in seen:
            seen.add(w)
            vocab.append(w)

    top_words = vocab[:top_k]
    bg_words = vocab[top_k:]

    # Determine number of word tokens to reach target_tokens (~2.5 tokens/synthetic word)
    n_words = max(120, int((target_tokens - 140) / 3.2))
    # Clear frequency separation so top_k are strictly unique top counts
    top_counts = [max(18, n_words // 18) + (top_k - i) * 6 for i in range(top_k)]
    stream: list[str] = []
    for w, cnt in zip(top_words, top_counts):
        stream.extend([w] * cnt)
    rem = max(30, n_words - len(stream))
    max_bg_count = max(1, top_counts[-1] - 5)
    bg_counter: Counter[str] = Counter()
    for _ in range(rem):
        for _try in range(20):
            cand = rng.choice(bg_words)
            if bg_counter[cand] < max_bg_count:
                bg_counter[cand] += 1
                stream.append(cand)
                break
    rng.shuffle(stream)

    def _assemble(words: list[str]) -> str:
        lines = [" ".join(words[i : i + 20]) for i in range(0, len(words), 20)]
        return (
            "Below is a sequence of coded words. Identify the "
            f"{top_k} most frequent words in descending order of frequency.\n\n"
            + "\n".join(lines)
            + f"\n\nList the {top_k} most frequent words separated by commas. Reply with only those words."
        )

    prompt = _assemble(stream)
    while len(tokenizer.encode(prompt, add_special_tokens=False)) > target_tokens and len(stream) > 80:
        # Remove only background words to preserve exact top_k counts
        for idx in range(len(stream) - 1, -1, -1):
            if stream[idx] not in top_words:
                stream.pop(idx)
                break
        prompt = _assemble(stream)

    counts = Counter(stream)
    ranked = [w for w, _ in counts.most_common(top_k)]
    assert ranked == top_words, f"Top-k ranking drifted: {ranked} vs {top_words}"
    gold_answer = ", ".join(top_words)
    rendered = _render_user_prompt(tokenizer, prompt)
    return {
        "item_id": item_id,
        "family": "synth_freq",
        "seed": seed,
        "target_tokens": target_tokens,
        "actual_prompt_tokens": len(tokenizer.encode(rendered, add_special_tokens=False)),
        "user_prompt": prompt,
        "rendered_prompt": rendered,
        "gold_answer": gold_answer,
        "gold_words": list(top_words),
        "prompt_sha256": sha256_text(prompt),
    }


def _build_synthetic_vt_example(
    *,
    item_id: str,
    seed: int,
    target_tokens: int,
    num_hops: int,
    tokenizer: Any,
) -> dict[str, Any]:
    rng = random.Random(seed)
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    var_names: list[str] = []
    seen: set[str] = set()
    while len(var_names) < num_hops + 12:
        vn = "".join(rng.choice(letters) for _ in range(4))
        if vn not in seen:
            seen.add(vn)
            var_names.append(vn)

    chain = var_names[: num_hops + 1]
    distractors = var_names[num_hops + 1 :]
    val = rng.randint(10000, 99999)

    assign_lines = [f"VAR {chain[0]} = {val}"]
    for i in range(1, len(chain)):
        assign_lines.append(f"VAR {chain[i]} = VAR {chain[i - 1]}")

    sample_prose = _synthetic_prose_sentence(rng, 0)
    toks_per_line = max(1, len(tokenizer.encode(sample_prose + "\n", add_special_tokens=False)))
    n_filler = max(30, int((target_tokens - 200) / toks_per_line))
    lines = [_synthetic_prose_sentence(rng, i) for i in range(n_filler)]

    # Add distractor variable assignments
    for dv in distractors[:8]:
        dval = rng.randint(10000, 99999)
        if dval == val:
            dval += 1
        lines.insert(rng.randint(0, len(lines)), f"VAR {dv} = {dval}")

    # Insert chain strictly in order at spread positions
    step = max(2, len(lines) // (len(assign_lines) + 1))
    offset = 0
    for idx, aline in enumerate(assign_lines):
        pos = min(len(lines), (idx + 1) * step + offset)
        lines.insert(pos, aline)
        offset += 1

    query = (
        f"Find all variables that are assigned the value {val} (directly or transitively). "
        "Output only the variable names separated by commas in assignment order."
    )

    def _assemble(cur_lines: list[str]) -> str:
        return "Memorize the variable assignments in the text below.\n\n" + "\n".join(cur_lines) + "\n\n" + query

    prompt = _assemble(lines)
    while len(tokenizer.encode(prompt, add_special_tokens=False)) > target_tokens and len(lines) > len(assign_lines) + 10:
        for idx in range(len(lines) - 1, -1, -1):
            if lines[idx] not in assign_lines:
                lines.pop(idx)
                break
        prompt = _assemble(lines)

    gold_answer = ", ".join(chain)
    rendered = _render_user_prompt(tokenizer, prompt)
    return {
        "item_id": item_id,
        "family": "synth_vt",
        "seed": seed,
        "target_tokens": target_tokens,
        "actual_prompt_tokens": len(tokenizer.encode(rendered, add_special_tokens=False)),
        "user_prompt": prompt,
        "rendered_prompt": rendered,
        "gold_answer": gold_answer,
        "gold_vars": list(chain),
        "prompt_sha256": sha256_text(prompt),
    }


def _build_short_instruction_example(*, item_id: str, seed: int, tokenizer: Any) -> dict[str, Any]:
    rng = random.Random(seed)
    topic = rng.choice(_PROSE_TOPICS)
    code = f"CHK-{rng.randint(100, 999)}"
    mode = seed % 4

    if mode == 0:
        prompt = (
            f"Write a JSON object with exactly two keys: \"topic\" and \"code\". "
            f"Set \"topic\" to \"{topic}\" and \"code\" to \"{code}\". Output only valid JSON."
        )
        gold = json.dumps({"topic": topic, "code": code})
    elif mode == 1:
        items = [f"{_rand_synthetic_word(rng)}" for _ in range(3)]
        prompt = (
            f"List these three items as a 3-bullet markdown list using '- ' prefixes and nothing else: "
            f"{items[0]}, {items[1]}, {items[2]}."
        )
        gold = "\n".join(f"- {x}" for x in items)
    elif mode == 2:
        word = _rand_synthetic_word(rng).upper()
        prompt = (
            f"Respond in ALL UPPERCASE with a single sentence of no commas confirming that "
            f"{code} passed inspection and end with the token {word}."
        )
        gold = f"STATUS REPORT {code} PASSED ROUTINE INSPECTION WITH CONFIRMATION {word}."
    else:
        n1, n2 = rng.randint(12, 95), rng.randint(12, 95)
        prompt = f"Compute {n1} + {n2} and reply with only the integer result."
        gold = str(n1 + n2)

    rendered = _render_user_prompt(tokenizer, prompt)
    return {
        "item_id": item_id,
        "family": "short_instruction_replay",
        "seed": seed,
        "target_tokens": 512,
        "actual_prompt_tokens": len(tokenizer.encode(rendered, add_special_tokens=False)),
        "user_prompt": prompt,
        "rendered_prompt": rendered,
        "gold_answer": gold,
        "prompt_sha256": sha256_text(prompt),
    }


def _build_tool_replay_examples(*, base_seed: int, tokenizer: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # 10 short single-turn tool calls using fresh synthetic prompts (disjoint from confirm partition)
    short_items = [
        it
        for it in generate_short_tool_preservation_items(partition="pilot", num_items=40)
        if it.get("expected_tool") is not None and isinstance(it.get("expected_args"), dict)
    ]
    for idx, it in enumerate(short_items[10:20]):
        rendered = tokenizer.apply_chat_template(
            it["messages"],
            tools=it["tools"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        gold = _format_native_tool_call(it["expected_tool"], it["expected_args"])
        rows.append(
            {
                "item_id": f"train_tool_short_{idx:03d}",
                "family": "tool_short_replay",
                "seed": base_seed + idx,
                "target_tokens": 1024,
                "actual_prompt_tokens": len(tokenizer.encode(rendered, add_special_tokens=False)),
                "user_prompt": str(it["messages"][-1]["content"]),
                "rendered_prompt": rendered,
                "gold_answer": gold,
                "prompt_sha256": sha256_text(rendered),
            }
        )

    # 10 fresh 20-turn multi-turn agent histories (~4K tokens, disjoint seed 330950)
    long_items = generate_long_agent_tool_history_items(
        partition="pilot",
        num_items=10,
        num_history_turns=20,
        generator_seed=base_seed + 50,
        id_prefix="phase3_train_tool_hist",
    )
    for idx, it in enumerate(long_items):
        rendered = tokenizer.apply_chat_template(
            it["messages"],
            tools=it["tools"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        gold = _format_native_tool_call(it["expected_tool"], it["expected_args"])
        rows.append(
            {
                "item_id": f"train_tool_hist_{idx:03d}",
                "family": "tool_hist_replay",
                "seed": base_seed + 50 + idx,
                "target_tokens": 4096,
                "actual_prompt_tokens": len(tokenizer.encode(rendered, add_special_tokens=False)),
                "user_prompt": str(it["messages"][-1]["content"]),
                "rendered_prompt": rendered,
                "gold_answer": gold,
                "prompt_sha256": sha256_text(rendered),
            }
        )
    return rows


def build_training_dataset(tokenizer: Any) -> list[dict[str, Any]]:
    """
    Build the exact deterministic 320-example Phase 3 LoRA training dataset
    (seeds 330000-330999).
    """
    rows: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    # 1. 110 Dense UUID/hex competing-key retrieval across 8K (20), 16K (26), 32K (38), 48K (26)
    # High crowding (140-840 competing rows) directly targets LFM3's 32K-128K collapse regime.
    depths = [0.0, 0.1, 0.25, 0.4, 0.5, 0.65, 0.8, 0.9, 1.0]
    uuid_specs = [(8192, 20), (16384, 26), (32768, 38), (49152, 26)]
    c = 0
    for length, count in uuid_specs:
        for i in range(count):
            kind = "uuid" if (i % 5 != 4) else "hex"
            mix_prose = (i % 6 == 5)
            rows.append(
                _build_dense_kv_example(
                    item_id=f"train_dense_uuid_{c:03d}",
                    seed=330000 + c,
                    target_tokens=length,
                    kind=kind,
                    tokenizer=tokenizer,
                    used_ids=used_ids,
                    depth_frac=depths[c % len(depths)],
                    mix_prose=mix_prose,
                )
            )
            c += 1

    # 2. 50 Dense numeric/alphanumeric competing-key retrieval across 8K (12), 16K (14), 32K (16), 48K (8)
    num_specs = [(8192, 12), (16384, 14), (32768, 16), (49152, 8)]
    c = 0
    for length, count in num_specs:
        for i in range(count):
            kind = "numeric" if (i % 2 == 0) else "alnum"
            rows.append(
                _build_dense_kv_example(
                    item_id=f"train_dense_num_{c:03d}",
                    seed=330200 + c,
                    target_tokens=length,
                    kind=kind,
                    tokenizer=tokenizer,
                    used_ids=used_ids,
                    depth_frac=depths[c % len(depths)],
                    mix_prose=(i % 4 == 3),
                )
            )
            c += 1

    # 3. 20 Multi-value & Multi-query retrieval across 8K (6), 16K (8), 32K (6)
    mv_lengths = [8192] * 6 + [16384] * 8 + [32768] * 6
    for i, length in enumerate(mv_lengths):
        mode = "multivalue" if (i % 2 == 0) else "multiquery"
        rows.append(
            _build_multivalue_or_multiquery_example(
                item_id=f"train_dense_multi_{i:03d}",
                seed=330300 + i,
                target_tokens=length,
                mode=mode,
                tokenizer=tokenizer,
                used_ids=used_ids,
            )
        )

    # 4. 48 Synthetic 1-hop (24) & 2-hop (24) QA across 8K (16), 16K (16), 32K (16)
    qa_lengths = [8192] * 16 + [16384] * 16 + [32768] * 16
    for i, length in enumerate(qa_lengths):
        rows.append(
            _build_synthetic_qa_example(
                item_id=f"train_qa_{i:03d}",
                seed=330400 + i,
                target_tokens=length,
                two_hop=(i % 2 == 1),
                tokenizer=tokenizer,
            )
        )

    # 5. 24 Synthetic word-frequency extraction across 8K (8), 16K (8), 32K (8)
    freq_lengths = [8192] * 8 + [16384] * 8 + [32768] * 8
    for i, length in enumerate(freq_lengths):
        rows.append(
            _build_synthetic_freq_example(
                item_id=f"train_freq_{i:03d}",
                seed=330500 + i,
                target_tokens=length,
                tokenizer=tokenizer,
                top_k=3 if (i % 2 == 0) else 5,
            )
        )

    # 6. 24 Synthetic multi-hop variable tracking across 8K (8), 16K (8), 32K (8)
    vt_lengths = [8192] * 8 + [16384] * 8 + [32768] * 8
    for i, length in enumerate(vt_lengths):
        rows.append(
            _build_synthetic_vt_example(
                item_id=f"train_vt_{i:03d}",
                seed=330600 + i,
                target_tokens=length,
                num_hops=2 + (i % 4),
                tokenizer=tokenizer,
            )
        )

    # 7. 24 Short verifiable instruction-following replay
    for i in range(24):
        rows.append(
            _build_short_instruction_example(
                item_id=f"train_short_inst_{i:03d}",
                seed=330700 + i,
                tokenizer=tokenizer,
            )
        )

    # 8. 20 Fresh native LFM3 tool-calling replay (10 short + 10 20-turn histories)
    rows.extend(_build_tool_replay_examples(base_seed=330900, tokenizer=tokenizer))

    assert len(rows) == 320, f"Expected 320 training rows, got {len(rows)}"
    return rows


def build_local_gate_dataset(tokenizer: Any) -> list[dict[str, Any]]:
    """
    Build the exact deterministic 48-pair local M1 Max gate dataset (seeds 331000-331099):
      - 32 fresh 16K dense UUID lookups (balanced across 10%/50%/90% depth, unseen template)
      - 16 fresh 16K controls: 4 numeric lookup, 4 first-row UUID lookup, 4 4-hop VT, 4 top-3 freq
    """
    rows: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    # Unseen template for local gate UUIDs (different from all _KV_LINE_TEMPLATES)
    gate_depths = [0.1, 0.5, 0.9]
    for i in range(32):
        rng = random.Random(331000 + i)
        depth = gate_depths[i % 3]
        n_rows = 280
        pairs: list[tuple[str, str]] = []
        while len(pairs) < n_rows:
            k, v = _rand_uuid(rng), _rand_uuid(rng)
            if k != v and k not in used_ids and v not in used_ids:
                used_ids.add(k)
                used_ids.add(v)
                pairs.append((k, v))
        t_idx = min(n_rows - 1, max(1, int(round(depth * (n_rows - 1)))))
        tk, tv = pairs[t_idx]
        body = "\n".join(f"One of the special magic uuids for {k} is: {v}." for k, v in pairs)
        prompt = (
            "Some special magic uuids are hidden within the following text. Make sure to memorize it. "
            "I will quiz you about the magic uuid afterwards.\n"
            + body
            + f"\nWhat is the special magic uuid for {tk} mentioned in the provided text? "
            f"The special magic uuid for {tk} mentioned in the provided text is"
        )
        rendered = _render_user_prompt(tokenizer, prompt)
        rows.append(
            {
                "item_id": f"gate16k_dense_uuid_{i:03d}",
                "task": "dense_uuid",
                "is_control": False,
                "seed": 331000 + i,
                "actual_prompt_tokens": len(tokenizer.encode(rendered, add_special_tokens=False)),
                "num_rows": n_rows,
                "target_row_index": t_idx,
                "depth_frac": depth,
                "user_prompt": prompt,
                "rendered_prompt": rendered,
                "gold_answer": tv,
                "references": [tv],
                "target_key": tk,
                "prompt_sha256": sha256_text(prompt),
            }
        )

    # 4 numeric key lookup controls
    for i in range(4):
        ex = _build_dense_kv_example(
            item_id=f"gate16k_ctrl_numeric_{i:03d}",
            seed=331040 + i,
            target_tokens=16384,
            kind="numeric",
            tokenizer=tokenizer,
            used_ids=used_ids,
            depth_frac=[0.2, 0.4, 0.6, 0.8][i],
            mix_prose=False,
        )
        ex["task"] = "ctrl_numeric"
        ex["is_control"] = True
        ex["references"] = [ex["gold_answer"]]
        rows.append(ex)

    # 4 first-row UUID target controls
    for i in range(4):
        ex = _build_dense_kv_example(
            item_id=f"gate16k_ctrl_first_row_{i:03d}",
            seed=331050 + i,
            target_tokens=16384,
            kind="uuid",
            tokenizer=tokenizer,
            used_ids=used_ids,
            depth_frac=0.0,
            mix_prose=False,
        )
        ex["task"] = "ctrl_first_row"
        ex["is_control"] = True
        ex["references"] = [ex["gold_answer"]]
        rows.append(ex)

    # 4 4-hop variable tracking controls
    for i in range(4):
        ex = _build_synthetic_vt_example(
            item_id=f"gate16k_ctrl_vt_{i:03d}",
            seed=331060 + i,
            target_tokens=16384,
            num_hops=4,
            tokenizer=tokenizer,
        )
        ex["task"] = "ctrl_vt"
        ex["is_control"] = True
        ex["references"] = list(ex["gold_vars"])
        rows.append(ex)

    # 4 top-3 frequency controls
    for i in range(4):
        ex = _build_synthetic_freq_example(
            item_id=f"gate16k_ctrl_freq_{i:03d}",
            seed=331070 + i,
            target_tokens=16384,
            tokenizer=tokenizer,
            top_k=3,
        )
        ex["task"] = "ctrl_freq"
        ex["is_control"] = True
        ex["references"] = list(ex["gold_words"])
        rows.append(ex)

    assert len(rows) == 48, f"Expected 48 local gate rows, got {len(rows)}"
    return rows


def grade_local_gate_item(item: dict[str, Any], raw_generation: str, *, hit_cap: bool) -> dict[str, Any]:
    """
    Grade a local 16K gate item deterministically.
    - `dense_uuid` and `ctrl_first_row` use untouched frozen `final_answer_correct_v1` (`niah_multikey_3`).
    - `ctrl_numeric` uses untouched frozen `final_answer_correct_v1` (`niah_multikey_2`).
    - `ctrl_vt` and `ctrl_freq` require clean completion (no cap hit, no unclosed think) and exact set match
      of extracted uppercase variable names / lowercase words in the final answer line (after any `</think>`).
    """
    task = str(item["task"])
    if task in ("dense_uuid", "ctrl_first_row"):
        res = score_final_answer_item(
            task="niah_multikey_3",
            raw_generation=raw_generation,
            references=item["references"],
            prompt_text=item["user_prompt"],
            hit_cap=hit_cap,
            thinking_requested=False,
            template_opened_think=False,
        )
        return {
            "correct": int(res["final_answer_correct"]),
            "reason": str(res["reason"]),
            "extracted": res.get("normalized_answer"),
        }
    if task == "ctrl_numeric":
        res = score_final_answer_item(
            task="niah_multikey_2",
            raw_generation=raw_generation,
            references=item["references"],
            prompt_text=item["user_prompt"],
            hit_cap=hit_cap,
            thinking_requested=False,
            template_opened_think=False,
        )
        return {
            "correct": int(res["final_answer_correct"]),
            "reason": str(res["reason"]),
            "extracted": res.get("normalized_answer"),
        }

    if hit_cap:
        return {"correct": 0, "reason": "cap_hit", "extracted": None}
    text = raw_generation.split("</think>")[-1].strip() if "</think>" in raw_generation else raw_generation.strip()
    if "<think>" in text:
        return {"correct": 0, "reason": "unclosed_think", "extracted": None}
    # Take the last non-empty line for final answer extraction
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    tail = lines[-1] if lines else ""
    if ":" in tail:
        tail = tail.split(":")[-1].strip()

    if task == "ctrl_vt":
        found = re.findall(r"\b[A-Z]{4}\b", tail)
        gold = list(item["references"])
        ok = (set(found) == set(gold)) and (len(found) == len(gold))
        return {"correct": int(ok), "reason": "correct" if ok else "vt_mismatch", "extracted": found}

    if task == "ctrl_freq":
        found = [w.lower() for w in re.findall(r"\b[a-z]{5,12}\b", tail.lower())]
        gold = [w.lower() for w in item["references"]]
        ok = (set(found) == set(gold)) and (len(found) == len(gold))
        return {"correct": int(ok), "reason": "correct" if ok else "freq_mismatch", "extracted": found}

    raise ValueError(f"Unknown local gate task: {task}")


def collect_historical_collision_index(repo_root: Path) -> tuple[set[str], set[str]]:
    """Collect prompt SHA256 hashes and UUID strings across prior v1/v2/v3 datasets."""
    prompt_hashes: set[str] = set()
    uuids: set[str] = set()
    scan_roots = [
        repo_root / "data" / "ruler",
        repo_root / "data" / "validation_v2",
        repo_root / "data" / "retrieval_v3",
        repo_root / "data" / "probes",
        repo_root / "data" / "ifeval",
    ]
    for root in scan_roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if p.name.endswith(".jsonl.gz"):
                with gzip.open(p, "rt", encoding="utf-8") as f:
                    for ln in f:
                        if not ln.strip():
                            continue
                        row = json.loads(ln)
                        txt = str(row.get("prompt") or row.get("user_prompt") or "")
                        if txt:
                            prompt_hashes.add(sha256_text(txt))
                            uuids.update(u.lower() for u in UUID_RE.findall(txt))
            elif p.name.endswith(".jsonl") and p.name in (
                "items_manifest.jsonl",
                "prompts.jsonl",
                "input_data.jsonl",
                "requests.jsonl",
            ):
                for ln in p.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    if row.get("prompt_sha256"):
                        prompt_hashes.add(str(row["prompt_sha256"]))
                    txt = str(row.get("prompt") or row.get("user_prompt") or "")
                    if txt:
                        prompt_hashes.add(sha256_text(txt))
                        uuids.update(u.lower() for u in UUID_RE.findall(txt))
    return prompt_hashes, uuids


def audit_phase3_isolation(
    *,
    train_rows: list[dict[str, Any]],
    gate_rows: list[dict[str, Any]],
    historical_prompt_hashes: set[str],
    historical_uuids: set[str],
) -> dict[str, Any]:
    train_hashes = {r["prompt_sha256"] for r in train_rows}
    gate_hashes = {r["prompt_sha256"] for r in gate_rows}
    train_uuids = {u.lower() for r in train_rows for u in UUID_RE.findall(r["user_prompt"])}
    gate_uuids = {u.lower() for r in gate_rows for u in UUID_RE.findall(r["user_prompt"])}

    train_vs_hist_prompts = len(train_hashes & historical_prompt_hashes)
    gate_vs_hist_prompts = len(gate_hashes & historical_prompt_hashes)
    train_vs_gate_prompts = len(train_hashes & gate_hashes)
    train_vs_hist_uuids = len(train_uuids & historical_uuids)
    gate_vs_hist_uuids = len(gate_uuids & historical_uuids)
    train_vs_gate_uuids = len(train_uuids & gate_uuids)
    dup_train_prompts = len(train_rows) - len(train_hashes)
    dup_gate_prompts = len(gate_rows) - len(gate_hashes)

    total_collisions = (
        train_vs_hist_prompts
        + gate_vs_hist_prompts
        + train_vs_gate_prompts
        + train_vs_hist_uuids
        + gate_vs_hist_uuids
        + train_vs_gate_uuids
        + dup_train_prompts
        + dup_gate_prompts
    )
    return {
        "audit_passed": total_collisions == 0,
        "total_collisions": total_collisions,
        "train_count": len(train_rows),
        "gate_count": len(gate_rows),
        "historical_prompt_hashes_checked": len(historical_prompt_hashes),
        "historical_uuids_checked": len(historical_uuids),
        "train_vs_hist_prompt_collisions": train_vs_hist_prompts,
        "gate_vs_hist_prompt_collisions": gate_vs_hist_prompts,
        "train_vs_gate_prompt_collisions": train_vs_gate_prompts,
        "train_vs_hist_uuid_collisions": train_vs_hist_uuids,
        "gate_vs_hist_uuid_collisions": gate_vs_hist_uuids,
        "train_vs_gate_uuid_collisions": train_vs_gate_uuids,
        "duplicate_train_prompts": dup_train_prompts,
        "duplicate_gate_prompts": dup_gate_prompts,
    }


def evaluate_local_gate(
    *,
    dense_net_gain: int,
    control_net_delta: int,
    first_row_losses: int,
    dense_cap_delta: int,
    short_tool_passes_ni: bool,
    short_tool_new_schema_failures: int,
    ifeval_passes_ni: bool,
    long_tool_passes_ni: bool,
) -> dict[str, Any]:
    checks = {
        "dense_gain_ge_8": dense_net_gain >= 8,
        "control_loss_le_1": control_net_delta >= -1,
        "first_row_zero_loss": first_row_losses == 0,
        "dense_caps_no_increase": dense_cap_delta <= 0,
        "short_tool_ni": bool(short_tool_passes_ni) and (short_tool_new_schema_failures == 0),
        "ifeval_ni": bool(ifeval_passes_ni),
        "long_tool_ni": bool(long_tool_passes_ni),
    }
    passed = all(checks.values())
    if passed:
        decision = "PROCEED_TO_128K_HOLDOUT"
    elif not (checks["dense_gain_ge_8"] and checks["control_loss_le_1"] and checks["first_row_zero_loss"] and checks["dense_caps_no_increase"]):
        decision = "STOP_RETAIN_BASELINE_LOCAL_GATE_FAIL"
    else:
        decision = "STOP_RETAIN_BASELINE_PRESERVATION_FAIL"
    return {"decision": decision, "passed": passed, "checks": checks}


def evaluate_phase3_final_decision(
    *,
    integrity_ok: bool,
    fac_macro_diff_pp: float,
    fac_ci_low_pp: float,
    strict_macro_diff_pp: float,
    strict_ci_low_pp: float,
    mk3_net_gain: int,
    worst_task_fac_diff_pp: float,
    all_preservation_guards_passed: bool,
    latency_ratio: float,
    peak_vram_ratio: float,
) -> dict[str, Any]:
    if not integrity_ok:
        return {"decision": "INVALID_OR_INCOMPLETE", "passed": False, "checks": {"integrity_ok": False}}

    checks = {
        "integrity_ok": True,
        "primary_fac_ge_5pp": fac_macro_diff_pp >= 5.0,
        "primary_fac_ci_gt_0": fac_ci_low_pp > 0.0,
        "secondary_strict_ge_3pp": strict_macro_diff_pp >= 3.0,
        "secondary_strict_ci_gt_0": strict_ci_low_pp > 0.0,
        "mk3_rescue_ge_4": mk3_net_gain >= 4,
        "no_catastrophic_task_regression": worst_task_fac_diff_pp > -15.0,
        "preservation_guards_passed": bool(all_preservation_guards_passed),
        "latency_ratio_le_1p05": latency_ratio <= 1.05,
        "peak_vram_ratio_le_1p02": peak_vram_ratio <= 1.02,
    }
    passed = all(checks.values())
    return {
        "decision": "PASS_ADOPT_LORA" if passed else "RETAIN_BASELINE",
        "passed": passed,
        "checks": checks,
    }

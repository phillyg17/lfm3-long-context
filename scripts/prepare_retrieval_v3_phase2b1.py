#!/usr/bin/env python3
"""Prepare fresh, token-matched Phase 2B.1 inputs offline. Never opens a model or a pod."""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.phase1b import _draw_unique_uuid, _verify_response_boundary
from lfm3_lc.phase2b import (
    build_phase2b_span_layout, collect_phase2b_forbidden, load_neutral_filler_token_pool,
)
from lfm3_lc.provenance import sha256_file, sha256_text, write_new_json
from lfm3_lc.retrieval_v3 import HEADER_TEXT, UUID_RE, _question_text, _row_text, derive_group_seed

CORPUS = ROOT / "third_party/RULER/scripts/data/synthetic/json/PaulGrahamEssays.json"
DEFAULT = ROOT / "data/retrieval_v3/phase2b1"
CONDITIONS = ("mid_0", "mid_140", "mid_280", "mid_560", "mid_1118",
              "mid_structured", "far_0", "far_1118")
DEPTHS = {"mid": 556, "far": 108}
SEEDS = {"timing_64k": [322000], "dev_64k": [322100, 322101, 322102, 322103]}


def check_intervals(intervals, size):
    """All intervals in one collection are half-open and must be disjoint."""
    last = 0
    for a, b in sorted(intervals):
        if not (last <= a < b <= size):
            raise ValueError(f"Invalid or overlapping source interval [{a},{b}), previous end {last}, size {size}")
        last = b


def schedule(index):
    # Cross physical order with query order in a four-table cycle.
    first_is_q1 = index % 2 == 0
    questions = ("q1", "q2") if index % 4 < 2 else ("q2", "q1")
    shift = index % len(CONDITIONS)
    order = CONDITIONS[shift:] + CONDITIONS[:shift]
    return first_is_q1, {questions[0]: order, questions[1]: order[::-1]}


def prior_ids():
    hashes, uuids, files = collect_phase2b_forbidden(ROOT)
    for split in SEEDS:
        source = ROOT / "data/retrieval_v3/phase2b" / split / "prompts.jsonl.gz"
        with gzip.open(source, "rt") as f:
            records = list(map(json.loads, f))
        for row in records:
            hashes.add(row["prompt_sha256"])
            uuids.update(u.lower() for u in UUID_RE.findall(row["prompt"]))
        files[str(source.relative_to(ROOT))] = len(records)
    return hashes, uuids, files


def encode(tk, text):
    return tk.encode(text, add_special_tokens=False)


def prose(tk, pool, start, end):
    """Fit a newline-terminated passage strictly inside the allocated source interval."""
    if start < 0 or end > len(pool) or end <= start:
        raise ValueError("Source exhausted")
    n = end - start
    for left in range(4):
        for right in (1, 0, 2, 3, 4):
            raw = tk.decode(pool[start+left:end-right], skip_special_tokens=False)
            for block in (raw.rstrip() + "\n", raw.strip() + "\n", raw.rstrip() + ".\n",
                          raw.rstrip() + " ...\n", raw.rstrip() + " [...]\n"):
                if len(encode(tk, block)) == n and not UUID_RE.search(block):
                    return block, [start+left, end-right]
    raise ValueError(f"No exact match within [{start},{end})")


def matched_targets(tk, rng, used):
    def pair(key):
        found = {}
        for _ in range(1000):
            u = _draw_unique_uuid(rng, used)
            ids = encode(tk, u)
            if key:
                before, after = _question_text(u, variant="A").split(u)
                if encode(tk, before + u + after) != encode(tk, before) + ids + encode(tk, after):
                    continue
            prev = found.get(len(ids))
            if prev and (key or encode(tk, prev)[0] != ids[0]):
                return prev, u
            found[len(ids)] = u
        raise RuntimeError("No suitable matched UUID pair")
    keys, vals = pair(True), pair(False)
    return list(zip(keys, vals))


def structure_row(tk, entry, length):
    """Replace one hex digit in each field with a non-hex letter at equal token cost."""
    def change(identifier, prefix):
        cost = len(encode(tk, prefix + identifier))
        for i, c in enumerate(identifier):
            if c in "abcdef":
                for letter in "ghijklmnopqrstuvwxyz":
                    candidate = identifier[:i] + letter + identifier[i+1:]
                    if len(encode(tk, prefix + candidate)) == cost:
                        return candidate
        raise ValueError("No length-matched non-UUID variant")
    key, value = (change(u, " ") for u in entry)
    row = _row_text(key, value)
    if UUID_RE.search(row) or len(encode(tk, row)) != length:
        raise ValueError("Invalid structured control")
    return row


def make_table(tk, pool, start, index, seed, split, used, hashes):
    rng = random.Random(seed)
    table = f"phase2b1_{split}_t{index:03d}"
    group = table + "_64k"
    targets = matched_targets(tk, rng, used)
    first, order = schedule(index)
    base = targets if first else targets[::-1]
    extra = [(_draw_unique_uuid(rng, used), _draw_unique_uuid(rng, used)) for _ in range(1118)]
    rank = list(range(1118))
    rng.shuffle(rank)
    # Relative rank is fixed as density increases. Target rows never enter this permutation.
    bodies, reservations, ranges = {}, {}, {}
    for depth, slot in DEPTHS.items():
        entries = extra[7:7+slot] + base[:1] + extra[:7] + base[1:] + extra[7+slot:]
        slots = [slot, slot+8] if first else [slot+8, slot]
        lines = [_row_text(k, v) for k, v in entries]
        cuts = [start]
        for line in lines:
            cuts.append(cuts[-1] + len(encode(tk, line)))
        check_intervals([(start, cuts[-1])], len(pool))
        reservations[depth] = [start, cuts[-1]]
        start = cuts[-1]
        ranks = {i: v for i, v in zip((s for s in range(1120) if s not in slots), rank, strict=True)}
        for cond in CONDITIONS:
            if not cond.startswith(depth + "_"):
                continue
            kind = cond.split("_")[1]
            count = 0 if kind == "structured" else int(kind)
            parts, intervals, active = [], [], []
            i = 0
            while i < len(lines):
                if i in slots or ranks[i] < count:
                    parts.append(lines[i])
                    active.append(i)
                    i += 1
                elif kind == "structured":
                    parts.append(structure_row(tk, entries[i], cuts[i+1]-cuts[i]))
                    i += 1
                else:
                    j = i + 1
                    while j < len(lines) and j not in slots and ranks[j] >= count:
                        j += 1
                    block, region = prose(tk, pool, cuts[i], cuts[j])
                    intervals.append(region)
                    parts.append(block)
                    i = j
            check_intervals(intervals, len(pool))
            ranges[cond] = intervals
            body = HEADER_TEXT + "".join(parts)
            if len(UUID_RE.findall(body)) != 2*(count+2):
                raise ValueError(f"Unexpected UUID count in {table}/{cond}")
            bodies[cond] = (body, count, slots, active, entries[active[0]])
    items, prompts, spans = [], [], {}
    for query, conditions in order.items():
        n = int(query[-1])-1
        (key, val), (alt, other) = targets[n], targets[1-n]
        for cond in conditions:
            body, count, slots, active, first_pair = bodies[cond]
            prompt = body + _question_text(key, variant="A")
            digest = sha256_text(prompt)
            if digest in hashes or prompt.count(key) != 2 or prompt.count(val) != 1:
                raise ValueError(f"Collision or incorrect binding for {table}/{cond}/{query}")
            hashes.add(digest)
            rendered = tk.apply_chat_template([{"role":"user","content":prompt}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False)
            for _, value in targets:
                _verify_response_boundary(tk, rendered, value)
            layout = build_phase2b_span_layout(
                tokenizer=tk, rendered_prompt=rendered, requested_key=key, requested_value=val,
                alternate_key=alt, alternate_value=other, first_key=first_pair[0], first_value=first_pair[1])
            spans[cond,query] = layout
            iid = f"{table}_{cond}_{query}"
            # Row indices count UUID bindings only. Slot numbers refer to the underlying dense layout.
            row1, row2 = [active.index(s)+1 for s in slots]
            item = dict(item_id=iid, table_id=table, table_index=index, condition=cond,
                        position_bucket=cond.split("_")[0], background_kind=cond.split("_")[1],
                        n_distractor_uuid_rows=count, n_total_uuid_rows=count+2, n_rows=count+2,
                        n_structured_rows=1118 if cond.endswith("structured") else 0,
                        base_group_id=group, length_label="64k", split=split, task="niah_multikey_3",
                        query_tag=query, query_order=list(order), condition_order=conditions,
                        candidate_score_order=["v1","v2"] if (index+n+CONDITIONS.index(cond))%2==0 else ["v2","v1"],
                        pair1_first_in_body=first, generator_seed=seed, sampling_seed=derive_group_seed(group,42),
                        pair1_row_1based=row1, pair2_row_1based=row2, target_slot_1based=slots[n]+1,
                        target_row_1based=(row1,row2)[n], requested_row_1based=(row1,row2)[n],
                        alternate_row_1based=(row1,row2)[1-n], first_row_1based=1,
                        current_first_key=first_pair[0], current_first_value=first_pair[1],
                        key1=targets[0][0], key2=targets[1][0], value1=targets[0][1], value2=targets[1][1],
                        target_key=key, references=[val], alternate_key=alt, alternate_value=other,
                        key_token_len=len(encode(tk,key)), value_token_len=len(encode(tk,val)),
                        value1_token_ids=encode(tk,targets[0][1]), value2_token_ids=encode(tk,targets[1][1]),
                        first_distinguishing_token_idx=0, body_sha256=sha256_text(body),
                        prompt_sha256=digest, rendered_sha256=sha256_text(rendered), spans=layout)
            items.append(item)
            prompts.append(dict(item_id=iid, prompt_sha256=digest, prompt=prompt))
    check_spans(spans)
    return items, prompts, dict(table=table, reserved=reservations, used=ranges), start


def check_spans(spans):
    for cond in CONDITIONS:
        depth = cond.split("_")[0]
        for q in ("q1","q2"):
            here = spans[cond,q]
            ref = spans[depth+"_1118",q]
            for field in ("input_tokens","distance_requested_to_query_tokens","distance_alternate_to_query_tokens"):
                if abs(here[field]-ref[field]) > 1:
                    raise ValueError(f"Span mismatch {cond}/{q}/{field}: {here[field]} vs {ref[field]}")
            for field in ("input_tokens","query_key_span","last_question_pos","last_prompt_pos"):
                if here[field] != spans[cond,"q1"][field]:
                    raise ValueError(f"Paired query mismatch {cond}/{field}")


def prepare(output):
    from transformers import AutoTokenizer
    if output.exists():
        raise FileExistsError(output)
    tk = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True)
    pool = load_neutral_filler_token_pool(CORPUS, tk)
    hashes, used, files = prior_ids()
    audit = dict(source_sha256=sha256_file(CORPUS), generator_sha256=sha256_file(Path(__file__)),
                 pool_tokens=len(pool), prior_files=files,
                 prior_prompts=len(hashes), prior_uuids=len(used), allocations=[], outputs={})
    start = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        for split, seeds in SEEDS.items():
            dest = Path(tmp)/split
            dest.mkdir()
            items, prompts = [], []
            for idx, seed in enumerate(seeds):
                a,b,rec,start = make_table(tk,pool,start,idx,seed,split,used,hashes)
                items.extend(a)
                prompts.extend(b)
                audit["allocations"].append(rec)
                print(split,seed,start,flush=True)
            for name, records in [("items_manifest.jsonl",items),("prompts.jsonl.gz",prompts)]:
                data = "".join(json.dumps(z,sort_keys=True)+"\n" for z in records).encode()
                (dest/name).write_bytes(gzip.compress(data,mtime=0) if name.endswith(".gz") else data)
                audit["outputs"][f"{split}/{name}"] = sha256_file(dest/name)
            write_new_json(dest/"dataset_meta.json", {
                "schema_version": "retrieval_v3_phase2b1_v1",
                "split": split, "total_items": len(items), "seeds": seeds,
                "conditions": list(CONDITIONS),
                "items_manifest_sha256": sha256_file(dest/"items_manifest.jsonl"),
                "prompts_gz_sha256": sha256_file(dest/"prompts.jsonl.gz"),
            })
            audit["outputs"][f"{split}/dataset_meta.json"] = sha256_file(dest/"dataset_meta.json")
        check_intervals([region for rec in audit["allocations"] for region in rec["reserved"].values()],len(pool))
        write_new_json(Path(tmp)/"allocation_audit.json",audit)
        Path(tmp).rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    prepare(parser.parse_args().out)

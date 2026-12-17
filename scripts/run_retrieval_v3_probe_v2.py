"""Phase 1 supplement. Compare only UUID tokens and separate row position from identity.

The pinned probe stays byte-identical. Load its streaming hook in an isolated
module so only this process's measurement callback changes. All behavior runs
and their source bindings remain independent of this script.
"""
from __future__ import annotations

import argparse
import csv
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lfm3_lc.mechanistic import chunked_prefill_with_cache
from lfm3_lc.provenance import (
    checkpoint_manifest_hashes, execution_identity, sha256_file, sha256_json, write_new_json,
)
from lfm3_lc.retrieval_v3 import (
    HEADER_TEXT, UUID_RE, FROZEN_LAYER14_HEADS, _question_text, _row_text, load_phase1_dataset,
)
from lfm3_lc.runner import GLOBAL_LAYERS, Lfm3LocalRunner

ORIGINAL = Path(__file__).with_name("run_retrieval_v3_probe.py")
PROTOCOL = ROOT / "protocols/retrieval_v3_phase1_20261215.md"
ADDENDUM = ROOT / "protocols/retrieval_v3_phase1_probe_v2.md"
DATA = ROOT / "data/retrieval_v3"
MODEL = ROOT / "models/LFM3-1.7B"
SCHEMA = "retrieval_v3_phase1_probe_v2"
FIELDS = ("key", "value")


def uuid_layout(tokenizer, rendered, item, row75):
    """Map UUID character offsets to half-open token intervals on the rendered prompt."""
    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    starts, ends = zip(*offsets)
    spans = item["spans"]
    if len(offsets) != spans["input_tokens"] or any(x > y for x, y in zip(ends, starts[1:])):
        raise ValueError("Unexpected token count or non-monotonic offsets")

    def interval(a, b):
        lo, hi = bisect_right(ends, a), bisect_left(starts, b)
        # LFM3 may attach the preceding space to the first hex character.
        # Never accept a token carrying any additional non-whitespace text.
        if (lo >= hi or starts[lo] > a or ends[hi - 1] < b
                or rendered[starts[lo]:a].strip() or rendered[b:ends[hi - 1]].strip()
                or any(x < y for x, y in zip(ends[lo:hi-1], starts[lo+1:hi]))):
            raise ValueError(f"Cannot isolate UUID at character {a}")
        return [lo, hi]

    n = item["n_rows"]
    start = rendered.index(HEADER_TEXT) + len(HEADER_TEXT)
    query = _question_text(item["target_key"], variant=item["variant"])
    stop = rendered.index(query, start)
    matches = list(UUID_RE.finditer(rendered, start, stop))
    ids = [m.group() for m in matches]
    if len(ids) != 2*n or len(set(ids)) != len(ids):
        raise ValueError("UUIDs must be unique with exactly two per body row")
    rows = list(zip(ids[::2], ids[1::2]))
    if "".join(_row_text(*pair) for pair in rows) != rendered[start:stop]:
        raise ValueError("Unrecognized body layout")
    target = item["target_row_1based"]
    original_first = rows.index((item["orig_row1_key"], item["orig_row1_value"])) + 1
    original_75 = rows.index((item["orig_row75_key"], item["orig_row75_value"])) + 1
    if (len({1, row75, target}) != 3 or not 1 < row75 <= n
            or rows[target-1] != (item["target_key"], item["references"][0])
            or rows[0] != (item["current_first_key"], item["current_first_value"])
            or rows[row75-1] != (item["current_row75_key"], item["current_row75_value"])
            or original_75 != item["swap75_current_row_1based"]):
        raise ValueError("Invalid row metadata")
    if item["variant"] in ("A", "B"):
        expected = (1, row75) if item["variant"] == "A" else (row75, 1)
        if (original_first, original_75) != expected:
            raise ValueError("A/B identity mismatch")

    by_row = []
    for i in range(n):
        by_row.append([interval(*matches[2*i+j].span()) for j in (0, 1)])
    for name, index in (("first", 1), ("target", target), ("swap75", original_75)):
        for j, field in enumerate(FIELDS):
            if by_row[index-1][j] != spans[f"{name}_{field}_span"]:
                raise ValueError(f"Token span mismatch for {name} {field}")
    question_mark = rendered.index("?", stop)
    if (bisect_right(ends, question_mark) != spans["last_question_pos"]
            or spans["last_prompt_pos"] != len(offsets)-1):
        raise ValueError("Capture position mismatch")
    return {
        "rows": by_row, "question_start": bisect_right(ends, stop),
        "landmarks": {"first": 1, "position75": row75, "target": target,
                      "original_first": original_first, "original75": original_75},
    }


def token_pools(layout, length):
    # Labels are positive for keys and negative for values. Zero excludes
    # template text, special tokens, question, assistant prefix and header.
    labels = np.zeros(length, dtype=np.int32)
    for row, fields in enumerate(layout["rows"], 1):
        for (lo, hi), sign in zip(fields, (1, -1), strict=True):
            if not 0 <= lo < hi <= layout["question_start"] <= length or labels[lo:hi].any():
                raise ValueError("Empty, overlapping, noncausal or non-body UUID span")
            labels[lo:hi] = sign * row
    target = layout["landmarks"]["target"]
    masks = {"key": labels > 0, "value": labels < 0, "any": labels != 0}
    pools = {}
    for name, mask in masks.items():
        gold = np.flatnonzero(mask & (np.abs(labels) == target))
        other = np.flatnonzero(mask & (np.abs(labels) != target))
        if not len(gold) or not len(other):
            raise ValueError(f"Missing {name} evidence or competitor")
        pools[name] = (gold, other)
    return labels, pools


def measure_uuid(logits_total, logits_rot, logits_nope, layout):
    """Rank within each pool, retain the original full causal softmax denominator."""
    a, rot, nope = (x.detach().float().cpu().numpy() for x in
                    (logits_total, logits_rot, logits_nope))
    if (a.ndim != 2 or rot.shape != a.shape or nope.shape != a.shape
            or not np.isfinite(a).all() or not np.allclose(rot + nope, a, atol=1e-5)):
        raise ValueError("Inconsistent attention decomposition")
    labels, pools = token_pools(layout, a.shape[1])
    probs = np.exp(a - a.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    result = []
    for h, scores in enumerate(a):
        def peak(idx):
            return int(idx[np.argmax(scores[idx])])

        def describe(pos):
            return {"pos": pos, "row": abs(int(labels[pos])),
                    "field": "key" if labels[pos] > 0 else "value",
                    "logit": float(scores[pos]), "mass": float(probs[h, pos])}

        def margin(i, j):
            return {name: float(x[h, i]) - float(x[h, j]) for name, x in
                    (("total", a), ("rot", rot), ("nope", nope))}

        comparisons = {}
        for name, (gold, other) in pools.items():
            i, j = peak(gold), peak(other)
            comparisons[name] = {
                "target": describe(i), "competitor": describe(j),
                "margin": margin(i, j),
                "target_rank": 1 + int(np.count_nonzero(scores[other] > scores[i])),
                "target_mass": float(probs[h, gold].sum()),
                "competitor_pool_mass": float(probs[h, other].sum()),
            }
        landmarks = {}
        for name, row in layout["landmarks"].items():
            record = {"row": row}
            for field, (lo, hi) in zip(FIELDS, layout["rows"][row-1]):
                pos = lo + int(np.argmax(scores[lo:hi]))
                i = comparisons[field]["target"]["pos"]
                record[field] = {
                    "pos": pos, "mass": float(probs[h, lo:hi].sum()),
                    "rank": 1 + int(np.count_nonzero(scores[labels * (1 if field == "key" else -1) > 0] > scores[pos])),
                    "target_minus_peak": margin(i, pos),
                }
            landmarks[name] = record
        result.append({"comparisons": comparisons, "landmarks": landmarks})
    return result


def load_hook():
    """Reuse the pinned implementation without modifying its source or other imports."""
    if (sha256_file(ORIGINAL) != "44543206d6e46205153be64c5bfee98a2644a9b9c262d99a6bebbf8147849c16"
            or sha256_file(PROTOCOL) != "6934d1560b9446d55bec94962444a1c291eedfcb458923a7d03640a467d468a0"):
        raise ValueError("Original protocol or hook changed")
    spec = importlib.util.spec_from_file_location("_phase1_isolated", ORIGINAL)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    legacy = hook.summarize_phase1_query_row

    def measure(**kwargs):
        # Keep the original diagnostic alongside the corrected pools.
        # Only the selected two H x K rows are copied to the CPU.
        cpu = {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in kwargs.items()}
        base = legacy(**cpu)
        corrected = measure_uuid(cpu["logits_total"], cpu["logits_rot"], cpu["logits_nope"],
                                 cpu["spans"]["uuid_layout"])
        return [{"head": old["head"], "legacy": old, "uuid": new}
                for old, new in zip(base, corrected, strict=True)]

    hook.summarize_phase1_query_row = measure
    return hook


def prepare(tokenizer, dataset, groups, variants):
    items, prompts, meta = load_phase1_dataset(dataset)
    selected = []
    seen = set()
    for item in items:
        key = (item["group_index"], item["variant"])
        if key[0] >= groups or key[1] not in variants:
            continue
        if key in seen or sorted(item["arm_order"]) != ["baseline", "scaled"]:
            raise ValueError("Duplicate trial or bad arm order")
        seen.add(key)
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompts[item["item_id"]]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        layout = uuid_layout(tokenizer, rendered, item, meta["landmark_rows_1based"]["idx_75"])
        token_pools(layout, item["spans"]["last_question_pos"] + 1)
        selected.append((item, rendered, dict(item["spans"], uuid_layout=layout)))
    if seen != {(i, v) for i in range(groups) for v in variants}:
        raise ValueError("Incomplete group/variant grid")
    return selected, meta


def audit():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    result = {"schema": SCHEMA, "script_sha256": sha256_file(Path(__file__)), "splits": {}}
    for split, groups, variants in (("phase1_pilot_16k", 1, "AB"), ("phase1_local_16k", 16, "ABCDEF"),
                                    ("phase1_l4_128k", 8, "ABF")):
        trials, meta = prepare(tokenizer, DATA / split, groups, variants)
        layouts = {it["item_id"]: spans["uuid_layout"] for it, _, spans in trials}
        offsets = {}
        for variant in variants:
            starts = {(it["group_index"], it["variant"]): spans["target_key_span"][0]
                      for it, _, spans in trials}
            offsets[variant] = [starts[i, variant] - starts[i, "A"] for i in range(groups)]
        result["splits"][split] = {
            "n_prompts": len(trials), "n_rows_each": meta["n_rows"],
            "manifest_sha256": meta["items_manifest_sha256"], "layout_sha256": sha256_json(layouts),
            "target_key_shift_tokens_vs_A": offsets,
            "variant_B": next(l["landmarks"] for k, l in layouts.items() if k.endswith("_B")),
        }
        if split == "phase1_pilot_16k":
            pilot = ROOT / "results/retrieval_v3/phase1_pilot_16k/probe_attempt01/probe_records.jsonl"
            counts = Counter()
            for line in pilot.read_text().splitlines():
                rec = json.loads(line)
                layout = layouts[rec["item_id"]]
                labels, _ = token_pools(layout, rec["input_tokens"])
                for head in rec["telemetry_by_role"]["last_question_pos"]["14"]:
                    if head["head"] in FROZEN_LAYER14_HEADS:
                        pos = head["strongest_competitor_pos"]
                        counts["uuid" if labels[pos] else
                               "question" if pos >= layout["question_start"] else "template"] += 1
            result["original_pilot"] = {"sha256": sha256_file(pilot), "competitor_classes": dict(counts)}
    return result


def write_head_summary(records, trials):
    """Reduce only the six frozen layer-14 heads, separately for each pass and role."""
    expected = {(it["item_id"], arm) for it, _, _ in trials for arm in it["arm_order"]}
    out = records.with_name("layer14_medians.csv")
    with records.open() as source, out.open("x", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(["item_id", "arm", "role", "legacy_margin", "uuid_margin",
                         "key_margin", "value_margin", "first_value_mass", "position75_value_mass"])
        for line in source:
            rec = json.loads(line)
            pair = (rec["item_id"], rec["arm"])
            if pair not in expected:
                raise ValueError("Unknown or duplicate probe pass")
            expected.remove(pair)
            roles = rec["telemetry_by_role"]
            if set(roles) != {"last_question_pos", "first_answer_pred_pos"}:
                raise ValueError("Missing capture position")
            for role, layers in roles.items():
                if set(layers) != set(map(str, GLOBAL_LAYERS)) or any(
                        [r["head"] for r in heads] != list(range(16)) for heads in layers.values()):
                    raise ValueError("Invalid layer or head coverage")
                vectors = []
                for h in FROZEN_LAYER14_HEADS:
                    row = layers["14"][h]
                    comp = row["uuid"]["comparisons"]
                    marks = row["uuid"]["landmarks"]
                    vectors.append([row["legacy"]["margin_target_vs_strongest_comp"]["total"],
                                    *(comp[k]["margin"]["total"] for k in ("any", "key", "value")),
                                    marks["first"]["value"]["mass"],
                                    marks["position75"]["value"]["mass"]])
                writer.writerow([*pair, role, *np.median(vectors, axis=0)])
        if expected:
            raise ValueError("Missing probe passes")
    return out


@torch.no_grad()
def run_stage(hook, runner, dataset, groups, destination):
    trials, meta = prepare(runner.tokenizer, dataset, groups, "AB")
    destination.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()
    _, first, first_spans = trials[0]
    parity = {arm: hook.verify_probe_logit_parity(runner, first, first_spans, logit_scale_c=c)
              for arm, c in (("baseline", 0.0), ("scaled", 0.10))}
    if not all(v["passed"] for v in parity.values()):
        raise RuntimeError(f"Probe changed model output: {parity}")
    binding = {
        "schema_version": SCHEMA, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_fingerprint": hook.EXPECTED_FP, "dtype": str(runner.dtype),
        "attn_implementation": "sdpa", "prefill_chunk": 4096,
        "dataset_items_manifest_sha256": meta["items_manifest_sha256"],
        "dataset_prompts_gz_sha256": meta["prompts_gz_sha256"],
        "selected_item_ids": [it["item_id"] for it, _, _ in trials],
        "frozen_layer14_heads": list(FROZEN_LAYER14_HEADS),
        "protocol_sha256": sha256_file(PROTOCOL), "addendum_sha256": sha256_file(ADDENDUM),
        "original_hook_sha256": sha256_file(ORIGINAL),
        "execution_identity": execution_identity(ROOT, Path(__file__).resolve(), str(runner.device)),
    }
    fingerprint = sha256_json(binding)
    write_new_json(destination / "probe_manifest.json",
                   {"binding": binding, "binding_sha256": fingerprint, "logit_parity": parity})
    records = destination / "probe_records.jsonl"
    count = 0
    with records.open("x", encoding="utf-8") as stream:
        for item, rendered, spans in trials:
            ids = runner.tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids
            if ids.shape[1] != spans["input_tokens"]:
                raise ValueError("Input length changed")
            ids = ids.to(runner.device)
            roles = {"last_question_pos": spans["last_question_pos"],
                     "first_answer_pred_pos": spans["last_prompt_pos"]}
            for arm in item["arm_order"]:
                c = 0.10 if arm == "scaled" else 0.0
                start = time.monotonic()
                with hook.phase1_streaming_probe_context(
                        runner.model, capture_positions=list(roles.values()),
                        spans=spans, logit_scale_c=c) as state:
                    cache, logits = chunked_prefill_with_cache(runner.model, ids, prefill_chunk_size=4096)
                    top1 = int(logits[0].argmax())
                    del cache, logits
                by_role = {role: {str(layer): state["telemetry"][layer, pos] for layer in GLOBAL_LAYERS}
                           for role, pos in roles.items()}
                record = {k: item[k] for k in ("item_id", "base_group_id", "group_index", "variant", "prompt_sha256")}
                record.update(arm=arm, logit_scale_c=c, input_tokens=ids.shape[1], **roles,
                              first_pred_top1_token_id=top1, binding_sha256=fingerprint,
                              probe_seconds=round(time.monotonic() - start, 3),
                              layout_sha256=sha256_json(spans["uuid_layout"]),
                              telemetry_by_role=by_role)
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                count += 1
                print(f"[{dataset.name}] {count}/{2*len(trials)} probe passes saved", flush=True)
    if count != 4 * groups:
        raise ValueError("Incomplete probe run")
    medians = write_head_summary(records, trials)
    write_new_json(destination / "probe_summary.json", {
        "schema_version": SCHEMA, "n_passes": count, "logit_parity": parity,
        "total_seconds": round(time.monotonic() - t0, 2), "binding_sha256": fingerprint,
        "records_sha256": sha256_file(records), "medians_sha256": sha256_file(medians),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true", help="Tokenize saved prompts without running the model")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/retrieval_v3/phase1_probe_v2")
    parser.add_argument("--groups", type=int, default=6, choices=range(6, 17),
                        help="First six groups by default. Use additional groups only per protocol.")
    args = parser.parse_args()
    hook = load_hook()
    if args.audit_only:
        print(json.dumps(audit(), indent=2))
        return
    if not torch.backends.mps.is_available():
        raise RuntimeError("The locked local study requires MPS. Use --audit-only for the CPU span audit.")
    if checkpoint_manifest_hashes(MODEL)["checkpoint_fingerprint"] != hook.EXPECTED_FP:
        raise ValueError("Wrong checkpoint")
    if not ADDENDUM.is_file() or sha256_file(Path(__file__)) not in ADDENDUM.read_text():
        raise ValueError("Probe source does not match addendum")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    runner = Lfm3LocalRunner(MODEL, device="mps", dtype=torch.bfloat16, attn_implementation="sdpa")
    run_stage(hook, runner, DATA / "phase1_pilot_16k", 1, args.out_dir / "pilot")
    run_stage(hook, runner, DATA / "phase1_local_16k", args.groups, args.out_dir / "local")


if __name__ == "__main__":
    main()


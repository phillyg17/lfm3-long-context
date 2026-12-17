"""Rebuild the post-hoc UUID position audit using saved v2 outputs only.

Print CSV to stdout. This does not change scores or resolve ambiguous generations.
"""
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
TASK = "niah_multikey_3"
UUID = r"[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}"
PAIR = re.compile(rf"One of the special magic uuids for ({UUID}) is: ({UUID})\.")
QUERY = re.compile(rf"What is the special magic uuid for ({UUID}) mentioned in the provided text\?")


def index(lines):
    records = {}
    for line in lines:
        row = json.loads(line)
        key = row["item_id"]
        if key in records:
            raise ValueError(f"Duplicate {key}")
        records[key] = row
    return records


def load(path):
    with path.open() as lines:
        return index(lines)


def classify(prompt, row):
    pairs = PAIR.findall(prompt)
    queries = QUERY.findall(prompt)
    keys, values = zip(*pairs)
    if (len(queries) != 1 or len(set(keys + values)) != 2 * len(keys)
            or len(pairs) != prompt.count("One of the special magic uuids for ")):
        raise ValueError(f"Unexpected prompt structure for {row['item_id']}")
    target = keys.index(queries[0])
    if row["references"] != [values[target]]:
        raise ValueError(f"Bad binding for {row['item_id']}")
    kind, position = "", ""
    if row["reason"] == "wrong_uuid":
        answer = row["normalized_answer"]
        if not isinstance(answer, str) or not re.fullmatch(UUID, answer) or answer == values[target]:
            raise ValueError(f"Unexpected extraction for {row['item_id']}")
        if answer in values:
            position = values.index(answer) + 1
            kind = "first_value" if position == 1 else "other_value"
        elif answer in keys:
            position = keys.index(answer) + 1
            kind = "query_key" if answer == queries[0] else "other_key"
        else:
            kind = "unmatched"
    return len(pairs), target + 1, kind, position


def audit(cohort, folder, n, writer):
    root = ROOT / "results/validation_v2" / folder / "merged_cap4096"
    data = ROOT / "data/validation_v2" / f"v2_{cohort}_128k"
    with gzip.open(data / "prompts.jsonl.gz", "rt") as lines:
        prompts = index(lines)
    arms = {}
    for arm in ("baseline", "scaled"):
        responses = load(root / arm / "raw/responses.jsonl")
        scored = load(root / arm / "final_answer_scored.jsonl")
        if len(prompts) != n or prompts.keys() != responses.keys() or prompts.keys() != scored.keys():
            raise ValueError(f"Incomplete {cohort} {arm}")
        arms[arm] = responses
        counts = Counter()
        for key, row in sorted(scored.items()):
            raw = responses[key]
            if row["task"] != TASK:
                continue
            prompt = prompts[key]["prompt"]
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            if any(r["prompt_sha256"] != digest for r in (prompts[key], row, raw)):
                raise ValueError(f"Prompt mismatch for {key}")
            size, target, kind, position = classify(prompt, row)
            counts[kind or row["reason"]] += 1
            writer.writerow([cohort, arm, key, size, target, row["reason"], kind, position,
                             row["final_answer_correct"], int(raw["hit_cap"]), raw["total_seconds"]])
        print(cohort, arm, dict(counts), file=sys.stderr)
    if cohort == "screen":
        base, scaled = arms.values()
        print("Paired cap hits", sum(base[i]["hit_cap"] and scaled[i]["hit_cap"] for i in base),
              file=sys.stderr)
        for dense in (True, False):
            ids = [i for i, row in base.items() if (row["task"] == TASK) == dense]
            print("UUID" if dense else "Other", len(ids),
                  *(round(mean(rows[i]["total_seconds"] for i in ids), 2) for rows in (base, scaled)),
                  file=sys.stderr)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["cohort", "arm", "item_id", "n_pairs_in_prompt", "target_row", "scorer_reason",
                     "wrong_uuid_source", "source_row", "final_answer_correct", "hit_cap", "seconds"])
    audit("screen", "modal_screen_13x20", 260, writer)
    audit("cap_dev", "modal_cap_dev", 70, writer)

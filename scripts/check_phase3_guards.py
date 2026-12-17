"""Regrade the archived MPS responses and export paired scores without prompt text."""
import argparse
import csv
import json
from pathlib import Path

from langdetect import DetectorFactory

from run_phase3_local_guards import (
    ROOT, ADAPTER_SHA, CONFIG_SHA, LONG_TOOL_GENERATION,
    _load_jsonl, _load_jsonl_gz, _long_baseline, _long_grade, _long_seed, _tango_pair_summary,
    generate_long_agent_tool_history_items, generate_short_tool_preservation_items,
    grade_ifeval_strict_prompt, grade_local_gate_item, sha256_file,
)
from lfm3_lc.provenance import sha256_json

RESULTS = ROOT / "results/phase3_lora"
LOCAL = RESULTS / "local_guards"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def indexed(rows, n):
    items = {r["item_id"]: r for r in rows}
    require(len(items) == len(rows) == n, f"Expected {n} distinct items")
    return items


def paired_local(name, n):
    rows = _load_jsonl(LOCAL / f"{name}_responses.jsonl")
    require(len(rows) == 2 * n, f"Incorrect row count for {name}")
    return tuple(indexed([r for r in rows if r["arm"] == a], n) for a in ("baseline", "lora"))


def load_matched(folder):
    items = generate_long_agent_tool_history_items(
        partition="confirm", num_items=200, num_history_turns=90,
        generator_seed=20261215, id_prefix="agent_hist_v2",
    )
    baseline, hashes = _long_baseline(items)
    meta = json.loads((folder / "long_tool_manifest.json").read_text())
    info = json.loads((folder / "long_tool_summary.json").read_text())
    require(meta["baseline_files"] == hashes and meta["generation"] == LONG_TOOL_GENERATION
            and meta["adapter"] == ADAPTER_SHA and meta["config"] == CONFIG_SHA
            and meta["runner_sha256"] == sha256_file(ROOT / "scripts/run_phase3_local_guards.py")
            and info["binding"] == sha256_json(meta), "Long-tool run identity mismatch")
    require(info["adapter_off_token_hashes"] == {
        it["item_id"]: sha256_json(baseline[it["item_id"]]["generated_token_ids"])
        for it in items[:3] + items[100:103]
    }, "Adapter-off parity evidence mismatch")
    path = folder / "long_tool_lora_responses.jsonl"
    require(sha256_file(path) == info["response_sha256"], "Matched response file changed")
    candidate = indexed(_load_jsonl(path), 200)
    for iid, r in candidate.items():
        require(r["binding"] == info["binding"] and r["seed"] == _long_seed(iid)
                and r["input_tokens"] == baseline[iid]["input_tokens"]
                and r["prompt_sha256"] == baseline[iid]["prompt_sha256"]
                and r["output_tokens"] == len(r["generated_token_ids"]), f"Identity mismatch {iid}")
    return items, baseline, candidate


def export(output, matched):
    DetectorFactory.seed = 0
    scores = []

    def check(name, items, arms, grade, recorded, folder=LOCAL):
        base, cand = arms
        require(set(base) == set(cand) == set(indexed(items, len(items))), name)
        maps = [{}, {}]
        for it in items:
            iid = it["item_id"]
            for j, row in enumerate((base[iid], cand[iid])):
                score = grade(it, row)
                require(score in (0, 1), iid)
                if recorded in row:
                    require(row[recorded] == score, f"Grade drift for {iid}")
                maps[j][iid] = int(score)
            scores.append([name, iid, it["task"] if name == "gate16k" else name,
                           maps[0][iid], maps[1][iid], base[iid]["output_tokens"], cand[iid]["output_tokens"],
                           int(base[iid]["hit_cap"]), int(cand[iid]["hit_cap"])])
        saved = json.loads((folder / f"{name}_summary.json").read_text())
        if name != "gate16k":
            result = _tango_pair_summary(*maps, margin=.02)
            require(all(saved[k] == v for k, v in result.items()), f"Summary drift for {name}")
            passes = result["tango"]["non_inferiority"]["passes_non_inferiority"]
            if name == "short_tool":
                passes = passes and not (saved["new_schema_failures"] or saved["new_tool_name_failures"])
            require(passes == saved["passes_guard"], f"Pass flag drift for {name}")
        print(name, len(items), *(sum(m.values()) for m in maps))

    gate = _load_jsonl_gz(ROOT / "data/phase3_lora/local_gate_16k/gate.jsonl.gz")
    check("gate16k", gate, paired_local("gate16k", 48),
          lambda it, r: grade_local_gate_item(it, r["raw_generation"], hit_cap=r["hit_cap"])["correct"],
          "correct")
    short = generate_short_tool_preservation_items(partition="confirm", num_items=140)
    check("short_tool", short, paired_local("short_tool", 140),
          lambda it, r: _long_grade(it, r)["passed"], "strict_pass")
    items = [dict(r, item_id=f"ifeval_{r['key']:06d}") for r in _load_jsonl(ROOT / "data/ifeval/input_data.jsonl")]
    cached = indexed(_load_jsonl(ROOT / "results/confirm/ifeval_baseline_mps_v1/raw/responses.jsonl"), 541)
    require(max(r["input_tokens"] for r in cached.values()) < 4096, "Check IFEval chunking")
    responses = indexed(_load_jsonl(LOCAL / "ifeval_lora_responses.jsonl"), 541)
    check("ifeval", items, (cached, responses), lambda it, r: grade_ifeval_strict_prompt(
        r["raw_generation"], instruction_id_list=it["instruction_id_list"], kwargs_list=it["kwargs"],
        thinking_requested=False, template_opened_think=False, hit_cap=r["hit_cap"])["passed"],
        "strict_prompt_pass")
    items, base, cand = load_matched(matched)
    check("long_tool", items, (base, cand), lambda it, r: _long_grade(it, r)["passed"],
          "strict_executable_pass", matched)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["suite", "item_id", "task", "base_pass", "lora_pass", "base_tokens",
                         "lora_tokens", "base_cap", "lora_cap"])
        writer.writerows(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-dir", type=Path, default=RESULTS / "matched_guards")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.out, args.matched_dir)

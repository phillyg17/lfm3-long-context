"""
Local M1 Max ($0) Phase 3 LoRA gate and preservation guard runner.

Supports four resumable suites:
  - `gate16k`:    48 fresh 16K pairs (32 dense UUID + 16 controls), paired Adapter OFF vs ON
  - `short_tool`: 140 native LFM3 short executable tool calls (confirm), paired Adapter OFF vs ON
  - `ifeval`:     541 Google IFEval prompts, project verifier (verifies 5-item OFF parity vs saved baseline, runs ON)
  - `long_tool`:  200 fresh 90-turn ~16.9K tool histories (requires 6-item OFF parity vs Mac-4 baseline, runs ON)

All scoring reuses untouched frozen graders (`final_answer_scorer.py`, `ifeval_eval.py`, `tool_eval.py`)
and Tango (1998) one-sided 95% non-inferiority bounds (`stats.py`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.ifeval_eval import grade_ifeval_strict_prompt  # noqa: E402
from lfm3_lc.lora import PINNED_LFM3_FINGERPRINT, load_lora_adapter, set_lora_enabled  # noqa: E402
from lfm3_lc.phase3_lora import grade_local_gate_item  # noqa: E402
from lfm3_lc.provenance import checkpoint_manifest_hashes, sha256_file, sha256_text  # noqa: E402
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402
from lfm3_lc.stats import exact_mcnemar_pvalue, tango_paired_score_ci  # noqa: E402
from lfm3_lc.tool_eval import (  # noqa: E402
    generate_long_agent_tool_history_items,
    generate_short_tool_preservation_items,
    validate_and_grade_tool_response,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _tango_pair_summary(base_map: dict[str, int], cand_map: dict[str, int], *, margin: float = 0.02) -> dict[str, Any]:
    keys = sorted(set(base_map.keys()) & set(cand_map.keys()))
    if len(keys) != len(base_map) or len(keys) != len(cand_map):
        raise ValueError(f"Key mismatch: base={len(base_map)}, cand={len(cand_map)}, overlap={len(keys)}")
    n = len(keys)
    both_1 = sum(1 for k in keys if base_map[k] == 1 and cand_map[k] == 1)
    both_0 = sum(1 for k in keys if base_map[k] == 0 and cand_map[k] == 0)
    b = sum(1 for k in keys if base_map[k] == 0 and cand_map[k] == 1)
    c = sum(1 for k in keys if base_map[k] == 1 and cand_map[k] == 0)
    base_acc = sum(base_map[k] for k in keys) / n
    cand_acc = sum(cand_map[k] for k in keys) / n
    tango = tango_paired_score_ci(
        improved_b=b,
        regressed_c=c,
        n_pairs=n,
        non_inferiority_margin=margin,
        one_sided_ni=True,
    )
    mcn_p = exact_mcnemar_pvalue(b, c)
    return {
        "n_pairs": n,
        "baseline_acc_pct": round(100.0 * base_acc, 3),
        "lora_acc_pct": round(100.0 * cand_acc, 3),
        "diff_pp": round(100.0 * (cand_acc - base_acc), 3),
        "both_pass": both_1,
        "both_fail": both_0,
        "lora_wins_b": b,
        "baseline_wins_c": c,
        "tango": tango,
        "exact_mcnemar_p": mcn_p,
    }


def _run_gate16k(runner: Lfm3LocalRunner, out_dir: Path) -> dict[str, Any]:
    rows = _load_jsonl_gz(ROOT / "data" / "phase3_lora" / "local_gate_16k" / "gate.jsonl.gz")
    raw_path = out_dir / "gate16k_responses.jsonl"
    done_keys = {(r["item_id"], r["arm"]) for r in _load_jsonl(raw_path)}
    out_dir.mkdir(parents=True, exist_ok=True)

    with raw_path.open("a", encoding="utf-8") as rf:
        for idx, it in enumerate(rows):
            arms = ("baseline", "lora") if (idx % 2 == 0) else ("lora", "baseline")
            item_seed = (42 + int(sha256_text(it["item_id"])[:8], 16)) & 0x7FFFFFFF
            for arm in arms:
                if (it["item_id"], arm) in done_keys:
                    continue
                set_lora_enabled(runner.model, arm == "lora")
                t0 = time.perf_counter()
                g = runner.generate_one(
                    it["rendered_prompt"],
                    max_new_tokens=4096,
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    seed=item_seed,
                    prefill_chunk_size=4096,
                )
                dt = time.perf_counter() - t0
                grade = grade_local_gate_item(it, g["raw_generation"], hit_cap=g["hit_cap"])
                rec = {
                    "item_id": it["item_id"],
                    "task": it["task"],
                    "is_control": bool(it["is_control"]),
                    "arm": arm,
                    "seed": item_seed,
                    "elapsed_s": round(dt, 3),
                    "prompt_tokens": g["input_tokens"],
                    "output_tokens": g["output_tokens"],
                    "hit_cap": g["hit_cap"],
                    "raw_generation": g["raw_generation"],
                    "correct": grade["correct"],
                    "reason": grade["reason"],
                    "extracted": grade["extracted"],
                }
                rf.write(json.dumps(rec) + "\n")
                rf.flush()
                done_keys.add((it["item_id"], arm))
                print(
                    f"[gate16k] {idx+1}/{len(rows)} {it['item_id']} arm={arm} "
                    f"ok={grade['correct']} out={g['output_tokens']} t={dt:.1f}s ({grade['reason']})",
                    flush=True,
                )

    all_rows = _load_jsonl(raw_path)
    by_task: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in all_rows:
        by_task.setdefault(r["task"], {}).setdefault(r["arm"], []).append(r)

    task_summary = {}
    for t, amap in sorted(by_task.items()):
        b_map = {r["item_id"]: int(r["correct"]) for r in amap["baseline"]}
        l_map = {r["item_id"]: int(r["correct"]) for r in amap["lora"]}
        b_ok = sum(b_map.values())
        l_ok = sum(l_map.values())
        b_caps = sum(int(r["hit_cap"]) for r in amap["baseline"])
        l_caps = sum(int(r["hit_cap"]) for r in amap["lora"])
        wins = sum(1 for k in b_map if b_map[k] == 0 and l_map[k] == 1)
        losses = sum(1 for k in b_map if b_map[k] == 1 and l_map[k] == 0)
        task_summary[t] = {
            "n": len(b_map),
            "baseline_correct": b_ok,
            "lora_correct": l_ok,
            "net_delta": l_ok - b_ok,
            "wins": wins,
            "losses": losses,
            "baseline_caps": b_caps,
            "lora_caps": l_caps,
            "baseline_mean_out": round(sum(r["output_tokens"] for r in amap["baseline"]) / len(b_map), 1),
            "lora_mean_out": round(sum(r["output_tokens"] for r in amap["lora"]) / len(l_map), 1),
        }

    dense = task_summary["dense_uuid"]
    ctrl_tasks = [t for t in task_summary if t != "dense_uuid"]
    ctrl_b = sum(task_summary[t]["baseline_correct"] for t in ctrl_tasks)
    ctrl_l = sum(task_summary[t]["lora_correct"] for t in ctrl_tasks)
    summary = {
        "suite": "gate16k",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dense_net_gain": dense["net_delta"],
        "dense_baseline_correct": dense["baseline_correct"],
        "dense_lora_correct": dense["lora_correct"],
        "dense_cap_delta": dense["lora_caps"] - dense["baseline_caps"],
        "control_baseline_correct": ctrl_b,
        "control_lora_correct": ctrl_l,
        "control_net_delta": ctrl_l - ctrl_b,
        "first_row_losses": task_summary["ctrl_first_row"]["losses"],
        "gate16k_passed": (
            dense["net_delta"] >= 8
            and (ctrl_l - ctrl_b) >= -1
            and task_summary["ctrl_first_row"]["losses"] == 0
            and (dense["lora_caps"] - dense["baseline_caps"]) <= 0
        ),
        "by_task": task_summary,
    }
    (out_dir / "gate16k_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _run_short_tool(runner: Lfm3LocalRunner, out_dir: Path) -> dict[str, Any]:
    items = generate_short_tool_preservation_items(partition="confirm", num_items=140)
    raw_path = out_dir / "short_tool_responses.jsonl"
    done_keys = {(r["item_id"], r["arm"]) for r in _load_jsonl(raw_path)}
    out_dir.mkdir(parents=True, exist_ok=True)

    with raw_path.open("a", encoding="utf-8") as rf:
        for idx, it in enumerate(items):
            rendered = runner.tokenizer.apply_chat_template(
                it["messages"],
                tools=it["tools"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            item_seed = (42 + int(sha256_text(it["item_id"])[:8], 16)) & 0x7FFFFFFF
            for arm in ("baseline", "lora"):
                if (it["item_id"], arm) in done_keys:
                    continue
                set_lora_enabled(runner.model, arm == "lora")
                g = runner.generate_one(
                    rendered,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=0.0,
                    top_p=0.95,
                    seed=item_seed,
                    prefill_chunk_size=4096,
                )
                gr = validate_and_grade_tool_response(
                    g["raw_generation"],
                    expected_tool=it["expected_tool"],
                    expected_args=it["expected_args"],
                    thinking_requested=False,
                    template_opened_think=False,
                    hit_cap=g["hit_cap"],
                )
                rec = {
                    "item_id": it["item_id"],
                    "arm": arm,
                    "output_tokens": g["output_tokens"],
                    "hit_cap": g["hit_cap"],
                    "raw_generation": g["raw_generation"],
                    "strict_pass": int(round(float(gr["passed"]))),
                    "schema_valid": int(gr["schema_valid"]),
                    "tool_name_match": int(gr["tool_name_match"]),
                }
                rf.write(json.dumps(rec) + "\n")
                rf.flush()
                done_keys.add((it["item_id"], arm))
            if (idx + 1) % 20 == 0 or idx + 1 == len(items):
                print(f"[short_tool] {idx+1}/{len(items)} done", flush=True)

    rows = _load_jsonl(raw_path)
    base_rows = {r["item_id"]: r for r in rows if r["arm"] == "baseline"}
    lora_rows = {r["item_id"]: r for r in rows if r["arm"] == "lora"}
    tango = _tango_pair_summary(
        {k: int(v["strict_pass"]) for k, v in base_rows.items()},
        {k: int(v["strict_pass"]) for k, v in lora_rows.items()},
        margin=0.02,
    )
    new_schema_fail = sum(
        1 for k in base_rows if base_rows[k]["schema_valid"] == 1 and lora_rows[k]["schema_valid"] == 0
    )
    new_tool_fail = sum(
        1 for k in base_rows if base_rows[k]["tool_name_match"] == 1 and lora_rows[k]["tool_name_match"] == 0
    )
    summary = {
        "suite": "short_tool",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "new_schema_failures": new_schema_fail,
        "new_tool_name_failures": new_tool_fail,
        "passes_guard": bool(tango["tango"]["non_inferiority"]["passes_non_inferiority"])
        and new_schema_fail == 0
        and new_tool_fail == 0,
        **tango,
    }
    (out_dir / "short_tool_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _run_ifeval(runner: Lfm3LocalRunner, out_dir: Path) -> dict[str, Any]:
    in_path = ROOT / "data" / "ifeval" / "input_data.jsonl"
    raw_items = _load_jsonl(in_path)
    items = [
        {
            "item_id": f"ifeval_{int(r['key']):06d}",
            "prompt": str(r["prompt"]),
            "instruction_id_list": list(r["instruction_id_list"]),
            "kwargs": list(r["kwargs"]),
        }
        for r in raw_items
    ]
    base_resp = {
        r["item_id"]: r["raw_generation"]
        for r in _load_jsonl(ROOT / "results" / "confirm" / "ifeval_baseline_mps_v1" / "raw" / "responses.jsonl")
    }
    base_grad = {
        r["item_id"]: int(round(float(r["passed"])))
        for r in _load_jsonl(ROOT / "results" / "confirm" / "ifeval_baseline_mps_v1" / "raw" / "graded.jsonl")
    }

    # Verify exact Adapter-OFF parity on first 5 items against saved MPS baseline
    set_lora_enabled(runner.model, False)
    parity_matches = 0
    for it in items[:5]:
        rendered, _ = runner.render_prompt(it["prompt"], enable_thinking=False)
        item_seed = (42 + int(sha256_text(it["item_id"])[:8], 16)) & 0x7FFFFFFF
        g = runner.generate_one(
            rendered, max_new_tokens=1024, do_sample=False, temperature=0.0, top_p=0.95, seed=item_seed
        )
        if g["raw_generation"] == base_resp[it["item_id"]]:
            parity_matches += 1
    print(f"[ifeval] Adapter-OFF 5-item parity vs saved baseline: {parity_matches}/5", flush=True)

    raw_path = out_dir / "ifeval_lora_responses.jsonl"
    done_ids = {r["item_id"] for r in _load_jsonl(raw_path)}
    out_dir.mkdir(parents=True, exist_ok=True)
    set_lora_enabled(runner.model, True)

    with raw_path.open("a", encoding="utf-8") as rf:
        for idx, it in enumerate(items):
            if it["item_id"] in done_ids:
                continue
            rendered, _ = runner.render_prompt(it["prompt"], enable_thinking=False)
            item_seed = (42 + int(sha256_text(it["item_id"])[:8], 16)) & 0x7FFFFFFF
            g = runner.generate_one(
                rendered, max_new_tokens=1024, do_sample=False, temperature=0.0, top_p=0.95, seed=item_seed
            )
            gr = grade_ifeval_strict_prompt(
                g["raw_generation"],
                instruction_id_list=it["instruction_id_list"],
                kwargs_list=it["kwargs"],
                thinking_requested=False,
                template_opened_think=False,
                hit_cap=g["hit_cap"],
            )
            rec = {
                "item_id": it["item_id"],
                "output_tokens": g["output_tokens"],
                "hit_cap": g["hit_cap"],
                "raw_generation": g["raw_generation"],
                "strict_prompt_pass": int(round(float(gr["passed"]))),
            }
            rf.write(json.dumps(rec) + "\n")
            rf.flush()
            done_ids.add(it["item_id"])
            if (idx + 1) % 25 == 0 or idx + 1 == len(items):
                print(f"[ifeval] {idx+1}/{len(items)} done", flush=True)

    lora_grad = {r["item_id"]: int(r["strict_prompt_pass"]) for r in _load_jsonl(raw_path)}
    tango = _tango_pair_summary(base_grad, lora_grad, margin=0.02)
    summary = {
        "suite": "ifeval",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "adapter_off_5item_parity": parity_matches,
        "passes_guard": bool(tango["tango"]["non_inferiority"]["passes_non_inferiority"]),
        **tango,
    }
    (out_dir / "ifeval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


LONG_TOOL_GENERATION = dict(
    max_new_tokens=256, do_sample=False, temperature=0.0, top_p=0.95, prefill_chunk_size=4096,
)
ADAPTER_SHA = "ea5bfe2f7add73a060ae957124a0c6ba835db4a9cf74d6538e237a75ec7bc90f"
CONFIG_SHA = "c43ced7bb21ccc627392504d59915373e07e2cd7b80e1e98fe4e2e8c601a95a6"


def _long_seed(iid):
    return (42 + int(sha256_text(iid)[:8], 16)) & 0x7FFFFFFF


def _long_baseline(items):
    from importlib.metadata import version
    from lfm3_lc.provenance import sha256_json, validate_response_rows

    baseline = {}
    hashes = {}
    for batch in range(2):
        folder = ROOT / "results/validation_v2/mac4_tool_history_mps" / f"batch_{batch:02d}" / "baseline"
        manifest = json.loads((folder / "run_manifest.json").read_text())
        binding = manifest["binding"]
        identity = binding["execution_identity"]
        subset = items[100 * batch:100 * (batch + 1)]
        expected = dict(
            **LONG_TOOL_GENERATION, seed=42, dtype="bfloat16", attn_implementation="sdpa",
            enable_thinking=False, intervention_mode="none", checkpoint_fingerprint=PINNED_LFM3_FINGERPRINT,
            selected_items_sha256=sha256_text("\n".join(it["item_id"] + ":" + it["prompt_sha256"] for it in subset)),
        )
        if sha256_json(binding) != manifest["binding_sha256"] or identity["device"] != "mps":
            raise ValueError(f"Invalid baseline binding in batch {batch}")
        for k, v in expected.items():
            if binding[k] != v:
                raise ValueError(f"Baseline mismatch in {k} for batch {batch}")
        for source in ("src/lfm3_lc/runner.py", "src/lfm3_lc/tool_eval.py", "src/lfm3_lc/scoring.py"):
            if sha256_file(ROOT / source) != identity["source_sha256"][source]:
                raise ValueError(f"Source drift in {source}")
        for name, recorded in identity["packages"].items():
            if version(name) != recorded:
                raise ValueError(f"Package drift in {name}")
        path = folder / "raw/responses.jsonl"
        rows = _load_jsonl(path)
        validity = validate_response_rows(rows, [it["item_id"] for it in subset], manifest["binding_sha256"])
        if validity["n_infra_errors"]:
            raise ValueError("Baseline contains infrastructure errors")
        hashes[str(batch)] = sha256_file(path)
        baseline.update({r["item_id"]: r for r in rows})
    for it in items:
        row = baseline[it["item_id"]]
        if row["prompt_sha256"] != it["prompt_sha256"] or row["seed_used"] != _long_seed(it["item_id"]):
            raise ValueError(f"Baseline item mismatch for {it['item_id']}")
    return baseline, hashes


def _long_grade(it, row):
    return validate_and_grade_tool_response(
        row["raw_generation"], expected_tool=it["expected_tool"], expected_args=it["expected_args"],
        thinking_requested=False, template_opened_think=False, hit_cap=row["hit_cap"],
    )


def _long_generate(runner, it):
    rendered = runner.tokenizer.apply_chat_template(
        it["messages"], tools=it["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return runner.generate_one(rendered, seed=_long_seed(it["item_id"]), **LONG_TOOL_GENERATION)


def _run_long_tool(runner: Lfm3LocalRunner, out_dir: Path) -> dict[str, Any]:
    from lfm3_lc.provenance import sha256_json

    items = generate_long_agent_tool_history_items(
        partition="confirm", num_items=200, num_history_turns=90,
        generator_seed=20261215, id_prefix="agent_hist_v2",
    )
    baseline, hashes = _long_baseline(items)
    if runner.device.type != "mps" or runner.dtype != torch.bfloat16 or runner.attn_implementation != "sdpa":
        raise ValueError("Matched long-tool evaluation needs the original MPS BF16 SDPA setup")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "long_tool_lora_responses.jsonl"
    manifest = out_dir / "long_tool_manifest.json"
    binding = dict(
        generation=LONG_TOOL_GENERATION, enable_thinking=False, seed=42, device="mps",
        dtype="bfloat16", attention="sdpa", checkpoint=PINNED_LFM3_FINGERPRINT, adapter=ADAPTER_SHA,
        config=CONFIG_SHA, baseline_files=hashes, runner_sha256=sha256_file(__file__),
        lora_sha256=sha256_file(ROOT / "src/lfm3_lc/lora.py"),
    )
    signature = sha256_json(binding)
    if manifest.exists():
        if json.loads(manifest.read_text()) != binding:
            raise ValueError("Long-tool settings changed. Use a fresh output directory.")
    elif raw_path.exists() or (out_dir / "long_tool_summary.json").exists():
        raise ValueError("Unbound earlier results. Use a fresh matched output directory.")
    else:
        manifest.write_text(json.dumps(binding, indent=2) + "\n")

    rows = _load_jsonl(raw_path)
    if len(rows) > len(items):
        raise ValueError("Unexpected extra responses")
    for r, it in zip(rows, items):
        if (r.get("binding") != signature or r["item_id"] != it["item_id"]
                or r["prompt_sha256"] != it["prompt_sha256"] or r["seed"] != _long_seed(it["item_id"])):
            raise ValueError("Mismatched or duplicate response in resume file")

    # Repeat the original three spot checks and check the second cached batch too.
    set_lora_enabled(runner.model, False)
    parity = {}
    for it in items[:3] + items[100:103]:
        iid = it["item_id"]
        g = _long_generate(runner, it)
        fields = ("generated_token_ids", "raw_generation", "input_tokens", "stop_reason", "hit_cap")
        if any(g[k] != baseline[iid][k] for k in fields):
            raise ValueError(f"Adapter-off parity failed for {iid}. Cannot use cached baseline.")
        parity[iid] = sha256_json(g["generated_token_ids"])
        print(f"[long_tool] adapter-off parity {iid} passed", flush=True)
    set_lora_enabled(runner.model, True)
    with raw_path.open("a", encoding="utf-8") as rf:
        for it in items[len(rows):]:
            iid = it["item_id"]
            g = _long_generate(runner, it)
            if g["input_tokens"] != baseline[iid]["input_tokens"]:
                raise ValueError(f"Input token mismatch for {iid}")
            grade = _long_grade(it, g)
            row = dict(
                item_id=iid, binding=signature, prompt_sha256=it["prompt_sha256"], seed=_long_seed(iid),
                strict_executable_pass=int(grade["passed"]), schema_valid=int(grade["schema_valid"]),
                tool_name_match=int(grade["tool_name_match"]),
                **{k: g[k] for k in ("raw_generation", "generated_token_ids", "input_tokens",
                                      "output_tokens", "stop_reason", "hit_cap", "total_seconds")},
            )
            rf.write(json.dumps(row) + "\n")
            rf.flush()
            rows.append(row)
            if len(rows) % 10 == 0 or len(rows) == 1:
                print(f"[long_tool] {len(rows)}/200", flush=True)
    base, candidate = {}, {}
    for it, row in zip(items, rows, strict=True):
        iid = it["item_id"]
        base[iid] = int(_long_grade(it, baseline[iid])["passed"])
        candidate[iid] = int(_long_grade(it, row)["passed"])
        if (row["strict_executable_pass"] != candidate[iid] or
                runner.tokenizer.decode(row["generated_token_ids"], skip_special_tokens=False) != row["raw_generation"]):
            raise ValueError(f"Corrupt response for {iid}")
    tango = _tango_pair_summary(base, candidate, margin=0.02)
    summary = dict(
        suite="long_tool", created_at_utc=datetime.now(timezone.utc).isoformat(),
        binding=signature, response_sha256=sha256_file(raw_path), adapter_off_token_hashes=parity,
        prefill_chunk_size=LONG_TOOL_GENERATION["prefill_chunk_size"],
        passes_guard=bool(tango["tango"]["non_inferiority"]["passes_non_inferiority"]), **tango,
    )
    (out_dir / "long_tool_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Run local M1 Max Phase 3 LoRA gate & preservation guards.")
    p.add_argument("--suite", choices=["gate16k", "short_tool", "ifeval", "long_tool"], required=True)
    p.add_argument("--adapter-dir", type=Path, default=ROOT / "results" / "phase3_lora" / "adapter_v1")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--device", default="mps")
    args = p.parse_args()

    adapter_dir = args.adapter_dir if args.adapter_dir.is_absolute() else (ROOT / args.adapter_dir)
    if args.out_dir is None:
        args.out_dir = ROOT / "results/phase3_lora" / ("matched_guards" if args.suite == "long_tool" else "local_guards")
    if args.suite == "long_tool" and sha256_file(adapter_dir / "adapter_config.json") != CONFIG_SHA:
        raise ValueError("Adapter configuration mismatch")
    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)

    ckpt = checkpoint_manifest_hashes(ROOT / "models" / "LFM3-1.7B")
    if ckpt["checkpoint_fingerprint"] != PINNED_LFM3_FINGERPRINT:
        raise ValueError("Backbone fingerprint mismatch")

    runner = Lfm3LocalRunner(
        ROOT / "models" / "LFM3-1.7B", device=args.device, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    load_lora_adapter(runner.model, adapter_dir, expected_backbone_fingerprint=PINNED_LFM3_FINGERPRINT,
                      expected_weights_sha256=ADAPTER_SHA if args.suite == "long_tool" else None)
    runner.model.eval()

    if args.suite == "gate16k":
        res = _run_gate16k(runner, out_dir)
    elif args.suite == "short_tool":
        res = _run_short_tool(runner, out_dir)
    elif args.suite == "ifeval":
        res = _run_ifeval(runner, out_dir)
    else:
        res = _run_long_tool(runner, out_dir)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

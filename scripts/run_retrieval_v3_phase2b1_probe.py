#!/usr/bin/env python3
"""
Phase 2B.1 Optional Layer-14 Streaming Attention Replay on All 48 Middle Prompts (§3.4).

Runs as a separate, read-only replay on unchanged inputs for all 48 middle prompts
(`mid_0`, `mid_140`, `mid_280`, `mid_560`, `mid_1118`, `mid_structured` x 4 tables x 2 queries):
  - Captures Layer-14 attention ONLY at `last_question_pos` and `last_prompt_pos` with full
    causal softmax normalization over ALL keys.
  - Maps ALL record values (valid hex UUIDs + all 1,118 non-hex structured records).
  - Enforces 25% contingency remaining-work budget gate before each table.
  - Strictly operational logging ONLY (`suppress_live_scores=True`).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lfm3_lc.mechanistic import chunked_prefill_with_cache  # noqa: E402
from lfm3_lc.phase2b import load_phase2b_dataset  # noqa: E402
from lfm3_lc.phase2b1 import (  # noqa: E402
    PHASE2B1_MIDDLE_CONDITIONS,
    build_phase2b1_all_record_layout,
    build_phase2b1_manifest_schedule,
    check_phase2b1_budget_gate,
    phase2b1_layer14_probe_context,
    summarize_frozen_layer14_heads,
)
from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    execution_identity,
    sha256_file,
    sha256_json,
    write_new_json,
)
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402
from run_retrieval_v3_phase2a_eval import query_live_pod_uptime_seconds  # noqa: E402
from run_retrieval_v3_phase2b1_pilot import verify_phase2b1_data_hashes  # noqa: E402

EXPECTED_FP = "877972c76376710f377f06b5"


def _clear_dev(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def verify_phase2b1_probe_rows(
    *,
    probe_rows: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
    expected_schedule_ids: list[str],
    expected_binding_sha: str,
    expected_device: str,
) -> None:
    """Reject missing cells, duplicates, stale bindings, mixed devices, prompt drift, or order divergence."""
    expected_ids = set(expected_schedule_ids)
    seen: set[str] = set()
    for r in probe_rows:
        iid = r["item_id"]
        if iid in seen:
            raise ValueError(f"Duplicate probe row: {iid}")
        if iid not in items_by_id:
            raise ValueError(f"Unknown probe item_id: {iid}")
        seen.add(iid)
        it = items_by_id[iid]
        if r.get("provenance_binding_sha256") != expected_binding_sha:
            raise ValueError(f"Stale probe binding on {iid}")
        if r.get("device") != expected_device:
            raise ValueError(f"Mixed probe backend on {iid}: {r.get('device')} != {expected_device}")
        if r.get("prompt_sha256") != it["prompt_sha256"]:
            raise ValueError(f"Probe prompt hash mismatch on {iid}")
        for fld in ("frozen_layer14_last_question", "frozen_layer14_last_prompt"):
            if not r.get(fld):
                raise ValueError(f"Missing {fld} on {iid}")
    if seen != expected_ids:
        raise ValueError(f"Incomplete probe rows: missing={len(expected_ids - seen)}")
    if [r["item_id"] for r in probe_rows] != expected_schedule_ids:
        raise ValueError("Probe execution order diverged from 48-prompt manifest schedule")


def run_phase2b1_layer14_probe(
    *,
    data_root: Path,
    model_dir: Path,
    protocol_path: Path,
    out_dir: Path,
    device: str = "cuda",
    prefill_chunk: int = 4096,
    resume: bool = False,
    authorized_limit_usd: float | None = 1.25,
    rate_per_hr: float = 1.10,
    export_buffer_seconds: float = 180.0,
    shutdown_buffer_seconds: float = 60.0,
    initial_elapsed_pod_seconds: float = 0.0,
    unposted_charges_usd: float = 0.0,
) -> dict[str, Any]:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Frozen protocol missing: {protocol_path}")

    verified_hashes = verify_phase2b1_data_hashes(data_root)
    items, prompts, ds_meta = load_phase2b_dataset(data_root / "dev_64k")
    table_schedules = build_phase2b1_manifest_schedule(items, require_four_crossed_combos=True)
    mid_schedules: list[tuple[str, list[dict[str, Any]]]] = [
        (tid, [it for it in grp if it["condition"] in PHASE2B1_MIDDLE_CONDITIONS])
        for tid, grp in table_schedules
    ]
    flat_ids = [it["item_id"] for _, grp in mid_schedules for it in grp]
    assert len(flat_ids) == 48

    ckpt = checkpoint_manifest_hashes(model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_FP:
        raise ValueError(f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    man_p = out_dir / "probe_manifest.json"
    sum_p = out_dir / "probe_summary.json"
    out_jsonl = raw_dir / "layer14_probe.jsonl"
    if sum_p.exists():
        raise FileExistsError(f"Refusing to overwrite completed Layer-14 probe summary: {sum_p}")

    binding = {
        "schema_version": "retrieval_v3_phase2b1_layer14_probe_v1",
        "protocol_sha256": sha256_file(protocol_path),
        "allocation_audit_sha256": verified_hashes["allocation_audit.json"],
        "items_manifest_sha256": ds_meta["items_manifest_sha256"],
        "prompts_gz_sha256": ds_meta["prompts_gz_sha256"],
        "schedule_items_sha256": sha256_json(flat_ids),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "device": device,
        "target_layer": 14,
        "frozen_heads": [15, 12, 9, 2, 5, 14],
        "prefill_chunk_size": int(prefill_chunk),
        "execution_identity": execution_identity(ROOT, entrypoint=Path(__file__), device=device),
    }
    binding_sha = sha256_json(binding)

    done: dict[str, dict[str, Any]] = {}
    items_by_id = {it["item_id"]: it for it in items}
    if out_jsonl.exists():
        if not resume:
            raise FileExistsError(f"Refusing to overwrite existing probe output without --resume: {out_jsonl}")
        prev = json.loads(man_p.read_text(encoding="utf-8"))
        if prev.get("binding_sha256") != binding_sha:
            raise ValueError("Probe resume binding mismatch")
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("provenance_binding_sha256") != binding_sha:
                    raise ValueError(f"Stale probe row on resume: {r.get('item_id')}")
                if r["item_id"] in done:
                    raise ValueError(f"Duplicate probe row on resume: {r['item_id']}")
                done[r["item_id"]] = r
    else:
        write_new_json(
            man_p,
            {
                "schema_version": "retrieval_v3_phase2b1_probe_manifest_v1",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "binding_sha256": binding_sha,
                "binding": binding,
                "suppress_live_scores": True,
                "total_items": len(flat_ids),
                "schedule_items": flat_ids,
            },
        )

    pending = [iid for iid in flat_ids if iid not in done]
    print(f"[phase2b1_probe] total=48 done={len(done)} pending={len(pending)} device={device}", flush=True)
    runner = (
        Lfm3LocalRunner(model_dir, device=device, dtype=torch.bfloat16, attn_implementation="sdpa")
        if pending
        else None
    )

    t0 = time.perf_counter()
    budget_stopped = False
    budget_log: list[dict[str, Any]] = []

    with out_jsonl.open("a", encoding="utf-8") as fh:
        for tid, grp in mid_schedules:
            rem_t = [it for it in grp if it["item_id"] not in done]
            if not rem_t:
                continue

            if authorized_limit_usd is not None:
                live_up = query_live_pod_uptime_seconds()
                elapsed_pod = live_up if live_up is not None else (initial_elapsed_pod_seconds + (time.perf_counter() - t0))
                rem_total = sum(1 for iid in flat_ids if iid not in done)
                obs_avg = (sum(r["probe_seconds"] for r in done.values()) / len(done)) if done else 4.2
                gate = check_phase2b1_budget_gate(
                    authorized_limit_usd=authorized_limit_usd,
                    all_in_usd_per_hr=rate_per_hr,
                    elapsed_pod_seconds=elapsed_pod,
                    projected_remaining_work_seconds=rem_total * obs_avg,
                    export_buffer_seconds=export_buffer_seconds,
                    shutdown_buffer_seconds=shutdown_buffer_seconds,
                    contingency_factor=1.25,
                    unposted_charges_usd=unposted_charges_usd,
                )
                budget_log.append({"table_id": tid, "remaining_prompts": rem_total, **gate})
                print(
                    f"[PROBE BUDGET GATE] before {tid}: elapsed={gate['elapsed_pod_seconds']:.0f}s "
                    f"proj_25pct=${gate['projected_total_usd']:.3f}/${gate['authorized_limit_usd']:.2f} "
                    f"allowed={gate['allowed']}",
                    flush=True,
                )
                if not gate["allowed"]:
                    budget_stopped = True
                    break

            for it in rem_t:
                assert runner is not None
                iid = it["item_id"]
                rendered, _ = runner.render_prompt(prompts[iid], enable_thinking=False)
                lay = build_phase2b1_all_record_layout(tokenizer=runner.tokenizer, rendered_prompt=rendered, item_meta=it)
                p_ids_list = runner.tokenizer.encode(rendered, add_special_tokens=False)
                if len(p_ids_list) != int(it["spans"]["input_tokens"]):
                    raise RuntimeError(f"Probe token mismatch on {iid}: {len(p_ids_list)} != {it['spans']['input_tokens']}")
                p_ids = torch.tensor([p_ids_list], device=device, dtype=torch.long)
                q_pos = int(lay["last_question_pos"])
                e_pos = int(lay["last_prompt_pos"])

                tp0 = time.perf_counter()
                with phase2b1_layer14_probe_context(
                    runner.model, capture_positions=[q_pos, e_pos], layout=lay, target_layer=14
                ) as st:
                    pkv, _ = chunked_prefill_with_cache(runner.model, p_ids, prefill_chunk_size=int(prefill_chunk))
                if device == "cuda":
                    torch.cuda.synchronize()
                probe_s = time.perf_counter() - tp0
                if set(st["telemetry"].keys()) != {q_pos, e_pos}:
                    raise RuntimeError(f"Probe missed capture position(s) on {iid}: got {sorted(st['telemetry'].keys())}")
                del pkv, p_ids
                _clear_dev(device)

                row = {
                    "item_id": iid,
                    "table_id": it["table_id"],
                    "table_index": int(it["table_index"]),
                    "condition": it["condition"],
                    "query_tag": it["query_tag"],
                    "device": device,
                    "n_records": lay["n_records"],
                    "n_competitor_records": lay["n_competitor_records"],
                    "last_question_pos": q_pos,
                    "last_prompt_pos": e_pos,
                    "probe_seconds": round(probe_s, 4),
                    "prompt_sha256": it["prompt_sha256"],
                    "provenance_binding_sha256": binding_sha,
                    "frozen_layer14_last_question": summarize_frozen_layer14_heads(st["telemetry"][q_pos]),
                    "frozen_layer14_last_prompt": summarize_frozen_layer14_heads(st["telemetry"][e_pos]),
                    "all_heads_last_question": st["telemetry"][q_pos],
                    "all_heads_last_prompt": st["telemetry"][e_pos],
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                done[iid] = row
                print(
                    f"[PROBE {len(done):2d}/48] {iid} | recs={lay['n_records']:4d} t={probe_s:.2f}s",
                    flush=True,
                )

    if budget_stopped:
        (out_dir / "incomplete_probe_budget_stop.json").write_text(
            json.dumps(
                {"status": "incomplete_probe_budget_stop", "completed": len(done), "total": 48, "budget_log": budget_log},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise SystemExit(2)

    all_rows = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    verify_phase2b1_probe_rows(
        probe_rows=all_rows,
        items_by_id=items_by_id,
        expected_schedule_ids=flat_ids,
        expected_binding_sha=binding_sha,
        expected_device=device,
    )

    summary = {
        "schema_version": "retrieval_v3_phase2b1_probe_operational_summary_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "binding_sha256": binding_sha,
        "binding": binding,
        "n_prompts": len(all_rows),
        "layer14_probe_jsonl_sha256": sha256_file(out_jsonl),
        "total_probe_seconds": round(sum(r["probe_seconds"] for r in all_rows), 2),
        "budget_log": budget_log,
        "note": "Operational probe summary only (attention margins analyzed strictly offline).",
    }
    write_new_json(sum_p, summary)
    print(json.dumps({"probe_completed": True, "n_prompts": len(all_rows), "total_probe_seconds": summary["total_probe_seconds"]}, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2B.1 optional Layer-14 streaming attention replay on 48 middle prompts.")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/retrieval_v3/phase2b1")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--protocol", type=Path, default=ROOT / "protocols/retrieval_v3_phase2b1.md")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--authorized-limit-usd", type=float, default=1.25)
    p.add_argument("--rate-per-hr", type=float, default=1.10)
    p.add_argument("--export-buffer-seconds", type=float, default=180.0)
    p.add_argument("--shutdown-buffer-seconds", type=float, default=60.0)
    p.add_argument("--initial-elapsed-pod-seconds", type=float, default=0.0)
    p.add_argument("--unposted-charges-usd", type=float, default=0.0)
    args = p.parse_args()

    run_phase2b1_layer14_probe(
        data_root=args.data_root if args.data_root.is_absolute() else (ROOT / args.data_root),
        model_dir=args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir),
        protocol_path=args.protocol if args.protocol.is_absolute() else (ROOT / args.protocol),
        out_dir=args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir),
        device=args.device,
        prefill_chunk=args.prefill_chunk,
        resume=args.resume,
        authorized_limit_usd=args.authorized_limit_usd,
        rate_per_hr=args.rate_per_hr,
        export_buffer_seconds=args.export_buffer_seconds,
        shutdown_buffer_seconds=args.shutdown_buffer_seconds,
        initial_elapsed_pod_seconds=args.initial_elapsed_pod_seconds,
        unposted_charges_usd=args.unposted_charges_usd,
    )


if __name__ == "__main__":
    main()

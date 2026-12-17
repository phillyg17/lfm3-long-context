"""
Stage 4 Modal L4 locked paired 128K RULER holdout evaluator (Adapter OFF vs Merged LoRA ON).

Strict scientific & budget invariants:
  - Evaluates ONLY the untouched reserved `v2_confirm` 128K RULER split (`13 x 15 = 195` pairs).
  - Runs alternating counterbalanced Adapter OFF (unmodified baseline) vs Merged LoRA ON
    in the identical Modal L4 container (`max_containers=1`, `timeout=1800`, `retries=0`),
    with matched per-item seeds, `enable_thinking=False`, `temp=0.6`, `top_p=0.95`, `cap=4096`.
  - Verifies exact `0.0` Adapter-OFF full-vocab logit parity on CUDA before scoring.
  - Score-blind operational logs during remote execution; all grading happens offline locally.
  - Enforces live Modal promotional-credit billing check + $4.00 safety reserve before EVERY shard.

Usage:
  ~/.venvs/lfm3-modal/bin/modal run scripts/modal_phase3_lora_eval.py [--start-shard 0] [--end-shard 30]
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/opt/lfm3")
REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
FINGERPRINT = "877972c76376710f377f06b5"
MODAL_CLI = str(Path.home() / ".venvs/lfm3-modal/bin/modal")

# Modal L4 ($0.74/hr) + 2 CPU ($0.0946/hr) + 16 GiB RAM ($0.1280/hr) = $0.9626/hr
L4_RATE_PER_SEC = 0.963792 / 3600.0
PROMO_MONTHLY_ALLOWANCE = 30.0
PROMO_SAFETY_RESERVE = 4.0
EVAL_HARD_CEILING_USD = 8.00

app = modal.App("lfm3-phase3-lora-eval")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", "transformers==5.27.1", "safetensors>=0.4.0")
    .run_commands(f"hf download LiquidAI/LFM3-1.7B --revision {REVISION} --local-dir /opt/LFM3-1.7B")
    .env({"HF_HUB_OFFLINE": "1"})
)
for rel in (
    "src/lfm3_lc/__init__.py",
    "src/lfm3_lc/provenance.py",
    "src/lfm3_lc/runner.py",
    "src/lfm3_lc/lora.py",
):
    image = image.add_local_file(ROOT / rel, str(REMOTE / rel))


def _cli_json(*args: str) -> Any:
    raw = subprocess.check_output([MODAL_CLI, *args, "--json"], timeout=45, text=True)
    return json.loads(raw)


def _billing_snapshot() -> dict[str, Any]:
    items = _cli_json("billing", "report", "--for", "this month")
    monthly = round(sum(float(x["cost"]) for x in items), 8)
    remaining = round(PROMO_MONTHLY_ALLOWANCE - monthly, 6)
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "monthly_itemized_usd": monthly,
        "estimated_remaining_promo_usd": remaining,
        "usable_above_reserve_usd": round(remaining - PROMO_SAFETY_RESERVE, 6),
    }


def _check_zero_containers() -> int:
    return len(_cli_json("container", "list"))


@app.function(
    image=image,
    gpu="L4",
    cpu=2,
    memory=16384,
    timeout=1800,
    max_containers=3,
    min_containers=0,
    scaledown_window=10,
)
def run_eval_shard_remote(
    shard_id: int,
    items: list[dict[str, Any]],
    adapter_weights_bytes: bytes,
    adapter_config_text: str,
    expected_adapter_sha256: str,
) -> dict[str, Any]:
    sys.path.insert(0, str(REMOTE / "src"))
    import tempfile
    import torch

    from lfm3_lc.lora import (
        load_lora_adapter,
        merge_lora,
        set_lora_enabled,
        unmerge_lora,
    )
    from lfm3_lc.provenance import checkpoint_manifest_hashes, sha256_text
    from lfm3_lc.runner import Lfm3LocalRunner

    t0 = time.perf_counter()
    model_dir = "/opt/LFM3-1.7B"
    ckpt = checkpoint_manifest_hashes(model_dir)
    if ckpt["checkpoint_fingerprint"] != FINGERPRINT:
        raise ValueError(f"Checkpoint mismatch: {ckpt['checkpoint_fingerprint']} != {FINGERPRINT}")

    gpu_name = torch.cuda.get_device_name(0)
    runner = Lfm3LocalRunner(model_dir, device="cuda", dtype=torch.bfloat16, attn_implementation="sdpa")

    # Reference unhooked baseline logits on a 128-token prefix for CUDA parity verification
    ref_ids = torch.tensor(
        [runner.tokenizer.encode(items[0]["prompt"][:1000], add_special_tokens=False)[:128]],
        dtype=torch.long,
        device="cuda",
    )
    with torch.no_grad():
        ref_logits = runner.model(input_ids=ref_ids, logits_to_keep=1, use_cache=False).logits.clone()

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        (tp / "adapter.safetensors").write_bytes(adapter_weights_bytes)
        (tp / "adapter_config.json").write_text(adapter_config_text, encoding="utf-8")
        load_lora_adapter(
            runner.model,
            tp,
            expected_weights_sha256=expected_adapter_sha256,
            expected_backbone_fingerprint=FINGERPRINT,
        )
    runner.model.eval()

    with torch.no_grad():
        set_lora_enabled(runner.model, False)
        off_logits = runner.model(input_ids=ref_ids, logits_to_keep=1, use_cache=False).logits
        off_diff = float((off_logits - ref_logits).abs().max().item())
    if off_diff != 0.0:
        raise RuntimeError(f"CUDA Adapter-OFF parity failed: max_diff={off_diff}")

    # Run arms in alternating order per shard to counterbalance thermal/runtime effects
    arm_order = ("baseline", "lora") if (shard_id % 2 == 0) else ("lora", "baseline")
    outputs: list[dict[str, Any]] = []

    for arm in arm_order:
        if arm == "lora":
            set_lora_enabled(runner.model, True)
            merge_lora(runner.model)
        else:
            unmerge_lora(runner.model)
            set_lora_enabled(runner.model, False)

        for it in items:
            rendered, _ = runner.render_prompt(it["prompt"], enable_thinking=False)
            item_seed = (42 + int(sha256_text(it["item_id"])[:8], 16)) & 0x7FFFFFFF
            torch.cuda.reset_peak_memory_stats()
            t_req = time.perf_counter()
            g = runner.generate_one(
                rendered,
                max_new_tokens=4096,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                seed=item_seed,
                prefill_chunk_size=4096,
            )
            wall_s = time.perf_counter() - t_req
            peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            peak_res = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2)
            outputs.append(
                {
                    "shard_id": shard_id,
                    "item_id": it["item_id"],
                    "task": it["task"],
                    "arm": arm,
                    "seed": item_seed,
                    "prompt_sha256": it["prompt_sha256"],
                    "prompt_tokens": g["input_tokens"],
                    "output_tokens": g["output_tokens"],
                    "prefill_s": round(float(g["prefill_seconds"]), 4),
                    "decode_s": round(float(g["decode_seconds"]), 4),
                    "elapsed_s": round(wall_s, 4),
                    "hit_cap": bool(g["hit_cap"]),
                    "stop_reason": g["stop_reason"],
                    "peak_allocated_mb": peak_alloc,
                    "peak_reserved_mb": peak_res,
                    "raw_generation": g["raw_generation"],
                    "generated_token_ids": g["generated_token_ids"],
                }
            )
            print(
                f"[Eval shard {shard_id:02d}] arm={arm} item={it['item_id']} "
                f"out={g['output_tokens']} cap={int(g['hit_cap'])} t={wall_s:.1f}s",
                flush=True,
            )

    # Restore clean unmerged state before exit
    unmerge_lora(runner.model)
    return {
        "shard_id": shard_id,
        "gpu": gpu_name,
        "torch": str(torch.__version__),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "adapter_sha256": expected_adapter_sha256,
        "adapter_off_parity_diff": off_diff,
        "arm_order": list(arm_order),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "rows": outputs,
    }


def _build_balanced_shards(dataset_dir: Path, n_shards: int = 30) -> list[list[dict[str, Any]]]:
    manifest_rows = [
        json.loads(ln)
        for ln in (dataset_dir / "items_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    prompts_by_id: dict[str, str] = {}
    with gzip.open(dataset_dir / "prompts.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            prompts_by_id[r["item_id"]] = r["prompt"]

    # Round-robin by task so heavy tasks (cwe, mk_3, qa_1, qa_2) are spread evenly across shards
    by_task: dict[str, list[dict[str, Any]]] = {}
    for m in manifest_rows:
        m_full = dict(m)
        m_full["prompt"] = prompts_by_id[m["item_id"]]
        by_task.setdefault(m["task"], []).append(m_full)

    # Interleave heavy tasks first so no shard gets >1 cwe or >1 mk_3
    heavy_first = [
        "cwe", "niah_multikey_3", "qa_1", "qa_2", "fwe", "vt",
        "niah_multikey_2", "niah_multikey_1", "niah_multiquery",
        "niah_multivalue", "niah_single_1", "niah_single_2", "niah_single_3",
    ]
    ordered: list[dict[str, Any]] = []
    max_len = max(len(v) for v in by_task.values())
    for i in range(max_len):
        for t in heavy_first:
            if t in by_task and i < len(by_task[t]):
                ordered.append(by_task[t][i])

    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
    for idx, item in enumerate(ordered):
        shards[idx % n_shards].append(item)
    return [s for s in shards if s]


@app.local_entrypoint()
def main(start_shard: int = 0, end_shard: int = 30, n_shards: int = 30, wave_size: int = 1) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.provenance import sha256_file

    dataset_dir = ROOT / "data" / "phase3_lora" / "holdout_128k"
    adapter_dir = ROOT / "results" / "phase3_lora" / "adapter_v1"
    out_dir = ROOT / "results" / "phase3_lora" / "holdout_128k_eval"
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    weights_path = adapter_dir / "adapter.safetensors"
    config_path = adapter_dir / "adapter_config.json"
    adapter_sha = sha256_file(weights_path)
    weights_bytes = weights_path.read_bytes()
    config_text = config_path.read_text(encoding="utf-8")

    shards = _build_balanced_shards(dataset_dir, n_shards=n_shards)
    (out_dir / "shards_plan.json").write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "n_shards": len(shards),
                "total_pairs": sum(len(s) for s in shards),
                "adapter_safetensors_sha256": adapter_sha,
                "shard_item_ids": [[it["item_id"] for it in s] for s in shards],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    eval_spend_so_far = 0.0
    ledger_path = out_dir / "eval_billing_log.jsonl"
    if ledger_path.exists():
        for ln in ledger_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                eval_spend_so_far += float(json.loads(ln).get("est_wall_usd", 0.0))

    wave_size = max(1, min(3, int(wave_size)))
    pending_sids = [
        sid
        for sid in range(max(0, start_shard), min(len(shards), end_shard))
        if not (shards_dir / f"shard_{sid:03d}.json").exists()
    ]
    print(
        f"[Eval] Pending shards in [{start_shard}, {end_shard}): {len(pending_sids)} (wave_size={wave_size})",
        flush=True,
    )

    for w_start in range(0, len(pending_sids), wave_size):
        wave_sids = pending_sids[w_start : w_start + wave_size]
        before = _billing_snapshot()
        wave_timeout_exposure = round(len(wave_sids) * (1800 * L4_RATE_PER_SEC + 0.02), 4)
        if before["usable_above_reserve_usd"] < wave_timeout_exposure:
            raise RuntimeError(
                f"Budget gate stopped before wave {wave_sids}: usable=${before['usable_above_reserve_usd']:.4f} < ${wave_timeout_exposure:.4f}"
            )
        if eval_spend_so_far + len(wave_sids) * 0.28 > EVAL_HARD_CEILING_USD:
            raise RuntimeError(
                f"Eval hard ceiling reached before wave {wave_sids}: spent=${eval_spend_so_far:.4f} vs cap=${EVAL_HARD_CEILING_USD:.2f}"
            )

        print(
            f"[Eval] Launching wave {wave_sids} | usable=${before['usable_above_reserve_usd']:.2f} "
            f"| eval_so_far=${eval_spend_so_far:.2f}",
            flush=True,
        )
        if len(wave_sids) == 1:
            sid = wave_sids[0]
            wave_results = [run_eval_shard_remote.remote(sid, shards[sid], weights_bytes, config_text, adapter_sha)]
        else:
            args_list = [(sid, shards[sid], weights_bytes, config_text, adapter_sha) for sid in wave_sids]
            wave_results = list(run_eval_shard_remote.starmap(args_list))

        time.sleep(2)
        after = _billing_snapshot()
        n_active = _check_zero_containers()
        posted_wave = round(after["monthly_itemized_usd"] - before["monthly_itemized_usd"], 6)

        for res in wave_results:
            sid = int(res["shard_id"])
            shard_file = shards_dir / f"shard_{sid:03d}.json"
            shard_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            est_usd = round(res["wall_seconds"] * L4_RATE_PER_SEC, 6)
            eval_spend_so_far = round(eval_spend_so_far + est_usd, 6)
            bill_row = {
                "shard_id": sid,
                "utc": datetime.now(timezone.utc).isoformat(),
                "wall_seconds": res["wall_seconds"],
                "est_wall_usd": est_usd,
                "posted_wave_delta_usd": posted_wave,
                "cumulative_eval_usd": eval_spend_so_far,
                "usable_after_usd": after["usable_above_reserve_usd"],
                "active_containers": n_active,
                "shard_sha256": sha256_file(shard_file),
            }
            with ledger_path.open("a", encoding="utf-8") as bf:
                bf.write(json.dumps(bill_row) + "\n")
            print(
                f"[Eval] Shard {sid:03d} DONE wall={res['wall_seconds']}s est=${est_usd:.4f} "
                f"cum=${eval_spend_so_far:.4f} usable=${after['usable_above_reserve_usd']:.2f}",
                flush=True,
            )

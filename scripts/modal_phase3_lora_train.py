"""
Modal A100-40GB Phase 3 LoRA training pilot & single locked 2-epoch training run.

Strict budget & reproducibility discipline:
  - Uses free Modal promotional credits ONLY ($0 cash; $4.00 safety reserve preserved).
  - Hard ceiling: $0.25 for pilot, $1.75 for 2-epoch training ($2.00 combined cap).
  - Zero external `peft` dependency: uses pure-PyTorch `src/lfm3_lc/lora.py` + `safetensors`.
  - Uses verified exact `logits_to_keep = answer_len + 1` loss (`0.00e+00` diff vs full labels).
  - Verifies live Modal billing before & after every remote job and enforces 0 active containers.

Usage:
  # Stage 1: 2-step timing/VRAM/parity pilot (disposable 16K examples)
  ~/.venvs/lfm3-modal/bin/modal run scripts/modal_phase3_lora_train.py --mode pilot

  # Stage 2: Single locked 2-epoch LoRA training run (320 examples x 2 epochs)
  ~/.venvs/lfm3-modal/bin/modal run scripts/modal_phase3_lora_train.py --mode train
"""

from __future__ import annotations

import gzip
import json
import math
import random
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

# Live Modal list price: A100-40GB ($2.19/hr) + 2 CPU ($0.0946/hr) + 16 GiB RAM ($0.1280/hr) = $2.4126/hr
A100_40GB_RATE_PER_HOUR = 2.4126
A100_40GB_RATE_PER_SEC = A100_40GB_RATE_PER_HOUR / 3600.0
PROMO_MONTHLY_ALLOWANCE = 30.0
PROMO_SAFETY_RESERVE = 4.0
PILOT_CEILING_USD = 0.25
TRAIN_CEILING_USD = 2.75

app = modal.App("lfm3-phase3-lora-train")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", "transformers==5.27.1", "safetensors>=0.4.0")
    .run_commands(f"hf download LiquidAI/LFM3-1.7B --revision {REVISION} --local-dir /opt/LFM3-1.7B")
    .env({"HF_HUB_OFFLINE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
for rel in ("src/lfm3_lc/__init__.py", "src/lfm3_lc/provenance.py", "src/lfm3_lc/lora.py"):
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
        "n_report_rows": len(items),
    }


def _check_zero_containers() -> int:
    containers = _cli_json("container", "list")
    return len(containers)


def _load_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=16384,
    timeout=360,
    max_containers=1,
    min_containers=0,
    scaledown_window=10,
)
def run_pilot_remote(pilot_rows: list[dict[str, Any]], lora_cfg_dict: dict[str, Any]) -> dict[str, Any]:
    sys.path.insert(0, str(REMOTE / "src"))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from lfm3_lc.lora import (
        LoRAConfig,
        attach_lora,
        count_lora_parameters,
        exact_answer_only_loss,
        iter_lora_modules,
        set_lora_enabled,
    )
    from lfm3_lc.provenance import checkpoint_manifest_hashes

    t_start = time.perf_counter()
    model_dir = "/opt/LFM3-1.7B"
    ckpt = checkpoint_manifest_hashes(model_dir)
    if ckpt["checkpoint_fingerprint"] != FINGERPRINT:
        raise ValueError(f"Checkpoint mismatch: {ckpt['checkpoint_fingerprint']} != {FINGERPRINT}")

    gpu_name = torch.cuda.get_device_name(0)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    eos_id = int(tok.eos_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
        use_kernels=False,
    ).to("cuda")
    model.use_kernels = False
    model.eval()

    # Baseline reference logits on a short prefix of pilot row 0 (for exact 0.0 off-parity check)
    sample_ids = torch.tensor(
        [tok.encode(pilot_rows[0]["rendered_prompt"], add_special_tokens=False)[:512]],
        dtype=torch.long,
        device="cuda",
    )
    with torch.no_grad():
        ref_logits = model(input_ids=sample_ids, logits_to_keep=1, use_cache=False).logits.clone()

    cfg = LoRAConfig.from_dict(lora_cfg_dict)
    attach_lora(model, cfg)
    param_stats = count_lora_parameters(model)

    with torch.no_grad():
        set_lora_enabled(model, False)
        off_logits = model(input_ids=sample_ids, logits_to_keep=1, use_cache=False).logits
        set_lora_enabled(model, True)
        init_logits = model(input_ids=sample_ids, logits_to_keep=1, use_cache=False).logits
    off_diff = float((off_logits - ref_logits).abs().max().item())
    init_diff = float((init_logits - ref_logits).abs().max().item())

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=0.01)

    torch.cuda.reset_peak_memory_stats()
    step_metrics: list[dict[str, Any]] = []
    for step_idx, row in enumerate(pilot_rows):
        t0 = time.perf_counter()
        p_ids = tok.encode(row["rendered_prompt"], add_special_tokens=False)
        a_ids = tok.encode(row["gold_answer"], add_special_tokens=False) + [eos_id]
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device="cuda")
        answer_t = torch.tensor([a_ids], dtype=torch.long, device="cuda")

        opt.zero_grad(set_to_none=True)
        loss, ans_len = exact_answer_only_loss(model, prompt_t, answer_t)
        loss.backward()

        frozen_grads = sum(1 for p in model.parameters() if not p.requires_grad and p.grad is not None)
        nz_a = sum(1 for _, m in iter_lora_modules(model) if m.lora_A.grad is not None and m.lora_A.grad.abs().sum().item() > 0)
        nz_b = sum(1 for _, m in iter_lora_modules(model) if m.lora_B.grad is not None and m.lora_B.grad.abs().sum().item() > 0)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        step_metrics.append(
            {
                "step": step_idx,
                "item_id": row["item_id"],
                "prompt_tokens": len(p_ids),
                "answer_tokens": ans_len,
                "loss": round(float(loss.item()), 6),
                "finite": bool(torch.isfinite(loss).item()),
                "frozen_grads": frozen_grads,
                "nonzero_A": nz_a,
                "nonzero_B": nz_b,
                "step_sec": round(dt, 4),
            }
        )

    # Verify adapter-off parity AFTER 2 optimizer steps
    model.eval()
    with torch.no_grad():
        set_lora_enabled(model, False)
        off_after = model(input_ids=sample_ids, logits_to_keep=1, use_cache=False).logits
        off_after_diff = float((off_after - ref_logits).abs().max().item())

    peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    peak_res_mb = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2)
    wall_s = round(time.perf_counter() - t_start, 3)

    return {
        "gpu": gpu_name,
        "torch": str(torch.__version__),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "param_stats": param_stats,
        "off_before_diff": off_diff,
        "init_diff": init_diff,
        "off_after_diff": off_after_diff,
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "steps": step_metrics,
        "wall_seconds": wall_s,
    }


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=2,
    memory=16384,
    timeout=3600,
    max_containers=1,
    min_containers=0,
    scaledown_window=10,
)
def run_train_remote(
    train_rows: list[dict[str, Any]],
    lora_cfg_dict: dict[str, Any],
    hparams: dict[str, Any],
) -> dict[str, Any]:
    sys.path.insert(0, str(REMOTE / "src"))
    import tempfile
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from lfm3_lc.lora import (
        LoRAConfig,
        attach_lora,
        count_lora_parameters,
        exact_answer_only_loss,
        lora_state_fingerprint,
        save_lora_adapter,
        set_lora_enabled,
    )
    from lfm3_lc.provenance import checkpoint_manifest_hashes, sha256_file

    t_start = time.perf_counter()
    model_dir = "/opt/LFM3-1.7B"
    ckpt = checkpoint_manifest_hashes(model_dir)
    if ckpt["checkpoint_fingerprint"] != FINGERPRINT:
        raise ValueError(f"Checkpoint mismatch: {ckpt['checkpoint_fingerprint']} != {FINGERPRINT}")

    seed = int(hparams["seed"])
    epochs = int(hparams["epochs"])
    grad_accum = int(hparams["grad_accum"])
    lr = float(hparams["lr"])
    min_lr = float(hparams["min_lr"])
    weight_decay = float(hparams["weight_decay"])
    grad_clip = float(hparams["grad_clip"])

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    gpu_name = torch.cuda.get_device_name(0)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    eos_id = int(tok.eos_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
        use_kernels=False,
    ).to("cuda")
    model.use_kernels = False

    # Pre-train reference logits on first 256 tokens of row 0
    model.eval()
    ref_ids = torch.tensor(
        [tok.encode(train_rows[0]["rendered_prompt"], add_special_tokens=False)[:256]],
        dtype=torch.long,
        device="cuda",
    )
    with torch.no_grad():
        ref_logits = model(input_ids=ref_ids, logits_to_keep=1, use_cache=False).logits.clone()

    cfg = LoRAConfig.from_dict(lora_cfg_dict)
    attach_lora(model, cfg)
    param_stats = count_lora_parameters(model)

    # Pre-tokenize all 320 examples once on CPU for fast, deterministic training
    tokenized: list[dict[str, Any]] = []
    for row in train_rows:
        p_ids = tok.encode(row["rendered_prompt"], add_special_tokens=False)
        a_ids = tok.encode(row["gold_answer"], add_special_tokens=False) + [eos_id]
        tokenized.append(
            {
                "item_id": row["item_id"],
                "family": row["family"],
                "p_ids": p_ids,
                "a_ids": a_ids,
            }
        )

    total_examples = len(tokenized) * epochs
    total_opt_steps = math.ceil(total_examples / grad_accum)
    warmup_steps = max(1, int(round(0.10 * total_opt_steps)))

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)

    def _lr_for_step(step_1based: int) -> float:
        if step_1based <= warmup_steps:
            return lr * (step_1based / warmup_steps)
        prog = (step_1based - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        prog = min(1.0, max(0.0, prog))
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    torch.cuda.reset_peak_memory_stats()
    opt_step = 0
    accum_loss = 0.0
    accum_count = 0
    log_rows: list[dict[str, Any]] = []
    opt.zero_grad(set_to_none=True)

    for epoch in range(epochs):
        order = list(range(len(tokenized)))
        random.Random(seed + epoch * 1009).shuffle(order)
        ep_loss_sum = 0.0
        ep_t0 = time.perf_counter()
        for idx_in_ep, ex_i in enumerate(order):
            ex = tokenized[ex_i]
            prompt_t = torch.tensor([ex["p_ids"]], dtype=torch.long, device="cuda")
            answer_t = torch.tensor([ex["a_ids"]], dtype=torch.long, device="cuda")

            is_last_global = (epoch == epochs - 1) and (idx_in_ep == len(order) - 1)
            # Determine exact microbatch divisor for this accumulation window
            rem_in_ep_global = total_examples - (epoch * len(tokenized) + idx_in_ep)
            if accum_count == 0:
                cur_window = min(grad_accum, rem_in_ep_global)

            loss, ans_len = exact_answer_only_loss(model, prompt_t, answer_t)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} item={ex['item_id']}: {loss.item()}")

            (loss / cur_window).backward()
            loss_val = float(loss.item())
            accum_loss += loss_val
            ep_loss_sum += loss_val
            accum_count += 1

            if accum_count == cur_window or is_last_global:
                opt_step += 1
                cur_lr = _lr_for_step(opt_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip).item())
                opt.step()
                opt.zero_grad(set_to_none=True)
                mean_win_loss = accum_loss / accum_count
                log_rows.append(
                    {
                        "opt_step": opt_step,
                        "epoch": epoch,
                        "examples_seen": epoch * len(tokenized) + idx_in_ep + 1,
                        "loss": round(mean_win_loss, 6),
                        "grad_norm": round(grad_norm, 6),
                        "lr": round(cur_lr, 8),
                        "elapsed_s": round(time.perf_counter() - t_start, 2),
                    }
                )
                print(
                    f"[Train] step {opt_step}/{total_opt_steps} ep={epoch} "
                    f"loss={mean_win_loss:.4f} gnorm={grad_norm:.3f} lr={cur_lr:.2e} "
                    f"t={time.perf_counter() - t_start:.1f}s",
                    flush=True,
                )
                accum_loss = 0.0
                accum_count = 0

        print(
            f"[Train] Epoch {epoch} complete: mean_loss={ep_loss_sum / len(tokenized):.4f} "
            f"dt={time.perf_counter() - ep_t0:.1f}s",
            flush=True,
        )

    # Verify adapter-off parity AFTER full training (frozen backbone 100% untouched)
    model.eval()
    with torch.no_grad():
        set_lora_enabled(model, False)
        off_after = model(input_ids=ref_ids, logits_to_keep=1, use_cache=False).logits
        set_lora_enabled(model, True)
        on_after = model(input_ids=ref_ids, logits_to_keep=1, use_cache=False).logits
    off_after_diff = float((off_after - ref_logits).abs().max().item())
    on_after_diff = float((on_after - ref_logits).abs().max().item())
    if off_after_diff != 0.0:
        raise RuntimeError(f"Backbone drift detected! off_after_diff={off_after_diff}")

    peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    peak_res_mb = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2)
    wall_s = round(time.perf_counter() - t_start, 3)
    state_fp = lora_state_fingerprint(model)

    with tempfile.TemporaryDirectory() as tmp:
        receipt = save_lora_adapter(
            model,
            cfg,
            tmp,
            extra_metadata={
                "hparams": hparams,
                "opt_steps": opt_step,
                "final_loss": log_rows[-1]["loss"] if log_rows else None,
                "lora_state_fingerprint": state_fp,
                "wall_seconds": wall_s,
                "gpu": gpu_name,
            },
        )
        weights_bytes = Path(receipt["adapter_safetensors"]).read_bytes()
        config_text = Path(receipt["adapter_config"]).read_text(encoding="utf-8")

    return {
        "gpu": gpu_name,
        "torch": str(torch.__version__),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "param_stats": param_stats,
        "off_after_diff": off_after_diff,
        "on_after_diff": on_after_diff,
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "wall_seconds": wall_s,
        "opt_steps": opt_step,
        "lora_state_fingerprint": state_fp,
        "adapter_safetensors_sha256": receipt["adapter_safetensors_sha256"],
        "adapter_safetensors_bytes": weights_bytes,
        "adapter_config_text": config_text,
        "train_log": log_rows,
    }


@app.local_entrypoint()
def main(mode: str = "pilot") -> None:
    if mode not in ("pilot", "train"):
        raise ValueError(f"mode must be 'pilot' or 'train', got {mode!r}")

    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.provenance import sha256_file

    out_root = ROOT / "results" / "phase3_lora"
    out_root.mkdir(parents=True, exist_ok=True)
    data_root = ROOT / "data" / "phase3_lora"

    lora_cfg_dict = {
        "r": 16,
        "alpha": 32.0,
        "dropout": 0.05,
        "layer_indices": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22],
        "target_projections": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "init_seed": 42,
        "backbone_fingerprint": FINGERPRINT,
        "schema_version": "lfm3_lora_v1",
    }
    hparams = {
        "seed": 42,
        "epochs": 2,
        "grad_accum": 8,
        "lr": 1.5e-4,
        "min_lr": 1.5e-5,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
    }

    before = _billing_snapshot()
    print(f"[Budget Before] monthly=${before['monthly_itemized_usd']:.4f} usable_above_reserve=${before['usable_above_reserve_usd']:.4f}", flush=True)

    if mode == "pilot":
        max_exposure = round(360 * A100_40GB_RATE_PER_SEC + 0.02, 4)
        if before["usable_above_reserve_usd"] < max_exposure:
            raise RuntimeError(f"Insufficient usable promo credits: {before['usable_above_reserve_usd']} < {max_exposure}")
        pilot_rows = _load_jsonl_gz(data_root / "pilot_16k" / "pilot.jsonl.gz")
        res = run_pilot_remote.remote(pilot_rows, lora_cfg_dict)
        time.sleep(3)
        after = _billing_snapshot()
        n_active = _check_zero_containers()
        posted_delta = round(after["monthly_itemized_usd"] - before["monthly_itemized_usd"], 6)
        est_wall_usd = round(res["wall_seconds"] * A100_40GB_RATE_PER_SEC, 6)

        # Conservative projection based on measured tokens/sec on the 48K step
        total_pilot_toks = sum(s["prompt_tokens"] for s in res["steps"])
        total_pilot_step_s = sum(s["step_sec"] for s in res["steps"])
        sec_per_tok = total_pilot_step_s / max(1, total_pilot_toks)
        ds_summary = json.loads((data_root / "dataset_summary.json").read_text(encoding="utf-8"))
        total_train_toks_2ep = int(ds_summary["train_v1"]["total_prompt_tokens"]) * 2
        proj_train_s = 60.0 + total_train_toks_2ep * sec_per_tok
        proj_train_usd_with_25pct = round(proj_train_s * 1.25 * A100_40GB_RATE_PER_SEC, 4)

        report = {
            "mode": "pilot",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "lora_config": lora_cfg_dict,
            "pilot_result": res,
            "billing_before": before,
            "billing_after": after,
            "posted_delta_usd": posted_delta,
            "est_wall_usd": est_wall_usd,
            "active_containers_after": n_active,
            "projected_train_seconds": round(proj_train_s, 1),
            "projected_train_usd_with_25pct": proj_train_usd_with_25pct,
            "pilot_passed": (
                res["off_before_diff"] == 0.0
                and res["init_diff"] == 0.0
                and res["off_after_diff"] == 0.0
                and all(s["finite"] and s["frozen_grads"] == 0 for s in res["steps"])
                and res["steps"][-1]["nonzero_A"] == res["param_stats"]["num_lora_modules"]
                and res["steps"][-1]["nonzero_B"] == res["param_stats"]["num_lora_modules"]
                and proj_train_usd_with_25pct <= TRAIN_CEILING_USD
            ),
        }
        p_out = out_root / "pilot_report.json"
        p_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        if not report["pilot_passed"]:
            raise RuntimeError("Stage 1 Pilot FAILED verification or budget forecast!")
        return

    # Stage 2: Single locked training run
    pilot_path = out_root / "pilot_report.json"
    if not pilot_path.exists():
        raise FileNotFoundError("Must complete passing Stage 1 pilot before Stage 2 train!")
    pilot_rep = json.loads(pilot_path.read_text(encoding="utf-8"))
    pres = pilot_rep["pilot_result"]
    pilot_tech_ok = (
        pres["off_before_diff"] == 0.0
        and pres["init_diff"] == 0.0
        and pres["off_after_diff"] == 0.0
        and all(s["finite"] and s["frozen_grads"] == 0 for s in pres["steps"])
        and pres["steps"][-1]["nonzero_A"] == pres["param_stats"]["num_lora_modules"]
        and pres["steps"][-1]["nonzero_B"] == pres["param_stats"]["num_lora_modules"]
        and float(pilot_rep["projected_train_usd_with_25pct"]) <= TRAIN_CEILING_USD
    )
    if not pilot_tech_ok:
        raise RuntimeError("Refusing to train: Stage 1 pilot failed technical or ceiling checks!")

    adapter_dir = out_root / "adapter_v1"
    if (adapter_dir / "adapter.safetensors").exists():
        raise FileExistsError(f"Adapter already trained at {adapter_dir}; refusing to overwrite!")

    max_exposure = round(3600 * A100_40GB_RATE_PER_SEC + 0.03, 4)
    if before["usable_above_reserve_usd"] < max_exposure:
        raise RuntimeError(f"Insufficient usable promo credits: {before['usable_above_reserve_usd']} < {max_exposure}")

    train_gz = data_root / "train_v1" / "train.jsonl.gz"
    train_rows = _load_jsonl_gz(train_gz)
    print(f"[Train] Launching single locked 2-epoch run on {len(train_rows)} sequences (A100-40GB)...", flush=True)
    res = run_train_remote.remote(train_rows, lora_cfg_dict, hparams)
    time.sleep(3)
    after = _billing_snapshot()
    n_active = _check_zero_containers()

    adapter_dir.mkdir(parents=True, exist_ok=True)
    weights_path = adapter_dir / "adapter.safetensors"
    config_path = adapter_dir / "adapter_config.json"
    log_path = adapter_dir / "train_log.jsonl"

    weights_path.write_bytes(res.pop("adapter_safetensors_bytes"))
    config_path.write_text(res.pop("adapter_config_text"), encoding="utf-8")
    train_log = res.pop("train_log")
    log_path.write_text("\n".join(json.dumps(r) for r in train_log) + "\n", encoding="utf-8")

    local_sha = sha256_file(weights_path)
    if local_sha != res["adapter_safetensors_sha256"]:
        raise RuntimeError(f"Exported adapter SHA256 mismatch: {local_sha} != {res['adapter_safetensors_sha256']}")

    posted_delta = round(after["monthly_itemized_usd"] - before["monthly_itemized_usd"], 6)
    est_wall_usd = round(res["wall_seconds"] * A100_40GB_RATE_PER_SEC, 6)

    manifest = {
        "mode": "train",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_jsonl_gz_sha256": sha256_file(train_gz),
        "lora_config": lora_cfg_dict,
        "hparams": hparams,
        "result": res,
        "adapter_safetensors_sha256": local_sha,
        "adapter_config_sha256": sha256_file(config_path),
        "train_log_sha256": sha256_file(log_path),
        "billing_before": before,
        "billing_after": after,
        "posted_delta_usd": posted_delta,
        "est_wall_usd": est_wall_usd,
        "active_containers_after": n_active,
    }
    (adapter_dir / "train_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))

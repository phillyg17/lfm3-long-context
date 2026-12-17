# Phase 3 LoRA Training Protocol (Frozen — 8K–48K Crowding Curriculum)

**Frozen:** 2026-12-16 UTC (prior to Stage 2 training; updated from initial 4K–16K draft after Stage 1 pilot showed low 16K loss `0.038`/`0.0009` and only `8.45 GB` VRAM on `A100-40GB`)  
**Target Model:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751` (`checkpoint_fingerprint = 877972c76376710f377f06b5`, BF16 SDPA)  
**Policy:** Single locked training run (`$0` cash; Modal free promotional credits only; `$4.00` safety reserve preserved; `$0.25` pilot ceiling + `$2.75` training ceiling; `timeout = 3600s` on `A100-40GB`).

## Adapter Specification
- **Implementation:** Pure-PyTorch `LoRALinear` (`src/lfm3_lc/lora.py`, zero `peft` dependency, FP32 adapter weights, `safetensors` serialization).
- **Target Layers:** All 11 attention layers (`[2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]`: 6 global + 5 sliding). All 13 short-conv layers, 24 MLPs, norms, and tied embeddings remain frozen (`requires_grad=False`).
- **Target Projections:** `q_proj`, `k_proj`, `v_proj`, `o_proj` (`44` modules, `2,342,912` trainable parameters = `0.135%`).
- **Hyperparameters:** `r = 16`, `alpha = 32.0`, `dropout = 0.05`, `init_seed = 42`, `seed = 42`, `epochs = 2`, `batch_size = 1`, `grad_accum = 8` (`80` optimizer steps over `320 × 2 = 640` sequences), `AdamW` (`lr = 1.5e-4`, `min_lr = 1.5e-5`, `betas = (0.9, 0.95)`, `weight_decay = 0.01`, `grad_clip = 1.0`, `10%` linear warmup + cosine decay), `gradient_checkpointing_enable(use_reentrant=False)`, `use_cache = False`, `use_kernels = False`, exact answer+EOS-only loss via `logits_to_keep = answer_len + 1`.

## Isolated Data Pins (0 Collisions vs. 1,716 Historical Prompts & 317,911 UUIDs)
- `data/phase3_lora/train_v1/train.jsonl.gz` (`320` sequences, `6,308,152` prompt tokens, `8K–48K` crowding curriculum + short replay, `max 49,160` tokens): `10bda7c80be1559bd0ad03c5e2a3a9bfbf33e005e9c61af7ea67dedcf825cbbd`
- `data/phase3_lora/pilot_16k/pilot.jsonl.gz` (`2` disposable `16K + 48K` sequences, `max 49,119` tokens): `6910aac3b55484052abc307506a7810d155bae7a58b5cd232a92aa648376f3f7`
- `data/phase3_lora/local_gate_16k/gate.jsonl.gz` (`48` local 16K pairs): `54f17a6951307843d80efb701237839fd1ac0b798c82bd3678a12ec18fc7081a`
- `data/phase3_lora/isolation_audit.json`: `61b4688cf38fd0e6e058b7110d5e244c830548470266265355b8c36ec437d0f1`

## Code SHA256 Pins
- `src/lfm3_lc/lora.py`: `468cd75a8e96920c8bf12b6e19e527aef0fdc5eab721df5b2e8004253eda3ace`
- `src/lfm3_lc/phase3_lora.py`: `a132be67e0b6c49ab5883f8505a954aab29f216ff72c3b8f591908665987c2b7`
- `scripts/prepare_phase3_lora_data.py`: `2410985efc22f1e2a87611d2e885252e4c8d71ac6e22c218e659f278ebd0c710`
- `scripts/modal_phase3_lora_train.py`: `35a480492876b244909b44f365ca85e06705d08c69bca434b9f0d9e35b96396c`
- `scripts/run_phase3_local_guards.py`: `0b5dac8d45183e3c81e559a955d1b14934e0db3a9660ced017d7090c9937519e`
- `scripts/modal_phase3_lora_eval.py`: `3fc8ae7eb011da9dc003fbf39576d87cb925b75506fb2e28dc1a20bd6f3fdf25`
- `scripts/analyze_phase3_lora.py`: `37c9f93d046a6c48ffc0a8acc732320214978762a77c31faa3efed5acf569871`
- `tests/test_phase3_lora.py`: `d35e1f1f49b8d6ee53edd9d803ae8de4803a6a7588088b5eca00e9bd6e347fb4`

## Stage 1 Pilot Pass Criteria (Required Before Stage 2)
1. Exact `0.0` Adapter-OFF full-vocab logit diff before and after 2 optimizer steps (`16K` + `48K`).
2. `0` gradients on frozen backbone parameters; `44/44` nonzero LoRA `A` and `B` gradients by step 2; finite loss; peak VRAM safely `< 40 GB`.
3. Measured step time projects total 2-epoch training + 25% contingency `<= $2.25` on Modal `A100-40GB`.

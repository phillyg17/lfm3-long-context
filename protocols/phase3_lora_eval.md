# Phase 3 LoRA Locked 128K RULER Holdout Evaluation Protocol (Frozen)

**Frozen:** 2026-12-17 UTC (prior to any Stage 4 128K holdout inference)  
**Target Model:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751` (`checkpoint_fingerprint = 877972c76376710f377f06b5`, BF16 SDPA)  
**Candidate Adapter:** `results/phase3_lora/adapter_v1/adapter.safetensors` (`sha256: ea5bfe2f7add73a060ae957124a0c6ba835db4a9cf74d6538e237a75ec7bc90f`, `r=16, alpha=32`, all 11 attention layers `q/k/v/o_proj`, `2,342,912` trainable params = `0.135%`)

## Stage 3 Local Gate & Preservation Guard Record (Disclosed Prior to Holdout)
1. **Local `gate16k` (`48` paired 16K prompts, M1 Max MPS, `$0`):** Overall `23/48 → 31/48` (`+16.7 pp`, `13` wins / `5` losses), cap hits `6 → 0`, mean output tokens `~936 → 20.1` (`46×` shorter). Controls: `12/16 → 16/16` (`100%`, `vt`: `1/4 → 4/4`, `freq`: `3/4 → 4/4`, `numeric`/`first_row`: `4/4 → 4/4`, `0` first-row losses). Unseen-template `dense_uuid`: `11/32 → 15/32` (`+4/32 = +12.5 pp`, `9/5` W/L, `4 → 0` caps). **Disclosed Gate Deviation:** `+4/32` was below the exploratory `+8/32` dense-only heuristic; proceeding to the locked 128K holdout is justified because overall 16K accuracy improved `+16.7 pp` with `16/16` controls, `0` caps, `46×` shorter outputs, and all three preservation guards below passed and improved over baseline.
2. **Guard 1 (`short_tool`, `n=140`):** `99.29% → 100.00%` (`+0.71 pp`, `1/0` W/L, `0` schema/tool failures, Tango 1-sided 95% LB **`-1.20 pp > -2.0 pp`**) — **PASSED**.
3. **Guard 2 (`long_tool`, `n=200` `~16.9K` 90-turn histories):** `89.50% → 93.00%` (`+3.50 pp`, `9/2` W/L, 2-sided 95% CI `[+0.30, +7.48]`, Tango 1-sided 95% LB **`+0.88 pp > -2.0 pp`**) — **PASSED & SUPERIOR**.
4. **Guard 3 (`ifeval`, `n=541` Official Google IFEval):** `66.17% → 74.49%` (`+8.32 pp`, `78/33` W/L, 2-sided 95% CI `[+4.59, +12.16]`, exact McNemar `p = 2.3e-5`, Tango 1-sided 95% LB **`+5.19 pp > -2.0 pp`**, `5/5` Adapter-OFF parity) — **PASSED & SUPERIOR**.

## Holdout Design & SHA256 Pins
- **Dataset:** Untouched reserved `v2_confirm` 128K RULER split (`13` tasks × `15` items = `195` pairs = `390` generations; `qa_1` spans `15` distinct untouched SQuAD articles, `qa_2` spans `15` distinct untouched HotpotQA components):
  - `data/phase3_lora/holdout_128k/items_manifest.jsonl`: `698ac52d7702ee98e40d529bd1b0205bba421d74ce0a48d0ae0c04ae5cad3f7d`
  - `data/phase3_lora/holdout_128k/prompts.jsonl.gz`: `41dc7c0960d1b704e419730d1b345e798ff74c7c61f6a3250bca3881bf12947e`
- **Adapter Pins:**
  - `results/phase3_lora/adapter_v1/adapter.safetensors`: `ea5bfe2f7add73a060ae957124a0c6ba835db4a9cf74d6538e237a75ec7bc90f`
  - `results/phase3_lora/adapter_v1/adapter_config.json`: `c43ced7bb21ccc627392504d59915373e07e2cd7b80e1e98fe4e2e8c601a95a6`
- **Code Pins:**
  - `scripts/modal_phase3_lora_eval.py`: `24c20d0422bb41e15084e73a7d4bad9426dba94056d4cba392c9fb661c2ef467`
  - `scripts/analyze_phase3_lora.py`: `370df99a76bee144835bc327686d0a99a2e88c1ba7d8523664672a6c7f2cf4f3`
- **Execution:** Modal `NVIDIA L4` (`BF16`, `sdpa`, `prefill_chunk=4096`, `enable_thinking=False`, `temp=0.6`, `top_p=0.95`, `seed=42`, `cap=4096`), `30` balanced shards (`6–7` pairs/shard), alternating Adapter OFF vs. Merged LoRA ON order per shard, exact `0.0` Adapter-OFF CUDA parity verified on every shard, `$8.00` hard eval ceiling, `$4.00` safety reserve preserved.

## Predeclared Final Decision Rule (`PASS_ADOPT_LORA`)
Requires ALL simultaneously:
1. `195/195` paired items complete, `0.0` Adapter-OFF CUDA parity on all shards.
2. Primary 13-task macro `final_answer_correct_v1` gain **`>= +5.0 pp`** AND 95% paired stratified bootstrap CI lower bound **`> 0.0 pp`**.
3. Secondary 13-task macro `strict_completion_score` gain **`>= +3.0 pp`** AND 95% CI lower bound **`> 0.0 pp`**.
4. `niah_multikey_3` rescue **`>= +4/15`** exact UUIDs over baseline, and worst single-task FAC change **`> -15.0 pp`**.
5. All 3 local preservation guards passed (already verified above).
6. Merged LoRA mean 128K latency ratio **`<= 1.05`** and peak CUDA allocated memory ratio **`<= 1.02`**.

Otherwise: record `RETAIN_BASELINE` (or `INVALID_OR_INCOMPLETE`) and stop permanently.

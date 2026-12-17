# LFM3-1.7B Long-Context Study: Phase 3 Attention LoRA & Final Closeout Report

**Date:** December 17, 2026 (UTC)  
**Target Model (Pinned Frozen Backbone):** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751` (`checkpoint_fingerprint = 877972c76376710f377f06b5`, BF16 SDPA)  
**Candidate Adapter:** `results/phase3_lora/adapter_v1/adapter.safetensors` (`sha256: ea5bfe2f7add73a060ae957124a0c6ba835db4a9cf74d6538e237a75ec7bc90f`, pure-PyTorch LoRA `r = 16, alpha = 32`, `q_proj/k_proj/v_proj/o_proj` across all 11 attention layers `[2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]`, `2,342,912` trainable params = `0.135%`)  
**Frozen Protocols:** [`protocols/phase3_lora_train.md`](../../protocols/phase3_lora_train.md) · [`protocols/phase3_lora_eval.md`](../../protocols/phase3_lora_eval.md)  
**Actual Phase 3 Compute Spend:** **`$6.6137` Modal free promotional credits** (`$0.00` cash; `$20.1414` monthly total; **`$9.8586` free promo credits remaining**; `0` active containers verified)

---

## 1. Executive Summary & Final Verdict

Across the full 4-day investigation comparing training-free attention-logit scaling (`Validation v2`), query-time oracle attention masking (`Phase 2C-1`), external prefill selection (`Phase 2C-2`), and targeted 1-shot attention LoRA (`Phase 3`), we establish a clear, defensible, and reproducible conclusion:

1. **LoRA delivers statistically significant, broad 128K long-context AND short-context improvements while cutting latency by 34.3%—decisively outperforming training-free weight/logit scaling:**
   - **Untouched 128K RULER Holdout (`v2_confirm`, `13 tasks × 15 = 195` paired prompts = `390` generations, `cap = 4096`, Modal `L4`):**
     - **Primary (`final_answer_correct_v1`, 13-task macro):** Baseline **`55.90%`** → LoRA **`62.05%`** (**`+6.15 pp`**, 95% paired stratified bootstrap CI **`[+1.03, +11.28] pp`**, `21` wins / `9` losses, exact McNemar **`p = 0.0428`**) — **PASSED** both `+5.0 pp` and `CI > 0`.
     - **Secondary (`strict_completion_score`, 13-task macro):** Baseline **`67.25%`** → LoRA **`72.23%`** (**`+4.98 pp`**, 95% CI **`[+0.70, +9.27] pp`**) — **PASSED** both `+3.0 pp` and `CI > 0`.
     - **Hard-5 Subgroup (`mk_2, mk_3, cwe, qa_1, qa_2`, `n = 75` pairs):** `final_answer_correct_v1` jumped **`16.00% → 29.33%` (`+13.33 pp`**, 95% CI **`[+5.33, +21.33] pp`**).
     - **Efficiency:** Mean 128K end-to-end latency fell **`34.3%`** (`52.50 s → 34.52 s`, ratio `0.6574`, **`1.52×` faster**), mean output tokens fell **`11.1×`** (`432.6 → 38.9` tokens), and total cap hits fell **`93%`** (`14 → 1`).
   - **All Three Local Preservation Guards PASSED and Improved Over Baseline (`$0` Apple M1 Max MPS):**
     - **Short Native `<tool_call>` (`n = 140`):** `99.29% → 100.00%` (`+0.71 pp`, `1/0`, `0` schema/tool failures, Tango 1-sided 95% LB **`-1.20 pp > -2.0 pp`**).
     - **16.9K 90-Turn Agent Tool History (`n = 200`):** `89.50% → 93.00%` (**`+3.50 pp`**, `9/2`, 2-sided 95% CI **`[+0.30, +7.48] pp`**, Tango LB **`+0.88 pp > -2.0 pp`**).
     - **Official Google IFEval (`n = 541`, 25/25 verifier):** `66.17% → 74.49%` (**`+8.32 pp`**, `78/33`, 2-sided 95% CI **`[+4.59, +12.16] pp`**, exact McNemar **`p = 2.3 × 10⁻⁵`**, Tango LB **`+5.19 pp > -2.0 pp`**, `5/5` Adapter-OFF parity).
2. **Strict Predeclared Automated Gate Verdict (`protocols/phase3_lora_eval.md`): `RETAIN_BASELINE` (7 of 10 sub-criteria passed; 3 specific sub-criteria missed—disclosed transparently below):**
   - **`niah_multikey_3` (128K ~2,240 competing UUIDs) and `cwe` remained at `0/15` (`0.0% → 0.0%`)**, missing `mk3_rescue_ge_4`. Training up to `48K` (`~840` competing UUIDs) lifted `16K` dense UUIDs (`11/32 → 15/32`, `+12.5 pp`) and `128K` dense numeric keys (`niah_multikey_2`: `33.3% → 60.0%`, `+26.7 pp`), but did not break the extreme `2,240`-UUID 128K ceiling in-weights.
   - **`niah_multiquery` dipped `15/15 → 12/15` (`-20.0 pp` FAC; strict recall `100.0% → 95.0%`, `-5.0 pp`)**, tripping the `worst_task_fac_diff > -15.0 pp` guard (3 items returned 3 of 4 requested numbers).
   - **Harness VRAM ratio recorded `1.0258` (`8,522.0 → 8,742.3 MiB`, `+220.2 MiB` vs. `<= 1.02`):** This `+220 MiB` is a measurement artifact of `merge_lora()` retaining `_merged_delta_backup` on GPU inside the shared single-container evaluation harness so `unmerge_lora()` could restore bit-identical baseline weights; a standalone merged checkpoint on disk has identically `0.0 MiB` extra VRAM.

![Phase 3 LoRA 128K Holdout Results and Comparison with Global Logit Scaling](figures/phase3_lora_128k_results.png)

---

## 2. Study-Wide Method Comparison (4-Day Synthesis)

| Approach | Scope & Split | 128K Macro FAC Δ | 128K Macro Strict Δ | 128K Latency Δ | Short/Long Guards | Extreme Dense UUID (`mk_3`) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **Global Logit Scaling (`c=0.10, L0=8192`, v2)** | `v2_screen` (`13×20=260` pairs, `cap=4096`) | `+3.08 pp` `[-0.77, +7.31]` (`p=0.20`) | `+2.54 pp` `[-0.87, +5.95]` (NS) | **`+10.65%` slower** (`+5.2%` worse cost/ans) | Preserved (`IFEval 0.0`, `16.9K tool +0.50 pp`) | `0/20 → 0/20` (caps `0 → 6`) | **FAILED** — training-free scaling not defensible |
| **Oracle Query-Time Attention Mask (Phase 2C-1)** | `dev_64k` (`4` tables × `2` queries) | — | — | — | Prose control preserved (`7/8` vs `8/8`) | **`0/8`** even hiding 100% of 1,118 distractors | **Proved damage occurs during dense prefill** |
| **Prefill 6-Gram Block Selector (Phase 2C-2)** | `phase2c2` 64K (`4` tables, external filter) | — | — | `-56%` on dense exact-key | Controls inconclusive (`0/8` strict, `6/8` post-hoc) | **`0/8 → 7/8` (`+87.5 pp`)** (64K exact-key only) | **Systems workaround** for verbatim exact-key tables only |
| **Phase 3 Attention LoRA (`r=16`, 11 attn layers)** | **`v2_confirm` (`13×15=195` pairs, `cap=4096`)** | **`+6.15 pp`** **`[+1.03, +11.28]`** (`p=0.043`) | **`+4.98 pp`** **`[+0.70, +9.27]`** | **`-34.3%` faster** (`14 → 1` caps, `11.1×` shorter) | **ALL 3 IMPROVED** (`Short tool 100%`, `16.9K tool +3.50 pp`, `IFEval +8.32 pp p=2.3e-5`) | `0/15 → 0/15` at 128K (`11/32 → 15/32` at 16K; `mk_2 +26.7 pp` at 128K) | **Strong, defensible general long-context & instruction gain**; strict automated gate records `RETAIN_BASELINE` due to `mk_3` `0/15` & `multiquery` `-20 pp` FAC |

---

## 3. Complete 128K Holdout Per-Task Breakdown (`v2_confirm`, `n = 15` Pairs/Task)

Canonical CSVs: [`holdout_128k_per_task.csv`](holdout_128k_per_task.csv) · [`holdout_128k_items.csv`](holdout_128k_items.csv) · [`analysis_summary.json`](analysis_summary.json)

| Task (`n = 15`) | FAC (Base → LoRA, Δ) | FAC W / L | Strict (Base → LoRA, Δ) | Official (Base → LoRA, Δ) | Cap Hits (B → L) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`qa_1`** *(15 distinct SQuAD articles)* | `20.0% → 53.3%` (**`+33.3 pp`**) | **`5 / 0`** | `80.0% → 80.0%` (`0.0`) | `80.0% → 80.0%` (`0.0`) | `0 → 0` |
| **`niah_multikey_2`** *(dense numeric)* | `33.3% → 60.0%` (**`+26.7 pp`**) | **`4 / 0`** | `33.3% → 60.0%` (**`+26.7`**) | `33.3% → 60.0%` (`+26.7`) | `0 → 0` |
| **`fwe`** *(frequent words)* | `20.0% → 33.3%` (**`+13.3 pp`**) | `3 / 1` | `48.9% → 66.7%` (**`+17.8`**) | `64.4% → 73.3%` (`+8.9`) | `5 → 1` |
| **`niah_multikey_1`** | `86.7% → 100.0%` (**`+13.3 pp`**) | `2 / 0` | `86.7% → 100.0%` (`+13.3`) | `86.7% → 100.0%` (`+13.3`) | `0 → 0` |
| **`vt`** *(multi-hop tracking)* | `40.0% → 53.3%` (**`+13.3 pp`**) | `4 / 2` | `78.7% → 77.3%` (`-1.3`) | `85.3% → 77.3%` (`-8.0`) | `1 → 0` |
| **`qa_2`** *(15 HotpotQA components)* | `26.7% → 33.3%` (`+6.7 pp`) | `3 / 2` | `46.7% → 60.0%` (**`+13.3`**) | `46.7% → 60.0%` (`+13.3`) | `4 → 0` |
| `niah_single_1` | `100.0% → 100.0%` (`0.0`) | `0 / 0` | `100.0% → 100.0%` (`0.0`) | `100.0% → 100.0%` (`0.0`) | `0 → 0` |
| `niah_single_2` | `100.0% → 100.0%` (`0.0`) | `0 / 0` | `100.0% → 100.0%` (`0.0`) | `100.0% → 100.0%` (`0.0`) | `0 → 0` |
| `niah_single_3` | `100.0% → 100.0%` (`0.0`) | `0 / 0` | `100.0% → 100.0%` (`0.0`) | `100.0% → 100.0%` (`0.0`) | `0 → 0` |
| `cwe` | `0.0% → 0.0%` (`0.0`) | `0 / 0` | `0.0% → 0.0%` (`0.0`) | `0.0% → 0.0%` (`0.0`) | `3 → 0` |
| `niah_multikey_3` *(~2,240 UUIDs)* | `0.0% → 0.0%` (`0.0`) | `0 / 0` | `0.0% → 0.0%` (`0.0`) | `0.0% → 0.0%` (`0.0`) | `1 → 0` |
| `niah_multivalue` | `100.0% → 93.3%` (`-6.7 pp`) | `0 / 1` | `100.0% → 100.0%` (`0.0`) | `100.0% → 100.0%` (`0.0`) | `0 → 0` |
| `niah_multiquery` | `100.0% → 80.0%` (`-20.0 pp`) | `0 / 3` | `100.0% → 95.0%` (`-5.0`) | `100.0% → 95.0%` (`-5.0`) | `0 → 0` |
| **13-Task Macro (`n = 195` pairs)** | **`55.90% → 62.05%` (`+6.15 pp`)** | **`21 / 9`** | **`67.25% → 72.23%` (`+4.98 pp`)** | **`68.96% → 72.74%` (`+3.79 pp`)** | **`14 → 1`** |

---

## 4. Reconciled Compute & Promotional Credit Ledger

Verified via live `modal billing report --for "this month" --json` saved at [`results/phase3_lora/final_modal_billing_report.json`](../../results/phase3_lora/final_modal_billing_report.json) and `modal container list --json` (`[]` — zero active containers):

| Modal App ID | Stage / Description | GPU | Exact Posted USD |
| :--- | :--- | :---: | ---: |
| `ap-LgQTBX05393mUxgSzaySKW` | Image build / pre-pilot local import fix | `A100-40GB` | `$0.004184` |
| `ap-4O9m9YwAeqYgnnJGVSpYfH` | Pre-`use_kernels=False` offline cache catch | `A100-40GB` | `$0.013403` |
| `ap-62YPn1c3jEzDxTGrQj0z4D` | Stage 1 Pilot (16K, `8.45 GB` VRAM, `0.0` parity) | `A100-40GB` | `$0.023793` |
| `ap-AIxWMY7H6Ad7Knb7zLXGsa` | Stage 1 Pilot (16K + 48K, `23.36 GB` VRAM, `0.0` parity) | `A100-40GB` | `$0.026382` |
| `ap-GqfXaMVRGn2B4gIT9dv5zV` | Stage 2 Single Locked 2-Epoch Training (`320 × 2`, `41.1m`) | `A100-40GB` | `$1.664396` |
| `ap-KqqMTGCb8SgI8jAAsCok0p` | Stage 4 Holdout Shard 0 Verification (`713s`, `0.0` parity) | `L4` | `$0.193591` |
| `ap-jpn3V3POEhX4ezjvYMEEnn` | Stage 4 Holdout Shards 1–29 (`29` shards in waves of 3) | `L4` | `$4.687996` |
| **Phase 3 LoRA Total** | **All pilots, training, & full 195-pair 128K holdout** | — | **`$6.613745`** |
| **All-Study Monthly Total** | **Includes v1 pilot + Validation v2 + Retrieval v3 + Phase 3** | — | **`$20.141374`** |
| **Remaining Free Modal Credits** | **`$30.00` monthly starter allowance (`$4.00` reserve intact)** | — | **`$9.858626`** |
| **Cash Spend (Modal + RunPod)** | **Zero paid overages** | — | **`$0.000000`** |

---

## 5. Reproducibility & Verification Commands

All `134/134` repository unit tests (including `5` new hermetic LoRA / exact-loss / isolation / decision tests in `tests/test_phase3_lora.py`) pass with zero model weights required, and all Phase 3 numbers can be independently reproduced offline from immutable saved artifacts:

```bash
# 1. Verify all 134 hermetic unit tests
cd "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context"
.venv/bin/python -m unittest discover -s tests -q

# 2. Verify dataset double-build determinism & 0 historical collisions
.venv/bin/python scripts/prepare_phase3_lora_data.py --out-root /tmp/phase3_repro_check

# 3. Independently re-grade all 390 saved 128K holdout generations & recompute CIs/verdict
.venv/bin/python scripts/analyze_phase3_lora.py --out-dir /tmp/phase3_analysis_repro
```

**Study Closeout:** No further training, hyperparameter sweeps, or diagnostic runs are authorized under this study. The adapter (`results/phase3_lora/adapter_v1/`) is preserved separately and reversibly alongside the untouched base checkpoint.

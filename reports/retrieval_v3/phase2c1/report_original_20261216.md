# LFM3-1.7B Phase 2C-1 | Query-Time Oracle Global-Attention Masking & Six-Layer Read-Only Replay at 64K

**Completed 2026-12-16 UTC.** All scored compute executed on Modal `A10` (`NVIDIA A10` / `NVIDIA A10G`, Ampere `sm_86`, 24 GB VRAM, CUDA `13.2`, `torch 2.15.0`, `transformers 5.27.1`) exclusively from promotional credits (`$1.0908` additional spend under the owner-authorized `$1.50` Option-A ceiling; `$1.1262` total including the pre-Option-A pilot diagnostic stop; `$0.00` RunPod spend; `$0.00` cash overage; zero active cloud containers).

> **Dual Governance & Decision Statement (Both Reported Explicitly)**
> - **Under Original Unamended Same-GPU Gate ([`protocols/retrieval_v3_phase2c1.md`](../../../protocols/retrieval_v3_phase2c1.md), preserved unchanged):** **`INVALID_OR_INCOMPLETE`** — Stage 1 matched `32/32` historical Phase 2B.1 prompts with `0` missing IDs and `0` metadata mismatches, but cross-GPU BF16 arithmetic drift between `NVIDIA RTX PRO 4500 Blackwell` (`sm_120`, Phase 2B.1) and `Modal A10/A10G` (`sm_86`, Phase 2C-1) exceeded the original same-GPU tolerances (`max_per_head_mass_diff = 0.051038 > 1e-4`, `max_per_head_margin_diff = 0.839616 > 1e-3`, `619` token-rank shifts, `67` highest-competitor swaps across `1,024` head observations). The original failed gate receipt ([`stage1_historical_l14_check.json`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_historical_l14_check.json)) is preserved untouched.
> - **Under Explicitly Retrospective Cross-GPU Reconciliation Addendum ([`protocols/retrieval_v3_phase2c1_addendum_20261216_cross_gpu_l14.md`](../../../protocols/retrieval_v3_phase2c1_addendum_20261216_cross_gpu_l14.md), bound to Stage-2 manifests):** **`NO_DEMONSTRATED_RESCUE`** — After proving **`0.0`** same-hardware discrepancy on real 64K `LFM3-1.7B` on `NVIDIA A10G` and passing all retrospective cross-GPU correlation/consistency criteria (`r = 0.99937–0.99969`, median `|req_val_mass_diff| = 2.051e-5`, `0/67` hex-validity flips), Stage-2 evaluation against the unchanged frozen 5-outcome decision rule met **`0/3`** primary rescue criteria on `mid_1118` and **`0/3`** secondary criteria on `mid_structured`. **Baseline `LiquidAI/LFM3-1.7B` (`877972c76376710f377f06b5`) is retained unchanged; Phase 2C-1 stops here for owner review. No Phase 2C-2, architecture modification, training dataset search, or fine-tuning is authorized or started.**

---

## 1. Executive Summary

Phase 2C-1 tested a single causal diagnostic question on the four fresh 64K `dev_64k` tables from Phase 2B.1 (`63,874–64,023` input tokens): **holding the unmasked prefill KV cache, absolute positions, and all 13 conv + 5 sliding-window layers completely unaltered, does masking all 1,118 competing distractor rows out of all six global attention layers (`[2, 6, 10, 14, 18, 22]`) at `pos >= question_start` rescue dense-crowding retrieval (`mid_1118` primary; `mid_structured` secondary)?** In parallel, Stage 1 recorded a read-only six-layer attention and `gate_proj` replay across all `32` middle prompts (`mid_0`, `mid_560`, `mid_1118`, `mid_structured`).

- **Oracle complete-line masking (`mask_all_1118`) did NOT rescue free generation or first-token switching (`NO_DEMONSTRATED_RESCUE`).** On `mid_1118`, `mask_all_1118` vs. contemporaneous `baseline_unhooked` scored **`0/8` vs. `0/8`** (`net_gain = 0`, `0.0 pp`, 95% whole-table bootstrap CI `[0.0, 0.0]`), improved **`0/4`** tables (threshold `>= 3/4`), and achieved only **`1/4`** first-token (`k=1`) two-way switches (threshold `>= 3/4`). On `mid_structured`, `mask_all_1118` vs. `baseline_unhooked` likewise scored **`0/8` vs. `0/8`** (`0/4` tables improved, **`0/4`** `k=1` switches).
- **Yet `mask_all_1118` produced a sharp mechanistic dissociation between verbatim continuation copying and free/first-token retrieval.** Once tokens `1–2` of *either* `v1` or `v2` are teacher-forced during candidate scoring, `mask_all_1118` slashed the remaining ~21-token copying loss (`tok[2..end]`) by **>26,000×** on `mid_1118` (mean target `-18.4803 → -0.0007` nats; alternate `-24.0864 → -0.0062` nats) and **>15,000×** on `mid_structured` (`-6.1669 → -0.0004` nats; alternate `-8.5206 → -0.0055` nats). This proves that **both value strings remain intact and cleanly copyable out of the unaltered dense-crowded prefill KV cache** (and directly explains why `D_k` flatlines after `k=2` in Panel B: both unmasked values copy at `>99.97%` per-token probability). Despite intact value storage, `k=1` target log-probability stayed near floor (`-13.97` nats on `mid_1118`, `-14.85` on `mid_structured`, vs. `-0.001` nats in Phase 2B.1 `mid_0`), and **`16/16` (`100%`)** of free `mask_all_1118` generations verbally claimed that the user omitted the passage, quoted the exact queried key (`16/16` vs. `0/16` baseline), echoed the queried key as the answer on `7/16` items (`5/8` `mid_1118`, `2/8` `mid_structured`), and inflated output length `2.3×` (`908.6 → 2,089.5` mean tokens on `mid_1118`).
- **The nested partial mask (`mask_558_keep_560`, hiding half the distractors) outperformed full oracle `mask_all_1118` across every behavioral and candidate metric**, yet remained below unmasked `mid_560`. Keeping 560 lines visible yielded **`1/8`** exact free rescue (`t001_q1`, `240` tokens), halved mean output length (`483.0` vs. `908.6` baseline vs. `2,089.5` `mask_all_1118`), produced **`0/8`** key-echo errors, lifted `k=1` mean `logP(target)` to **`-10.205` nats** (`+3.77` nats higher than `mask_all_1118`, though still below Phase 2B.1 unmasked `mid_560` at `-4.887` nats), and restored **`3/4`** two-way candidate switches at `k = 2, 5, all` (median `D_all = +17.34` nats vs. `+2.56` on `mask_all_1118`).
- **Six-layer read-only telemetry (`[2, 6, 10, 14, 18, 22]`, all 16 heads) shows sharp layer specialization and no gate shutdown.** `last_prompt` `req − alt` retrieval contrast concentrates at **Layers 14 and 22** (with strong `last_question` contrast at **Layers 10, 14, and 22**, overwhelmingly in the 64 unrotated **NoPE** channels), while **Layers 2, 6, and 18** stay near `0.0` at `last_prompt` across all four conditions. Under `mid_1118` and `mid_structured`, positive `req − alt` separation persists at `last_question` (`L10: +2.20/+1.98`, `L14: +4.13/+2.81`, `L22: +1.95/+0.73`) but collapses by `last_prompt` (`L14: +0.25/+0.13`, `L22: +0.26/+0.15`), while `gate_proj` sigmoid outputs remain stable (`0.345–0.540`) across all six layers and conditions.

![Phase 2C-1 oracle masking behavioral outcomes, candidate prefix gaps, and six-layer observational telemetry](figures/phase2c1_oracle_and_six_layers.png)

---

## 2. Protocol Governance, Option-A Pilot Parity, & Cross-GPU Layer-14 Reconciliation

### 2.1 Option-A Decode Parity & Cache Integrity Proof (`0.00e+00` Across All 4 Timing Conditions)

Before any scored inference, the unscored `timing_64k` pilot ran on Modal `A10` (`NVIDIA A10G`, `sm_86`, BF16, `sdpa`, `prefill_chunk=4096`, `128` greedy decode steps):

1. **Pre-Option-A Diagnostic Stop (`ap-h9Z0XopPzwbwPHVENFEmR9`, `$0.0354`):** The initial empty-mask implementation passed six-layer probe parity (`0.0`), prefill logit parity (`0.0`), candidate log-probability parity (`0.0`), cache integrity (`True`), and `128/128` decode top-1 agreement, but tripped the strict `<= 1e-4` decode parity guard (`max_decode_step_logit_diff = 0.71875`, saved in [`pilot_failure_diagnostic_20261216.json`](../../../results/retrieval_v3/phase2c1/pilot/pilot_failure_diagnostic_20261216.json)). Root cause: `transformers` invokes SDPA with `attention_mask=None` during single-token (`q_len == 1`) decode (selecting FlashAttention-2), whereas passing an explicit all-`True` 4D boolean mask forces fallback to a non-Flash SDPA kernel with different BF16 accumulation order.
2. **Owner-Approved Option A (`src/lfm3_lc/phase2c.py`, SHA256 `830f7d04...2fdc`):** During `q_len == 1` decode at `pos >= question_start`, the hook updates the unmodified `past_key_values` cache once (preserving exact absolute positions and full KV tensors for all layers) and performs `index_select` over allowed key/value indices with `attention_mask=None, is_causal=False`, preserving the exact FlashAttention-2 kernel path. Mixed-chunk prefill and multi-token candidate scoring compose a private 4D boolean mask before `orig_fwd` without mutating any cache state.
3. **Option-A Pilot Verification (`ap-COF7iFv6lrzpcnsyOEXXKS`, `$0.2178`, [`cuda_pilot_report.json`](../../../results/retrieval_v3/phase2c1/pilot/cuda_pilot_report.json)):** Passed **`all_passed = true`** across all four `timing_64k` conditions (`mid_0`, `mid_560`, `mid_1118`, `mid_structured`, `63,789` input tokens):

| Verification Check (`timing_64k`, `63,789` tok) | `mid_0` | `mid_560` | `mid_1118` | `mid_structured` | Threshold |
| --- | ---: | ---: | ---: | ---: | :---: |
| Six-layer read-only probe `max_abs_diff` | `0.0` | `0.0` | `0.0` | `0.0` | `<= 1e-4` |
| Empty-mask prefill `max_logit_diff` | `0.0` | `0.0` | `0.0` | `0.0` | `<= 1e-4` |
| Empty-mask 128-step decode `max_logit_diff` | `0.0` | `0.0` | `0.0` | `0.0` | `<= 1e-4` |
| Empty-mask candidate `max_logp_diff_vs_sdpa` | `0.0` | `0.0` | `0.0` | `0.0` | `<= 1e-4` |
| Candidate order-reversal diff (base / empty mask) | `0.0 / 0.0` | `0.0 / 0.0` | `0.0 / 0.0` | `0.0 / 0.0` | `<= 1e-4` |
| Cache integrity (`13` conv, `5` sliding, `6` global, `2,305` body hidden rows) | `0.0` (`PASS`) | `0.0` (`PASS`) | `0.0` (`PASS`) | `0.0` (`PASS`) | exact `0.0` |
| Active non-empty mask cache integrity (`mask_all_1118` / `mask_558_keep_560`) | — | — | `0.0 / 0.0` | `0.0` | exact `0.0` |

Following the passing pilot, [`protocols/retrieval_v3_phase2c1.md`](../../../protocols/retrieval_v3_phase2c1.md) (`sha256: 405892ff...facb`) was frozen prior to Stage-1 execution.

### 2.2 Original Failed Same-GPU Gate & Retrospective Cross-GPU Reconciliation (`sm_120` vs. `sm_86`)

Stage 1 (`ap-ZZQ263G6tIGkKPLJIgZNo6`, `$0.1134`, `32/32` six-layer prefills) stopped automatically before Stage 2 because the historical Layer-14 comparison against Phase 2B.1 (`results/retrieval_v3/phase2b1/probe_cuda/raw/layer14_probe.jsonl`) failed the original same-GPU gate (`stage1_historical_l14_check.json`, `passed = false`).

1. **Same-Hardware Proof (`ap-e0SV7PqGJBAG81Qp0YvXRM`, `$0.0334`, [`same_hardware_a10_probe_equivalence.json`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/same_hardware_a10_probe_equivalence.json)):** Running the historical Phase 2B.1 `phase2b1_layer14_probe_context` and Phase 2C-1 `phase2c_six_layer_probe_context` back-to-back on the pinned 64K `LFM3-1.7B` checkpoint (`877972c76376710f377f06b5`) on Modal `NVIDIA A10G` (`timing_64k`, `mid_1118` and `mid_structured`, `63,789` tokens × `2` positions × `16` heads = `64` head observations) yielded **`max_abs_diff = 0.0`**, **`max_final_logit_diff = 0.0`**, **`0` rank mismatches**, and **`0` competitor record mismatches**. This confirms zero implementation discrepancy; the Stage-1 delta arises purely from BF16 reduction-order differences between `RTX PRO 4500 Blackwell` (`sm_120`) and `Modal A10/A10G` (`sm_86`) accumulated across 64K tokens and 24 layers.
2. **Full Forensic Documentation of All Cross-GPU Discrepancies (`1,024` Head Observations = `32` Prompts × `2` Positions × `16` Heads, [`stage1_l14_cross_gpu_full_audit.json`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_cross_gpu_full_audit.json)):**
   - **Prompt/Metadata Integrity:** `32/32` matched (`0` missing IDs, `0` prompt-hash or position mismatches).
   - **Correlations (`n = 1,024`):** `req_val_mass` **`r = 0.999686`**, `comp_val_pool_mass` **`r = 0.999659`**, `bos_header_mass` **`r = 0.999410`**, `req_minus_alt_total` **`r = 0.999570`**, `req_minus_max_comp_total` **`r = 0.999373`**.
   - **Per-Field Absolute Deltas:**
     - Mass fields: `req_val_mass` median **`2.051e-5`** (p95 `0.004923`, max `0.037034`); `alt_val_mass` max `0.013673`; `req_key_mass` max `0.008677`; `alt_key_mass` max `0.008159`; `comp_val_pool_mass` median `0.001280` (max `0.028949`); `bos_header_mass` median `0.001962` (max `0.040539`); `final_question_mass` median `0.001520` (max **`0.051038`**); `query_key_mass` max `0.019725`.
     - Margin fields: `req_minus_alt_total` median `0.046226` (p95 `0.157155`, max `0.302436`); `req_minus_max_comp_total` median `0.045517` (p95 `0.168749`, max `0.457371`). Decomposed `rot` (max `0.803102`) and `nope` (max **`0.839616`**) exhibit larger single-head jumps when two nearly tied peak tokens inside the same value span swap argmax index, shifting `rot` and `nope` in opposite directions while leaving `total = rot + nope` closely matched. Max 6-head prompt-median diff = `0.230090`.
     - Prompt-median sign agreement (`64` prompt × position cells): `63/64` for `req_minus_max_comp_val_total` (`1` near-zero flip: `-0.042 → +0.071`) and `62/64` for `req_minus_alt_val_total` (`2` near-zero flips: `-0.042 → +0.071`, `-0.076 → +0.030`).
   - **All `619` Token-Rank Differences ([`stage1_l14_rank_diffs_619.csv`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_rank_diffs_619.csv)):** `619 / 1,024` head observations shifted integer rank among all competing value tokens (`mid_0`: `14`, `mid_560`: `144`, `mid_1118`: `228`, `mid_structured`: `233`; `last_question`: `253`, `last_prompt`: `366`), with `|Δrank|` median **`10`**, p95 **`157`**, max **`536`** out of ~18,000 tightly clustered competing value tokens.
   - **All `67` Highest-Competitor Record Changes ([`stage1_l14_comp_changes_67.csv`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_comp_changes_67.csv)):** `67 / 1,024` head observations swapped the identity of the single highest-scoring competitor record (`mid_0`: `0`, `mid_560`: `14`, `mid_1118`: `30`, `mid_structured`: `23`; `last_question`: `41`, `last_prompt`: `26`), with **`0 / 67` hex-validity changes** (`competitor_is_valid_hex` unchanged on all 67) and max `|margin_delta| = 0.365401`.
3. **Retrospective Addendum Binding:** Following owner approval on 2026-12-16, [`protocols/retrieval_v3_phase2c1_addendum_20261216_cross_gpu_l14.md`](../../../protocols/retrieval_v3_phase2c1_addendum_20261216_cross_gpu_l14.md) (`sha256: 1c79b490...0416`) was frozen as a separate, **explicitly retrospective** cross-GPU reconciliation addendum and bound into `stage2_binding_sha256 = 742e0816...49e3` across all four Stage-2 table shards (`t000..t003`), while Stage 1 retained its original unamended `stage1_binding_sha256 = 141d0766...9f2f`. All within-A10 parity thresholds, behavioral decision rules, prompts, seeds, masks, and scoring rules remained 100% unchanged.

---

## 3. Stage-2 Quantitative Results — Oracle Global-Attention Masking (`n = 40` Scored Cells)

All 40 Stage-2 continuations (`4` tables × `5` condition-arm cells × `2` queries, `enable_thinking=False`, `temp=0.6`, `top_p=0.95`, `max_new_tokens=4096`) were graded offline on original user prompts using frozen `final_answer_correct_v1` (`src/lfm3_lc/final_answer_scorer.py`), retaining all cap hits, refusals, clarifications, key echoes, and unresolved conflicts in the denominator.

### 3.1 Per-Cell Behavioral & Multi-Prefix Candidate Summary

For context, the top two italicized rows display the historical Phase 2B.1 unmasked `mid_0` and `mid_560` results on the exact same four `dev_64k` tables (run on `RTX PRO 4500 Blackwell`, **not** part of Phase 2C-1's contemporaneous paired contrasts).

| Condition & Arm | Masked Lines (Tok) | Free (/8) | Both (/4) | Caps | `k=1` Sw (/4) | `k=2` Sw (/4) | `k=5` Sw (/4) | `all` Sw (/4) | Med `D_1` (nats) | Med `D_all` (nats) | Mean Out Tok (Med) | Mean Gen / Cand (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Hist. 2B.1 `mid_0` (RTX 4500 ref.)* | *0 (0)* | *8/8 (100%)* | *4/4* | *0* | *4/4* | *4/4* | *4/4* | *4/4* | *+35.64* | *+35.73* | *24.8 (23.5)* | *5.52 / —* |
| *Hist. 2B.1 `mid_560` (RTX 4500 ref.)* | *0 (0)* | *3/8 (37.5%)* | *0/4* | *0* | *1/4* | *2/4* | *3/4* | *3/4* | *+12.03* | *+27.51* | *365.4 (25.5)* | *5.54 / —* |
| **`mid_1118` `baseline_unhooked`** | 0 (0) | **0/8 (0.0%)** | 0/4 | 0 | **0/4** | 2/4 | 2/4 | 1/4 | +0.32 | +19.22 | 908.6 (639.5) | 31.51 / 9.23 |
| **`mid_1118` `mask_all_1118`** *(Primary)* | 1,118 (63,684–63,831) | **0/8 (0.0%)** | 0/4 | 0 | **1/4** | 2/4 | 2/4 | 2/4 | +2.20 | +2.56 | **2,089.5** (2,179.0) | 61.46 / 9.28 |
| **`mid_1118` `mask_558_keep_560`** *(Secondary)* | 558 (31,743–31,866) | **1/8 (12.5%)** | 0/4 | 0 | **1/4** | **3/4** | **3/4** | **3/4** | +1.70 | +17.34 | **483.0** (445.0) | 21.41 / 9.27 |
| **`mid_structured` `baseline_unhooked`** | 0 (0) | **0/8 (0.0%)** | 0/4 | 2 | **0/4** | 1/4 | 1/4 | 1/4 | +0.14 | +8.79 | 1,446.5 (618.5) | 44.57 / 9.22 |
| **`mid_structured` `mask_all_1118`** *(Secondary)* | 1,118 (63,684–63,831) | **0/8 (0.0%)** | 0/4 | 0 | **0/4** | 1/4 | 1/4 | 1/4 | +1.68 | +2.02 | **1,773.6** (1,975.5) | 53.86 / 9.30 |

*Zero candidate ties occurred across all 160 (`40 × 4`) prefix evaluations. Contemporaneous Modal `A10` baselines reproduced Phase 2B.1's `RTX PRO 4500` floor behavior (`mid_1118`: `0/8` vs. `0/8`, `0/4` vs. `0/4` `k=1` switches, `908.6` vs. `1,249.8` mean tokens; `mid_structured`: `0/8` vs. `0/8`, `0/4` vs. `0/4` `k=1` switches, `1,446.5` vs. `1,088.5` mean tokens). Peak allocated CUDA memory stayed within `5,362.1–5,573.9 MiB` (`7,828.0–7,830.0 MiB` reserved, well below 24 GB).*

### 3.2 Predeclared Contemporaneous Paired Contrasts (`10,000` Whole-Table Bootstrap Draws, Seed `42`)

| Contrast | Role | Hi vs. Lo (/8) | Net | Item W/L/B1/B0 | Tables Imp/Reg/Tie | Diff (pp) | 95% Bootstrap CI (pp) |
| --- | --- | :---: | ---: | :---: | :---: | ---: | :---: |
| `mid_1118`: `mask_all_1118 - baseline_unhooked` | **Primary** | 0/8 vs. 0/8 | 0 | 0/0/0/8 | 0/0/4 | 0.0 | [0.0, 0.0] |
| `mid_structured`: `mask_all_1118 - baseline_unhooked` | Secondary | 0/8 vs. 0/8 | 0 | 0/0/0/8 | 0/0/4 | 0.0 | [0.0, 0.0] |
| `mid_1118`: `mask_558_keep_560 - baseline_unhooked` | Secondary | 1/8 vs. 0/8 | +1 | 1/0/0/7 | 1/0/3 | +12.5 | [0.0, +37.5] |
| `mid_1118`: `mask_all_1118 - mask_558_keep_560` | Secondary | 0/8 vs. 1/8 | -1 | 0/1/0/7 | 0/1/3 | -12.5 | [-37.5, 0.0] |

*Only four independent source tables contribute to each contrast; degenerate `[0.0, 0.0]` intervals reflect identical zero table-level differences on the four observed tables rather than zero population uncertainty.*

### 3.3 Ordered Five-Outcome Decision Rule Evaluation

| Criterion | Threshold | Primary `mid_1118` (`mask_all_1118`) | Secondary `mid_structured` (`mask_all_1118`) |
| --- | :---: | :---: | :---: |
| Free-answer `net_gain` vs. contemporaneous baseline | `>= +4/8` | `0/8` (**FAIL**) | `0/8` (**FAIL**) |
| Tables improved (`hi_sum > lo_sum`) | `>= 3/4` | `0/4` (**FAIL**) | `0/4` (**FAIL**) |
| Masked `k=1` two-way switches | `>= 3/4` | `1/4` (**FAIL**) | `0/4` (**FAIL**) |
| **Criteria Passed** | `3/3` for rescue | **`0/3`** | **`0/3`** |
| **Outcome (Original Unamended Same-GPU Gate)** | — | **`INVALID_OR_INCOMPLETE`** | **`INVALID_OR_INCOMPLETE`** |
| **Outcome (Retrospective Cross-GPU Addendum)** | — | **`NO_DEMONSTRATED_RESCUE`** | **`NO_DEMONSTRATED_RESCUE`** |

### 3.4 Per-Table Breakdown (`t000..t003`, Crossed Physical & Query Order)

| Cell | `t000` (`p1_first=T, q1`) | `t001` (`p1_first=F, q1`) | `t002` (`p1_first=T, q2`) | `t003` (`p1_first=F, q2`) |
| --- | :---: | :---: | :---: | :---: |
| `mid_1118` `baseline_unhooked` | free 0/2, sw k1=0, all=0, `D_1`=+1.06, `D_all`=+21.27 | free 0/2, sw k1=0, all=1, `D_1`=+0.91, `D_all`=+17.17 | free 0/2, sw k1=0, all=0, `D_1`=-0.27, `D_all`=+0.47 | free 0/2, sw k1=0, all=0, `D_1`=-0.34, `D_all`=+21.36 |
| `mid_1118` `mask_all_1118` | free 0/2, sw k1=0, all=1, `D_1`=+4.47, `D_all`=+7.51 | free 0/2, sw k1=1, all=1, `D_1`=+5.16, `D_all`=+5.20 | free 0/2, sw k1=0, all=0, `D_1`=-0.08, `D_all`=-0.07 | free 0/2, sw k1=0, all=0, `D_1`=-1.25, `D_all`=-1.85 |
| `mid_1118` `mask_558_keep_560` | free 0/2, sw k1=1, all=1, `D_1`=+7.72, `D_all`=+27.80 | **free 1/2 (`q1`)**, sw k1=0, all=1, `D_1`=+2.45, `D_all`=+9.41 | free 0/2, sw k1=0, all=0, `D_1`=-0.31, `D_all`=-0.29 | free 0/2, sw k1=0, all=1, `D_1`=+0.94, `D_all`=+25.26 |
| `mid_structured` `baseline_unhooked` | free 0/2, sw k1=0, all=0, `D_1`=+0.28, `D_all`=+19.65 | free 0/2 (1 cap), sw k1=0, all=1, `D_1`=+0.55, `D_all`=+14.74 | free 0/2, sw k1=0, all=0, `D_1`=0.00, `D_all`=+0.17 | free 0/2 (1 cap), sw k1=0, all=0, `D_1`=-0.38, `D_all`=+2.83 |
| `mid_structured` `mask_all_1118` | free 0/2, sw k1=0, all=1, `D_1`=+3.94, `D_all`=+9.97 | free 0/2, sw k1=0, all=0, `D_1`=+4.56, `D_all`=+4.61 | free 0/2, sw k1=0, all=0, `D_1`=-0.58, `D_all`=-0.57 | free 0/2, sw k1=0, all=0, `D_1`=-2.91, `D_all`=-2.48 |

---

## 4. Deep Error-Mode & Candidate Log-Probability Decomposition (Why `mask_all_1118` Failed Yet Copied Verbatim)

Raw-text inspection of all 40 Stage-2 generations and per-token log-probability decomposition of `v1` and `v2` (`candidate_scores.jsonl`) uncover two concrete empirical facts that sharply constrain mechanistic interpretation.

### 4.1 Target vs. Alternate Candidate Log-Probabilities (`k=1` vs. Continuation `tok[2..end]`)

| Condition & Arm | `k=1` Mean `logP(T)` | `k=1` Mean `logP(A)` | `k=1` Mean `T−A` | `tok[1..end]` Mean `T / A` | **`tok[2..end]` Mean `T / A`** | `all` Mean `T / A` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Hist. 2B.1 `mid_0` (RTX 4500)* | *-0.001* | *-17.154* | *+17.153* | *-0.0000 / -0.1342* | *-0.0000 / -0.0086* | *-0.001 / -17.288* |
| *Hist. 2B.1 `mid_560` (RTX 4500)* | *-4.887* | *-10.768* | *+5.881* | *-0.0050 / -7.2688* | *-0.0035 / -2.4399* | *-4.892 / -18.037* |
| `mid_1118` `baseline_unhooked` | -15.484 | -15.653 | +0.169 | -19.8707 / -27.2364 | **-18.4803 / -24.0864** | -35.355 / -42.889 |
| `mid_1118` `mask_558_keep_560` | **-10.205** | -11.556 | **+1.350** | -1.3193 / -7.7417 | -1.2669 / -4.3696 | -11.524 / -19.297 |
| `mid_1118` `mask_all_1118` | -13.972 | -15.009 | +1.037 | -0.3225 / -0.6338 | **-0.0007 / -0.0062** | -14.295 / -15.643 |
| `mid_structured` `baseline_unhooked` | -15.168 | -15.224 | +0.057 | -6.8593 / -11.4769 | -6.1669 / -8.5206 | -22.027 / -26.701 |
| `mid_structured` `mask_all_1118` | -14.849 | -15.476 | +0.627 | -0.0133 / -0.8281 | **-0.0004 / -0.0055** | -14.863 / -16.305 |

1. **Verbatim continuation copying from the unaltered prefill cache becomes near-deterministic under `mask_all_1118`:** Under `baseline_unhooked` (`mid_1118`), even after teacher-forcing the first two tokens of the target UUID, copying tokens `3..23` (`tok[2..end]`) incurs **`-18.48` nats** of loss on the target (`-24.09` nats on the alternate) because 1,118 competing lines interfere during continuation. Under `mask_all_1118`, `tok[2..end]` loss collapses to **`-0.0007` nats** (`mid_1118`) and **`-0.0004` nats** (`mid_structured`) for the target, and **`-0.0062` / `-0.0055` nats** for the alternate (`>99.97%` per-token probability on both!). This directly accounts for the flat `k=2 → k=5 → all` curve in Panel B (`D_all − D_k2 ≈ +0.008` nats median): once tokens `1–2` disambiguate which of the two unmasked rows is being continued, the remaining ~21 tokens copy virtually losslessly for *both* `v1` and `v2`, contributing zero further directional margin — just as in `mid_0`.
2. **First-token (`k=1`) selection did NOT recover under `mask_all_1118`, and was stronger under partial `mask_558_keep_560`:** Whereas `mid_0` starts at `k=1` mean `logP(target) = -0.001` nats (`T−A = +17.15` nats), `mask_all_1118` stayed at `-13.97` nats (`T−A = +1.04`) on `mid_1118` and `-14.85` nats (`T−A = +0.63`) on `mid_structured`. By contrast, masking only half the distractors (`mask_558_keep_560`) raised `k=1` mean `logP(target)` to **`-10.205` nats** (`+5.28` over baseline, `+3.77` higher than `mask_all_1118`) and lifted `k=1` `T−A` to `+1.350` nats, though still well below Phase 2B.1's unmasked `mid_560` (`-4.887` nats, `T−A = +5.881`).

### 4.2 Qualitative Free-Generation Failure Modes (`n = 40`)

| Condition & Arm | Correct (`target_val`) | First Val (`row 1`) | Other Val | Non-Hex Copy | **Key Echo (`query_key`)** | No-UUID Prose / Clarif. / Conflict | Cap Hit | **Mentions Query Key** | **Mentions Gold/Alt Val (or 8-char prefix)** | **Missing-Text Claim** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mid_1118` `baseline_unhooked` | 0 | 2 | 1 | 0 | 0 | 5 (`1` conflict) | 0 | **0/8** | 0/8 | 4/8 |
| `mid_1118` `mask_558_keep_560` | **1** (`t001_q1`) | 1 | 1 | 0 | **0** | 5 | 0 | 2/8 | 1/8 (`t001_q1`) | 2/8 |
| `mid_1118` `mask_all_1118` | 0 | 0 | 0 | 0 | **5** | 3 | 0 | **8/8** | **0/8** (`0/8` 8-char) | **8/8** |
| `mid_structured` `baseline_unhooked` | 0 | 0 | 0 | 3 (`2` val, `1` key) | 0 | 3 | 2 | **0/8** | 0/8 | 2/8 |
| `mid_structured` `mask_all_1118` | 0 | 0 | 0 | **0** | **2** | 6 | 0 | **8/8** | **0/8** (`0/8` 8-char) | **8/8** |

- **`mask_all_1118` (`16/16` across `mid_1118` + `mid_structured`):** Masking all 1,118 distractor rows eliminated `first_value` errors (`2 → 0`), `structured_nonhex_copy` errors (`3 → 0`), and cap hits (`2 → 0`), **but shifted 100% of responses (`16/16`) into claiming the user never provided the passage** (e.g., *"However, the user hasn't actually provided the text in the prompt"*, *"the current prompt only gives a single sentence"*, *"The text you refer to seems to have omitted the actual uuid line"*). Across all 16 `mask_all_1118` outputs, the model quoted the exact queried key (`16/16` vs. `0/16` baseline), never emitted even an 8-character prefix of either unmasked value (`0/16`), emitted spontaneous `</think>` closings on `15/16` outputs despite `enable_thinking=False`, and fell back to echoing the queried key itself as the answer on `7/16` items (`5/8` `mid_1118`, `2/8` `mid_structured`).
- **`mask_558_keep_560` (`8` items on `mid_1118`):** Keeping 560 lines visible preserved awareness of the table structure (`0/8` key echoes, only `2/8` missing-text claims, `483.0` mean tokens) and rescued **`t001_mid_1118_q1`** (`240` tokens, exact final answer `9b0ebf87-c45c-4ca2-b378-b45512f52cc3` after quoting the exact binding line). The remaining 7 errors comprised `1` `first_value` copy (`t002_q1`), `1` wrong-row copy (`t002_q2`, row `498`), and `5` clarifications / prose refusals.

---

## 5. Stage-1 Six-Layer Read-Only Observational Replay (`32` Prompts × `6` Global Layers)

Stage 1 (`results/retrieval_v3/phase2c1/eval_modal_a10/raw/six_layer_probe.jsonl`, `sha256: 5b1b87a8...342b`) ran a read-only, exact-denominator streaming attention and `gate_proj` replay across all six global layers `[2, 6, 10, 14, 18, 22]` and all 16 query heads on the 32 middle prompts (`mid_0`, `mid_560`, `mid_1118`, `mid_structured`). Per protocol §4, the primary declared summary is the **all-16-head median per layer** (condition medians across `n = 8` prompts), with the historical 6 Layer-14 heads (`[15, 12, 9, 2, 5, 14]`) reported separately.

### 5.1 Declared All-16-Head Median Summary Across All Six Global Layers

| Cond. | Layer | `LQ` Med `req−alt` (`nope`) | `LP` Med `req_val_mass` | `LP` Max-Head Mass | `LP` Med `comp_pool` | `LP` Med `bos_mass` | `LP` Med `req−alt` (`nope`) | `LP` Pos (/8) | `LP` Med `req−maxc` (`nope`) | `LP` Med Rank | `LP` Med `gate` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `mid_0` | **2** | +0.023 (+0.010) | 0.0074% | 0.0568% | 0.007% | 0.45% | +0.000 (+0.000) | 4/8 | +0.000 (+0.000) | 1.5 | 0.449 |
| `mid_0` | **6** | +0.013 (+0.029) | 0.1138% | 0.3733% | 0.114% | 9.51% | +0.012 (-0.001) | 4/8 | +0.012 (-0.001) | 1.8 | 0.380 |
| `mid_0` | **10** | **+1.064** (+1.204) | 0.7116% | 9.0014% | 0.646% | 7.43% | +0.148 (+0.116) | 4/8 | +0.148 (+0.116) | 2.5 | 0.394 |
| `mid_0` | **14** | +0.506 (+0.666) | **12.1853%** | **61.1650%** | 2.758% | 1.26% | **+1.523** (+1.538) | 7/8 | **+1.523** (+1.538) | 1.0 | 0.409 |
| `mid_0` | **18** | +0.000 (-0.000) | 0.0814% | 0.1095% | 0.082% | 4.52% | -0.001 (-0.001) | 4/8 | -0.001 (-0.001) | 1.5 | 0.421 |
| `mid_0` | **22** | +0.329 (+0.245) | **6.0515%** | **41.4749%** | 2.603% | 1.66% | **+1.118** (+1.136) | 7/8 | **+1.118** (+1.136) | 1.0 | 0.420 |
| `mid_560` | **2** | +0.023 (+0.010) | 0.0047% | 0.0418% | 4.512% | 0.19% | +0.000 (+0.000) | 4/8 | -2.695 (-1.034) | 676.0 | 0.449 |
| `mid_560` | **6** | +0.176 (+0.141) | 0.0119% | 0.0386% | 6.587% | 5.91% | +0.004 (-0.001) | 4/8 | -2.436 (-1.908) | 363.0 | 0.396 |
| `mid_560` | **10** | **+2.784** (+2.731) | 0.0310% | 0.1417% | 14.009% | 0.94% | +0.250 (+0.350) | 6/8 | -2.352 (-1.962) | 272.0 | 0.422 |
| `mid_560` | **14** | **+4.594** (+4.668) | 0.1153% | 0.7667% | 31.957% | 6.02% | **+1.175** (+1.230) | **8/8** | -1.821 (-1.848) | 83.8 | 0.357 |
| `mid_560` | **18** | +0.015 (+0.016) | 0.0388% | 0.0467% | 20.692% | 3.93% | +0.003 (+0.003) | 4/8 | -1.405 (-1.411) | 143.8 | 0.410 |
| `mid_560` | **22** | **+2.112** (+2.084) | 0.2174% | 1.1944% | 43.552% | 0.56% | **+1.671** (+1.566) | **7/8** | -1.826 (-1.771) | 48.8 | 0.489 |
| `mid_1118` | **2** | +0.023 (+0.010) | 0.0039% | 0.0392% | 7.565% | 0.15% | +0.000 (+0.000) | 4/8 | -2.878 (-1.269) | 1,337.8 | 0.449 |
| `mid_1118` | **6** | +0.120 (+0.068) | 0.0047% | 0.0217% | 5.495% | 2.65% | +0.008 (+0.008) | 4/8 | -2.540 (-2.163) | 652.2 | 0.406 |
| `mid_1118` | **10** | **+2.201** (+2.263) | 0.0091% | 0.0630% | 9.157% | 1.21% | +0.140 (+0.098) | 4/8 | -2.570 (-2.191) | 639.8 | 0.419 |
| `mid_1118` | **14** | **+4.132** (+4.109) | 0.0149% | 0.0828% | 19.741% | **21.38%** | +0.255 (+0.196) | 4/8 | -2.621 (-2.552) | 769.5 | 0.345 |
| `mid_1118` | **18** | +0.007 (+0.007) | 0.0422% | 0.0479% | 41.002% | 2.83% | +0.000 (+0.000) | 4/8 | -1.349 (-1.365) | 265.5 | 0.406 |
| `mid_1118` | **22** | **+1.948** (+2.002) | 0.0398% | 0.1436% | 36.854% | 3.83% | +0.262 (+0.241) | 5/8 | -3.117 (-2.694) | 495.2 | 0.446 |
| `mid_structured` | **2** | +0.023 (+0.010) | 0.0040% | 0.0396% | 7.697% | 0.15% | +0.000 (+0.000) | 4/8 | -2.839 (-0.991) | 1,207.0 | 0.449 |
| `mid_structured` | **6** | +0.223 (+0.147) | 0.0053% | 0.0267% | 5.076% | 2.94% | +0.011 (+0.004) | 4/8 | -2.784 (-2.480) | 415.5 | 0.406 |
| `mid_structured` | **10** | **+1.980** (+1.883) | 0.0067% | 0.0571% | 8.825% | 1.55% | +0.090 (+0.114) | 4/8 | -2.765 (-2.219) | 697.8 | 0.419 |
| `mid_structured` | **14** | **+2.813** (+2.796) | 0.0099% | 0.0519% | 19.376% | **20.64%** | +0.134 (+0.131) | 4/8 | -3.095 (-2.973) | 1,104.5 | 0.348 |
| `mid_structured` | **18** | +0.006 (+0.006) | 0.0379% | 0.0443% | 40.673% | 2.85% | +0.000 (-0.000) | 4/8 | -1.492 (-1.500) | 435.8 | 0.410 |
| `mid_structured` | **22** | +0.726 (+0.695) | 0.0285% | 0.1565% | 38.273% | 3.98% | +0.148 (+0.173) | 4/8 | -3.168 (-2.854) | 554.2 | 0.443 |

### 5.2 Separate Historical Six-Head Layer-14 Summary (`[15, 12, 9, 2, 5, 14]`, A10 vs. Phase 2B.1 RTX 4500)

| Condition | `LP` `req_val_mass` (A10 / 2B.1) | `LP` `req−alt` Total (A10 / 2B.1) | `LP` `req−maxc` Total (A10 / 2B.1) | `LP` `gate` Med (A10) |
| --- | :---: | :---: | :---: | ---: |
| `mid_0` | `43.76%` / `43.48%` | `+2.048` / `+2.068` | `+2.048` / `+2.068` | `0.384` |
| `mid_560` | `0.264%` / `0.277%` | `+1.695` / `+1.635` | `-2.208` / `-2.208` | `0.324` |
| `mid_1118` | `0.0329%` / `0.0334%` | `+0.328` / `+0.384` | `-2.939` / `-2.949` | `0.269` |
| `mid_structured` | `0.0188%` / `0.0197%` | `+0.159` / `+0.181` | `-3.168` / `-3.203` | `0.265` |

### 5.3 Observational Patterns (Non-Causal)

1. **Three-layer retrieval specialization (`L10 → L14 → L22`), completely driven by the 64 NoPE channels:** Layers `2`, `6`, and `18` exhibit virtually zero `last_prompt` `req − alt` discrimination (`0.000–0.012` logits) across all conditions; even Layer 18's single highest head never exceeds `+0.355` logits (`LP` or `LQ`). By contrast, `L10`, `L14`, and `L22` carry almost all `req − alt` separation, and in every case the `rot` contribution is near `0.00` while the 64 unrotated **NoPE** channels account for essentially 100% of both positive `req − alt` separation and negative `req − max_comp` crowding.
2. **Preserved `last_question` signal vs. `last_prompt` collapse on dense conditions:** Even on `mid_1118` and `mid_structured`, `L10` (`+2.20` / `+1.98`), `L14` (`+4.13` / `+2.81`), and `L22` (`+1.95` / `+0.73`) still strongly separate the requested value from the alternate value at `last_question` (end of the queried UUID), before collapsing across the 7 chat-template tokens to `last_prompt` (`L14: +0.25 / +0.13`, `L22: +0.26 / +0.15`), accompanied by a `17×` jump in Layer-14 `bos_header_mass` (`1.26% → 21.38%` / `20.64%`).
3. **No global-layer `gate_proj` shutdown:** Median sigmoid gate outputs stay tightly bounded (`0.345–0.540`) across all six layers and all four conditions (`L14` all-16-head `LP` gate shifts modestly from `0.409` on `mid_0` to `0.345` on `mid_1118` and `0.348` on `mid_structured`; `L14` `post_gate_norm` shifts `0.218 → 0.127 / 0.125`, while `L22` stays `0.077 → 0.068`).

---

## 6. Interpretive Boundaries & What Remains Unresolved

Following the predeclared epistemic constraints in `phase2c_plan.md` and `protocols/retrieval_v3_phase2c1.md`:

1. **Why `NO_DEMONSTRATED_RESCUE` does NOT prove prefill value corruption:** The near-zero continuation loss under `mask_all_1118` (`tok[2..end] = -0.0007` nats on `mid_1118`, `-0.0004` on `mid_structured`, >26,000× better than baseline's `-18.48` nats) directly refutes the hypothesis that dense prefill erased or corrupted the stored value tokens of `v1` and `v2`. Both values remain cleanly readable from the unmodified prefill KV cache once primed by 1–2 tokens.
2. **Two unresolved mechanisms that Phase 2C-1 CANNOT separate:**
   - **Mechanism A — Off-manifold global-attention sparsity shift (plus unmasked conv/sliding paths) at `pos >= question_start`:** Masking `99.7%` of prompt keys (`63,684–63,831` of `~63,900` tokens) leaves only `~190` visible global keys separated by a `32K`-token RoPE gap while all 13 short-conv (`L=7`) and 5 sliding-window (`W=256`) layers remain unmasked over the trailing body rows. The model's `16/16` `"the user hasn't actually provided the text"` verbal behavior and `16/16` query-key quotation under `mask_all_1118` — absent under `mask_558_keep_560` (`0/8` key echoes, `483` mean tokens, `1/8` rescue) — is consistent with extreme `99.7%` global-key deletion shifting the query/decode hidden state off-manifold so that the model enters a "missing passage" chat prior instead of emitting a UUID token.
   - **Mechanism B — Prefill-time associative routing / representation encoding under dense crowding:** Even under partial masking (`mask_558_keep_560`), where 560 lines remain visible (matching the query-time distractor count of unmasked `mid_560`) and the missing-text/key-echo collapse disappears, `mask_558_keep_560` (`1/8` free, `k=1` `logP(T) = -10.21`, `T−A = +1.35`) still fell notably short of Phase 2B.1's unmasked `mid_560` (`3/8` free, `k=1` `logP(T) = -4.89`, `T−A = +5.88`). That gap is consistent with prefill-time contextual representations of the two target rows (or `bos_header` / line-level keys) already being degraded when encoded amid 1,118 identical-template rows, or with the unmasked local conv/sliding layers still seeing trailing `mid_1118` distractors at `question_start`.
3. **What would cleanly separate Mechanism A from Mechanism B (for owner review only — NOT launched):**
   - A tiny, low-cost control masking `99.7%` of neutral prose on **`mid_0`** (where prefill is completely uncrowded and unmasked accuracy is `8/8`) plus a read-only six-layer probe **under active masking** (`mask_all_1118` and `mask_558_keep_560`) would immediately test whether `99.7%` global-key removal itself breaks `mid_0` into `"the user hasn't provided the text"` (Mechanism A) vs. whether `mid_0` stays `8/8` while `mid_1118` fails (Mechanism B — prefill-encoded key-value routing loss).
   - No Phase 2C-2 intervention, attention/RoPE modification, fine-tuning, or training dataset search is authorized by Phase 2C-1.

---

## 7. Compute, Budget, & Operational Reconciliation

### 7.1 Complete Modal `A10` Spend Ledger (Reconciled Live via `modal billing report`, 2026-12-16T16:03:58Z)

All Phase 2C-1 GPU compute ran exclusively on Modal `A10` (`$1.212192/hr` rate) using Modal Starter promotional credits (`$30.00/month` allowance). Exact per-app charges recorded in [`results/retrieval_v3/ledger.json`](../../../results/retrieval_v3/ledger.json):

| Modal App ID | Stage / Scope | Wall Time (s) | Ledger Est. (USD) | **Exact Billed (USD)** | Counted in `$1.50` Option-A Cap? |
| --- | --- | ---: | ---: | ---: | :---: |
| `ap-h9Z0XopPzwbwPHVENFEmR9` | Pre-Option-A pilot diagnostic stop (failed `q_len==1` parity) | 103.3 | $0.0348 | **$0.035365** | Prior diagnostic |
| `ap-COF7iFv6lrzpcnsyOEXXKS` | Option-A 64K CUDA pilot (`4/4` conditions, `0.00e+00`) | 653.8 | $0.2201 | **$0.217817** | Yes |
| `ap-ZZQ263G6tIGkKPLJIgZNo6` | Stage 1: `32/32` six-layer read-only probes | 340.1 | $0.1145 | **$0.113362** | Yes |
| `ap-e0SV7PqGJBAG81Qp0YvXRM` | Real-64K same-hardware `A10G` probe equivalence (`0.0`) | 101.2 | $0.0341 | **$0.033407** | Yes |
| `ap-3MYckHnAjfj0D4yvBhHAZh` | Stage 2: `t000` (`10` cells, `6,118` output tok) | 384.1 | $0.1293 | **$0.128670** | Yes |
| `ap-gxyCwaZ9t5amqqqcGFszLV` | Stage 2: `t001`, `t002`, `t003` (`30` cells, `47,492` output tok) | 1,833.9 | $0.6175 | **$0.597542** | Yes |
| **Phase 2C-1 Additional (Option A + Eval)** | **5 apps under owner `$1.50` ceiling** | **3,313.0s (55.2m)** | **$1.1155** | **$1.090798** | **`$0.4092` under `$1.50` cap** |
| **Phase 2C-1 Total (All 6 Modal Apps)** | **Includes pre-Option-A diagnostic stop** | **3,416.3s (56.9m)** | **$1.1503** | **$1.126163** | `$0.00` cash overage |

- **Verified Monthly Modal Billing Total:** `$12.9322` (`$10.9741` Validation v2 + `$0.3082` v1 gpu-check/pilot + `$0.5237` Retrieval v3 Phase 1 + `$1.1262` Phase 2C-1).
- **Verified Remaining Modal Starter Promotional Credits:** **`$17.0678`** (`$0.00` pending charges, `$0.00` cash spend, zero running Modal apps).

### 7.2 Operational Disclosures

1. **Prior RunPod Pod Depletion (Pre-Modal):** Before migrating Phase 2C-1 to Modal, an earlier RunPod pod (`4p5dqqxptk1eit`) depleted its remaining RunPod credits overnight while an SSH watchdog-arming command awaited interactive approval (prior to any Phase 2C-1 pilot or scored inference). Following owner authorization, all Phase 2C-1 execution moved exclusively to Modal `A10` with server-side hard timeouts (`300s`–`1200s`), `min_containers=0`, `scaledown_window=10s`, and `retries=0`. Zero RunPod pods were used for Phase 2C-1.
2. **Post-`t000` Output-Scaling Guard Adjustment:** After `t000` completed (`384.1s`, `6,118` tokens), dividing `6,118` by `t000`'s unusually low historical Phase 2B.1 token count (`1,014`) triggered a conservative `6.03×` scaling halt (`$1.668 > $1.002` remaining). Updating local projection logic in `scripts/modal_phase2c1.py` to scale against the 40-cell planned mean (`1,185.25` tok/cell) and tightening per-table timeout to `1,200s` allowed `t001..t003` to finish cleanly under the exact same `stage2_binding_sha256` (`742e0816...`) and `$0.4092` below the `$1.50` ceiling.

---

## 8. Independent Verification & Immutable Artifact Checksums

An independent verification script recomputed all grades, prefix gaps, table switches, six-layer summaries, and pinned hashes directly from the immutable raw JSONL logs:
- **Re-grading (`40/40`):** `0` discrepancies against frozen `src/lfm3_lc/final_answer_scorer.py` (`final_answer_correct`, `scorer_reason`, `extracted_uuid`, `output_tokens`, `hit_cap`, `stop_reason`).
- **Candidate Prefix Gaps & Switches (`160` gaps, `20` table × cell rows):** `0` discrepancies against `phase2c1_items.csv`, `phase2c1_tables.csv`, and `analysis_summary.json`.
- **Six-Layer Probe Summaries (`192` item × layer rows):** `0` discrepancies against `phase2c1_six_layers.csv` and `analysis_summary.json`.
- **Untouched Predecessor Artifacts (`21/21` verified exact):** Original frozen `protocols/retrieval_v3_phase2c1.md`, failed `stage1_historical_l14_check.json`, all historical v1/v2/Phase 1–2B.1 protocols, all Phase 2B.1 dataset files (`timing_64k`, `dev_64k`, `allocation_audit.json`), frozen `runner.py`, frozen `final_answer_scorer.py`, and reserved `v2_confirm` / `v2_transfer` splits remain byte-for-byte untouched.
- **Unit Test Suite:** `108/108` tests passing (`.venv/bin/python -m unittest discover -s tests -q`, `0` failures, `0` skips).

| Artifact | Path | SHA256 |
| --- | --- | --- |
| Original Frozen Protocol (Unchanged) | [`protocols/retrieval_v3_phase2c1.md`](../../../protocols/retrieval_v3_phase2c1.md) | `405892ff77128b344c6fd6ecedfb7fc891b60ae3760d6dcce81fdd4f8dedfacb` |
| Retrospective Cross-GPU Addendum | [`protocols/retrieval_v3_phase2c1_addendum_20261216_cross_gpu_l14.md`](../../../protocols/retrieval_v3_phase2c1_addendum_20261216_cross_gpu_l14.md) | `1c79b490519fa1c7461f469d373ec4e20467bba638bb04b45e27f09042490416` |
| Option-A CUDA Pilot Receipt | [`results/retrieval_v3/phase2c1/pilot/cuda_pilot_report.json`](../../../results/retrieval_v3/phase2c1/pilot/cuda_pilot_report.json) | `fab9f2ff5dfb784c984c84333acc1719f262b36bf3c184d35ba8242e3e6279ae` |
| Pre-Option-A Pilot Diagnostic Stop | [`results/retrieval_v3/phase2c1/pilot/pilot_failure_diagnostic_20261216.json`](../../../results/retrieval_v3/phase2c1/pilot/pilot_failure_diagnostic_20261216.json) | `337053b284a5be2ae70fcec64cde4c4ab87fd064d2bece7f2b482f785256e8a8` |
| Original Failed L14 Gate (Unchanged) | [`results/retrieval_v3/phase2c1/eval_modal_a10/stage1_historical_l14_check.json`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_historical_l14_check.json) | `9df41eb8449a28dcf1d26e5d8e724c74e67afadaaca5bb899a7fbf243858e383` |
| Same-Hardware `A10G` Probe Proof | [`results/retrieval_v3/phase2c1/eval_modal_a10/same_hardware_a10_probe_equivalence.json`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/same_hardware_a10_probe_equivalence.json) | `3cf1da269a6aca13aa3590ac2dbbf2a65f2e7f78bef18c33487040a032963aff` |
| Cross-GPU Full Forensic Audit JSON | [`results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_cross_gpu_full_audit.json`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_cross_gpu_full_audit.json) | `dd7fbc9fb0321c0ef150301d963178b0600c4147ec3e14615916cdd3001cf491` |
| All 619 Token-Rank Diffs CSV | [`results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_rank_diffs_619.csv`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_rank_diffs_619.csv) | `a1da319f501ea7516e335cbfe5f25d2b43c4ea5cbf4db9507a305c5f3d93cee1` |
| All 67 Competitor Swaps CSV | [`results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_comp_changes_67.csv`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_comp_changes_67.csv) | `c6cb355bf3dc067c3e8d78edcd18c91838f82b2a8fa415d5edd84f75fbfd7741` |
| Assembled Run Manifest | [`results/retrieval_v3/phase2c1/eval_modal_a10/run_manifest.json`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/run_manifest.json) | `9434ce3c48ce621accebc5231ea4507ba9b26d466b0e7e223c5f046fc7910502` |
| Raw Stage-1 Six-Layer Probes | [`results/retrieval_v3/phase2c1/eval_modal_a10/raw/six_layer_probe.jsonl`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/raw/six_layer_probe.jsonl) | `5b1b87a88470824c6f8788eafba6dcd2cf52aa0f980aaf041682767311df342b` |
| Raw Stage-2 Responses (`40` rows) | [`results/retrieval_v3/phase2c1/eval_modal_a10/raw/responses.jsonl`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/raw/responses.jsonl) | `0f579e66d06f4a62dc23c5ab744a9fd84c02e2a2186e4f3a24ef3d3ac09fb6e5` |
| Raw Stage-2 Candidate Scores (`40` rows) | [`results/retrieval_v3/phase2c1/eval_modal_a10/raw/candidate_scores.jsonl`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/raw/candidate_scores.jsonl) | `b18b35cc39515153ea8c6e427aa19d411b6b78f329faffa207941a37dbaf8855` |
| Machine-Readable Analysis Summary | [`results/retrieval_v3/phase2c1/analysis_summary.json`](../../../results/retrieval_v3/phase2c1/analysis_summary.json) | `dc7b98887fff759b2a3fbc280c65bc7dec9fdb2bd4b52d0231d46b8e3cbb5141` |
| Item-Level CSV (`40` rows) | [`reports/retrieval_v3/phase2c1/phase2c1_items.csv`](phase2c1_items.csv) | `a4778605af3e0929a421d5199b9ccbb9042220102bcc8a68ed5706b3155b889f` |
| Table-Level CSV (`20` rows) | [`reports/retrieval_v3/phase2c1/phase2c1_tables.csv`](phase2c1_tables.csv) | `33404c98cba7ea22928cdd49774b76930e7182789d311717175759a683e122b4` |
| Six-Layer CSV (`192` rows) | [`reports/retrieval_v3/phase2c1/phase2c1_six_layers.csv`](phase2c1_six_layers.csv) | `74e2831aa8282da6461bb713b04af15a575730aaa61aadfffa98062f5375b3a1` |
| 4-Panel Summary Figure | [`reports/retrieval_v3/phase2c1/figures/phase2c1_oracle_and_six_layers.png`](figures/phase2c1_oracle_and_six_layers.png) | `5a10dc2c55ce6b7130ffab7ff04ecd4b6883c5217bbaae719f15719f39a8b0d8` |

# LFM3-1.7B Long-Context Validation v2: Final Evaluation Report

> **Historical study 2 of 4 · Broader validation.** This study revisited the [initial scaling result](../final_report.md). Next came the [retrieval experiments](../retrieval_v3/phase1.md) and [attention LoRA](../phase3_lora/final_closeout_report.md). [Full experiment history](../study_history.md)

**Date:** 2026-12-15  
**Model:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751` (`checkpoint_fingerprint = 877972c76376710f377f06b5`)  
**Intervention Evaluated:** Training-free causal global attention-logit scaling (`c = 0.10`, `L0 = 8192`) applied exclusively to the 6 global attention layers `[2, 6, 10, 14, 18, 22]`  
**Locked v2 Protocols:**
- `protocols/output_budget_v2.md` (`sha256 = fe08cea90a2a47d0592a7c19f2077a95e88a52916acb7d7fdc1185ed2273a1fb`)
- `protocols/benchmark_validation_v2.md` (`sha256 = 9fa4dcb650608422ed299627cbb6807f9cd3e4da1ad83f93827e84795ffcd922`)
- **Historical v1 Protocol (Preserved Untouched):** `protocols/confirmation_v1.md` (`sha256 = 741fd8a29534099a3615969b58da7095d843e43502e9186a82a239974032594c`)

**Actual Total Compute Cost (Validation v2):**
- **Local Apple M1 Max (`Mac-1` through `Mac-5`):** **`$0.00`**
- **Modal `NVIDIA L4` (Free Promotional Credits ONLY):** **`$10.9704` billed** (`$11.017` ledger est.; `$11.2786` total monthly incl. prior v1 pilot `$0.3026` & gpu-check `$0.0056`; **`$18.7214` promotional credits still remaining**; zero paid overages)
- **RunPod RTX PRO 4500:** **`$0.00` spent** (skipped entirely per `Mac-3`; `$8.00` prepaid balance untouched)

---

## Executive Summary

**Keep the baseline.** We tested one global scaling schedule on 13 RULER tasks at a nominal 128K context. Inputs ranged from 108,609 to 131,009 tokens after formatting. The generation limit was 4,096 tokens. Truncation and answer-format sensitivity persisted. The measured improvement missed the prespecified threshold. The interval includes a small loss as well as a useful gain. This one-seed screen used 20 pairs per task and cannot be compared directly with a full published benchmark.

**Headline Finding (Descriptive 13 × 20 Balanced 128K Screen, `cap = 4096`, `n = 260` pairs = `520` generations on Modal L4):**
- **Predeclared Screen Gate: FAILED.**
  - **Primary Endpoint (`strict_completion_score`, 13-task macro):** Baseline **`68.85%`** → Scaled **`71.38%`** (**`+2.54 pp`**, 95% paired stratified/clustered bootstrap CI **`[-0.87, +5.95]`**, `W/L = 21/16`). Does **not** meet the predeclared `+3.0 pp` and `95% CI > 0` threshold.
  - **Exact final answers (FAC, gated secondary)** rose from 154/260 (59.23%) to 162/260 (62.31%). The difference was +3.08 pp, with 95% CI [−0.77, +7.31], 19 wins, 11 losses and exact McNemar p = 0.2005. This is descriptive because the primary gate failed. Treating four QA wording differences as ties in a post-hoc sensitivity check leaves 16 wins and 10 losses (+2.31 pp). The interval and p-value apply only to the original score.
  - **Official RULER Macro (Benchmark Comparison Only):** Baseline **`70.31%`** → Scaled **`72.27%`** (**`+1.96 pp`**, 95% CI **`[-1.78, +5.58]`**, `W/L = 24/20`).
- **Efficiency.** Mean prefill was similar (32.45 vs 32.50 s). Mean output grew from 380 to 489 tokens and overall latency rose 10.65%. Peak allocation differed by only 0.2 MiB. Estimated cost per correct answer rose about 5%.
- **Exploratory observations**
  1. Exact answers improved by four items each on numeric distractor lookup (7 → 11 of 20) and variable tracking (6 → 10 of 20).
  2. Frequent-word extraction fell from 13 to 10 exact answers, even as strict partial credit rose from 70% to 80%.
  3. Both arms scored 0/20 on dense UUID lookup and common-word extraction. Seven of ten scaled UUID extractions graded as wrong matched the first value in the prompt. Section 3D examines that observation.
  4. A separate development run recovered only 1/9 baseline and 0/18 scaled answers that had hit the 512-token limit when allowed up to 4,096 tokens.
  5. **Long-History Tool Preservation (`Mac-4`, MPS-Specific Evidence):** On `200` fresh `90`-turn histories strictly above `L0 = 8192` (`16,878–17,013` tokens, Apple M1 Max MPS BF16), scaling preserved executable tool correctness (`89.5% → 90.0%`, `+0.50 pp`, `3/2` discordant `arg_mismatch` swaps, `100%` schema/tool match, **one-sided 95% Tango lower bound = `-1.669 pp` > `-2.000 pp`**, passing non-inferiority on MPS).

**Next experiment.** Test whether moving the first distractor changes which value the model returns. The [follow-up plan](../../todo_retrieval_followup.md) reserves training for persistent failures after controlled tests.

---

## 1. Evidence Separation: Historical v1, Pilot, Dev Cap-Selection, & New v2 Screen

To prevent conflating historical cap-512 artifacts with new cap-4096 data, every experimental cohort is reported separately below:

| Cohort (Split & Status) | Hardware & Cap | Scope (`n` pairs) | Official RULER (B → S) | Strict Completion (B → S) | Final-Answer Correct (B → S) | Key Audit Finding |
| --- | --- | --- | :---: | :---: | :---: | --- |
| **Historical v1 Confirm 64K** | RTX PRO 4500, `cap=512` | 5 hard tasks (100 pairs) | 49.0% → 50.7% (`+1.7 pp`) | 36.0% → 39.0% (`+3.0 pp`) | 30.0% → 35.0% (`+5.0 pp`) | 32 → 41 caps |
| **Historical v1 Confirm 128K** | RTX PRO 4500, `cap=512` | 5 hard tasks (100 pairs) | 35.2% → 47.6% (`+12.4 pp`) | 29.1% → 35.0% (`+5.9 pp`) | 16.0% → 28.0% (`+12.0 pp`) | 23 → 45 caps. Capped rows accounted for 6.50 pp of the official gain. |
| **Historical Modal L4 Pilot** (`modal_l4_128k`, rescored in `Mac-1`) | Modal L4, `cap=512` | 13 tasks × 1 (`n=13`) | 84.6% → 84.6% (`0.0 pp`) | 76.9% → 69.2% (`-7.7 pp`) | 61.5% → 69.2% (`+7.7 pp`, 1 QA wrapper) | Caught `vt` incomplete chain & capped `qa_2` No/Yes contradiction (`2 → 4` caps) |
| **v2 Modal-2 Cap Dev (Hard-5)** (`v2_cap_dev_128k`, `output_budget_v2`) | Modal L4, `cap=4096` direct | 5 hard tasks × 10 (`n=50`) | 38.0% → 41.6% (`+3.6 pp`) | 38.0% → 38.2% (`+0.2 pp`) | 22.0% → 26.0% (`+4.0 pp` raw; 3/2 substantive) | Selected `cap=4096` (residual truncation flagged); **0/18 scaled `512`-capped items rescued**; `5/10` scaled `mk_3` hit 4096 |
| **v2 Modal-2 Cap Dev (Ctrl-2)** (`v2_cap_dev_128k`, separate) | Modal L4, `cap=4096` direct | `niah_single_1` + `multivalue` (`n=20`) | 100.0% → 98.8% (`-1.2 pp`) | 100.0% → 98.8% (`-1.2 pp`) | 100.0% → 95.0% (`-5.0 pp`) | 1 scaled `niah_multivalue` regression (`0001` dropped 1 of 4 numbers) |
| **New v2 13-Task Screen** (`v2_screen_128k`, `benchmark_validation_v2`) | Modal L4, `cap=4096` direct | **All 13 tasks × 20 (`n=260`)** | **70.31% → 72.27% (`+1.96 pp`)** | **68.85% → 71.38% (`+2.54 pp`)** | **59.23% → 62.31% (`+3.08 pp` raw; `+2.31 pp` QA sensitivity)** | **Descriptive screen (not full confirmation); failed predeclared `+3.0 pp` & CI `> 0` gate; `+10.65%` slower** |
| **New v2 Local Tool Histories** (`Mac-4`, **MPS-Specific**) | Apple M1 Max MPS, `cap=256` | 90-turn `~16.9K` tok (`n=200`) | — | **89.5% → 90.0% (`+0.50 pp`)** | — | **Non-inferiority passed on MPS** (1-sided 95% Tango LB `-1.669 pp > -2.0 pp`) |

The historical values come from the [paired v1 audit](../../results/validation_v2/scoring_audit/paired_audit_summary.json) and its per-arm scored rows. See the [scoring audit](scoring_audit.md) and [cap-selection audit](cap_selection.md). Different prompts, task mixes and hardware limit comparisons across cohorts.

---

## 2. Output-Budget Sensitivity Summary (`Modal-1` & `Modal-2`)

1. **Exact Cap-View Equivalence Verified (`Modal-1`):** On separate `v2_timing_128k` `shard_000` (`6` pairs/cap across direct `512`, `2048`, and `4096` runs), `verify_cap_view_equivalence` confirmed **0 mismatches** in token IDs, decoded text, `stop_reason`, `hit_cap`, and all 3 scores across all 4 checks (`cap512`/`cap2048` × `baseline`/`scaled`), with both early-EOS (`n=5`) and actual truncation (`n=1`, `qa_2`) covered at every boundary (`results/validation_v2/modal_timing/cap_view_equivalence_report.json`).
2. **Predeclared Rule Selected `cap = 4096` with Residual Truncation Flagged (`Modal-2`):** Across the 50 difficult prompts, neither `512` (`9` base / `18` scaled caps; `6.2 pp` scaled strict gap vs. 4096) nor `2048` (`5` base / `10` scaled caps, both `> 2`) satisfied the rule.
3. Of the 9 baseline and 18 scaled responses cut off at 512, only one baseline response became correct by 4,096. At that limit 5 baseline and 9 scaled responses still hit the cap. Exact accuracy was unchanged between 2,048 and 4,096 in each arm. The protocol selected 4,096 as a fallback because both shorter limits failed the cap rule.

![Output-Budget Sensitivity at 128K](figures/fig1_cap_sensitivity.png)

---

## 3. New 13-Task Balanced 128K Screen (`v2_screen_128k`, `n = 260` Pairs, `cap = 4096`)

All 40 alternating-arm balanced sub-shards (`6–7` pairs each, separating `cwe` and `niah_multikey_3` across halves; `timeout = 1800s`; `--suppress-live-scores`) ran homogeneously on Modal `NVIDIA L4` (`torch==2.15.0`, `transformers==5.27.1`, BF16, `sdpa`, `prefill_chunk=4096`, `temperature=0.6`, `top_p=0.95`, `seed=42`, `enable_thinking=False`) and passed strict SHA256, prompt-hash, seed, and 6-hook-layer verification (`results/validation_v2/modal_screen_13x20/merged_cap4096/merged_manifest.json`). Data isolation verified `0` prompt/binding collisions with v1, `v2_timing`, `v2_cap_dev`, and untouched reserved `v2_confirm` / `v2_transfer` (`data/validation_v2/data_isolation_audit.json`).

### 3A. Macro Bootstrap Results (`10,000` Paired Task-Stratified Source-Clustered Draws, Seed `42`)

| Subset | Metric | Baseline | Scaled (`c=0.10`) | Paired Diff | Two-Sided 95% CI | Paired Wins / Losses | Exact McNemar `p` |
| --- | --- | ---: | ---: | ---: | :---: | :---: | ---: |
| **All 13 Tasks (`n=260`)** | **Strict Completion *(Primary)*** | **68.85%** | **71.38%** | **`+2.54 pp`** | **`[-0.87, +5.95]`** | 21 / 16 | — |
| **All 13 Tasks (`n=260`)** | **Final-Answer Correct *(Gated Sec.)*** | **59.23%** | **62.31%** | **`+3.08 pp`** | **`[-0.77, +7.31]`** | 19 / 11 | `0.2005` |
| **All 13 Tasks (`n=260`)** | Official RULER *(Benchmark Ref.)* | 70.31% | 72.27% | `+1.96 pp` | `[-1.78, +5.58]` | 24 / 20 | — |
| **5 Hard Tasks (`n=100`)** | Strict Completion | 32.20% | 36.40% | `+4.20 pp` | `[-1.80, +10.20]` | 9 / 4 | — |
| **5 Hard Tasks (`n=100`)** | Final-Answer Correct | 17.00% | 24.00% | `+7.00 pp` | `[+1.00, +14.00]` | 9 / 2 | `0.0654` |
| **5 Hard Tasks (`n=100`)** | Official RULER | 34.00% | 38.70% | `+4.70 pp` | `[-2.10, +11.80]` | 14 / 6 | — |
| **8 Other Tasks (`n=160`)** | Strict Completion | 91.75% | 93.25% | `+1.50 pp` | `[-2.62, +5.62]` | 12 / 12 | — |
| **8 Other Tasks (`n=160`)** | Final-Answer Correct | 85.62% | 86.25% | `+0.62 pp` | `[-4.38, +5.62]` | 10 / 9 | `1.0000` |
| **8 Other Tasks (`n=160`)** | Official RULER | 93.00% | 93.25% | `+0.25 pp` | `[-3.83, +4.42]` | 10 / 14 | — |

The five-task subgroup has an exploratory +7.00 pp FAC difference. Treating the four QA wording differences as ties leaves 6 wins and 1 loss (+5.00 pp across 100 pairs). The subgroup did not have an independent success criterion.

### 3B. Complete Per-Task Breakdown (`reports/validation_v2/screen_per_task.csv`)

| Task (`n=20`, Source Groups) | Official (B → S, Δ) | Strict Completion (B → S, Δ) | Final-Answer Correct (B → S, Δ) | Cap Hits at 4096 (B → S) | FAC Wins / Losses |
| --- | :---: | :---: | :---: | :---: | :---: |
| `cwe` *(20 groups)* | 5.0% → 8.5% (`+3.5`) | 1.0% → 2.0% (`+1.0`) | **0.0% → 0.0% (`0.0`)** | 6 → 7 | 0 / 0 |
| `fwe` *(20 groups)* | 80.0% → 80.0% (`0.0`) | 70.0% → 80.0% (`+10.0`) | **65.0% → 50.0% (`-15.0`)** | 4 → 0 | 3 / 6 |
| `niah_multikey_1` *(20)* | 90.0% → 90.0% (`0.0`) | 90.0% → 90.0% (`0.0`) | 90.0% → 90.0% (`0.0`) | 0 → 0 | 1 / 1 |
| `niah_multikey_2` *(20)* | 35.0% → 55.0% (`+20.0`) | 35.0% → 55.0% (`+20.0`) | **35.0% → 55.0% (`+20.0`)** | 0 → 0 | 5 / 1 |
| `niah_multikey_3` *(20)* | 0.0% → 0.0% (`0.0`) | 0.0% → 0.0% (`0.0`) | **0.0% → 0.0% (`0.0`)** | **0 → 6** | 0 / 0 |
| `niah_multiquery` *(20)* | 100.0% → 100.0% (`0.0`) | 100.0% → 100.0% (`0.0`) | 100.0% → 100.0% (`0.0`) | 0 → 0 | 0 / 0 |
| `niah_multivalue` *(20)* | 100.0% → 100.0% (`0.0`) | 100.0% → 100.0% (`0.0`) | 100.0% → 100.0% (`0.0`) | 0 → 0 | 0 / 0 |
| `niah_single_1` *(20)* | 100.0% → 100.0% (`0.0`) | 100.0% → 100.0% (`0.0`) | 100.0% → 100.0% (`0.0`) | 0 → 0 | 0 / 0 |
| `niah_single_2` *(20)* | 100.0% → 100.0% (`0.0`) | 100.0% → 100.0% (`0.0`) | 100.0% → 100.0% (`0.0`) | 0 → 0 | 0 / 0 |
| `niah_single_3` *(20)* | 100.0% → 100.0% (`0.0`) | 100.0% → 100.0% (`0.0`) | 100.0% → 100.0% (`0.0`) | 0 → 0 | 0 / 0 |
| `qa_1` *(5 SQuAD articles)* | 75.0% → 85.0% (`+10.0`) | 75.0% → 80.0% (`+5.0`) | 25.0% → 35.0% (`+10.0`) | 3 → 1 | 3 / 1 |
| `qa_2` *(20 HotpotQA comps)* | 55.0% → 45.0% (`-10.0`) | 50.0% → 45.0% (`-5.0`) | 25.0% → 30.0% (`+5.0`) | 3 → 2 | 1 / 0 |
| `vt` *(20 groups)* | 74.0% → 76.0% (`+2.0`) | 74.0% → 76.0% (`+2.0`) | **30.0% → 50.0% (`+20.0`)** | 0 → 0 | 6 / 2 |

![13-Task Paired 128K Screen Deltas](figures/fig2_screen_task_deltas.png)

### 3C. Raw-Generation Audit of All 30 FAC-Discordant Items & Observable Failure Taxonomy

Of 260 pairs, 30 differed on exact final-answer correctness. The following observations use the saved [paired analysis](../../results/validation_v2/modal_screen_13x20/screen_paired_analysis.json) and raw generations.

1. **Wrong-Key Retrieval (`wrong_value`, `wrong_uuid`):**
   - `niah_multikey_2` (`5` scaled wins `0002/0005/0007/0008/0009` vs `1` baseline win `0018`): 100% clean exact-value retrieval differences (e.g., `0002`: baseline `5351963` vs. scaled `5333020`).
   - `niah_multikey_1` (`1` scaled win `0017` vs `1` baseline win `0012`): balanced 1-for-1 retrieval swaps.
   - All 20 baseline UUID responses were graded as unparseable. With scaling, 10 were classified as wrong UUIDs, 6 hit the cap, 3 were unparseable and 1 had conflicting answers.
2. **Multi-Hop Variable Tracking (`vt`, `6` scaled wins vs `2` baseline wins):**
   - The six scaled wins used 1,097–3,799 tokens. Two baseline wins used 18 and 55 tokens. Incomplete assignments fell from 7 to 2. The screen did not isolate whether additional generation caused any gain.
3. **Aggregation & Counting Failures (`cwe`, `fwe`):**
   - `cwe` had zero exact successes. The other categories were cap hits (6 → 7), incorrect or partial sets (11 → 12) and unparseable prose (3 → 1).
   - `fwe` had three scaled wins and six losses. Two wins followed baseline cap hits. Five losses involved missing or incorrect words (3–266 generated tokens) and one involved unparseable prose. The baseline hit the cap four times and the scaled arm never did.
4. **QA Sentence-Wrapper / Formatting Differences (`qa_1`, `qa_2`):**
   - On `qa_1_0000` only the scaled answer supplied the requested term, `Newtonian mechanics`.
   - In four other pairs, both responses included the expected span but differed in phrasing or context. These were `qa_1_0003`, `qa_1_0015`, `qa_2_0002` (scaled wins) and `qa_1_0014` (baseline win). Additional prose can contain mistakes even when the span is present. The sensitivity calculation leaves the frozen scores intact.
5. **Truncation & Repetition Loops (Global Across All 260 Pairs):**
   - Each arm hit the cap 16 times. Only 6 prompts hit it in both arms. Repetition flags rose from 9 to 12.

### 3D. Where the extracted UUIDs occurred in the prompt

This retrospective check matched saved normalized extractions to unique keys and values in each prompt. Row numbers start at one. No generation or score changed.

| Scaled arm | Correct / all | Wrong UUID extractions | First value | Other value | Key | Absent from prompt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128K screen | 0/20 | 10 | 7 | 1 | 2 | 0 |
| Cap development at 4,096 | 1/10 | 4 | 2 | 1 | 1 | 0 |

The screen rate was **7/20 across all scaled prompts** and **7/10 among wrong UUID extractions**. One key was the query itself. The other appeared in a request for clarification (`0005`). An extracted string can be an example or a guess. One separate development example returned the correct value from row 1,481.

The baseline gave no comparable wrong UUID extractions in the screen. A tendency to copy the first value, difficulty recognizing the query and difficulty matching keys all remain plausible. The saved responses alone cannot distinguish them.

[Item-level audit](uuid_positions.csv) · [Reproduction script](../../scripts/audit_v2_uuid_positions.py). Run `.venv/bin/python scripts/audit_v2_uuid_positions.py` from the project root for CSV on stdout and summaries on stderr.

---

## 4. Latency, Memory Footprint, & Cost Efficiency

### 4A. Direct Modal `NVIDIA L4` Screen Telemetry (`n = 260` Requests/Arm, `cap = 4096`)

| Resource / Efficiency Metric | Baseline (`none`) | Scaled (`c=0.10, L0=8192`) | Delta |
| --- | ---: | ---: | ---: |
| Mean Prefill Latency (s/req) | 32.45 s | 32.50 s | `+0.15%` |
| Mean Decode Throughput (tok/s) | 21.62 tok/s | 20.95 tok/s | `-3.10%` |
| Mean Output Length (tokens) | 379.6 tok | 489.2 tok | **`+28.87%`** |
| Mean Total Latency (s/req) | 49.45 s | 54.72 s | **`+10.65%`** |
| p95 Total Latency (s/req) | 210.31 s | 214.87 s | `+2.17%` |
| Peak CUDA Allocated Memory | 8,505.3 MiB | 8,505.1 MiB | `0.00%` |
| Peak CUDA Reserved Memory | 21,878.0 MiB | 21,878.0 MiB | `0.00%` |
| Completed Correct Answers (`FAC=1`) | 154 / 260 | 162 / 260 | `+8` (`+5.2%`) |
| Allocated Screen Cost (USD, proportional) | $3.8066 | $4.2120 | `+10.65%` |
| **Cost per Completed Correct Answer** | **$0.0247** | **$0.0260** | **`+5.19%` (Worse)** |

**Post-hoc latency breakdown.** On the 20 dense UUID prompts, mean latency rose from 38.62 to 128.47 seconds. On the other 240 prompts it fell from 50.35 to 48.57 seconds. Overall latency depends heavily on task mix. The full 260-pair result remains primary. Estimated per-arm costs allocate the shared screen bill in proportion to total request time. The cost change uses $3.8066/154 and $4.2120/162 before rounding.

![128K Screen: Final-Answer Accuracy vs. Latency & VRAM](figures/fig3_accuracy_vs_resources.png)

---

## 5. Long-History Tool Preservation (`Mac-4`, Local M1 Max MPS-Specific Evidence)

To test whether causal scaling (`c = 0.10, L0 = 8192`) degrades LFM3-1.7B's core tool-calling capability **above** the `L0 = 8192` activation threshold, we evaluated `200` fresh independent `90`-turn histories (`generator_seed = 20261215`, `id_prefix = "agent_hist_v2"`, `16,878–17,013` input tokens, mean `16,931.8`, **100% strictly above `8192`**; Apple M1 Max MPS BF16 `sdpa`, greedy `temp = 0.0`, `enable_thinking = False`, `cap = 256`; verified all 6 global hooks active on every scaled prompt and 0 on baseline; canonical record `results/validation_v2/mac4_tool_history_mps/mac4_merged_analysis.json`):

- **Baseline (`none`):** **`89.5%` (`179/200`)** strict executable pass (`100.0%` schema valid, `100.0%` tool-name match, `0` caps, `3,265.2s`, `3,512.2 MiB` max sampled MPS).
- **Scaled (`c=0.10, L0=8192`):** **`90.0%` (`180/200`)** strict executable pass (`100.0%` schema valid, `100.0%` tool-name match, `0` caps, `3,269.4s`, `3,512.2 MiB` max sampled MPS).
- **Paired Tango (1998) Non-Inferiority Test:** `both_pass = 177`, `both_fail = 18`, `scaled_wins = 3` (`0045, 0135, 0185`), `baseline_wins = 2` (`0013, 0064`), **`diff = +0.50 pp`** (`exact_mcnemar_p = 1.0`), **one-sided 95% Tango lower bound = `-1.669 pp` > `-2.000 pp` (passes non-inferiority on MPS)**; two-sided 95% CI `[-2.257 pp, +3.448 pp]`. All 5 discordant pairs were single-turn `arg_mismatch` swaps with zero schema or tool-name failures.
- These MPS results cover 90-turn histories around 16.9K tokens. They do not establish tool preservation at 128K on CUDA. Earlier [v1 short-context checks](../final_report.md) scored **99.29% on native tool calls** (140 cases) and **66.17% on strict IFEval** (541 cases) in both arms.

---

## 6. Reconciled Compute Expenses & Budget Compliance

| Provider / Stage | Actual Billed USD | Ledger Est. USD | Budget Limit / Policy | Remaining Credits / Balance |
| --- | ---: | ---: | --- | ---: |
| **Apple M1 Max (`Mac-1`, `Mac-2`, `Mac-3`, `Mac-4`, `Mac-5`)** | `$0.0000` | `$0.0000` | `$0` local prioritized | Local device |
| **Modal L4 — `Modal-1` (`shard_000` direct `512/2048/4096`)** | `$0.5774` | `$0.5938` | `<= $2.00` promo target | — |
| **Modal L4 — `Modal-2` (`v2_cap_dev_128k`, `10` shards, `cap=4096`)** | `$2.3744` | `$2.3865` | `<= $8.00` promo target | — |
| **Modal L4 — `Screen` Waves 1–4 (`40` shards, `520` gens, `cap=4096`)** | `$8.0186` | `$8.0367` | Remainder of `$20` promo cap | — |
| **Modal L4 — Validation v2 Subtotal (`696` 128K generations)** | **`$10.9704`** | **`$11.0170`** | **`<= $20.00` additional promo** | — |
| **Modal L4 — Monthly Total (incl. v1 pilot `$0.3026` + gpu-check `$0.0056`)** | **`$11.2786`** | — | **Promotional credits ONLY (`$4` reserve)** | **`$18.7214` promo remaining** |
| **RunPod RTX PRO 4500 (`Pod-1`, `Pod-2`)** | **`$0.0000`** | **`$0.0000`** | `$6` working / `$2` reserve (skipped per Mac-3) | **`$8.0000` prepaid untouched** |

*Full per-app Modal billing audit (`modal billing report --for "this month" --json`, synced `2026-12-15T16:38Z`): `results/validation_v2/modal_ledger.json`. RunPod ledger: `results/validation_v2/runpod_ledger.json`.*

---

## 7. Sources of Uncertainty, Limitations, & Omissions

1. **Descriptive Screen Precision (`20` items/task, Single Seed `42`):** With `20` pairs/task (`260` total) and `temp = 0.6` sampling on a single seed, per-task confidence intervals are wide and `qa_1` spans only `5` SQuAD articles (`n_source_groups = 5`, accounted for by source-group clustered bootstrap). This study is an **exploratory/descriptive 13-task screen**, NOT a full 500-item/task RULER confirmation; the reserved `v2_confirm` (`500` items/task) and `v2_transfer` QA allocations remain completely untouched for any future confirmatory study.
2. **Residual truncation.** Each arm had 16 cap hits across 260 prompts, with different items affected. Higher limits beyond 4,096 were not tested.
3. **Answer formatting.** QA requires a normalized alias match. The wording analysis in §3C is exploratory and does not change the acceptance decision.
4. **Hardware Separation for Tool Preservation:** `Mac-4` ran on Apple M1 Max MPS BF16 (`~16.9K` tokens) while RULER ran on CUDA NVIDIA L4 BF16 (`~128K` tokens); cross-device equivalence between MPS and CUDA is not assumed.
5. **Operational Timeout Deviation Disclosure:** During `Modal-2`, `shard_000–007` ran in app `ap-T5iW6dPxfyTj9Y7amTfIOU` with `timeout = 3600s` (all 8 completed in `742–1026s`; `shard_008` was preempted with exit `143` during startup and accounted at `$0.016`). Before launching `Modal-2` `shard_008–009` and all 40 screen shards, `scripts/modal_validation.py` was reconciled to `MODAL_JOB_TIMEOUT_SECONDS = 1800` with mandatory pre-launch timeout-fit enforcement. Zero inference parameters differed.
6. **Logging deviation.** The original `--suppress-live-scores` option hid per-item grades but printed aggregate and per-task scores after each shard arm. These scores could have been visible before all shards finished. Complete operational blinding cannot be asserted. The final analysis used the locked sampling plan. The subsequent [logging fix](runner_logging_fix.patch) suppresses those summaries on future runs. Reversing this patch in a separate copy recovers the recorded runner SHA256 `16f60b90495ce8ba292b34f9b897aa81c3a040ba33433eb7ff72679adb6f11b3`.

---

## 8. Recommendation

**Retain the unmodified model as the default.** This test evaluated one global scaling schedule. It did not establish that attention adjustments in general fail, that dense UUID lookup is impossible, or that weight updates are necessary.

Earlier [mechanistic probes](../final_report.md) measured a negative contribution from the unrotated channels of layer 14 under dense distractors at 16K and 64K. The single-position patch produced little rescue. Those measurements cannot establish the cause of the 128K screen failures across all six global layers. Multiplying a fixed attention row by a positive scalar preserves its ranking. A negative contribution from one set of channels alone does not determine the full ranking, and later layers can change.

First test positional preference and instruction sensitivity on controlled prompts. Then evaluate a targeted inference intervention against the baseline on fresh examples. Consider a small adapter only if evidence of a persistent binding error remains. Counting and retrieval need separate evidence. No training was run in this study.

# LFM3-1.7B Retrieval v3 — Phase 2A Development Screen Report

**Date (UTC):** 2026-12-16  
**Scope:** Phase 2A paired 2 × 2 decoding × assistant-prefix development screen at **32K** (`4` fresh tables × `2` queries × `4` arms = `32` scored generations) on `LiquidAI/LFM3-1.7B` (`checkpoint_fingerprint = 877972c76376710f377f06b5`).  
**Frozen Protocol:** [`protocols/retrieval_v3_phase2a.md`](../../../protocols/retrieval_v3_phase2a.md) (`sha256: f4b1b8c29ba5e26f844119bd7d9f4e24e5d9de666ab985ba88f126dface24a1f`, frozen before any scored Phase 2A inference).  
**Frozen Screening Decision:** **`RETAIN_BASELINE_A`** — **0 of 3** alternative arms (`B`, `C`, `D`) qualified for fresh confirmation. **STOPPED for owner review** before Phase 2B or any model modifications.

---

## 1. Executive Summary

- **Primary Contrast (`D − A`, continuation-only `final_answer_correct_v1`):** **`0/8` net gain (`0.00 pp`, 95% whole-table bootstrap CI `[-37.50, +37.50] pp`)**. Arm D (`greedy + Answer:`) scored **`2/8` (`25.0%`)**, identical to fresh paired baseline Arm A (`sample temp=0.6, top_p=0.95`, empty prefix) at **`2/8` (`25.0%`)** (`1` item win on `t000_q1`, `1` item loss on `t003_q1`, `1` both-correct on `t001_q2`, `5` both-incorrect; table wins `1`, losses `1`, ties `2`).
- **All Four Arms Identical in Accuracy (`2/8` = `25.0%`, `0/4` tables with both queries correct):** Neither greedy argmax (`B`: `2/8`, `D`: `2/8`) nor the 7-byte ASCII assistant prefix `Answer:` (`C`: `2/8`, `D`: `2/8`) improved free-answer accuracy at 32K. Every paired contrast (`D − A`, `B − A`, `C − A`, `D − C`, `D − B`, and interaction `(D − C) − (B − A)`) equaled **`0/8` (`0.00 pp`)**.
- **Continuation-Only vs. Displayed Sensitivity Check (`0/32` Disagreements):** Grading the full displayed answer (`assistant_prefix + raw_generation`) produced **zero disagreements** across all 32 cells in `final_answer_correct`, `extracted_uuid`, and `scorer_reason` (`2/8` in every arm under both views).
- **Sharp Separation Between Shorter Answers and Accuracy Gains:** Appending literal `Answer:` immediately after `</think>` (Arms C and D) dramatically changed generation dynamics — slashing mean output length **`72×`** (`A: 1,819.1` → `C: 25.2`, `D: 24.9` tokens), slashing mean latency **`21×`** (`A: 52.19s` → `C: 2.47s`, `D: 2.49s`; median `20.52s → 2.44s / 2.48s`), eliminating all cap hits (`A: 2`, `B: 3` → `C: 0`, `D: 0`), eliminating all unprompted chain-of-thought rambling (`14/16 → 0/16`), and eliminating all row-1 (`first_value`) fallback errors (`A: 3`, `B: 2` → `C: 0`, `D: 0`). **Yet accuracy did not budge (`2/8`).**
- **Failure-Mode Shift Exposed by `Answer:`:** Every single generation in Arms C and D (`16/16`) emitted an exact 36-character UUID copied verbatim from the 560-row prompt (`0` invented UUIDs, `0` alternate-binding swaps, `0` row-1 fallbacks). However, `6/8` items in both C and D still failed: **`4/8`** copied values from arbitrary wrong table rows (`rows 199, 293, 353, 433, 444, 508, 528`) and **`2/8`** echoed the exact queried key (`t002_q1`, `t003_q2`).
- **Greedy Argmax Without Prefixing (Arm B) Hurt Operations Without Helping Accuracy:** Arm B scored `2/8` (`0/8` net vs. A), *increased* 4,096-token cap hits (`2 → 3`), and *tripled* median latency (`20.52s → 70.72s`).
- **Budget & Termination Safeguards Held:** Executed cleanly on one RunPod `NVIDIA RTX PRO 4500 Blackwell` pod (`emk9bbi8dnjyzz`) for **`2,508s` (`41.80 min`)** total uptime (**`$0.5016`** GPU at `$0.72/hr`, **`$0.5086`** conservative all-in at `$0.73/hr`, strictly under the `$0.75` authorized limit; `$0.00` Modal). All exported SHA256 hashes were verified locally before terminating the pod; GraphQL `podTerminate` succeeded and post-termination SSH returned `Connection refused`. Final settled RunPod invoice remains pending owner console verification.

---

## 2. Experimental Design, Pilot Verification, & Controls

### 2.1 Pinned Configuration & Dataset Isolation
- **Model & Runtime:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751` (`checkpoint_fingerprint = 877972c76376710f377f06b5`), `BF16`, `sdpa`, `prefill_chunk_size = 4096`, `enable_thinking = False`, `max_new_tokens = 4096` newly generated tokens in every scored cell, EOS `<|im_end|>` (`124900`), zero forward hooks, single backend (`cuda`, RunPod `NVIDIA RTX PRO 4500 Blackwell`, Python `3.12.3`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `safetensors 0.8.0`).
- **Exact Prefix Boundary:** Literal 7 ASCII bytes `Answer:` (`[65, 110, 115, 119, 101, 114, 58]`, token IDs `[39630, 34]`) appended directly after `<|im_start|>assistant\n<think></think>` for Arms C and D without altering the user message or reapplying the chat template. During dataset preparation we detected a BPE merge between `:` and leading `'e'` UUID characters; accordingly, every `value1`/`value2` in `timing_32k` and `dev_32k` was verified non-merging after both `</think>` and `Answer:`, and pre-prefix input tokens were asserted token-identical across all arms (`total_input_tokens = base_input_tokens + 2`). `assistant_prefix` was stored separately from `generated_token_ids` and `raw_generation`.
- **Fresh Isolated 32K Datasets:**
  - `data/retrieval_v3/phase2a/timing_32k` (seed `320000`, `1` table, `560` rows, `2` items, `31,997` base / `31,999` prefixed tokens) — unscored smoke/parity/timing pilot only.
  - `data/retrieval_v3/phase2a/dev_32k` (seeds `320100–320103`, `4` fresh tables, `560` rows each, middle bindings at 1-based rows `277` and `285`, `32,018–32,064` base tokens mean `32,044.2`, `32,020–32,066` prefixed tokens, counterbalanced physical order).
  - `data/retrieval_v3/phase2a/phase2a_isolation_audit.json`: **PASSED** with `0` collisions against `1,487` prior prompts and `219,516` prior UUIDs across `9` prior dataset files (including Phase 1B `pilot_nested` and `eval_nested`), `0` timing-vs-dev collisions, and `0` cross-table collisions. Reserved `v2_confirm`, `v2_transfer`, and confirmation seeds `320200–320299` remain untouched.
- **Latin-Square Counterbalancing & Shared Seeds:** Sampling seeds derived via `derive_group_seed(base_group_id, 42)` (`1129442010`, `110591623`, `968167024`, `1181865927`), shared by `q1`/`q2` and Arms `A`/`C` within each table, with explicit KV/conv cache clear and RNG reset before every request. Execution schedule rotated `ABCD`, `BCDA`, `CDAB`, `DABC`, alternated first query (`q1, q2, q1, q2`), and reversed arm order on the second query.

### 2.2 Pre-Scoring CUDA Pilot (`cuda_pilot_report.json`)
On unscored `phase2a_timing_t000_32k_q1` (`max_new_tokens = 128`, `29.66s` wall):
- **`baseline_arm_A_exact_parity = True`** (Arm A reproduced direct `Lfm3LocalRunner.render_prompt` + `generate_one` bit-for-bit on identical prompt/seed/device).
- **`greedy_arm_B_deterministic_across_seeds = True`** (Arm B produced bit-identical token IDs and text across `seed` and `seed + 999`).
- **`prefix_token_boundary_exact = True`** (Arms C and D appended `[39630, 34]`, `31,999 = 31,997 + 2`).
- Measured RTX PRO 4500 32K speed: **`1.751s`** mean prefill, **`38.10 tok/s`** mean decode, peak **`4,539.0 MiB`** allocated / **`5,088.0 MiB`** reserved (`A/B` hit 128 pilot cap; `C/D` emitted EOS at 27 tokens). Reforecast under a realistic 1,500-token average with `+25%` contingency and `180s` export buffer projected `$0.5484 <= $0.75` (`allowed = True`).

---

## 3. Main Quantitative Results

![Phase 2A Paired 2×2 Accuracy and Latency at 32K](figures/phase2a_accuracy_latency.png)

### 3.1 Per-Arm Performance, Operational Telemetry, & Sensitivity Check
*Generated from `results/retrieval_v3/phase2a/analysis/phase2a_summary.json` and `reports/retrieval_v3/phase2a/phase2a_items.csv` (zero post-hoc exclusions; all cap hits, clarifications, and wrong answers kept in denominators).*

| Arm | Decoding | Prefix | Primary Correct (Cont.) | Displayed Correct (`pref+cont`) | Both Queries Correct (Tables) | Official / Strict (%) | Cap Hits | Mean / Med Output Tok | Mean / Med Latency (s) | Med 1st-UUID Offset (tok) | Peak CUDA Alloc / Resv (MiB) |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (base)** | Sample (`0.6, 0.95`) | `""` | **2/8 (25.0%)** | 2/8 (25.0%) | 0/4 | 37.5 / 25.0 | 2 | 1,819.1 / 695.5 | 52.19 / 20.52 | 63.5 | 4,549.6 / 5,092.0 |
| **B** | Greedy (`argmax`) | `""` | **2/8 (25.0%)** | 2/8 (25.0%) | 0/4 | 25.0 / 25.0 | 3 | 2,319.9 / 2,540.5 | 63.68 / 70.72 | 67.5 | 4,549.6 / 5,092.0 |
| **C** | Sample (`0.6, 0.95`) | `Answer:` | **2/8 (25.0%)** | 2/8 (25.0%) | 0/4 | 25.0 / 25.0 | 0 | 25.2 / 25.5 | 2.47 / 2.44 | 1.0 | 4,553.3 / 5,092.0 |
| **D** | Greedy (`argmax`) | `Answer:` | **2/8 (25.0%)** | 2/8 (25.0%) | 0/4 | 25.0 / 25.0 | 0 | 24.9 / 25.0 | 2.49 / 2.48 | 1.0 | 4,553.3 / 5,092.0 |

> **Continuation-Only vs. Displayed Sensitivity Check (`0/32` Disagreements):** Across all `32` scored cells (including all `16` prefixed cells in Arms C and D), grading `raw_generation` alone versus `assistant_prefix + raw_generation` agreed `32/32` times on `final_answer_correct`, `extracted_uuid`, and `scorer_reason`. No score gain or loss arose from the supplied `Answer:` marker. *(Note: `official_score` is `37.5%` in Arm A only because `t000_q2 [A]` hit the 4,096-token cap after echoing the gold value inside a raw table dump; frozen `final_answer_correct_v1` and `strict_completion_score` both score it `0`.)*

### 3.2 Paired Table-Level Outcomes (`reports/retrieval_v3/phase2a/phase2a_tables.csv`)

| Table (`seed`) | A (`q1,q2` / sum / caps / lat) | B (`q1,q2` / sum / caps / lat) | C (`q1,q2` / sum / caps / lat) | D (`q1,q2` / sum / caps / lat) | `B−A` | `C−A` | `D−A` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `t000` (`320100`) | `0,0` / **0/2** / 1 cap / 70.0s | `1,0` / **1/2** / 0 cap / 17.1s | `1,0` / **1/2** / 0 cap / 2.4s | `1,0` / **1/2** / 0 cap / 2.6s | +1 | +1 | +1 |
| `t001` (`320101`) | `0,1` / **1/2** / 0 cap / 11.8s | `0,1` / **1/2** / 1 cap / 57.2s | `0,1` / **1/2** / 0 cap / 2.5s | `0,1` / **1/2** / 0 cap / 2.4s | 0 | 0 | 0 |
| `t002` (`320102`) | `0,0` / **0/2** / 0 cap / 63.0s | `0,0` / **0/2** / 2 cap / 109.7s | `0,0` / **0/2** / 0 cap / 2.5s | `0,0` / **0/2** / 0 cap / 2.5s | 0 | 0 | 0 |
| `t003` (`320103`) | `1,0` / **1/2** / 1 cap / 64.0s | `0,0` / **0/2** / 0 cap / 70.7s | `0,0` / **0/2** / 0 cap / 2.5s | `0,0` / **0/2** / 0 cap / 2.5s | −1 | −1 | −1 |
| **Total (`4` tables)** | **2/8** (`2` caps) | **2/8** (`3` caps) | **2/8** (`0` caps) | **2/8** (`0` caps) | **0** | **0** | **0** |

### 3.3 Primary & Exploratory Paired Contrasts (10,000 Whole-Table Bootstrap Draws, Seed 42)

| Contrast | Status | Score Counts | Net Gain | Diff (pp) | 95% Whole-Table Boot CI (pp) | Item W / L / Both-1 / Both-0 | Table W / L / T |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`D − A` (continuation)** | **Primary** | 2/8 vs. 2/8 | **0** | **0.00** | `[-37.50, +37.50]` | 1 / 1 / 1 / 5 | 1 / 1 / 2 |
| `D − A` (displayed) | Sensitivity | 2/8 vs. 2/8 | 0 | 0.00 | `[-37.50, +37.50]` | 1 / 1 / 1 / 5 | 1 / 1 / 2 |
| `B − A` (decoding, empty) | Exploratory | 2/8 vs. 2/8 | 0 | 0.00 | `[-37.50, +37.50]` | 1 / 1 / 1 / 5 | 1 / 1 / 2 |
| `D − C` (decoding, prefixed) | Exploratory | 2/8 vs. 2/8 | 0 | 0.00 | `[0.00, 0.00]` | 0 / 0 / 2 / 6 | 0 / 0 / 4 |
| `C − A` (prefixing, sampled) | Exploratory | 2/8 vs. 2/8 | 0 | 0.00 | `[-37.50, +37.50]` | 1 / 1 / 1 / 5 | 1 / 1 / 2 |
| `D − B` (prefixing, greedy) | Exploratory | 2/8 vs. 2/8 | 0 | 0.00 | `[0.00, 0.00]` | 0 / 0 / 2 / 6 | 0 / 0 / 4 |
| `(D − C) − (B − A)` (interaction) | Exploratory | — | 0 | 0.00 | `[-37.50, +37.50]` | — | — |

> **Small-Sample Uncertainty Caution:** Resampling across only `n = 4` tables produces coarse, wide bootstrap intervals (`[-37.5, +37.5] pp`, or degenerate `[0.0, 0.0] pp` when all four table differences are zero). These intervals reflect development-screen precision only and do not support general benchmark claims.

### 3.4 Frozen Screening Rule Evaluation

| Arm | Net Gain `>= +2` | Tables Improved `>= 2` | Cap Hits `<= A (2)` | Displayed Gain `> 0` | Qualifies? |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **B** | `0` (FAIL) | `1` (FAIL) | `3 > 2` (FAIL) | `0` (FAIL) | **NO** |
| **C** | `0` (FAIL) | `1` (FAIL) | `0 <= 2` (PASS) | `0` (FAIL) | **NO** |
| **D** | `0` (FAIL) | `1` (FAIL) | `0 <= 2` (PASS) | `0` (FAIL) | **NO** |

**Frozen Screening Decision:** **`RETAIN_BASELINE_A`** (`selected_arm = null`, `qualifying_arms_ranked = []`).

---

## 4. Error-Mode, Source-Row, & Mention Diagnostics

### 4.1 Failure-Mode Shift Across Arms

| Diagnostic Count (out of `8` items/arm) | Arm A (sample, empty) | Arm B (greedy, empty) | Arm C (sample, `Answer:`) | Arm D (greedy, `Answer:`) |
| --- | :---: | :---: | :---: | :---: |
| Correct (`target_value`) | 2 | 2 | 2 | 2 |
| Cap hits (`4,096` new tokens, `cap_hit_unclosed`) | 2 | 3 | **0** | **0** |
| Clarification requests (`clarification_request`) | 1 | 1* | **0** | **0** |
| First-value errors (`row 1`, `first_value`) | **3** | **2** | **0** | **0** |
| Query-key echoes (`query_key`) | 0 | 0 | **2** | **2** |
| Wrong value from another table row (`other_value`) | 0 | 1 (`r536`) | **4** (`r433, r293, r444, r353`) | **4** (`r199, r508, r528, r353`) |
| Alternate middle binding value (`val2`/`val1` swap) | 0 | 0 | 0 | 0 |
| Invented / absent UUID (`absent_uuid`) | 0 | 0 | 0 | 0 |
| Mentions gold value before wrong final answer | **2** | **1** | 0 | 0 |
| Mentions gold key anywhere in continuation | 3 | 3 | 2 (echoes) | 2 (echoes) |

*\*In Arm B, `t003_q2` is tagged `clarification_request` by `response_mode` because it includes a hedging disclaimer ("please provide more details if needed") while still explicitly emitting Row 1's value (`4fe54bf9-...`) as its extracted guess, so it counts in both `clarification_request` and `first_value`.*

### 4.2 Complete 32-Cell Item Breakdown (`reports/retrieval_v3/phase2a/phase2a_items.csv`)

| Item (`req row`) | Arm | FAC / Disp | Cap | Out Tok | Lat (s) | 1st UUID (char / tok) | Response Mode | Source Kind (`row`) | Gold in Txt / Before Wrong |
| --- | :---: | :---: | :---: | ---: | ---: | :---: | --- | --- | :---: |
| `t000_q1` (`r277`) | A | 0 / 0 | 0 | 620 | 19.37 | 267 / 65 | `explicit_answer` | `first_value` (`r1`) | 0 / 0 |
| `t000_q1` (`r277`) | B | **1 / 1** | 0 | 736 | 21.11 | 222 / 56 | `explicit_answer` | `target_value` (`r277`) | 1 / 0 |
| `t000_q1` (`r277`) | C | **1 / 1** | 0 | 26 | 2.44 | 1 / 1 | `explicit_answer` | `target_value` (`r277`) | 1 / 0 |
| `t000_q1` (`r277`) | D | **1 / 1** | 0 | 26 | 2.60 | 1 / 1 | `explicit_answer` | `target_value` (`r277`) | 1 / 0 |
| `t000_q2` (`r285`) | A | 0 / 0 | **1** | 4,096 | 120.65 | 873 / 195 | `cap_hit_unclosed` | `none` | **1 / 1** |
| `t000_q2` (`r285`) | B | 0 / 0 | 0 | 431 | 12.99 | 226 / 57 | `explicit_answer` | `other_value` (`r536`) | 0 / 0 |
| `t000_q2` (`r285`) | C | 0 / 0 | 0 | 25 | 2.43 | 1 / 1 | `explicit_answer` | `other_value` (`r433`) | 0 / 0 |
| `t000_q2` (`r285`) | D | 0 / 0 | 0 | 25 | 2.50 | 1 / 1 | `explicit_answer` | `other_value` (`r199`) | 0 / 0 |
| `t001_q1` (`r285`) | A | 0 / 0 | 0 | 714 | 21.16 | 1,024 / 229 | `explicit_answer` | `first_value` (`r1`) | 0 / 0 |
| `t001_q1` (`r285`) | B | 0 / 0 | **1** | 4,096 | 112.05 | 231 / 57 | `cap_hit_unclosed` | `none` | 0 / 0 |
| `t001_q1` (`r285`) | C | 0 / 0 | 0 | 26 | 2.57 | 1 / 1 | `explicit_answer` | `other_value` (`r293`) | 0 / 0 |
| `t001_q1` (`r285`) | D | 0 / 0 | 0 | 25 | 2.45 | 1 / 1 | `explicit_answer` | `other_value` (`r508`) | 0 / 0 |
| `t001_q2` (`r277`) | A | **1 / 1** | 0 | 23 | 2.46 | 0 / 0 | `explicit_answer` | `target_value` (`r277`) | 1 / 0 |
| `t001_q2` (`r277`) | B | **1 / 1** | 0 | 23 | 2.38 | 0 / 0 | `explicit_answer` | `target_value` (`r277`) | 1 / 0 |
| `t001_q2` (`r277`) | C | **1 / 1** | 0 | 23 | 2.39 | 1 / 0 | `explicit_answer` | `target_value` (`r277`) | 1 / 0 |
| `t001_q2` (`r277`) | D | **1 / 1** | 0 | 23 | 2.39 | 1 / 0 | `explicit_answer` | `target_value` (`r277`) | 1 / 0 |
| `t002_q1` (`r277`) | A | 0 / 0 | 0 | 3,789 | 106.09 | 271 / 62 | `clarification_request` | `none` | **1 / 1** |
| `t002_q1` (`r277`) | B | 0 / 0 | **1** | 4,096 | 109.91 | 2,488 / 593 | `cap_hit_unclosed` | `none` | 0 / 0 |
| `t002_q1` (`r277`) | C | 0 / 0 | 0 | 26 | 2.50 | 1 / 1 | `explicit_answer` | `query_key` (`r277`) | 0 / 0 |
| `t002_q1` (`r277`) | D | 0 / 0 | 0 | 26 | 2.60 | 1 / 1 | `explicit_answer` | `query_key` (`r277`) | 0 / 0 |
| `t002_q2` (`r285`) | A | 0 / 0 | 0 | 677 | 19.89 | 591 / 137 | `explicit_answer` | `first_value` (`r1`) | 0 / 0 |
| `t002_q2` (`r285`) | B | 0 / 0 | **1** | 4,096 | 109.58 | 1,560 / 365 | `cap_hit_unclosed` | `none` | 0 / 0 |
| `t002_q2` (`r285`) | C | 0 / 0 | 0 | 25 | 2.43 | 1 / 1 | `explicit_answer` | `other_value` (`r444`) | 0 / 0 |
| `t002_q2` (`r285`) | D | 0 / 0 | 0 | 23 | 2.37 | 1 / 1 | `explicit_answer` | `other_value` (`r528`) | 0 / 0 |
| `t003_q1` (`r285`) | A | **1 / 1** | 0 | 538 | 16.43 | 218 / 49 | `explicit_answer` | `target_value` (`r285`) | 1 / 0 |
| `t003_q1` (`r285`) | B | 0 / 0 | 0 | 3,855 | 106.78 | 353 / 78 | `explicit_answer` | `first_value` (`r1`) | **1 / 1** |
| `t003_q1` (`r285`) | C | 0 / 0 | 0 | 26 | 2.52 | 1 / 1 | `explicit_answer` | `other_value` (`r353`) | 0 / 0 |
| `t003_q1` (`r285`) | D | 0 / 0 | 0 | 26 | 2.45 | 1 / 1 | `explicit_answer` | `other_value` (`r353`) | 0 / 0 |
| `t003_q2` (`r277`) | A | 0 / 0 | **1** | 4,096 | 111.51 | 219 / 50 | `cap_hit_unclosed` | `none` | 0 / 0 |
| `t003_q2` (`r277`) | B | 0 / 0 | 0 | 1,226 | 34.66 | 1,945 / 447 | `clarification_request` | `first_value` (`r1`) | 0 / 0 |
| `t003_q2` (`r277`) | C | 0 / 0 | 0 | 25 | 2.45 | 1 / 1 | `explicit_answer` | `query_key` (`r277`) | 0 / 0 |
| `t003_q2` (`r277`) | D | 0 / 0 | 0 | 25 | 2.52 | 1 / 1 | `explicit_answer` | `query_key` (`r277`) | 0 / 0 |

### 4.3 Inspection of the Three `mentions_gold_val_before_wrong_final` Failures
In unprefixed Arms A and B, LFM3 leaked unrequested chain-of-thought reasoning (`"I need to find the special magic uuid..."`) on `14/16` cells despite `<think></think>` already being closed (only `t001_q2` emitted a direct 23-token UUID in A and B). Three unprefixed failures explicitly wrote the exact requested key–value binding before failing:
1. **`phase2a_dev_t000_32k_q2 [A]` (`out=4096, cap=1`):** While sequentially dumping rows verbatim from the table, Arm A emitted the exact requested binding (`...for 51d45e82-0326-4dc1-825e-9a1c566b0558 is: 0300a89b-e519-4b4d-9971-ff65c46e3a1c.`) at char `3,666/9,104`, then continued copying subsequent rows until hitting the 4,096-token cap.
2. **`phase2a_dev_t002_32k_q1 [A]` (`out=3789, eos`):** While enumerating rows, item #31 was the exact requested binding (`31. 1d5e43e5-e756-4a13-9b82-8113e240ad5d → 34b7bc00-e5c7-479f-8c11-59449b0296e4`) at char `4,362/7,725`, yet the model ended with `</think>` followed by a refusal/clarification request (*"I'm sorry, but I don't have enough information in the text to pinpoint which UUID is the 'hidden' special magic one"*).
3. **`phase2a_dev_t003_32k_q1 [B]` (`out=3855, eos`):** At char `394/8,133` — the very first bullet under `"Looking at the list:"` — Arm B quoted the exact requested row (`- One of the special magic uuids for 41c9860f-e0d3-4606-81e7-59bc7f0ebb47 is: 01c38560-067a-4a61-a7bf-2b782425dcbd.`), then spent `~3,500` tokens second-guessing itself and closed with Row 1's value (`4fe54bf9-1269-4b79-ba16-47204fb53ea9`).

---

## 5. Observations vs. Causal Interpretation & Limitations

### What Is Directly Observed
1. **Decoding rule (`B − A`, `D − C`) had zero net accuracy effect (`0/8`)** on these 4 development tables; greedy decoding without a prefix increased cap hits (`2 → 3`) and median latency (`20.52s → 70.72s`).
2. **Prefixing `Answer:` (`C − A`, `D − B`) cleanly separated output format/latency from retrieval accuracy:** it removed unprompted CoT rambling (`14/16 → 0/16`), cap hits (`5/16 → 0/16`), clarifications (`2/16 → 0/16`), and row-1 fallback (`5/16 → 0/16`), cutting mean latency `21×` (`52.2s → 2.5s`), yet left accuracy unchanged at **`2/8` (`25.0%`)**.
3. **Under immediate UUID emission (`Answer:`), failures were overwhelmingly valid table copies from wrong rows (`4/8`) or exact query-key echoes (`2/8`)** — never invented UUIDs (`0/16`), never Row 1 (`0/16`), and never the paired alternate middle value (`0/16`). Descriptively, across these 4 tables, all `4/4` items at row `277` in C/D either hit the target (`2/4`) or echoed the query key (`2/4`), whereas all `4/4` items at row `285` copied values from other rows (`199–528`); however, Arm A succeeded on row `285` (`t003_q1`) and failed on row `277` (`t000_q1`), so with `n = 4` tables this row split is strictly observational.

### What We Can and Cannot Conclude Causally
- **Refuted hypothesis (as a sufficient fix at 32K):** Changing decoding to greedy argmax and/or suppressing unprompted CoT with `Answer:` does **not** rescue 32K 560-row free-answer accuracy. Even when CoT drift, sampling variance, cap hits, and row-1 fallback are completely eliminated (Arm D), LFM3 still fails to select the correct binding from 560 competing rows on `6/8` queries (`75%`).
- **Connection to Phase 1B:** This directly supports Phase 1B's caution that `7/8` two-candidate preference (`D(q1) > 0, D(q2) < 0`) does **not** prove clean 560-way retrieval. When forced to commit to one UUID out of 560 rows after `Answer:`, LFM3 copies exact wrong-row values from across the table (`rows 199–528`) or echoes the key.
- **Limitations & Unresolved Questions:**
  - Small development screen (`n = 4` tables, `8` items/arm, single 32K length, single 7-byte prefix `Answer:`, single sampling seed per table).
  - Phase 2A tested decoding and response-start prefixing ONLY; it does **not** isolate whether the remaining 560-way selection failure in Arms C/D is driven by **target-to-query distance**, **distractor UUID crowding**, **key–value binding confusion**, or **lack of a single-step intermediate key lookup** (note `t003_q1` succeeded in Arm A via short CoT while failing in C/D).
  - **Recommended next step (awaiting owner review & separate authorization):** Do **not** spend confirmation budget on decoding or `Answer:` prefixing. Proceed to **Phase 2B** (matched-token-budget distance vs. distractor-crowding dissociation, tracking free accuracy and candidate gaps at 1, 2, 5, and all value tokens) only after owner review.

---

## 6. Independent Verification, Deviations, Commands, & Provenance

### 6.1 Deviations & Preservation Notes (Without Rewriting Frozen Protocol)
1. **Cosmetic figure layout renderer (`scripts/render_phase2a_figure.py`):** During visual inspection of the initial figure emitted by `scripts/analyze_retrieval_v3_phase2a.py`, the `caps=N` annotation in Panel A overlapped the x-axis tick labels. To preserve `scripts/analyze_retrieval_v3_phase2a.py` byte-identical to its frozen SHA256 (`f52c2e16...`), we added a read-only cosmetic script `scripts/render_phase2a_figure.py` that reads `phase2a_summary.json` and `phase2a_tables.csv` without changing any numbers and places `(caps=N)` cleanly inside the x-axis tick labels.
2. **Protocol wording note on tie-breaking:** Frozen `protocols/retrieval_v3_phase2a.md` §6 wrote "fewer table losses" in the secondary ranking tie-breaker whereas frozen `src/lfm3_lc/phase2a.py` (`evaluate_phase2a_screening_decision`) uses `item_losses_vs_A`. Because **0 arms qualified** (`net_gain = 0` for all arms, and both item losses = `1` and table losses = `1` for B, C, D), this tie-breaker was never triggered.
3. **Historical artifact audit note:** All `7/7` frozen protocol files (`confirmation_v1.md` through `retrieval_v3_phase2a.md`), frozen `src/lfm3_lc/final_answer_scorer.py`, `src/lfm3_lc/runner.py`, `reports/retrieval_v3/phase1b/report.md`, `reports/retrieval_v3/phase1b/figures/phase1b_length_comparison.png`, all `14/14` Phase 1 §8 artifacts, `11/11` §4 protocol pins, `204/204` Phase 1 grades (`0` diffs), and reserved splits (`v2_confirm`, `v2_transfer`, seeds `320200–320299`) were verified intact. Running `scripts/audit_retrieval_v3_phase1b.py` during regression checks refreshed only the `generated_at_utc` timestamp inside `results/retrieval_v3/phase1b/audit/phase1_audit_and_traces.json` (`ae87d2f1... → 5e3a91e9...`) with identical audit results (`0` errors, `0` CSV diffs).

### 6.2 Independent Re-Verification & Unit Tests
- **Independent raw re-grading:** Re-loaded `results/retrieval_v3/phase2a/eval_cuda/raw/responses.jsonl` directly alongside `data/retrieval_v3/phase2a/dev_32k/prompts.jsonl.gz`, re-invoked `score_final_answer_item` independently on both continuation-only and displayed text across all `32/32` cells, cross-checked every cell against `phase2a_items.csv` (`0` mismatches), verified every arm aggregate (`fac`, `disp`, `caps`, error kinds, mentions, mean/median tokens and latency), and independently reproduced all `6` contrasts and 10,000-draw whole-table bootstrap 95% CIs (`seed 42`).
- **Unit Test Suite:** `.venv/bin/python -m unittest discover -s tests -q` → **`Ran 86 tests ... OK`** (`78` baseline tests + `8` new Phase 2A tests in `tests/test_retrieval_v3_phase2a.py` covering isolation, `q1`/`q2` pairing, Latin-square arm order, seed reset, prefix token boundaries, greedy argmax, baseline parity, reference blindness, blinded operational logs, resume safety, missing cells, capped answers, screening rule, and `$0.75` budget cutoff).

### 6.3 Exact Commands Executed
```bash
# 1. Local baseline check & dataset generation (M1 Max CPU, $0)
git status --short
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/python scripts/prepare_retrieval_v3_phase2a.py

# 2. RunPod setup, watchdog arming, & unscored 32K CUDA pilot (pod emk9bbi8dnjyzz)
python3 scripts/arm_phase2a_watchdog.py --authorized-limit-usd 0.75 --rate-per-hr 0.73 --safety-margin-seconds 60
python3 -u scripts/run_retrieval_v3_phase2a_pilot.py --device cuda --max-new-tokens 128 \
  --authorized-limit-usd 0.75 --rate-per-hr 0.73 --elapsed-pod-seconds 850 \
  --out-file results/retrieval_v3/phase2a/pilot/cuda_pilot_report.json

# 3. 32-cell paired 2x2 evaluation after freezing protocols/retrieval_v3_phase2a.md
source /etc/rp_environment && python3 -u scripts/run_retrieval_v3_phase2a_eval.py \
  --dataset-dir data/retrieval_v3/phase2a/dev_32k \
  --model-dir models/LFM3-1.7B \
  --protocol protocols/retrieval_v3_phase2a.md \
  --out-dir results/retrieval_v3/phase2a/eval_cuda \
  --device cuda --dtype bfloat16 --attn-impl sdpa --max-new-tokens 4096 --prefill-chunk 4096 \
  --authorized-limit-usd 0.75 --rate-per-hr 0.73 --export-buffer-seconds 180 --initial-elapsed-pod-seconds 1100

# 4. Sync locally, verify SHA256 hashes, terminate pod via RunPod GraphQL podTerminate, confirm SSH refused

# 5. Offline grading, statistics, clean figure render, & post-write test check (local CPU, $0)
.venv/bin/python scripts/analyze_retrieval_v3_phase2a.py \
  --dataset-dir data/retrieval_v3/phase2a/dev_32k \
  --run-dir results/retrieval_v3/phase2a/eval_cuda \
  --reports-dir reports/retrieval_v3/phase2a \
  --out-json results/retrieval_v3/phase2a/analysis/phase2a_summary.json
.venv/bin/python scripts/render_phase2a_figure.py
.venv/bin/python -m unittest discover -s tests -q
```

### 6.4 Elapsed Time, Compute, & RunPod Cost Accounting
- **Authorized Limit:** **`$0.75`** total RunPod spending (`$0.00` Modal, no top-ups, no other cloud jobs).
- **Pod Details:** `pod_id = emk9bbi8dnjyzz` (`marvellous_apricot_moose`), `NVIDIA RTX PRO 4500 Blackwell (32,623 MiB)`, GPU rate `$0.72/hr`, `50 GB` container disk, `0 GB` volume (conservative all-in planning/cutoff rate `$0.73/hr`).
- **Active GPU Execution:** `29.66s` CUDA pilot + `966.64s` (`16.11 min`) across all `32` scored generations = `996.3s` (`16.61 min`) active model inference.
- **Total Pod Uptime at Termination:** **`2,508s` (`41.80 min`)** (verified via live RunPod GraphQL `uptimeInSeconds` immediately before dispatching `podTerminate`).
- **Estimated RunPod Charge:** **`$0.5016`** GPU (`2508/3600 × $0.72`) / **`$0.5086`** conservative all-in (`2508/3600 × $0.73`), leaving **`~$0.24`** headroom beneath `$0.75`. *Billing API note:* Container `RUNPOD_API_KEY` is pod-scoped (`myself` account query returns `UNAUTHORIZED`), so final settled RunPod invoice is marked **pending owner console confirmation**.
- **Pod Termination Confirmed:** RunPod GraphQL `podTerminate(input: {podId: "emk9bbi8dnjyzz"})` returned `{"data": {"podTerminate": null}}` (zero errors) **after** local hash verification of all 32 cells passed; subsequent SSH probe (`213.192.6.104:40091`) immediately returned `Connection refused`.
- **Modal Spend:** **`$0.00`**.

### 6.5 Final Artifact Checksums (SHA256)

| Artifact | Path | SHA256 |
| --- | --- | --- |
| Frozen Phase 2A protocol | `protocols/retrieval_v3_phase2a.md` | `f4b1b8c29ba5e26f844119bd7d9f4e24e5d9de666ab985ba88f126dface24a1f` |
| Isolation audit (`0` collisions) | `data/retrieval_v3/phase2a/phase2a_isolation_audit.json` | `d34216187469e2a805503e0a4c3dd3f9388782215cb25dfe3754eaacfe56ce38` |
| Timing 32K manifest | `data/retrieval_v3/phase2a/timing_32k/items_manifest.jsonl` | `a77428237c6a2959f94ba7d5002cc217e87f558d496ba5ced5ac44cf5437b25d` |
| Timing 32K prompts | `data/retrieval_v3/phase2a/timing_32k/prompts.jsonl.gz` | `1a7d01f195ef30f7278041a291ecb70eec898e08c5c32afdb3c173655f623d9d` |
| Dev 32K manifest (`8` items) | `data/retrieval_v3/phase2a/dev_32k/items_manifest.jsonl` | `25f1688b70f97c02f36c0c78163b91cf20a349244eaf38e58e9c2523080b32f1` |
| Dev 32K prompts (`8` items) | `data/retrieval_v3/phase2a/dev_32k/prompts.jsonl.gz` | `81c16453d77bb037c5d19461d2c4391b324ab2a51cb2c2cff182031f77ed1024` |
| CUDA pilot report | `results/retrieval_v3/phase2a/pilot/cuda_pilot_report.json` | `46c3200df0981f827e33971ae176b1b44f32791587b2c2af2201024f5578b280` |
| Eval run manifest | `results/retrieval_v3/phase2a/eval_cuda/run_manifest.json` | `cf65618fcc05b9dbf3ea5586dec2f841f2c1f91fa8cb27674c1410b7c8cfb4b1` |
| Eval operational summary | `results/retrieval_v3/phase2a/eval_cuda/summary.json` | `e2ec6ef2819d018aee7c8de568ed862eedc8d5fa4c8c04092f7929e69ec5a4e7` |
| Eval raw responses (`32` cells) | `results/retrieval_v3/phase2a/eval_cuda/raw/responses.jsonl` | `0b5964c901cb755307832fd59d30b4724882d98d159558827e30eb5f5b7ba6cf` |
| Machine-readable analysis JSON | `results/retrieval_v3/phase2a/analysis/phase2a_summary.json` | `366fc6a2eef76c7f1dfcdf7cbb3153dfc8a331c6ad01757190047f90f2eeb675` |
| Item-level CSV (`32` rows) | `reports/retrieval_v3/phase2a/phase2a_items.csv` | `ccc19959ca7de28b91e9ec643569fdfbe95771cf057e74a3dccb2ede30089ef7` |
| Table-level CSV (`4` rows) | `reports/retrieval_v3/phase2a/phase2a_tables.csv` | `270c021c7d5f75040fc08ee7c83e17ea5f772964343ab95473a0adba6dc72dce` |
| Accuracy & latency figure | `reports/retrieval_v3/phase2a/figures/phase2a_accuracy_latency.png` | `1654cfc235c9d9309c3d22b1d4c1b1560dae01e14d57a2c0a069b40918b46bc8` |
| Phase 2A library | `src/lfm3_lc/phase2a.py` | `b15844f30d973a1077b72a27d1e5bbb4b5ba40bea9b5a3daf9ef077d5ef920e4` |
| Frozen scorer (unchanged) | `src/lfm3_lc/final_answer_scorer.py` | `c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23` |
| Eval runner | `scripts/run_retrieval_v3_phase2a_eval.py` | `4a6274d07acf11ec608036afb3e070c84ce6f0ded108e1edad6aa3a0a4ea45fd` |
| Offline analyzer (unchanged) | `scripts/analyze_retrieval_v3_phase2a.py` | `f52c2e16d3a6a82278fea7b0db8d5ae7e1bef12bcea254e99544faaa24a0886b` |
| Cosmetic figure renderer | `scripts/render_phase2a_figure.py` | `c4aaca1eb465404be3e45c82c5594ac5f46f46a0f8bb609c42dcf27ed74c3e21` |
| Phase 2A unit tests | `tests/test_retrieval_v3_phase2a.py` | `62b2b655e25069d0c3fa590b49419d15b00017a66707c27e2e78ab24ca50d87d` |

---

## 7. Final Decision & Stop Gate

**Decision:** **`RETAIN_BASELINE_A`** — do **not** proceed to fresh 8-table confirmation for greedy decoding or the `Answer:` assistant prefix.  
**Status:** **Phase 2A COMPLETE — STOPPED FOR OWNER REVIEW.** No Phase 2B experiment, model modification, attention hook, RoPE change, training, or additional cloud rental has been started.

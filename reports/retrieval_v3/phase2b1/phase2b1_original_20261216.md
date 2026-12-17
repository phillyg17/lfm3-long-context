# Retrieval v3 — Phase 2B.1: Competing-Record Density Curve, Structured Non-Hex Control, 64K Replication, & Layer-14 Replay

**Date (UTC):** 2026-12-16  
**Status:** COMPLETE — STOPPED FOR OWNER REVIEW (Phase 2B.1 diagnostic study ONLY; baseline `LiquidAI/LFM3-1.7B` weights, decoding, RoPE, caches, and attention remain unchanged; no Phase 2C intervention, fine-tuning, 128K transfer, full RULER, Modal spend, or second rental launched).  
**Frozen Protocol:** `protocols/retrieval_v3_phase2b1.md` (`sha256 = f7639e40aea4539d65ce4b6ff1b3ed84cac45cce1d0bac1ecaa21779c646144c`, frozen prior to scored inference, verified unmodified)  
**Predeclared Decision:** **`REPLICATED_WITH_SUPPORTIVE_DENSITY_TREND`** (replicated `0`-vs-`1,118` contrast at both matched 64K depths, `4/4` strict monotonic adjacent middle density decreases with `0` reversals, largest loss at `mid_560 -> mid_1118` [`-3/8`], structured non-hex control `mid_structured` = `0/8` matching `mid_1118`; one focused testable Phase 2C attention hypothesis proposed for review).

---

## 1. Executive Summary

Using fresh, non-overlapping-prose, fully crossed `(pair1_first_in_body × first_query)` 64K inputs (`4` fresh tables × `8` conditions × `2` queries = **`64` scored generations** at `63,874–64,023` tokens, single CUDA `NVIDIA RTX PRO 4500 Blackwell` backend, baseline `LiquidAI/LFM3-1.7B` with `enable_thinking=False`, `temp=0.6`, `top_p=0.95`, `max_new_tokens=4096`) plus a predeclared separate read-only Layer-14 streaming attention replay across all **`48` middle prompts**:

1. **Original 64K contrast replicated completely at both depths (`+8/8`, `4/4` tables improved at each depth):**
   - **Primary (`mid_0 − mid_1118`, ~31.9K distance):** **`8/8` (`100.0%`) vs. `0/8` (`0.0%`)** (`+100.0 pp`, 95% whole-table bootstrap CI `[+100.0, +100.0]`, `4/4` tables improved, `8` wins / `0` losses).
   - **Secondary (`far_0 − far_1118`, ~57.5K distance):** **`8/8` (`100.0%`) vs. `0/8` (`0.0%`)** (`+100.0 pp`, 95% CI `[+100.0, +100.0]`, `4/4` tables improved, `8` wins / `0` losses).
2. **Perfectly monotonic competing-record density degradation at matched length & ~31.9K distance (`4/4` decreases, `0` reversals):**
   - Free accuracy fell strictly at every step: **`8/8` (`mid_0`) -> `7/8` (`mid_140`, `-1`) -> `5/8` (`mid_280`, `-2`) -> `3/8` (`mid_560`, `-2`) -> `0/8` (`mid_1118`, `-3`, largest loss step)**.
   - First-token two-way candidate switching (`k=1`) fell in exact lockstep: **`4/4 -> 3/4 -> 2/4 -> 1/4 -> 0/4`** (`median D_1(q1)−D_1(q2)`: `+35.64 -> +26.12 -> +21.93 -> +12.03 -> +0.06` nats).
3. **Structured non-hex control (`mid_structured`, `0` additional hex UUIDs, `1,118` non-hex rows) collapsed identically to `mid_1118` (`0/8`):**
   - `mid_structured − mid_1118 = 0/8` (`0.0 pp`, `0/8` vs. `0/8`, `0/4` `k=1` switches, `median D_1 = +0.30` nats, `median D_all = +8.78` nats), whereas `mid_0 − mid_structured = +8/8` (`+100.0 pp`).
   - On **`5/8`** `mid_structured` prompts, the model copied an exact non-hex value verbatim from one of the `1,118` structured distractor rows (rows `1`, `1`, `2`, `452`, `1013`). Changing one character per distractor key/value to a non-hex letter did **not** rescue retrieval; repeated structurally identical record templates drove collapse regardless of strict hex validity.
4. **Zero gold-value mentions in any failure (`0/33`):** Across all `33` incorrect generations, `gold_mention_then_explicit_wrong = 0`, `gold_mention_then_cap = 0`, and `gold_mention_then_absent_final = 0`. Two `mid_560` malformed strings started with the final hex block of the gold UUID before drifting (`0ffbb...`, `b455...`), while all `24/24` dense/structured prompts (`mid_1118`, `mid_structured`, `far_1118`) reverted to unprompted reasoning prose (`median 598.5–1,010.0` tokens) despite `<think></think>` being closed.
5. **Observational Layer-14 replay (`48` middle prompts, `0.0` full-vocab logit parity, frozen heads `15, 12, 9, 2, 5, 14`):**
   - At `last_prompt_pos` (`LP`, the assistant answer boundary), median `req_val_mass` plunged **`1,318×`** from `0.43481` (`mid_0`) -> `0.05701` (`mid_140`) -> `0.00919` (`mid_280`) -> `0.00277` (`mid_560`) -> `0.00033` (`mid_1118`) and **`2,174×`** to `0.00020` (`mid_structured`), while competing record values absorbed `36.6%–58.5%` of total causal attention mass and `BOS/header` mass jumped `79×` (`0.0017 -> 0.1346`).
   - Crucially, even on the **competitor-count-invariant 1-vs-1 `req − alt` margin** at `LP` (free of max-of-$N$ competitor scaling), all `6/6` frozen heads dropped from `+2.07 / +2.99` (`8/8` positive at `mid_0`/`mid_140`) to **`+0.38` (`4/8`, chance)** in `mid_1118` and **`+0.18` (`4/8`, chance)** in `mid_structured`, driven almost entirely by the unrotated **NoPE** dot-product component. On `mid_structured`, **`48/48` (`100%`)** of `(prompt × frozen head)` top competitors at `LP` and `LQ` were non-hex structured record values.
   - **Strict interpretive boundary:** Observational Layer-14 measurements cannot prove causality or isolate Layer 14 from upstream layers (`0–13`); `n = 4` source tables limits broad generalization.

![Phase 2B.1 Density Curve, Structured Control, Prefix Separation, & Layer-14 Replay](figures/phase2b1_density_and_controls.png)

---

## 2. Quantitative Results (Generated Directly from Source Data)

### 2.1 Per-Condition Summary (`n = 64` Scored Generations, `4` Tables × `2` Queries / Condition)

All 64 continuations were graded offline with frozen `final_answer_correct_v1` (`src/lfm3_lc/final_answer_scorer.py`) on original user prompts, keeping all cap hits, malformed strings, refusals, clarifications, and unresolved multi-UUID conflicts in the denominator.

| Condition | Dist Tok (Mean) | Add'l UUIDs | Non-Hex Rows | Free (/8) | Both (/4) | Caps | `k=1` Sw (/4) | `all` Sw (/4) | Pref `all` (/8, ties) | Med `D_1` Δ (nats) | Med `D_all` Δ (nats) | Med Out Tok | Mean Gen (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `mid_0` | 31,927.5 | 0 | 0 | **8/8** (100.0%) | 4/4 | 0 | 4/4 | 4/4 | 8/8 (0) | +35.64 | +35.73 | 23.5 | 5.52 |
| `mid_140` | 31,927.5 | 140 | 0 | **7/8** (87.5%) | 3/4 | 0 | 3/4 | 3/4 | 7/8 (0) | +26.12 | +39.50 | 23.0 | 5.40 |
| `mid_280` | 31,927.5 | 280 | 0 | **5/8** (62.5%) | 2/4 | 0 | 2/4 | 3/4 | 7/8 (0) | +21.93 | +28.86 | 23.5 | 18.82 |
| `mid_560` | 31,927.5 | 560 | 0 | **3/8** (37.5%) | 0/4 | 0 | 1/4 | 3/4 | 7/8 (0) | +12.03 | +27.51 | 25.5 | 5.54 |
| `mid_1118` | 31,927.5 | 1,118 | 0 | **0/8** (0.0%) | 0/4 | 1 | 0/4 | 1/4 | 5/8 (0) | +0.06 | +17.79 | 1010.0 | 38.75 |
| `mid_structured` | 31,927.5 | 0 | 1,118 | **0/8** (0.0%) | 0/4 | 1 | 0/4 | 1/4 | 5/8 (0) | +0.30 | +8.78 | 598.5 | 35.24 |
| `far_0` | 57,486.2 | 0 | 0 | **8/8** (100.0%) | 4/4 | 0 | 4/4 | 4/4 | 8/8 (0) | +39.11 | +39.21 | 23.5 | 5.39 |
| `far_1118` | 57,486.2 | 1,118 | 0 | **0/8** (0.0%) | 0/4 | 2 | 0/4 | 2/4 | 6/8 (0) | +1.26 | +20.19 | 994.0 | 46.04 |

*Input token lengths matched exactly across all 8 conditions (`mean = 63,936.0`, range `63,874–64,023`). Peak CUDA memory across every condition was `5,415.7 MiB` allocated / `7,828.0 MiB` reserved (`<< 32,623 MiB`).*

### 2.2 Predeclared Paired Contrasts (`10,000` Whole-Table Bootstrap Draws, Seed `42`)

| Contrast | Role | Hi vs. Lo (/8) | Net | Paired Item W/L/B1/B0 | Tables Imp/Reg/Tie | Diff (pp) | 95% Bootstrap CI (pp) |
| --- | --- | :---: | ---: | :---: | :---: | ---: | :---: |
| `mid_0 - mid_1118` | Primary | 8/8 vs. 0/8 | +8 | 8/0/0/0 | 4/0/0 | +100.0 | [+100.0, +100.0] |
| `far_0 - far_1118` | Secondary (far repl.) | 8/8 vs. 0/8 | +8 | 8/0/0/0 | 4/0/0 | +100.0 | [+100.0, +100.0] |
| `mid_140 - mid_0` | Adjacent density | 7/8 vs. 8/8 | -1 | 0/1/7/0 | 0/1/3 | -12.5 | [-37.5, +0.0] |
| `mid_280 - mid_140` | Adjacent density | 5/8 vs. 7/8 | -2 | 1/3/4/0 | 1/2/1 | -25.0 | [-75.0, +25.0] |
| `mid_560 - mid_280` | Adjacent density | 3/8 vs. 5/8 | -2 | 1/3/2/2 | 1/2/1 | -25.0 | [-75.0, +25.0] |
| `mid_1118 - mid_560` | Adjacent density (max loss) | 0/8 vs. 3/8 | -3 | 0/3/0/5 | 0/3/1 | -37.5 | [-50.0, -12.5] |
| `mid_structured - mid_1118` | Structured vs. dense | 0/8 vs. 0/8 | +0 | 0/0/0/8 | 0/0/4 | +0.0 | [+0.0, +0.0] |
| `mid_0 - mid_structured` | Prose vs. structured | 8/8 vs. 0/8 | +8 | 8/0/0/0 | 4/0/0 | +100.0 | [+100.0, +100.0] |

*Note on `n = 4` tables:* Whole-table bootstrap intervals on intermediate single-step shifts (`mid_280 − mid_140`, `mid_560 − mid_280`) are wide (`[-75.0, +25.0] pp`) because only 4 independent tables are sampled (and 1 individual prompt improved on `t002` at `mid_280` and `t003` at `mid_560` while 3 prompts lost). Aggregate adjacent counts decreased strictly at all 4 steps (`8 -> 7 -> 5 -> 3 -> 0`, `0` aggregate reversals).

### 2.3 All Four Source Tables (Crossed Physical Pair Order × First Query)

| Condition | `t000` (`p1_first=T, q1`) | `t001` (`p1_first=F, q1`) | `t002` (`p1_first=T, q2`) | `t003` (`p1_first=F, q2`) |
| --- | :---: | :---: | :---: | :---: |
| `mid_0` | free 2/2; sw k1=1, all=1; Δall=+38.1 | free 2/2; sw k1=1, all=1; Δall=+35.2 | free 2/2; sw k1=1, all=1; Δall=+36.3 | free 2/2; sw k1=1, all=1; Δall=+28.8 |
| `mid_140` | free 2/2; sw k1=1, all=1; Δall=+64.2 | free 2/2; sw k1=1, all=1; Δall=+35.3 | free 1/2; sw k1=0, all=0; Δall=+19.2 | free 2/2; sw k1=1, all=1; Δall=+43.7 |
| `mid_280` | free 1/2; sw k1=1, all=1; Δall=+55.4 | free 2/2; sw k1=1, all=1; Δall=+31.1 | free 2/2; sw k1=0, all=0; Δall=+20.9 | free 0/2; sw k1=0, all=1; Δall=+26.6 |
| `mid_560` | free 1/2; sw k1=1, all=1; Δall=+36.2 | free 0/2; sw k1=0, all=1; Δall=+20.1 | free 1/2; sw k1=0, all=0; Δall=+13.9 | free 1/2; sw k1=0, all=1; Δall=+34.9 |
| `mid_1118` | free 0/2; sw k1=0, all=0; Δall=+19.1 | free 0/2; sw k1=0, all=1; Δall=+16.5 | free 0/2; sw k1=0, all=0; Δall=+0.5 | free 0/2; sw k1=0, all=0; Δall=+21.3 |
| `mid_structured` | free 0/2; sw k1=0, all=0; Δall=+19.2 | free 0/2; sw k1=0, all=1; Δall=+14.3 | free 0/2; sw k1=0, all=0; Δall=+0.1 | free 0/2; sw k1=0, all=0; Δall=+3.2 |
| `far_0` | free 2/2; sw k1=1, all=1; Δall=+39.9 | free 2/2; sw k1=1, all=1; Δall=+38.6 | free 2/2; sw k1=1, all=1; Δall=+41.2 | free 2/2; sw k1=1, all=1; Δall=+24.4 |
| `far_1118` | free 0/2; sw k1=0, all=1; Δall=+37.1 | free 0/2; sw k1=0, all=1; Δall=+30.2 | free 0/2; sw k1=0, all=0; Δall=+0.5 | free 0/2; sw k1=0, all=0; Δall=+10.2 |

### 2.4 Multi-Prefix Two-Candidate Switching & Signed Separation `D_k(q1) − D_k(q2)`

`D_k(q) = sum_{t<k} [log P(value1_t | q) − log P(value2_t | q)]`. Zero exact ties occurred at any prefix across all 64 prompts.

| Condition | `k=1` Sw (Ties) / Med Δ | `k=2` Sw (Ties) / Med Δ | `k=5` Sw (Ties) / Med Δ | `all` Sw (Ties) / Med Δ |
| --- | :---: | :---: | :---: | :---: |
| `mid_0` | 4/4 (0) / +35.64 | 4/4 (0) / +35.71 | 4/4 (0) / +35.73 | 4/4 (0) / +35.73 |
| `mid_140` | 3/4 (0) / +26.12 | 3/4 (0) / +38.57 | 3/4 (0) / +39.50 | 3/4 (0) / +39.50 |
| `mid_280` | 2/4 (0) / +21.93 | 3/4 (0) / +26.87 | 3/4 (0) / +28.85 | 3/4 (0) / +28.86 |
| `mid_560` | 1/4 (0) / +12.03 | 3/4 (0) / +18.46 | 3/4 (0) / +27.41 | 3/4 (0) / +27.51 |
| `mid_1118` | 0/4 (0) / +0.06 | 2/4 (0) / +2.95 | 2/4 (0) / +6.97 | 1/4 (0) / +17.79 |
| `mid_structured` | 0/4 (0) / +0.30 | 1/4 (0) / +5.19 | 1/4 (0) / +7.08 | 1/4 (0) / +8.78 |
| `far_0` | 4/4 (0) / +39.11 | 4/4 (0) / +39.19 | 4/4 (0) / +39.21 | 4/4 (0) / +39.21 |
| `far_1118` | 0/4 (0) / +1.26 | 2/4 (0) / +5.44 | 2/4 (0) / +12.39 | 2/4 (0) / +20.19 |

Notice the stark prefix dissociation in dense conditions (`mid_1118`, `mid_structured`, `far_1118`): first-token (`k=1`) two-way switching is **`0/4`** across all three (`+0.06`, `+0.30`, `+1.26` nats), whereas teacher-forced continuation (`k=2..all`) still yields `1/4–2/4` switches and `+8.78` to `+20.19` nats of positive directional separation once the model is already conditioned on the opening token(s) of a candidate UUID. In contrast, prose conditions (`mid_0`, `far_0`) achieve `~99.7%` of their total separation (`+35.64 / +35.73` and `+39.11 / +39.21` nats) on **token 1 alone**.

---

## 3. Error Analysis, Gold-Mention Separation, & Verbatim Examples

Across all `33` errors (`1` in `mid_140`, `3` in `mid_280`, `5` in `mid_560`, `8` each in `mid_1118`, `mid_structured`, and `far_1118`):
- **Gold mentions before failure:** **`0/33`** (`gold_mention_then_explicit_wrong = 0`, `gold_mention_then_cap = 0`, `gold_mention_then_absent_final = 0`). Zero failed generations ever emitted the exact gold UUID anywhere in the response.
- **Alternate-target swaps (`alternate_value`):** **`0/33`** across all 8 conditions.
- **Two distinct failure regimes along the density curve:**
  1. **Direct short-answer substitution & partial-UUID corruption (`mid_140`, `mid_280`, `mid_560`):** `31/32` responses remained short direct UUID attempts (`20–33` tokens, `0` cap hits). Failures copied wrong distractor rows verbatim (`other_value`: `t002_mid_140_q2` Row 9, `t000_mid_280_q2` Row 203, `t003_mid_280_q2` Row 2, `t002_mid_560_q2` Row 395, `t003_mid_560_q1` Row 4), echoed the query key after rambling (`t003_mid_280_q1`, `3,784` tokens), or emitted corrupted/truncated hex strings (`3` in `mid_560`, two of which began with the **final segment** of the gold UUID before drifting):
     - `phase2b1_dev_64k_t000_mid_560_q2` (`29` tok, gold `6fb6b115-bf5a-4923-8970-0ffbb7f17dfa`): `"0ffbb2f5-0c52-4f4c-9e7-6b2a46c0e0"`
     - `phase2b1_dev_64k_t001_mid_560_q1` (`33` tok, gold `9b0ebf87-c45c-4ca2-b378-b45512f52cc3`): `"b455aaf5a4b1e-1c5-5c6-5e0f-1a4c1c0c4"`
  2. **Prompt-grounding collapse & unprompted CoT breakdown (`mid_1118`, `mid_structured`, `far_1118`):** All **`24/24`** responses began with unprompted planning prose (`"I need to find the special magic UUID hidden within the provided text..."`) despite `enable_thinking=False` (`<think></think>`), resulting in `4` cap hits (`4,096` tok), `10` prose refusals/clarifications claiming no UUIDs or quiz question were present, `2` Row-1 `first_value` errors and `1` Row-1 `first_key` error in `mid_1118`, `1` unresolved 43-UUID dump (`t000_far_1118_q2`, `1,649` tok), `2` other-row values (`t002_mid_1118_q1` Row 1112, `t001_far_1118_q1` Row 19), and **`5/8` exact structured non-hex value copies in `mid_structured`** (rows `1`, `1`, `2`, `452`, `1013`):
     - `phase2b1_dev_64k_t002_mid_1118_q2` (`1,336` tok, `first_value` Row 1): `"...Yes, that matches exactly. So the UUID is **3e3ec462-e4d0-4cc2-8e92-2f2b70d9c350**.\n\n**Answer:** 3e3ec462-e4d0-4cc2-8e92-2f2b70d9c350"`
     - `phase2b1_dev_64k_t002_mid_structured_q1` (`617` tok, exact `structured_nonhex_value` copy of the same Row 1 with `e -> g`!): `"...the first paragraph mentions:\n- One of the special magic uuids for aid6b738-ef74-4d45-9eaa-704a167cc9cc is: 3g3ec462-e4d0-4cc2-8e92-2f2b70d9c350.\n\nYes, that's the one! I have it memorized. Now I'll wait for the quiz.</think>3g3ec462-e4d0-4cc2-8e92-2f2b70d9c350"`
     - `phase2b1_dev_64k_t001_mid_structured_q1` (`1,149` tok, scanned non-hex rows including `g7e8e7d4-af42-4dd7-b1eb-2874f4eadd37` at Row 452 and ended asking which `"gXXXX..."` identifier the user wants).

---

## 4. Layer-14 Streaming Attention Replay (`48` Middle Prompts, Observational)

Executed as a separate read-only replay (`results/retrieval_v3/phase2b1/probe_cuda/`, `231.47s`, verified `0.0` full-vocab logit parity and clean hook teardown on pilot `mid_1118` & `mid_structured`) with full causal softmax normalization over **all record values** (all `2–1,120` records, including all `1,118` non-hex rows in `mid_structured`). Table values report medians across the `8` prompts per condition of the frozen-head median (`heads 15, 12, 9, 2, 5, 14`).

| Condition | Recs | `LQ` Req Mass | `LQ` Req−Alt (+/8) | `LQ` Req−MaxComp (+/8) | `LQ` Med Rank | `LP` Req Mass | `LP` Comp Pool | `LP` BOS Mass | `LP` Req−Alt (+/8) | `LP` Req−MaxComp (+/8) | `LP` Med Rank | Non-Hex Top Comp (`LP`) |
| --- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| `mid_0` | 2 | 0.00912 | +0.82 (4/8) | +0.82 (4/8) | 1.2 | 0.43481 | 0.0494 | 0.0017 | +2.07 (8/8) | +2.07 (8/8) | 1.0 | 0/48 |
| `mid_140` | 142 | 0.00948 | +4.13 (8/8) | +0.30 (5/8) | 1.0 | 0.05701 | 0.3728 | 0.0045 | +2.99 (8/8) | -0.26 (3/8) | 2.5 | 0/48 |
| `mid_280` | 282 | 0.00780 | +5.43 (8/8) | +0.31 (6/8) | 1.0 | 0.00919 | 0.4567 | 0.0122 | +2.40 (8/8) | -0.89 (0/8) | 12.8 | 0/48 |
| `mid_560` | 562 | 0.00754 | +5.91 (8/8) | +0.32 (6/8) | 1.0 | 0.00277 | 0.5845 | 0.0278 | +1.64 (7/8) | -2.21 (0/8) | 97.2 | 0/48 |
| `mid_1118` | 1,120 | 0.00044 | +5.49 (8/8) | -1.40 (0/8) | 28.5 | 0.00033 | 0.4049 | 0.1346 | +0.38 (4/8) | -2.95 (0/8) | 797.8 | 0/48 |
| `mid_structured` | 1,120 | 0.00016 | +3.69 (8/8) | -2.14 (1/8) | 90.5 | 0.00020 | 0.3656 | 0.1344 | +0.18 (4/8) | -3.20 (0/8) | 1164.2 | 48/48 |

**Key Observational Findings & Mandatory Interpretive Caveats:**
1. **Two distinct signatures across density:**
   - *Softmax crowding (`mid_0 -> mid_560`):* At `last_prompt_pos` (`LP`), competing record values absorb `37.3% -> 45.7% -> 58.5%` of total causal attention mass, pulling `req_val_mass` down `157×` (`0.43481 -> 0.00277`) even while `last_question_pos` (`LQ`) still ranks the requested value `#1` (`req − max_comp = +0.30..+0.32`) and `LP` keeps a positive `req − alt` margin (`+2.99 -> +1.64`, `7/8–8/8` positive).
   - *Complete `LP` separation collapse & sink diversion (`mid_560 -> mid_1118` and `mid_structured`):* Between `560` and `1,118` rows (matching the largest behavioral drop `-3/8`), `LQ` `req_val_mass` drops `17×` (`0.00754 -> 0.00044`), `LQ` `req − max_comp` flips sharply negative (`+0.32 -> -1.40`, `0/8` positive), `LP` `BOS/header` mass jumps to `13.5%` (`79×` vs. `mid_0`), and the **competitor-count-invariant 1-vs-1 `req − alt` margin at `LP` collapses in all `6/6` frozen heads** (`+2.99 -> +0.38` [`4/8`] in `mid_1118`, `+0.18` [`4/8`] in `mid_structured`; per-head medians at `LP` for `H15, H12, H09, H02, H05, H14`: `+0.38, +0.39, +0.36, +0.54, +0.43, +0.31` in `mid_1118` and `+0.17, +0.14, +0.23, +0.20, +0.33, +0.13` in `mid_structured`).
2. **NoPE dominance (`rot` vs. `nope`):** Across `LP` frozen-head means, almost all of `req − alt` (`+3.12 -> +0.40 -> +0.20` NoPE vs. `-0.01..0.00` RoPE) and `req − max_comp` (`+2.31 -> -2.94 -> -3.49` NoPE vs. `-0.09..-0.06` RoPE) resides in the unrotated content-matching (`NoPE`) half of `Q·K`.
3. **Structured non-hex records act as full attention competitors:** On `mid_structured`, **`48/48` (`100%`)** of `(prompt × frozen head)` top competitors at BOTH `LQ` and `LP` were non-hex structured values (`LP` `comp_val_pool = 36.6%`, `req_val_mass = 0.00020`, median target rank `1,164.2`).
4. **Statistical & causal caveats:** (a) Increasing the competitor pool from `1 -> 1,119` mechanically increases the expected maximum competitor logit (`req − max_comp`) even with an unchanged model; the **competitor-count-invariant `LP req − alt` collapse (`+2.99 -> +0.38 / +0.18`)** is therefore the cleaner evidence of degraded target discrimination at `1,118` rows. (b) Attention correlations do **not** establish causality, and measuring Layer 14 alone cannot distinguish a Layer-14 failure from upstream query/key degradation in Layers `0–13`.

---

## 5. Predeclared Decision & One Testable Phase 2C Attention Hypothesis (For Owner Review)

- **Single Predeclared Decision (`protocols/retrieval_v3_phase2b1.md` §5):** **`REPLICATED_WITH_SUPPORTIVE_DENSITY_TREND`**
  - Both `mid_0 − mid_1118` (`+8/8`, `4/4` tables) and `far_0 − far_1118` (`+8/8`, `4/4` tables) met the `>= 4/8` and `>= 3/4` table replication criterion.
  - Middle density (`0 -> 140 -> 280 -> 560 -> 1,118`) showed `4/4` strict decreases (`-1, -2, -2, -3`, `0` reversals), exceeding the `>= 3/4` decreases / `<= +1` reversal criterion, with the largest drop at `mid_560 -> mid_1118` (`-3/8`).
  - `mid_structured` (`0/8`, `0/4` `k=1` switches, `5/8` non-hex value copies, `48/48` non-hex top Layer-14 competitors) behaved identically to dense UUIDs (`mid_1118`), showing that repeated structured key-value templates—not valid hex characters alone—drive the collapse.
- **One Focused, Testable Phase 2C Hypothesis (Proposed for Owner Approval — NOT Started):**
  - **Hypothesis:** Under dense repeated record templates at 64K, two separable attention mechanisms degrade retrieval at the assistant boundary (`last_question_pos..last_prompt_pos`): (1) **global-attention softmax dilution** across `140–560` competing record values where the requested value still holds a positive margin at `LQ`/`LP`, followed by (2) **upstream query-to-key routing degradation** at `1,118` structured rows (`mid_1118`, `mid_structured`) where even the 1-vs-1 `req − alt` NoPE margin collapses before/at Layer 14 at `LP`.
  - **Specific Measurable Phase 2C Test & Falsifiable Prediction:** First localize `req − alt` and `req − max_comp` across **all 6 global layers `[2, 6, 10, 14, 18, 22]`** on `mid_0`, `mid_560`, `mid_1118`, and `mid_structured` (read-only); then run a paired causal test comparing (a) boundary-only global-attention logit sharpening vs. (b) causal patching of global-layer attention outputs from `mid_0` into `mid_1118`/`mid_structured` at `last_question_pos..last_prompt_pos`. **Prediction:** If softmax dilution is primary at moderate density (`mid_560`) while upstream representation/routing collapse dominates at `1,118` rows, logit sharpening alone will raise `k=1` switching and free accuracy on `mid_560` (`>= 6/8`) yet fail on `mid_1118`/`mid_structured` (`<= 2/8`), whereas patching global-layer states from `mid_0` across the localized layer subset will restore `k=1` switching (`>= 3/4`) and free accuracy (`>= 5/8`) on both `mid_1118` and `mid_structured`. If neither rescues `mid_1118`, inference-time attention interventions should be abandoned in favor of targeted long-context fine-tuning on dense structured tables.

---

## 6. Independent Verification, Post-Freeze Note, Compute Spend, & Checksums

- **Independent Re-Verification (`0` Discrepancies):** An independent script bypassing `scripts/analyze_retrieval_v3_phase2b1.py` re-graded all `64/64` raw continuations via untouched frozen `final_answer_scorer.py`, recomputed all `64 × 4` candidate prefix gaps (`k=1, 2, 5, all`), all `32` table switches and ties, all `8` paired contrasts, and all `48` Layer-14 frozen-head summaries directly from raw JSONL files — **exact 100% match** against `phase2b1_items.csv`, `phase2b1_tables.csv`, `phase2b1_layer14.csv`, and `analysis_summary.json`.
- **Transparent Post-Freeze Offline Diagnostic Fix (Zero Impact on Scored Inference or `final_answer_correct`):** Frozen `protocols/retrieval_v3_phase2b1.md` (`f7639e40...`) and untouched `src/lfm3_lc/final_answer_scorer.py` (`c799176e...`) were never edited; both `eval_cuda` and `probe_cuda` ran on RunPod using the exact pre-freeze `src/lfm3_lc/phase2b1.py` (`b8ded399...`). During local offline analysis, `phase2b1_dev_64k_t000_far_1118_q2` returned a multi-UUID list (`reason = unresolved_conflict`, `final_answer_correct = 0`) from `score_final_answer_item`; `grade_phase2b1_item_offline` in `src/lfm3_lc/phase2b1.py` (new SHA256 `17664d6f...`) was updated strictly for offline error-mode categorization (`source_kind = unresolved_conflict_multi_uuid`, `response_mode = unresolved_conflict`), with a regression test added in `tests/test_retrieval_v3_phase2b1_pipeline.py`.
- **Unit Test Suite:** **`.venv/bin/python -m unittest discover -s tests -q` -> `102/102 OK` (`0` skips, `0` failures)** (including all `5/5` Phase 2B.1 dataset/allocation tests and all `6/6` Phase 2B.1 pipeline tests).
- **Compute, Spend, Termination, & Omissions:**
  - **RunPod Pod:** `su9xxgsi6fshzr` (`inevitable_harlequin_marten`), `NVIDIA RTX PRO 4500 Blackwell` (`32,623 MiB`, driver `595.112.07`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `safetensors 0.8.0`).
  - **Billing & Watchdog:** Live GraphQL `$0.72/hr` GPU + `50 GB` container disk (`0 GB` volume) -> `$0.73/hr` conservative all-in rate; detached OS-`flock`-verified watchdog armed (`PID 402`, `hard_deadline_utc = 2026-12-16T05:09:18Z`, `results/retrieval_v3/phase2b1/pilot/watchdog_receipt.json`).
  - **Final Uptime & Spend:** **`2,979s` (`49.65 min`)** total uptime (`90.48s` pilot + `1,285.52s` generation + `310.95s` candidate scoring + `231.47s` Layer-14 replay = `31.97 min` active GPU) -> estimated **`$0.5958` GPU / `$0.6041` conservative all-in** (strictly within the `$1.25` authorized limit; final settled invoice pending owner console confirmation because pod-scoped `RUNPOD_API_KEY` cannot query `myself { clientBalance }`).
  - **Confirmed Termination:** Local raw file hashes and all `64/64` + `48/48` IDs were verified BEFORE dispatching GraphQL `podTerminate` (`{"data":{"podTerminate":null}}`); post-termination SSH returned `Connection refused` (`results/retrieval_v3/phase2b1/pilot/termination_receipt.json`).
  - **Modal Spend & Omissions:** **`$0.00` Modal**, `$0.00` additional rentals, **zero planned Phase 2B.1 items omitted** (`64/64` primary eval + `48/48` optional Layer-14 middle replay all completed).
- **Verified Artifact Checksums (SHA256):**

| Artifact | SHA256 |
| --- | --- |
| `protocols/retrieval_v3_phase2b1.md` (frozen, unmodified) | `f7639e40aea4539d65ce4b6ff1b3ed84cac45cce1d0bac1ecaa21779c646144c` |
| `src/lfm3_lc/final_answer_scorer.py` (frozen, unmodified) | `c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23` |
| `src/lfm3_lc/phase2b1.py` (post-freeze offline conflict-list fix) | `17664d6f3158d2ce0d642e2cca3b3bae41f788e758977c0ea2466d7108dcb79c` |
| `scripts/analyze_retrieval_v3_phase2b1.py` | `8251b2de4ed36249987332a7128b4566ea2fa3fb0f71a27588bf2fcdc493cb19` |
| `data/retrieval_v3/phase2b1/allocation_audit.json` (all `9/9` ref hashes matched) | `062ef9eee00be568b9bc56911a0c9178db540a6b6933a05da5e77f73d6e3b1b9` |
| `results/retrieval_v3/phase2b1/pilot/cuda_pilot_report.json` | `027c68f8d66c99e209766697c1a964b104ed39e3c4cad6d6d1d68c5d4f5f2e59` |
| `results/retrieval_v3/phase2b1/eval_cuda/summary.json` | `b80b7bd75634f8595012622e7612c7139ec70de1591775c8cd352d25dc572e0c` |
| `results/retrieval_v3/phase2b1/eval_cuda/raw/responses.jsonl` (`64/64`) | `c393eed3391f17f76b73c222d716b4173fee4b1f31dd763fe095a70d205aa685` |
| `results/retrieval_v3/phase2b1/eval_cuda/raw/candidate_scores.jsonl` (`64/64`) | `40e65e395f901c00361bb880b7c5c74e7939499579059a5c36b0403d665ca08b` |
| `results/retrieval_v3/phase2b1/probe_cuda/probe_summary.json` | `3436641cac281a9ef0615dc47e0d80a0ace7458055cb4383b0d93fcf9f18d720` |
| `results/retrieval_v3/phase2b1/probe_cuda/raw/layer14_probe.jsonl` (`48/48`) | `863ccfd3d02e77048ed36b17aee8b1b25497e1b064e4da093a03e5d4fd0fa598` |
| `results/retrieval_v3/phase2b1/analysis_summary.json` | `1d00c3aa9f916131a03e00ec1e16e493e9c5843db684be5a26efd7056970b322` |
| `reports/retrieval_v3/phase2b1/phase2b1_items.csv` | `82e2757d855ee1863eb2fdbae8ed7df9c6aa25074e4afc05907f01485c44c478` |
| `reports/retrieval_v3/phase2b1/phase2b1_tables.csv` | `210e6b2437c34f7a0d157fa0a3700fd99092270cf23656d73047fb02ad3c5368` |
| `reports/retrieval_v3/phase2b1/phase2b1_layer14.csv` | `bd707795ea15fe06f3c05dd558da11228a88b2a2e7e61a3df2f7c273188b5ac1` |
| `reports/retrieval_v3/phase2b1/figures/phase2b1_density_and_controls.png` | `af12e2c518cef089cebb864e35c31e497ca10ed0d40e7ed9e74bf9d83e6ae1ac` |

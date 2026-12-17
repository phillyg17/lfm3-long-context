# LFM3-1.7B Phase 2B.1 | Retrieval at 64K as competing records increase

**Reviewed 2026-12-16 UTC.** The [original report](phase2b1_original_20261216.md) is archived. This revision corrects response counts, distinguishes mentions from answers, and defines the attention measurements. The saved generations, scores, analysis files and [frozen protocol](../../../protocols/retrieval_v3_phase2b1.md) are unchanged.

**Decision under protocol §5 — `REPLICATED_WITH_SUPPORTIVE_DENSITY_TREND`.** Phase 2B.1 is complete. The baseline remains unchanged. No Phase 2C intervention, fine-tuning, 128K transfer or full RULER run has started.

## 1. Executive summary

**At the same 64K context length, retrieval fell from 8/8 correct with prose surrounding the two target records to 0/8 with 1,118 additional UUID records.** This contrast replicated on all four fresh tables at both tested distances, about 31,900 and 57,500 tokens from the question.

- At the middle distance, accuracy decreased at each step **in aggregate** as the competing record count rose from 0 to 140, 280, 560 and 1,118. Correct answers fell from 8 to 7, 5, 3 and 0 out of 8. Two individual tables improved at an intermediate step (§2.2).
- At 560 competing records, the model preferred the correct complete UUID over the other target in **7/8** paired candidate comparisons but generated it unaided on **3/8** prompts. Scoring supplied continuations progressively reveals each candidate’s prefix. Free generation requires selecting among all possible continuations.
- Replacing one character in each distractor key and value with a non-hex letter left accuracy at **0/8**. Five responses contained an exact distractor value in the text checked by the diagnostic. Two clearly presented it as the answer (§3). The control preserves both repeated syntax and UUID-like strings, so their effects remain confounded.
- At the final prompt token, median Layer 14 attention mass on the requested value fell from **43.48%** in `mid_0` to **0.0334%** in `mid_1118`. These measurements show an association with density. They cannot determine where the model first lost information or whether changing attention would improve generation.

The study used four fresh source tables with non-overlapping prose. Physical target order and first query were crossed. Each table contributed two queries for each of eight conditions, giving 64 generations and a separate read-only replay on all 48 middle prompts. The baseline `LiquidAI/LFM3-1.7B` ran on one NVIDIA RTX PRO 4500 Blackwell with `enable_thinking=False`, temperature 0.6, top-p 0.95 and a 4,096-token generation cap.

![Phase 2B.1 accuracy, candidate preferences and Layer 14 margins](figures/phase2b1_density_and_controls.png)

## 2. Quantitative Results (Generated Directly from Source Data)

### 2.1 Per-Condition Summary (`n = 64` Scored Generations, `4` Tables × `2` Queries / Condition)

Each prompt contains two target UUID rows. The extra rows column counts additional valid UUID pairs. `Free` counts correct unaided answers. `Both` counts tables where both queries were answered correctly. `Sw` counts tables where the higher-scoring candidate changed correctly with the query. `Pref all` counts individual prompts where the correct full candidate scored higher.

All 64 continuations were graded offline with frozen `final_answer_correct_v1` (`src/lfm3_lc/final_answer_scorer.py`) on original user prompts, keeping all cap hits, malformed strings, refusals, clarifications, and unresolved multi-UUID conflicts in the denominator.

| Condition | Dist Tok (Mean) | Extra UUID rows | Non-Hex Rows | Free (/8) | Both (/4) | Caps | `k=1` Sw (/4) | `all` Sw (/4) | Pref `all` (/8, ties) | Med `D_1` Δ (nats) | Med `D_all` Δ (nats) | Med Out Tok | Mean Gen (s) |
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

Only four tables contribute independent pairs. The two endpoint intervals have zero width because all four observed tables had the same improvement. They do not quantify uncertainty on unseen tables. The intermediate intervals are wide. The aggregate counts decreased at each step, but `t002` improved from 1/2 to 2/2 at 140 → 280 and `t003` improved from 0/2 to 1/2 at 280 → 560.

### 2.3 All four source tables by physical order and first query

| Condition | `t000` (`p1_first=T, q1`) | `t001` (`p1_first=F, q1`) | `t002` (`p1_first=T, q2`) | `t003` (`p1_first=F, q2`) |
| --- | :---: | :---: | :---: | :---: |
| `mid_0` | free 2/2, sw k1=1, all=1, Δall=+38.1 | free 2/2, sw k1=1, all=1, Δall=+35.2 | free 2/2, sw k1=1, all=1, Δall=+36.3 | free 2/2, sw k1=1, all=1, Δall=+28.8 |
| `mid_140` | free 2/2, sw k1=1, all=1, Δall=+64.2 | free 2/2, sw k1=1, all=1, Δall=+35.3 | free 1/2, sw k1=0, all=0, Δall=+19.2 | free 2/2, sw k1=1, all=1, Δall=+43.7 |
| `mid_280` | free 1/2, sw k1=1, all=1, Δall=+55.4 | free 2/2, sw k1=1, all=1, Δall=+31.1 | free 2/2, sw k1=0, all=0, Δall=+20.9 | free 0/2, sw k1=0, all=1, Δall=+26.6 |
| `mid_560` | free 1/2, sw k1=1, all=1, Δall=+36.2 | free 0/2, sw k1=0, all=1, Δall=+20.1 | free 1/2, sw k1=0, all=0, Δall=+13.9 | free 1/2, sw k1=0, all=1, Δall=+34.9 |
| `mid_1118` | free 0/2, sw k1=0, all=0, Δall=+19.1 | free 0/2, sw k1=0, all=1, Δall=+16.5 | free 0/2, sw k1=0, all=0, Δall=+0.5 | free 0/2, sw k1=0, all=0, Δall=+21.3 |
| `mid_structured` | free 0/2, sw k1=0, all=0, Δall=+19.2 | free 0/2, sw k1=0, all=1, Δall=+14.3 | free 0/2, sw k1=0, all=0, Δall=+0.1 | free 0/2, sw k1=0, all=0, Δall=+3.2 |
| `far_0` | free 2/2, sw k1=1, all=1, Δall=+39.9 | free 2/2, sw k1=1, all=1, Δall=+38.6 | free 2/2, sw k1=1, all=1, Δall=+41.2 | free 2/2, sw k1=1, all=1, Δall=+24.4 |
| `far_1118` | free 0/2, sw k1=0, all=1, Δall=+37.1 | free 0/2, sw k1=0, all=1, Δall=+30.2 | free 0/2, sw k1=0, all=0, Δall=+0.5 | free 0/2, sw k1=0, all=0, Δall=+10.2 |

### 2.4 Multi-Prefix Two-Candidate Switching & Signed Separation `D_k(q1) − D_k(q2)`

For each candidate, sum the log probabilities of its first `k` tokens given the prompt and that candidate’s preceding tokens. For `all`, use each complete candidate. `D_k(q)` is the sum for value 1 minus the sum for value 2. A two-way switch requires `D_k(q1) > 0` and `D_k(q2) < 0`. Zero exact ties occurred at any prefix across all 64 prompts.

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

The three dense conditions each had 0/4 tables where the model preferred the correct first token for both queries. Scoring the complete candidates raised this count to 1/4 in `mid_1118` and `mid_structured` and 2/4 in `far_1118`. A positive median difference between queries can arise even when the same candidate wins both comparisons.

## 3. Error analysis

The 33 failures comprise one at `mid_140`, three at `mid_280`, five at `mid_560` and all 24 responses across `mid_1118`, `mid_structured` and `far_1118`. No failure contained the complete gold value. All three `gold_mention_then_*` counts were zero. The scorer assigned no failure to `alternate_value`.

### 3.1 Intermediate densities

**22/24 responses were 20–33 tokens long** across `mid_140` (8/8), `mid_280` (6/8) and `mid_560` (8/8). The exceptions were `t002_mid_280_q2` (133 tokens, correct) and `t003_mid_280_q1` (3,784 tokens, query-key echo). None reached the cap.

Of the nine failures, five returned other record values, one echoed the query key and three produced malformed strings. Two malformed outputs shared a short prefix with the last block of the gold UUID. For example, `t000_mid_560_q2` began with `0ffbb` and `t001_mid_560_q1` with `b455`. Neither reproduced that block in full.

### 3.2 Dense and structured responses

All 24 responses opened with planning prose despite thinking being disabled. The mutually exclusive `source_kind` counts from [the item CSV](phase2b1_items.csv) are below. Each cap hit is counted once, regardless of any text before the cutoff.

| Diagnostic label | `mid_1118` | `mid_structured` | `far_1118` | Total |
| --- | ---: | ---: | ---: | ---: |
| `none` (prose or clarification) | 3 | 2 | 4 | 9 |
| `cap_hit` | 1 | 1 | 2 | 4 |
| `first_value` | 2 | 0 | 0 | 2 |
| `first_key` | 1 | 0 | 0 | 1 |
| `other_value` | 1 | 0 | 1 | 2 |
| `unresolved_conflict_multi_uuid` | 0 | 0 | 1 | 1 |
| `structured_nonhex_value` | 0 | 5 | 0 | 5 |
| **Total** | **8** | **8** | **8** | **24** |

**What the five non-hex matches mean.** For uncapped outputs the offline diagnostic scans the text after the last `</think>` marker, or the full generation if the marker is absent. It looks backwards for a matching non-hex identifier. The `structured_nonhex_copy_error` flag can capture examples in explanatory prose. Manual review of the five flagged [raw responses](../../../results/retrieval_v3/phase2b1/eval_cuda/raw/responses.jsonl) found the following uses of the matched value.

| `mid_structured` item | Matched row | How the response used the value |
| --- | ---: | --- |
| `t001_q1` | 452 | Gave examples and asked which identifier to find |
| `t002_q1` | 1 | Returned the value directly |
| `t002_q2` | 1 | Explicitly named the same value as the answer |
| `t003_q1` | 1,013 | Discussed examples and requested more details |
| `t003_q2` | 2 | Illustrated a mapping and asked which UUID was wanted |

Thus **5/8** had a diagnostic match and **2/8** clearly offered a matched distractor as the answer. This manual distinction is descriptive. All eight retain their original incorrect grades.

## 4. Layer 14 attention measurements

The 48-prompt replay ran separately from generation in 231.47 seconds. On the unscored `mid_1118` and `mid_structured` pilot examples, instrumented and baseline logits matched across the vocabulary (maximum absolute difference 0.0), top-1 predictions agreed, and hooks were removed.

**Reading the table.** `LQ` is the last question token and `LP` is the final prompt token before generation. For each prompt, the probe summarizes heads 15, 12, 9, 2, 5 and 14 by their median. The table takes the median across eight prompts. Positive counts use each prompt’s head median. The last column counts individual head–prompt pairs.

- **Mass** sums attention probabilities on tokens in the indicated span or pool. The softmax denominator includes every causally visible token, including prose and headers. The competing pool includes all other record values, including the alternate target and non-hex distractors.
- **Margins** compare peak token logits. `Req−Alt` subtracts the best token in the other target value from the best token in the requested value. `Req−MaxComp` instead subtracts the best token across all competing values.
- **Token rank** (`target_rank_all_vals` in the raw probe) is one plus the number of competing **value tokens** scoring strictly above the best requested-value token. A single record can contribute several higher-scoring tokens. Thus a median token rank of 1,164.25 is possible with 1,120 records. Fractional ranks arise from taking medians. The [probe implementation](../../../src/lfm3_lc/phase2b1.py#L606) does not compute a rank over distinct records.

| Condition | Recs | `LQ` Req Mass | `LQ` Req−Alt (+/8) | `LQ` Req−MaxComp (+/8) | `LQ` Token Rank | `LP` Req Mass | `LP` Comp Pool | `LP` BOS Mass | `LP` Req−Alt (+/8) | `LP` Req−MaxComp (+/8) | `LP` Token Rank | Non-Hex Top Comp (`LP`) |
| --- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| `mid_0` | 2 | 0.00912 | +0.82 (4/8) | +0.82 (4/8) | 1.25 | 0.43481 | 0.0494 | 0.0017 | +2.07 (8/8) | +2.07 (8/8) | 1.0 | 0/48 |
| `mid_140` | 142 | 0.00948 | +4.13 (8/8) | +0.30 (5/8) | 1.0 | 0.05701 | 0.3728 | 0.0045 | +2.99 (8/8) | -0.26 (3/8) | 2.5 | 0/48 |
| `mid_280` | 282 | 0.00780 | +5.43 (8/8) | +0.31 (6/8) | 1.0 | 0.00919 | 0.4567 | 0.0122 | +2.40 (8/8) | -0.89 (0/8) | 12.75 | 0/48 |
| `mid_560` | 562 | 0.00754 | +5.91 (8/8) | +0.32 (6/8) | 1.0 | 0.00277 | 0.5845 | 0.0278 | +1.64 (7/8) | -2.21 (0/8) | 97.25 | 0/48 |
| `mid_1118` | 1,120 | 0.00044 | +5.49 (8/8) | -1.40 (0/8) | 28.5 | 0.00033 | 0.4049 | 0.1346 | +0.38 (4/8) | -2.95 (0/8) | 797.75 | 0/48 |
| `mid_structured` | 1,120 | 0.00016 | +3.69 (8/8) | -2.14 (1/8) | 90.5 | 0.00020 | 0.3656 | 0.1344 | +0.18 (4/8) | -3.20 (0/8) | 1164.25 | 48/48 |

### 4.1 What the measurements support

At 280 and 560 extra records, the median margin against the strongest competitor was positive at `LQ` (+0.31 and +0.32) and negative at `LP` (−0.89 and −2.21). **Zero of eight prompts** had a positive `LP` margin at either density, yet the model answered 5/8 and 3/8 correctly. This Layer 14 statistic alone cannot determine whether retrieval will succeed. A positive scaling of a given head’s logits preserves their order and could concentrate attention on a competitor.

With 1,118 extra UUID rows, the median margin against the strongest competitor was already negative at `LQ` (−1.40). In the structured condition it was −2.14. Across the 48 head–prompt pairs in that condition, the highest-scoring competing value token belonged to a non-hex record in all 48 pairs at each position. The pool included 1,118 non-hex alternatives and only one valid alternate UUID. These counts alone give little information about preference for non-hex strings.

A larger pool gives more tokens a chance to exceed the target. `Req−Alt` compares the same two target values across conditions and avoids this maximum-over-a-growing-pool effect. Their representations may still change with the surrounding context. At `LP`, the median total margin fell from +2.99 at `mid_140` to +0.38 at `mid_1118` and +0.18 at `mid_structured`. In both dense conditions the median across heads was positive for 4/8 prompts. This count alone does not establish chance performance.

### 4.2 Rotated and unrotated contributions

To keep the two components additive, the table below uses **arithmetic means across the 48 head–prompt pairs per condition** at `LP`. Each component uses the same token positions selected by the total logits. The preceding table reports medians, which can differ from these means. Values are rounded independently.

| Condition | Req−Alt rotated | Req−Alt unrotated | Req−Alt total | Req−MaxComp rotated | Req−MaxComp unrotated | Req−MaxComp total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mid_0` | +0.0014 | +2.3636 | +2.3650 | +0.0014 | +2.3636 | +2.3650 |
| `mid_140` | -0.0025 | +3.2956 | +3.2931 | +0.0068 | -0.2861 | -0.2793 |
| `mid_280` | +0.0057 | +2.4659 | +2.4715 | +0.0008 | -1.3412 | -1.3404 |
| `mid_560` | -0.0034 | +1.9245 | +1.9211 | -0.0742 | -2.2833 | -2.3575 |
| `mid_1118` | +0.0002 | +0.4052 | +0.4054 | -0.0867 | -3.2869 | -3.3736 |
| `mid_structured` | +0.0033 | +0.2950 | +0.2983 | -0.0742 | -3.4917 | -3.5659 |

The unrotated component accounts for most of the mean margins in these heads. This decomposition describes the observed scores. It does not establish that modifying the unrotated component would rescue retrieval or rule out positional effects in earlier layers.

## 5. Decision and open question

**`REPLICATED_WITH_SUPPORTIVE_DENSITY_TREND`.** At both depths the prose advantage was 8/8 answers with 4/4 tables improved, exceeding the protocol thresholds of 4/8 answers and 3/4 tables. All four aggregate changes were decreases (−1, −2, −2, −3). The largest loss was from 560 to 1,118 distractors. The structured condition matched dense UUIDs on free accuracy and first-token switching. Making the distractors invalid UUIDs did not rescue retrieval. The study cannot separate repeated wording from identifier similarity, target distinctiveness or other changes in the surrounding tokens.

**Open hypothesis for owner review.** At moderate density, the requested value may lose its advantage over competing values between the question and the start of generation. If this contributes causally to failures, selectively improving that discrimination should increase both first-token switching and unaided accuracy on fresh matched examples relative to an unchanged baseline. Any apparent rescue from transferring states from a prompt containing the correct answer could reflect answer transfer. It would need separate controls before drawing a causal conclusion. The original intervention thresholds in the archive were proposals. This study establishes no decision rule for Phase 2C or fine-tuning.

## 6. Independent Verification, Post-Freeze Note, Compute Spend, & Checksums

- **Independent Re-Verification (`0` Discrepancies):** An independent script bypassing `scripts/analyze_retrieval_v3_phase2b1.py` re-graded all `64/64` raw continuations via untouched frozen `final_answer_scorer.py`, recomputed all `64 × 4` candidate prefix gaps (`k=1, 2, 5, all`), all `32` table switches and ties, all `8` paired contrasts, and all `48` Layer-14 frozen-head summaries directly from raw JSONL files — **agreement to the reported precision** against `phase2b1_items.csv`, `phase2b1_tables.csv`, `phase2b1_layer14.csv`, and `analysis_summary.json`.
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
| `reports/retrieval_v3/phase2b1/phase2b1_original_20261216.md` (archived) | `3a650aecdfccc7c74030c956ad7d954cff47ee8765cc1f0dd4cded41ffad8412` |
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

# LFM3-1.7B at 64K | Phase 2C-1 global attention masking

**Reviewed 16 December 2026. Retain the baseline.** Hiding all 1,118 distractors from the six global attention layers during the question and generation produced **0/8 correct answers** on dense UUID tables and **0/8** on structured non-hex tables. Both contemporaneous baselines also scored 0/8. Hiding 558 UUID distractors gave one correct answer on one table.

| Question | Reviewed finding |
| --- | --- |
| Did all scheduled observations arrive? | Yes. 32 read-only prefills, 40 generations and 40 candidate pairs. |
| Is this a valid run under the frozen protocol, including its addendum? | **`INVALID_OR_INCOMPLETE`**. A budget stop after the first table triggered §7. The cross-GPU addendum covers a different stop. |
| What did the completed behavioral comparisons show? | **`NO_DEMONSTRATED_RESCUE`**, descriptive only. Neither full-mask condition met any of the three rescue criteria. |

The [original report](report_original_20261216.md), [original analysis](../../../results/retrieval_v3/phase2c1/analysis_summary_original_20261216.json) and [independent review](review.md) are preserved. The [reviewed summary](../../../results/retrieval_v3/phase2c1/analysis_summary.json) separates protocol validity from the behavioral outcome. No grades, prompts, masks, model weights or frozen files changed.

## 1. Question and design

Can global attention recover the correct value if it can see only the two candidate records in the body of an already processed dense prompt? The intervention uses known record locations and is an oracle diagnostic. It does not choose which of the two candidates is correct.

- Four development tables from Phase 2B.1 each contributed two queries per condition. The same four tables support every comparison. Input lengths were 63,874–64,023 tokens. The two target records were about 32,000 tokens before the question.
- Stage 1 measured unmodified attention at two positions across layers 2, 6, 10, 14, 18 and 22. Stage 2 compared fresh A10 baselines with masks starting at the first question token. Both target lines, header and question remained available. Full masking left 183–202 visible prompt positions at the final prompt token. The partial mask retained both targets and the same 560 distractors present in `mid_560`.
- The body prefill and its stored entries were preserved. Later query and generated states can change. Convolution and sliding attention received no direct mask. The new hidden states can still affect those layers. Hiding dense rows after prefill differs from processing a body where prose replaced the distractors.
- In all Stage 2 arms the baseline model used BF16 SDPA on Modal A10, thinking disabled, temperature 0.6, top-p 0.95 and a 4,096-token cap. The scorer kept cap hits and malformed outputs in every denominator.

![Accuracy, candidate switching, and two unmasked global-layer measures](figures/phase2c1_oracle_and_six_layers.png)

## 2. Verification and protocol deviations

### 2.1 Decode parity

The [initial pilot](../../../results/retrieval_v3/phase2c1/pilot/pilot_failure_diagnostic_20261216.json) stopped on a 0.71875 maximum logit discrepancy at decode, despite identical top choices. Option A retained the full cache and selected visible keys and values in temporary tensors for eligible single-token steps. It used a private causal mask for mixed prefill and candidate continuations. The [passing A10 pilot](../../../results/retrieval_v3/phase2c1/pilot/cuda_pilot_report.json) tested the empty restriction through the active code path on all four timing conditions. All measured differences below were zero.

| Verification Check (`timing_64k`, `63,789` tok) | `mid_0` | `mid_560` | `mid_1118` | `mid_structured` | Threshold |
| --- | ---: | ---: | ---: | ---: | :---: |
| Six-layer read-only probe `max_abs_diff` | `0.0` | `0.0` | `0.0` | `0.0` | `<= 1e-4` |
| Empty-mask prefill `max_logit_diff` | `0.0` | `0.0` | `0.0` | `0.0` | `<= 1e-4` |
| Empty-mask 128-step decode `max_logit_diff` | `0.0` | `0.0` | `0.0` | `0.0` | `<= 1e-4` |
| Empty-mask candidate `max_logp_diff_vs_sdpa` | `0.0` | `0.0` | `0.0` | `0.0` | `<= 1e-4` |
| Candidate order-reversal diff (base / empty mask) | `0.0 / 0.0` | `0.0 / 0.0` | `0.0 / 0.0` | `0.0 / 0.0` | exact `0.0` |
| Cache integrity (`13` conv, `5` sliding, `6` global, `2,305` body hidden rows) | `0.0` (`PASS`) | `0.0` (`PASS`) | `0.0` (`PASS`) | `0.0` (`PASS`) | exact `0.0` |
| Active non-empty mask cache integrity (`mask_all_1118` / `mask_558_keep_560`) | — | — | `0.0 / 0.0` | `0.0` | exact `0.0` |

### 2.2 Cross-GPU comparison

The [frozen protocol](../../../protocols/retrieval_v3_phase2c1.md) predates Stage 1. All 32 prompt hashes and positions matched the RTX PRO 4500 historical replay. The [original check](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_historical_l14_check.json) failed because the largest absolute mass difference was 0.05103808 (tolerance 0.0001) and the largest margin-component difference was 0.839616 (tolerance 0.001).

The [cross-GPU audit](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_cross_gpu_full_audit.json) compared 1,024 head observations across both positions. Correlations were 0.999686 for requested mass, 0.999570 for the requested-minus-alternate margin and 0.999373 for the requested-minus-strongest-competitor margin. There were 619 token-rank differences and 67 changes in the leading competing record. High correlation coexists with meaningful local differences.

The [same-device comparison](../../../results/retrieval_v3/phase2c1/eval_modal_a10/same_hardware_a10_probe_equivalence.json) found zero shared-field and final-logit differences between the old and new probes on two A10 timing prompts (64 head observations). Each had **63,789** input tokens according to the receipt. The addendum lists 63,914 in error. The evidence is consistent with hardware-dependent numerical differences. These checks do not isolate the exact numerical cause.

The [retrospective addendum](../../../protocols/retrieval_v3_phase2c1_addendum_20261216_cross_gpu_l14.md) was recorded after Stage 1 and before Stage 2. It reconciled the historical comparison under revised criteria. All four Stage 2 manifests bind both documents. The original failure remains recorded.

### 2.3 Budget stop after table t000

The first table generated 6,118 tokens against a matched historical estimate of 1,014. The resulting 6.03× scale factor triggered a stop. The [original report §7.2](report_original_20261216.md#L239) records a projected $1.668 against $1.002 remaining. Before the last three tables the launcher switched to comparing observed mean tokens per cell with the overall planned mean of 1,185.25 and reduced the per-table timeout from 1,500 to 1,200 seconds.

The launcher SHA256 at review was `f7c4b25de76f89d716d3508cf4520a93df3b75e56b278fa6d075ed7b2e0f1113`. The addendum pins `d8ee65ec0e285bb11848249da8ed3d2d5761481a69018f4d623155dd6dbbbc6a`. The common Stage 2 binding does not capture that operational change. The model-side runner, scorer and behavioral thresholds remained fixed.

**Protocol §7 includes any budget stop.** The addendum retains that rule. I found no separate recorded exception for this restart. The completed measurements remain usable as exploratory observations. The run stayed within the monetary ceiling, which is a separate test.

## 3. Behavioral results

The two historical rows are RTX PRO 4500 reference observations from the [Phase 2B.1 source CSV](../phase2b1/phase2b1_items.csv). All paired differences use only contemporaneous A10 runs. `Free` counts unaided correct answers. `Both` counts tables with two correct generations. A switch means that the requested candidate outranked the alternate under each of the two queries. `D_k` is the log-probability difference between candidates 1 and 2 through token `k`. The median columns and panel B show the across-table median of `D_k(q1) − D_k(q2)`. Positive separation alone does not imply a switch.

### 3.1 Free answers and candidate preferences

| Condition & Arm | Masked Lines (Tok) | Free (/8) | Both (/4) | Caps | `k=1` Sw (/4) | `k=2` Sw (/4) | `k=5` Sw (/4) | `all` Sw (/4) | Med Δ`D_1` (nats) | Med Δ`D_all` (nats) | Mean Out Tok (Med) | Mean Gen / Cand (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Hist. 2B.1 `mid_0` (RTX 4500 ref.)* | *0 (0)* | *8/8 (100%)* | *4/4* | *0* | *4/4* | *4/4* | *4/4* | *4/4* | *+35.64* | *+35.73* | *23.25 (23.5)* | *5.52 / —* |
| *Hist. 2B.1 `mid_560` (RTX 4500 ref.)* | *0 (0)* | *3/8 (37.5%)* | *0/4* | *0* | *1/4* | *3/4* | *3/4* | *3/4* | *+12.03* | *+27.51* | *26.75 (25.5)* | *5.54 / —* |
| **`mid_1118` `baseline_unhooked`** | 0 (0) | **0/8 (0.0%)** | 0/4 | 0 | **0/4** | 2/4 | 2/4 | 1/4 | +0.32 | +19.22 | 908.6 (639.5) | 31.51 / 9.23 |
| **`mid_1118` `mask_all_1118`** *(Primary)* | 1,118 (63,684–63,831) | **0/8 (0.0%)** | 0/4 | 0 | **1/4** | 2/4 | 2/4 | 2/4 | +2.20 | +2.56 | **2,089.5** (2,179.0) | 61.46 / 9.28 |
| **`mid_1118` `mask_558_keep_560`** *(Secondary)* | 558 (31,743–31,866) | **1/8 (12.5%)** | 0/4 | 0 | **1/4** | **3/4** | **3/4** | **3/4** | +1.70 | +17.34 | **483.0** (445.0) | 21.41 / 9.27 |
| **`mid_structured` `baseline_unhooked`** | 0 (0) | **0/8 (0.0%)** | 0/4 | 2 | **0/4** | 1/4 | 1/4 | 1/4 | +0.14 | +8.79 | 1,446.5 (618.5) | 44.57 / 9.22 |
| **`mid_structured` `mask_all_1118`** *(Secondary)* | 1,118 (63,684–63,831) | **0/8 (0.0%)** | 0/4 | 0 | **0/4** | 1/4 | 1/4 | 1/4 | +1.68 | +2.02 | **1,773.6** (1,975.5) | 53.86 / 9.30 |

All 160 candidate comparisons had nonzero gaps. Peak allocated memory ranged from 5,362.1 to 5,573.9 MiB in the Stage 2 generation logs.

### 3.2 Predeclared Contemporaneous Paired Contrasts (`10,000` Whole-Table Bootstrap Draws, Seed `42`)

| Contrast | Role | Hi vs. Lo (/8) | Net | Item W/L/B1/B0 | Tables Imp/Reg/Tie | Diff (pp) | 95% Bootstrap CI (pp) |
| --- | --- | :---: | ---: | :---: | :---: | ---: | :---: |
| `mid_1118`: `mask_all_1118 - baseline_unhooked` | **Primary** | 0/8 vs. 0/8 | 0 | 0/0/0/8 | 0/0/4 | 0.0 | [0.0, 0.0] |
| `mid_structured`: `mask_all_1118 - baseline_unhooked` | Secondary | 0/8 vs. 0/8 | 0 | 0/0/0/8 | 0/0/4 | 0.0 | [0.0, 0.0] |
| `mid_1118`: `mask_558_keep_560 - baseline_unhooked` | Secondary | 1/8 vs. 0/8 | +1 | 1/0/0/7 | 1/0/3 | +12.5 | [0.0, +37.5] |
| `mid_1118`: `mask_all_1118 - mask_558_keep_560` | Secondary | 0/8 vs. 1/8 | -1 | 0/1/0/7 | 0/1/3 | -12.5 | [-37.5, 0.0] |

*Only four independent source tables contribute to each contrast; degenerate `[0.0, 0.0]` intervals reflect identical zero table-level differences on the four observed tables rather than zero population uncertainty.*

### 3.3 Behavioral criteria and protocol status

| Criterion | Threshold | Primary `mid_1118` (`mask_all_1118`) | Secondary `mid_structured` (`mask_all_1118`) |
| --- | :---: | :---: | :---: |
| Free-answer `net_gain` vs. contemporaneous baseline | `>= +4/8` | `0/8` (**FAIL**) | `0/8` (**FAIL**) |
| Tables improved (`hi_sum > lo_sum`) | `>= 3/4` | `0/4` (**FAIL**) | `0/4` (**FAIL**) |
| Masked `k=1` two-way switches | `>= 3/4` | `1/4` (**FAIL**) | `0/4` (**FAIL**) |
| **Criteria Passed** | `3/3` for rescue | **`0/3`** | **`0/3`** |
| **Protocol outcome after review** | — | **`INVALID_OR_INCOMPLETE`** | **`INVALID_OR_INCOMPLETE`** |
| **Descriptive threshold outcome only** | — | **`NO_DEMONSTRATED_RESCUE`** | **`NO_DEMONSTRATED_RESCUE`** |

### 3.4 Per-Table Breakdown (`t000..t003`, Crossed Physical & Query Order)

| Cell | `t000` (`p1_first=T, q1`) | `t001` (`p1_first=F, q1`) | `t002` (`p1_first=T, q2`) | `t003` (`p1_first=F, q2`) |
| --- | :---: | :---: | :---: | :---: |
| `mid_1118` `baseline_unhooked` | free 0/2, sw k1=0, all=0, Δ`D_1`=+1.06, Δ`D_all`=+21.27 | free 0/2, sw k1=0, all=1, Δ`D_1`=+0.91, Δ`D_all`=+17.17 | free 0/2, sw k1=0, all=0, Δ`D_1`=-0.27, Δ`D_all`=+0.47 | free 0/2, sw k1=0, all=0, Δ`D_1`=-0.34, Δ`D_all`=+21.36 |
| `mid_1118` `mask_all_1118` | free 0/2, sw k1=0, all=1, Δ`D_1`=+4.47, Δ`D_all`=+7.51 | free 0/2, sw k1=1, all=1, Δ`D_1`=+5.16, Δ`D_all`=+5.20 | free 0/2, sw k1=0, all=0, Δ`D_1`=-0.08, Δ`D_all`=-0.07 | free 0/2, sw k1=0, all=0, Δ`D_1`=-1.25, Δ`D_all`=-1.85 |
| `mid_1118` `mask_558_keep_560` | free 0/2, sw k1=1, all=1, Δ`D_1`=+7.72, Δ`D_all`=+27.80 | **free 1/2 (`q1`)**, sw k1=0, all=1, Δ`D_1`=+2.45, Δ`D_all`=+9.41 | free 0/2, sw k1=0, all=0, Δ`D_1`=-0.31, Δ`D_all`=-0.29 | free 0/2, sw k1=0, all=1, Δ`D_1`=+0.94, Δ`D_all`=+25.26 |
| `mid_structured` `baseline_unhooked` | free 0/2, sw k1=0, all=0, Δ`D_1`=+0.28, Δ`D_all`=+19.65 | free 0/2 (1 cap), sw k1=0, all=1, Δ`D_1`=+0.55, Δ`D_all`=+14.74 | free 0/2, sw k1=0, all=0, Δ`D_1`=0.00, Δ`D_all`=+0.17 | free 0/2 (1 cap), sw k1=0, all=0, Δ`D_1`=-0.38, Δ`D_all`=+2.83 |
| `mid_structured` `mask_all_1118` | free 0/2, sw k1=0, all=1, Δ`D_1`=+3.94, Δ`D_all`=+9.97 | free 0/2, sw k1=0, all=0, Δ`D_1`=+4.56, Δ`D_all`=+4.61 | free 0/2, sw k1=0, all=0, Δ`D_1`=-0.58, Δ`D_all`=-0.57 | free 0/2, sw k1=0, all=0, Δ`D_1`=-2.91, Δ`D_all`=-2.48 |

## 4. Candidate continuation and free answers

### 4.1 Teacher-forced log probabilities

The table reports mean **summed log probabilities** in nats for the target (T) and alternate (A). `tok[1..end]` excludes the first token and `tok[2..end]` excludes the first two. Each later probability conditions on the complete correct prefix of that candidate up to that position. Candidates in this sample range from 22 to 24 tokens.

| Condition & Arm | `k=1` Mean `logP(T)` | `k=1` Mean `logP(A)` | `k=1` Mean `T−A` | `tok[1..end]` Mean `T / A` | **`tok[2..end]` Mean `T / A`** | `all` Mean `T / A` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Hist. 2B.1 `mid_0` (RTX 4500)* | *-0.001* | *-17.154* | *+17.153* | *-0.000027 / -0.1342* | *-0.000026 / -0.0086* | *-0.001 / -17.288* |
| *Hist. 2B.1 `mid_560` (RTX 4500)* | *-4.887* | *-10.768* | *+5.881* | *-0.0050 / -7.2688* | *-0.0035 / -2.4399* | *-4.892 / -18.037* |
| `mid_1118` `baseline_unhooked` | -15.484 | -15.653 | +0.169 | -19.8707 / -27.2364 | **-18.4803 / -24.0864** | -35.355 / -42.889 |
| `mid_1118` `mask_558_keep_560` | **-10.205** | -11.556 | **+1.350** | -1.3193 / -7.7417 | -1.2669 / -4.3696 | -11.524 / -19.297 |
| `mid_1118` `mask_all_1118` | -13.972 | -15.009 | +1.037 | -0.3225 / -0.6338 | **-0.0007 / -0.0062** | -14.295 / -15.643 |
| `mid_structured` `baseline_unhooked` | -15.168 | -15.224 | +0.057 | -6.8593 / -11.4769 | -6.1669 / -8.5206 | -22.027 / -26.701 |
| `mid_structured` `mask_all_1118` | -14.849 | -15.476 | +0.627 | -0.0133 / -0.8281 | **-0.0004 / -0.0055** | -14.863 / -16.305 |

Under full masking, the dense UUID target's mean summed log probability after the first two tokens rose from −18.4803 to −0.000667 nats. The alternate rose from −24.0864 to −0.006165. Both supplied prefixes made subsequent tokens predictable. The model still assigned the correct first token a mean log probability of −13.97 and produced zero correct unaided answers in that arm.

These observations establish strong conditional continuation for either value under the mask. They cannot establish whether the original key–value binding survived, whether the whole cache is intact, or how often free generation would complete a UUID after receiving only two tokens. A free continuation from a supplied prefix was never tested.

### 4.2 Error labels and response text

The following mutually exclusive labels come from the [item CSV](phase2c1_items.csv). The last column separately counts exact key mentions anywhere in the generation.

| Condition | Arm | Correct | First value | Other value | Non-hex match | Query-key label | No parsed value or conflict | Cap | Mentions key |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UUID | Baseline | 0 | 2 | 1 | 0 | 0 | 5 | 0 | 0/8 |
| UUID | Partial | 1 | 1 | 1 | 0 | 0 | 5 | 0 | 2/8 |
| UUID | Full | 0 | 0 | 0 | 0 | 5 | 3 | 0 | 8/8 |
| Structured | Baseline | 0 | 0 | 0 | 3 | 0 | 3 | 2 | 0/8 |
| Structured | Full | 0 | 0 | 0 | 0 | 2 | 6 | 0 | 8/8 |

All 16 full-mask responses mentioned the queried key and none contained the complete requested value. The scorer classified seven as `query_key`. In at least two cases (UUID `t000_q1` and structured `t003_q2`) the model repeated the key while requesting the text. Treat seven as a diagnostic count. Several responses described missing text or a missing UUID line. These descriptions do not measure what the model internally retained. The structured baseline's three non-hex matches include two values and one key.

The partial mask produced the only correct answer (UUID `t001_q1`, 240 tokens). It had shorter mean generations and more complete-candidate switches than full masking, but both arms achieved only 1/4 first-token switches. Median first-token separation was lower under partial masking (+1.70 versus +2.20), and its conditioned suffix probabilities were also lower. No arm qualifies for advancement.

## 5. Six-layer measurements on unmodified prompts

Stage 1 contains 32 prompts with 16 heads per layer. `LQ` is the last question token, after the queried UUID. `LP` is the final prompt token, seven positions later. Medians are computed over heads per prompt and then over the eight prompts per condition. The max-head column takes the maximum per prompt before taking the median across prompts. The gate column reports the sigmoid gate. Ranks count competing **value tokens**, so a single record may contribute many higher-ranked positions.

Mass is normalized over every causally visible token. Margins compare the best requested-value token with either the other target's best token (`req−alt`) or the best token from every competing value (`req−maxc`). Parentheses show the unrotated contribution at the same peak positions. Separately computed component medians need not sum to the median total.

### 5.1 Declared All-16-Head Median Summary Across All Six Global Layers

| Cond. | Layer | `LQ` Med `req−alt` (`nope`) | `LP` Med `req_val_mass` | `LP` Median of Head Maxima | `LP` Med `comp_pool` | `LP` Med `bos_mass` | `LP` Med `req−alt` (`nope`) | `LP` Pos (/8) | `LP` Med `req−maxc` (`nope`) | `LP` Med Token Rank | `LP` Med `gate` |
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
| `mid_structured` | **6** | +0.223 (+0.147) | 0.0053% | 0.0267% | 5.076% | 2.93% | +0.011 (+0.004) | 4/8 | -2.784 (-2.480) | 415.5 | 0.406 |
| `mid_structured` | **10** | **+1.980** (+1.883) | 0.0067% | 0.0571% | 8.825% | 1.55% | +0.090 (+0.114) | 4/8 | -2.765 (-2.219) | 697.8 | 0.418 |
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

### 5.3 Interpretation

The largest median requested-minus-alternate contrasts at the question end on dense UUID prompts occur in layers 10, 14 and 22. Their medians are smaller at the prompt end. These two positions cannot establish a continuous decline, a particular failing layer or a mechanism caused by the intervening template.

| Layer 14, all heads | UUID LQ | UUID LP | Structured LQ | Structured LP |
| --- | ---: | ---: | ---: | ---: |
| Requested minus alternate | +4.132 | +0.255 | +2.813 | +0.134 |
| Requested minus strongest competitor | −1.359 | −2.621 | −1.970 | −3.095 |
| BOS/header mass | 10.37% | 21.38% | 16.46% | 20.64% |

The requested token already trailed the strongest competitor at the question end. The roughly 17-fold BOS/header contrast compares **prose and UUID at LP** (1.26% versus 21.38%). Within UUID prompts, the contrast between positions is about twofold.

The unrotated term is large in several aggregate contrasts. Small median rotated terms do not establish that individual heads ignore rotation. Layer 18 has a near-zero median requested-minus-alternate margin at LP, yet an individual head observation across the sampled positions reaches +1.525. Similarly, the observed gate medians provide no evidence for widespread gate closure but cannot rule out individual head effects.

## 6. What remains unresolved

Hiding about 99.7% of the prompt from global attention at the question boundary is an extreme change. It may alter how the model interprets the task. Dense prefill may also change the target representations or the context conveyed by sliding attention and convolutions. The unmodified probes cannot tell which explanation accounts for the masked outputs.

A matched prose control would test whether the same restriction impairs retrieval in an easier context. The same target lines, positions, query and retained token IDs can be used with both backgrounds. Even if prose survives masking, this comparison cannot isolate global cache representations from local context. See the [prose-control handoff](../../../todo_retrieval_phase2c1_control.md). No cloud run, training or deployment follows automatically.

## 7. Costs and accounting

The [saved ledger](../../../results/retrieval_v3/ledger.json) records the following Modal app costs. Phase 2C-1 inference used A10 promotional credits. The billing snapshot was taken on 16 December 2026 at 16:03:58 UTC.

| Modal App ID | Stage / Scope | Wall Time (s) | Ledger Est. (USD) | **Exact Billed (USD)** | Counted in `$1.50` Option-A Cap? |
| --- | --- | ---: | ---: | ---: | :---: |
| `ap-h9Z0XopPzwbwPHVENFEmR9` | Pre-Option-A pilot diagnostic stop (failed `q_len==1` parity) | 103.3 | $0.0348 | **$0.035365** | Prior diagnostic |
| `ap-COF7iFv6lrzpcnsyOEXXKS` | Option-A 64K CUDA pilot (`4/4` conditions, `0.00e+00`) | 653.8 | $0.2201 | **$0.217817** | Yes |
| `ap-ZZQ263G6tIGkKPLJIgZNo6` | Stage 1 `32/32` six-layer read-only probes | 340.1 | $0.1145 | **$0.113362** | Yes |
| `ap-e0SV7PqGJBAG81Qp0YvXRM` | Real-64K same-hardware `A10G` probe equivalence (`0.0`) | 101.2 | $0.0341 | **$0.033407** | Yes |
| `ap-3MYckHnAjfj0D4yvBhHAZh` | Stage 2 `t000` (`10` cells, `6,118` output tok) | 384.1 | $0.1293 | **$0.128670** | Yes |
| `ap-gxyCwaZ9t5amqqqcGFszLV` | Stage 2 `t001`, `t002`, `t003` (`30` cells, `47,492` output tok) | 1,833.9 | $0.6175 | **$0.597542** | Yes |
| **Phase 2C-1 Additional (Option A + Eval)** | **5 apps under owner `$1.50` ceiling** | **3,313.0s (55.2m)** | **$1.1155** | **$1.090798** | Yes |
| **Phase 2C-1 Total (All 6 Modal Apps)** | **Includes pre-Option-A diagnostic stop** | **3,416.3s (56.9m)** | **$1.1503** | **$1.126163** | `$0.00` cash overage |

The five post-diagnostic app charges totaled **$1.090798**. The monthly billed balance rose by **$1.0945** from $11.8377 to $12.9322 over the accounting window. The $0.0037 difference reflects the two accounting bases. Both are below $1.50. The last snapshot showed $17.0678 promotional credit remaining. This is a historical balance snapshot.

The [resumed job receipts](../../../results/retrieval_v3/phase2c1/eval_modal_a10/modal_cost_receipts.json) cover t001–t003. The complete ledger also records the diagnostic, successful pilot, Stage 1, same-hardware check and t000. The earlier RunPod instance `4p5dqqxptk1eit` exhausted credits while idle before pilot or scoring. The Modal figures exclude that loss. No RunPod inference was used for this study.

## 8. Reproducibility

Independent checks matched 40/40 grades, 160/160 prefix gaps, 20/20 table rows and the selected medians for 192/192 prompt-layer rows at stored precision. The frozen analyzer reproduced all three CSVs and the figure byte for byte. Its original summary matched apart from paths and generation time. The repository suite passed 108 tests.

Run the historical analyzer only with temporary output paths. It reconstructs the original numerical decision and does not detect the operational stop. Run `python3 scripts/reconcile_phase2c1_review.py` from the project root to verify the corrected summary against the archived output. The separate review step checks the original protocol, addendum, raw hashes and first table counts. It keeps the original analyzer and raw observations unchanged.

The following table lists current artifacts and archived originals.

| Artifact | Path | SHA256 |
| --- | --- | --- |
| Original Frozen Protocol (Unchanged) | [`protocols/retrieval_v3_phase2c1.md`](../../../protocols/retrieval_v3_phase2c1.md) | `405892ff77128b344c6fd6ecedfb7fc891b60ae3760d6dcce81fdd4f8dedfacb` |
| Retrospective Cross-GPU Addendum | [`protocols/retrieval_v3_phase2c1_addendum_20261216_cross_gpu_l14.md`](../../../protocols/retrieval_v3_phase2c1_addendum_20261216_cross_gpu_l14.md) | `1c79b490519fa1c7461f469d373ec4e20467bba638bb04b45e27f09042490416` |
| Option-A CUDA Pilot Receipt | [`results/retrieval_v3/phase2c1/pilot/cuda_pilot_report.json`](../../../results/retrieval_v3/phase2c1/pilot/cuda_pilot_report.json) | `fab9f2ff5dfb784c984c84333acc1719f262b36bf3c184d35ba8242e3e6279ae` |
| Pre-Option-A Pilot Diagnostic Stop | [`results/retrieval_v3/phase2c1/pilot/pilot_failure_diagnostic_20261216.json`](../../../results/retrieval_v3/phase2c1/pilot/pilot_failure_diagnostic_20261216.json) | `337053b284a5be2ae70fcec64cde4c4ab87fd064d2bece7f2b482f785256e8a8` |
| Original Failed L14 Gate (Unchanged) | [`results/retrieval_v3/phase2c1/eval_modal_a10/stage1_historical_l14_check.json`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_historical_l14_check.json) | `9df41eb8449a28dcf1d26e5d8e724c74e67afadaaca5bb899a7fbf243858e383` |
| Same-device `A10G` probe comparison | [`results/retrieval_v3/phase2c1/eval_modal_a10/same_hardware_a10_probe_equivalence.json`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/same_hardware_a10_probe_equivalence.json) | `3cf1da269a6aca13aa3590ac2dbbf2a65f2e7f78bef18c33487040a032963aff` |
| Cross-GPU Full Forensic Audit JSON | [`results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_cross_gpu_full_audit.json`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_cross_gpu_full_audit.json) | `dd7fbc9fb0321c0ef150301d963178b0600c4147ec3e14615916cdd3001cf491` |
| All 619 Token-Rank Diffs CSV | [`results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_rank_diffs_619.csv`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_rank_diffs_619.csv) | `a1da319f501ea7516e335cbfe5f25d2b43c4ea5cbf4db9507a305c5f3d93cee1` |
| All 67 Competitor Swaps CSV | [`results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_comp_changes_67.csv`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/stage1_l14_comp_changes_67.csv) | `c6cb355bf3dc067c3e8d78edcd18c91838f82b2a8fa415d5edd84f75fbfd7741` |
| Assembled Run Manifest | [`results/retrieval_v3/phase2c1/eval_modal_a10/run_manifest.json`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/run_manifest.json) | `9434ce3c48ce621accebc5231ea4507ba9b26d466b0e7e223c5f046fc7910502` |
| Raw Stage-1 Six-Layer Probes | [`results/retrieval_v3/phase2c1/eval_modal_a10/raw/six_layer_probe.jsonl`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/raw/six_layer_probe.jsonl) | `5b1b87a88470824c6f8788eafba6dcd2cf52aa0f980aaf041682767311df342b` |
| Raw Stage-2 Responses (`40` rows) | [`results/retrieval_v3/phase2c1/eval_modal_a10/raw/responses.jsonl`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/raw/responses.jsonl) | `0f579e66d06f4a62dc23c5ab744a9fd84c02e2a2186e4f3a24ef3d3ac09fb6e5` |
| Raw Stage-2 Candidate Scores (`40` rows) | [`results/retrieval_v3/phase2c1/eval_modal_a10/raw/candidate_scores.jsonl`](../../../results/retrieval_v3/phase2c1/eval_modal_a10/raw/candidate_scores.jsonl) | `b18b35cc39515153ea8c6e427aa19d411b6b78f329faffa207941a37dbaf8855` |
| Machine-Readable Analysis Summary | [`results/retrieval_v3/phase2c1/analysis_summary.json`](../../../results/retrieval_v3/phase2c1/analysis_summary.json) | `5b9125495a4f5f978db92fa6f9a29cc91fa3efe3fd53c2eda6a1ec85198a0aba` |
| Item-Level CSV (`40` rows) | [`reports/retrieval_v3/phase2c1/phase2c1_items.csv`](phase2c1_items.csv) | `a4778605af3e0929a421d5199b9ccbb9042220102bcc8a68ed5706b3155b889f` |
| Table-Level CSV (`20` rows) | [`reports/retrieval_v3/phase2c1/phase2c1_tables.csv`](phase2c1_tables.csv) | `33404c98cba7ea22928cdd49774b76930e7182789d311717175759a683e122b4` |
| Six-Layer CSV (`192` rows) | [`reports/retrieval_v3/phase2c1/phase2c1_six_layers.csv`](phase2c1_six_layers.csv) | `74e2831aa8282da6461bb713b04af15a575730aaa61aadfffa98062f5375b3a1` |
| 4-Panel Summary Figure | [`reports/retrieval_v3/phase2c1/figures/phase2c1_oracle_and_six_layers.png`](figures/phase2c1_oracle_and_six_layers.png) | `5a10dc2c55ce6b7130ffab7ff04ecd4b6883c5217bbaae719f15719f39a8b0d8` |
| Original report | [report_original_20261216.md](report_original_20261216.md) | `2fb2b8bc99b4a195606b8895a970b31495521288979cc4cbb8c0074d9d5cf4d7` |
| Original summary | [analysis_summary_original_20261216.json](../../../results/retrieval_v3/phase2c1/analysis_summary_original_20261216.json) | `dc7b98887fff759b2a3fbc280c65bc7dec9fdb2bd4b52d0231d46b8e3cbb5141` |
| Offline review step | [reconcile_phase2c1_review.py](../../../scripts/reconcile_phase2c1_review.py) | `939de435ec57c833d6c039272890564535f0ecd21033b2b01338d82a41758808` |

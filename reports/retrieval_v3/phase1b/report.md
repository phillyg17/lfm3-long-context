# Retrieval v3 — Phase 1B Diagnostic Report: Audit, Repeatability, Matched Query-Switch, and Generation Tracing in LFM3-1.7B

**Date:** 2026-12-15  
**Scope:** Phase 1B diagnostic ONLY (**STOPPED for owner review**; no Phase 2 interventions, attention/RoPE edits, LoRA/adapter training, or Modal jobs launched).  
**Protocol:** [protocols/retrieval_v3_phase1b.md](../../../protocols/retrieval_v3_phase1b.md) (`sha256: 6221689685b8...6697`, frozen prior to all Section C scored inference).  
**Pinned Model:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751` (`checkpoint_fingerprint = 877972c76376710f377f06b5`), baseline only (`0` intervention hooks), BF16, `sdpa`, `prefill_chunk = 4096`, `enable_thinking = False`, `temperature = 0.6`, `top_p = 0.95`, `max_new_tokens = 4096`.  
**Execution Hardware (Explicitly Separated):**
- **Sections A & B** (Audit, existing-trace analysis, and 64-generation 16K multi-seed repeatability at `run_seed ∈ {43, 44}`): local Apple M1 Max MPS (`$0.00` cloud).
- **Section C** (Matched query-switch `16K / 32K / 64K / 128K` pilot, `32` free generations + two-candidate likelihoods, and `32` extended 6-global-layer streaming probes): single owner-provisioned RunPod **NVIDIA RTX PRO 4500 Blackwell (32,623 MiB)** CUDA (explicitly authorized by the owner mid-pilot so all four nested lengths ran device-matched; kept strictly separate from both M1 Max MPS and the partial Phase 1 Modal L4 128K run).

---

## What the experiment shows

**At 32K, the model preferred the correct UUID over one matched alternative on 7 of 8 prompts, yet answered only 1 of 8 correctly on its own.** In one failure (`t001_32k_q1`), the model quoted the requested key with its correct value, then gave the first row’s value as its final answer. Choosing between two supplied continuations is easier than finding and producing the answer from 560 rows. These results leave open whether selection, response formatting, or both limit accuracy.

**At 64K and 128K, no free answers were correct.** Changing the question shifted the relative likelihood toward the requested value on all four tables at each length. The preferred value actually switched both ways on 0/4 tables at 64K and 1/4 at 128K. At 64K, all four tables already favored the same candidate for both queries after the first five scored tokens. Later tokens sometimes widened the gap. Section 4.3 separates these effects.

**What remains uncertain.** We reused four independent tables at all four lengths. Longer prompts also contained more distractors. Attention measurements describe where the model assigned weight during these runs. They cannot tell us whether changing that weight would improve the answer. Seed sensitivity in the separate MPS experiment also limits conclusions from one sampled response per prompt.

**Next test.** Compare sampling and greedy decoding, each with and without a fixed answer prefix, on fresh 32K prompts. Score unrestricted answers with the same grading rule. Keep the baseline weights unchanged. A separate experiment should vary distance and distractor count independently before testing attention changes.

*Review note, 2026-12-15.* This revision corrects the normalized differences in §4.2, the audit checksum in §7 and the scope of the interpretations. Section 4.3 is a post hoc analysis of saved token scores. The [original Phase 1B report](phase1b_original_20261215.md), frozen protocol and raw outputs are preserved.

![Phase 1B Matched Query-Switch and Mechanistic Length Comparison](figures/phase1b_length_comparison.png)

---

## 1. Section A — Phase 1 Audit & Record Corrections

All original Phase 1 artifacts, datasets, scorers, raw logs, and weights were verified read-only via [scripts/audit_retrieval_v3_phase1b.py](../../../scripts/audit_retrieval_v3_phase1b.py) (`results/retrieval_v3/phase1b/audit/phase1_audit_and_traces.json`):

- **Hash & Pin Verification:**
  - All **`14/14`** artifact hashes in `reports/retrieval_v3/phase1.md` §8 matched identically (`0` mismatches).
  - All **`11/11`** frozen protocol pins in `protocols/retrieval_v3_phase1_20261215.md` §4 matched identically (`0` mismatches).
  - All **`4/4`** predecessor protocols + Probe v2 script hash matched identically, and `LiquidAI/LFM3-1.7B` checkpoint fingerprint verified `877972c76376710f377f06b5`.
  - Original unmodified `reports/retrieval_v3/phase1.md` was archived BEFORE editing at [phase1_original_20261215.md](phase1_original_20261215.md) (`sha256: 7da56d83cfa11b2b081a3dbc8765733d730fdbe016d2793f99b10bda3d96374f`, recorded in [phase1_original_sha256.json](phase1_original_sha256.json)).
- **Full 204-Generation Integrity & Grade Reproduction:**
  - Loaded both local 16K batches (`192` rows) and Modal L4 128K shards `000–001` (`12` rows) via the verified loaders in `scripts/analyze_retrieval_v3_phase1.py`.
  - Verified `0` integrity errors across saved derived seeds (`derive_group_seed(base_group_id, 42)`), prompt hashes, `generated_token_ids` lengths/decoding, and dataset pairing.
  - Passing the **original prompt text** to frozen `final_answer_correct_v1` reproduced all **`204/204`** grades with **`0` diffs** against `reports/retrieval_v3/phase1_source_rows.csv`.
- **Key/Value Mention Tabulation & Six Audited Corrections Applied to [../phase1.md](../phase1.md) and [../../../STATUS.md](../../../STATUS.md):**
  1. **Partial 128K coverage (`2/8` groups, `12/48` planned CUDA generations):** Explicitly labeled partial. The 8-group 128K Variant F prompt-remedy criterion remains unresolved, and the `4` baseline A/B clarification requests came from only `2` independent groups (`g000, g001`).
  2. **Correction of `"0/12"` key-citation claim at 128K:** Scaled `phase1_l4_128k_g001_A` **explicitly quotes the exact requested key** `d13be69e-47cd-4f32-9008-e258c7e24b12` (`1/12` overall, `0/6` baseline, `1/6` scaled; target on row `1,141`) while proposing `e5e77d2e-d18d-4e78-a20c-17459b401f51b` / `...b7`, which begins with row `1,929`'s value UUID (`e5e77d2e-d18d-4e78-a20c-17459b401f51`) plus extra characters. Thus this response quotes the exact key yet fails the lookup (`0/12` quote the target value).
  3. **16K key-mention dissociation:** Across all `192` local 16K generations, **`39/108` correct generations omit the full requested key** (`11/51` baseline, `28/57` scaled), while `36/84` incorrect generations quote the requested key (`19/45` baseline, `17/39` scaled) and `9/84` incorrect generations quote the target value (`6` baseline, `3` scaled). Key repetition is neither necessary nor sufficient for correctness.
  4. **16K A/B swap & Variant F:** `0/16` baseline and `0/16` scaled pairs followed the changed row-1 value in both layouts. The 7 baseline A→B losses (`14/16 → 7/16`) include `3` capped B outputs (`g001_B, g009_B, g013_B`), `1` other-row value (`g002_B`), `1` fabricated UUID (`g010_B`), `1` query-key echo (`g011_B`), and `1` other-key (`g012_B`), with measured `[-5, +5]` token shifts. The identical `14/16 → 7/16` drop in Variant F does not by itself prove why F hurt.
  5. **Layer-14 legacy vs. UUID-only margins (`41/64` sign disagreements):** Preserved the original trigger alongside Probe v2, separating explicit wrong other-row values from key echoes, other keys, fabricated strings, and cap hits (detailed in §2 below).
  6. **Modal provenance & billing separation:** Removed the inaccurate direct-Python `modal_retrieval_v3.py` invocations from `phase1.md` §8 (direct Python execution is an offline dry-run check; exact host-side Modal CLI invocations were not saved in artifacts and are marked unavailable). Separated `$0.5244` estimated wall cost (`$0.5156` completed + `$0.0088` failed) from the last recorded billing snapshot in `ledger.json` (`2026-12-15T20:41:11Z`: `$11.7986` monthly billed, `$0.5162` sum of three `lfm3-retrieval-v3` app entries, `$18.2014` remaining promo credits at that historical snapshot — no live balance claim).

---

## 2. Section B.1–B.2 — Existing 16-Group Mechanistic Trace Analysis

Using `results/retrieval_v3/phase1_probe_v2_g16/local/` as the single 16-group source (`64` passes verified bit-for-bit against `layer14_medians.csv`, baseline and scaled analyzed separately):

### 2.1 Separated Error Categories at `last_question_pos` (Frozen Layer-14 Heads `(15, 12, 9, 2, 5, 14)`)

Pooling all explicit errors obscured an important distinction between **wrong values from other rows** and key echoes / other keys / fabricated UUIDs:

| Arm | Error Category (A/B Probed Passes) | Passes | Groups | Legacy `<=0` (P / G) | `uuid_any <=0` (P / G) | `uuid_key <=0` (P / G) | **`uuid_val <=0` (P / G)** | Med `any / key / val` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Baseline** | **Explicit wrong value (other row)** | 5 | 3 (`g002,g003,g004`) | 5/5 (3/3) | 2/5 (1/3) | 2/5 (1/3) | **4/5 (2/3)** | `+0.48 / +0.72 / -0.53` |
| **Baseline** | Cap hit (`cap4096`) | 3 | 3 (`g001,g009,g013`) | 3/3 (3/3) | 2/3 (2/3) | 0/3 (0/3) | 2/3 (2/3) | `-0.58 / +0.50 / -0.79` |
| **Baseline** | Explicit query-key echo | 1 | 1 (`g011_B`) | 1/1 (1/1) | 0/1 (0/1) | 0/1 (0/1) | 0/1 (0/1) | `+1.70 / +1.77 / +1.58` |
| **Baseline** | Explicit other key | 1 | 1 (`g012_B`) | 1/1 (1/1) | 0/1 (0/1) | 0/1 (0/1) | 0/1 (0/1) | `+0.77 / +0.77 / +1.80` |
| **Baseline** | Explicit fabricated (`absent_uuid`) | 1 | 1 (`g010_B`) | 1/1 (1/1) | 0/1 (0/1) | 0/1 (0/1) | 0/1 (0/1) | `+1.11 / +1.20 / +1.16` |
| **Scaled** | **Explicit wrong value (other row)** | 4 | 3 (`g002,g003,g009`) | 4/4 (3/3) | 3/4 (2/3) | 3/4 (2/3) | **3/4 (2/3)** | `-0.61 / -0.33 / -0.71` |
| **Scaled** | Explicit query-key echo | 3 | 3 (`g004,g013,g015`) | 3/3 (3/3) | 0/3 (0/3) | 0/3 (0/3) | 1/3 (1/3) | `+0.82 / +0.90 / +0.50` |
| **Scaled** | Cap hit (`cap4096`) | 2 | 2 (`g004,g013`) | 2/2 (2/2) | 0/2 (0/2) | 0/2 (0/2) | 1/2 (1/2) | `+0.65 / +0.68 / +0.04` |
| **Scaled** | Explicit other key | 1 | 1 (`g011_B`) | 1/1 (1/1) | 0/1 (0/1) | 0/1 (0/1) | 0/1 (0/1) | `+1.80 / +1.89 / +1.50` |
| **Scaled** | `no_uuid_prose` (typo) | 1 | 1 (`g015_B`) | 1/1 (1/1) | 0/1 (0/1) | 0/1 (0/1) | 0/1 (0/1) | `+0.78 / +0.78 / +1.55` |

- **Combined peak hides weak value margin:** On baseline `g004_A` (`any=+0.72, key=+0.72, val=-0.53`) and `g004_B` (`any=+0.74, key=+0.74, val=-0.45`), strong key matching masked a negative value margin. Across explicit wrong other-row values, `4/5` baseline passes (`2/3` groups) and `3/4` scaled passes (`2/3` groups) had nonpositive `value_margin` at `last_question_pos`.

### 2.2 Top-Competitor Row vs. Actual Returned Wrong Value Row

Joining each explicit wrong other-row value with the per-head strongest competitor row recorded in Probe v2 (marking per-row scores for non-top-1, non-landmark rows explicitly **unavailable** rather than inferring them):
- **Baseline (`5` wrong-value passes / `3` groups):**
  - `g003_A` & `g003_B` (**row 55**, `2/5` passes): Top-1 `value` competitor on **4/6** frozen Layer-14 heads (`15, 9, 2, 5`), **7/16** Layer-14 heads, plus L10 H14 and L22 H4/H6 at `last_question_pos` (and frozen H12 at `first_answer_pred_pos`).
  - `g004_A` (**row 93**): Top-1 `any`/`key` competitor on **1/6** frozen Layer-14 head (`H12`), **0/6** on `value` pool; all other heads' row-93 scores **unavailable**.
  - `g002_B` (**row 115**) & `g004_B` (**row 255**): **0/6** frozen Layer-14 heads matched in `any`, `key`, or `value` at either position (`g004_B` row 255 matched only non-frozen L14 H3 and L2 H1); frozen-head per-row scores **unavailable**.
- **Scaled (`4` wrong-value passes / `3` groups):**
  - `g003_A` & `g003_B` (**row 55**, `2/4` passes): Top-1 `value` competitor on **4/6** frozen Layer-14 heads (`15, 9, 2, 5`).
  - `g002_A` (**row 168**) & `g009_B` (**row 103**): **0/6** frozen Layer-14 heads matched at `last_question_pos` (`g009_B` row 103 matched frozen H15 at `first_answer_pred_pos`; `g002_A` matched only L10 H1 `any`); all other per-row scores **unavailable**.

### 2.3 A→B Transitions & `first_answer_pred_pos` Row-1 Mass Check

- **Margin signs were stable.** None of the seven baseline A→B losses changed the sign of the six-head median question-end key, value or combined UUID margin. Across those seven groups the medians moved from +0.85 to +0.77 for keys, +0.49 to +0.38 for values and +0.65 to +0.48 for the combined comparison. No group in either arm changed the sign of its value margin. The sign alone did not distinguish these losses.
- **Attention to the first value increased on both correct and incorrect passes.** From the last question token to the final rendered prompt token, median first-value mass rose from 0.0001 to 0.0053 on correct baseline passes (21/21 increases) and from 0.0001 to 0.0050 on incorrect passes (11/11 increases). The corresponding scaled medians rose from 0.0001 to 0.0066 and 0.0055. Comparing A to B at the final prompt token, mass rose in 4/7 consistently correct baseline groups and 4/7 groups that lost accuracy. These data do not establish a causal effect of the chat template or first-row attention.

---

## 3. Section B.3 — 16K Multi-Seed Repeatability on M1 Max MPS

Reusing the existing Phase 1 `run_seed = 42` baseline A/B generations (`32` gens) and adding `run_seed = 43` and `run_seed = 44` (`64` fresh baseline A/B generations via `scripts/run_retrieval_v3_phase1b_seeds.py`, exact prompt bytes, `derive_group_seed(base_group_id, run_seed)` shared across A/B, verified on every saved row; item-level CSV in [multiseed_ab_items.csv](multiseed_ab_items.csv)):

| `run_seed` | A Correct | B Correct | Net `B − A` (pp) | Losses (`A=1→B=0`) | Rescues (`A=0→B=1`) | Both 1 / Both 0 | A / B Cap Hits | Row-1 Switches | Exact McNemar `p` or pooled interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **42** (Phase 1) | **14/16 (87.5%)** | 7/16 (43.8%) | **−7 (−43.8 pp)** | 7 (`3` B caps) | 0 | 7 / 2 | 0 / 3 | **0/16** | `0.0156` |
| **43** (Phase 1B) | **8/16 (50.0%)** | 7/16 (43.8%) | **−1 (−6.2 pp)** | 4 (`1` B cap) | **3** | 4 / 5 | 1 / 2 | **0/16** | `1.0000` |
| **44** (Phase 1B) | **9/16 (56.2%)** | 9/16 (56.2%) | **0 (0.0 pp)** | 2 (`0` B caps) | **2** | 7 / 5 | 1 / 1 | **0/16** | `1.0000` |
| **Pooled (Clustered, `16` Base Groups)** | **31/48 (64.6%)** | **23/48 (47.9%)** | **−16.7 pp** | 13 | 5 | 18 / 12 | 2 / 6 | **0/48** | Group-clustered 95% CI `[-31.25, -2.08]` |

**The size of the swap effect varied across seeds.** B scored seven fewer correct answers than A at seed 42, one fewer at seed 43 and the same number at seed 44. Across the two new seeds, A scored 17/32 and B scored 16/32. Correctness varied across seeds for 11/16 groups in A and 7/16 in B. No pair tracked the changed first value in both layouts (0/48).

Across all three seeds, B averaged **16.7 percentage points below A** (95% bootstrap interval −31.25 to −2.08 points, resampling 16 base groups). Seven groups had a net loss, seven were unchanged and two improved. This interval reflects variation across groups conditional on these three seeds. It does not quantify how much of the original drop came from sampling or rule out a layout effect.

---

## 4. Section C.1–C.5 — Matched Query-Switch Experiment (`16K / 32K / 64K / 128K`, RunPod RTX PRO 4500 CUDA)

Four independent, isolated, nested tables (`phase1b_eval_t000..t003`, seeds `311100–311103`, `0` collisions with `1,447` prior prompt hashes and `197,116` prior UUIDs) evaluated on a single `NVIDIA RTX PRO 4500 Blackwell` (`32,623 MiB`, BF16, SDPA, `prefill_chunk=4096`, `temp=0.6`, `top_p=0.95`, `cap=4096`, group-shared seed `42`). All `32` items graded offline with frozen `final_answer_correct_v1` passing original prompt text (zero post-hoc exclusions; item-level CSVs in [query_switch_items.csv](query_switch_items.csv) and [query_switch_tables.csv](query_switch_tables.csv)).

### 4.1 Summary Across Nested Context Lengths (`n = 4` Independent Tables / `8` Prompts per Length)

| Length (Rows / Mean Tok) | Tables Switching Both Dirs (`D(q1)>0 & D(q2)<0`) | Ties | Prompts w/ Right Cand. Pref. | Median `D(q1)` / `D(q2)` / `D(q1)−D(q2)` | **Free answers correct (frozen scorer)** | Tables Both Free Correct | Free Cap Hits | Clarif. Requests | Free Quotes Req. Key | Mean Out Tok |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **16K** (`280` / `16,032`) | **4 / 4** | 0 | **8 / 8** | `+9.44 / -5.20 / +17.76` | **6 / 8** | 3 / 4 | 0 | 1 | 4 / 8 | 481.2 |
| **32K** (`560` / `31,918`) | **3 / 4** | 0 | **7 / 8** | `+7.02 / -2.90 / +11.53` | **1 / 8** | 0 / 4 | 2 | 1 | 4 / 8 | **2,735.8** |
| **64K** (`1,120` / `63,862`) | **0 / 4** (`3` fix-v1, `1` fix-v2) | 0 | **4 / 8** | `+19.73 / +10.36 / +8.47` | **0 / 8** | 0 / 4 | 0 | 2 | 0 / 8 | 752.5 |
| **128K** (`2,240` / `127,810`) | **1 / 4** (`2` fix-v1, `1` fix-v2) | 0 | **5 / 8** | `+13.18 / +4.20 / +6.07` | **0 / 8** | 0 / 4 | 0 | **5** | 0 / 8 | 201.8 |

### 4.2 Matched results for each table and length

`D(q)` is the summed log probability of value 1 minus that of value 2, in nats. A correct switch requires `D(q1) > 0` and `D(q2) < 0`. A positive difference `ΔD = D(q1) − D(q2)` indicates movement toward the requested candidate even when the preferred candidate stays fixed. The normalized difference `ΔD / N` uses the matched candidate **value** length in tokens. Values below come from [the table CSV](query_switch_tables.csv) and [item CSV](query_switch_items.csv), rounded only for display.

| Length | Table | Value 1 position | N | D(q1) | D(q2) | ΔD | ΔD / N | Preference | Free q1 | Free q2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 16K | t000 | Earlier | 26 | +13.158 | -4.938 | +18.095 | +0.695967 | Switch | Correct | Correct |
| 16K | t001 | Later | 24 | +0.254 | -17.226 | +17.480 | +0.728316 | Switch | Correct | Correct |
| 16K | t002 | Earlier | 25 | +12.581 | -5.467 | +18.048 | +0.721925 | Switch | Correct | Correct |
| 16K | t003 | Later | 25 | +6.304 | -1.999 | +8.304 | +0.332142 | Switch | key at row 112 | Clarification |
| 32K | t000 | Earlier | 26 | +5.710 | -2.216 | +7.926 | +0.304854 | Switch | Clarification / key at row 486 | value at row 519 |
| 32K | t001 | Later | 24 | +0.053 | -14.707 | +14.760 | +0.615011 | Switch | value at row 1 | Cap |
| 32K | t002 | Earlier | 25 | +12.788 | -3.592 | +16.381 | +0.655232 | Switch | Correct | value at row 1 |
| 32K | t003 | Later | 25 | +8.324 | +0.015 | +8.309 | +0.332340 | Both v1 | Cap | value at row 547 |
| 64K | t000 | Earlier | 26 | +30.724 | +17.395 | +13.328 | +0.512621 | Both v1 | value at row 1 | value at row 1 |
| 64K | t001 | Later | 24 | -6.378 | -10.282 | +3.904 | +0.162668 | Both v2 | Abandoned guess | Clarification |
| 64K | t002 | Earlier | 25 | +8.727 | +3.328 | +5.399 | +0.215975 | Both v1 | value at row 1 | value at row 1 |
| 64K | t003 | Later | 25 | +42.718 | +31.183 | +11.535 | +0.461413 | Both v1 | value at row 1 | Clarification |
| 128K | t000 | Earlier | 26 | +21.786 | +11.237 | +10.550 | +0.405760 | Both v1 | No UUID | No UUID |
| 128K | t001 | Later | 24 | -16.364 | -16.548 | +0.184 | +0.007683 | Both v2 | Clarification | Clarification |
| 128K | t002 | Earlier | 25 | +4.583 | -2.831 | +7.414 | +0.296543 | Switch | Clarification | Clarification |
| 128K | t003 | Later | 25 | +25.953 | +21.220 | +4.733 | +0.189322 | Both v1 | key at row 1 | Clarification |

The 32K results include two near ties. The correct preference on `t001 q1` had a margin of just 0.053 nats, and `t003 q2` favored the incorrect candidate by 0.015 nats. The protocol counts both according to their signs.

### 4.3 Where candidate preferences diverged (exploratory)

We computed [item-level prefix and remaining-token scores](candidate_prefix_scores.csv) from the [saved per-token log probabilities](../../../results/retrieval_v3/phase1b/eval_cuda/raw/responses.jsonl). Each entry shows **prompts favoring the correct candidate out of eight** and **tables switching correctly in both directions out of four**. For the first k tokens, sum each candidate’s first k conditional log probabilities with that candidate’s preceding tokens supplied. No tokens from these candidates were forced during free generation.

| Length | First token | First 2 tokens | First 5 tokens | Complete UUID |
| --- | --- | --- | --- | --- |
| 16K | 5/8, 1/4 | 7/8, 3/4 | 8/8, 4/4 | 8/8, 4/4 |
| 32K | 4/8, 0/4 | 7/8, 3/4 | 7/8, 3/4 | 7/8, 3/4 |
| 64K | 4/8, 0/4 | 4/8, 0/4 | 4/8, 0/4 | 4/8, 0/4 |
| 128K | 4/8, 0/4 | 4/8, 0/4 | 4/8, 0/4 | 5/8, 1/4 |

- **32K.** The correct preference rose from 4/8 after one token to 7/8 after two. Once the first five tokens were supplied, the remaining sequence had a summed log probability between −0.012 and 0 nats for both candidates on every prompt. This includes the wrong candidate. It measures continuation given a prefix and cannot establish that the model independently located the right value. All eight free responses began with “I need to find”. Two reached the 4,096-token cap. The only correct answer also followed a long preamble (3,254 output tokens).
- **64K.** On `t000` and `t003`, the remaining tokens penalized value 2 more than value 1. All four tables had already failed to switch at five tokens, including the two with small later penalties. The final tokens alone cannot explain the failures. Five free responses gave the first row’s value.
- **128K.** Only `t002` switched correctly using full candidate sequences. Five free responses asked for clarification, two contained no UUID, and one returned the first key. The same four tables recur across lengths, so these observations describe this sample only.

---

## 5. Section C.6 — Extended 6-Global-Layer Streaming Probe (`probe_cuda`)

Verified **`0.0`** max absolute full-vocabulary logit diff (`top1_agree = True`, `top10_agree = True`) before capture; full causal softmax normalization preserved across all `6` global layers `[2, 6, 10, 14, 18, 22]` (step-level CSV in [probe_layer14_steps.csv](probe_layer14_steps.csv)).

### 5.1 Layer 14 at the prompt and during answer generation

For each prompt we took medians across the six preselected heads (15, 12, 9, 2, 5, 14), then medians across available prompts. `req−alt` compares the requested and matched alternative values. `uuid_val` compares the target to the strongest competing value across the table. The BOS/header region includes all tokens before the first row. The reported masses are totals over regions of different sizes.

Teacher-forced steps (TF) supply the first token of the correct UUID directly. Natural steps (Nat) replay the model’s actual text at the extracted UUID, which may be wrong. Only 7, 6, 5 and 1 responses respectively had a traceable UUID. The natural and teacher-forced steps differ in prefix, position and sample composition. The same position may serve multiple roles.

| Length | Stream & Role (`n` Passes) | `bos_header` | `final_question` | `query_key` | `gen_prefix` | `req_val` | `alt_val` | `first_val` | `actual_wrong_val` (`n`) | `uuid_val` vs All | **`req−alt` Val** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **16K** | Prompt: `last_question_pos` (`8`) | `0.0516` | `0.4872` | `0.0760` | `0.0000` | `0.00729` | `0.00000` | `0.00004` | `0.00016` (`1`) | **`+0.75`** | **`+9.07`** |
| **16K** | Prompt: `last_prompt_pos` (`8`) | `0.1268` | `0.0299` | `0.0018` | `0.0000` | `0.00206` | `0.00048` | `0.00448` | `0.00051` (`1`) | `-2.15` | `+1.33` |
| **16K** | TF: `tf_gold_after_tok0` (`8`) | `0.0001` | `0.0327` | `0.0291` | `0.0132` | **`0.28346`** | `0.00000` | `0.00001` | `0.00016` (`1`) | **`+1.70`** | **`+12.56`** |
| **16K** | Nat: `nat_first_uuid_pred` (`7`) | `0.0007` | `0.0404` | `0.0295` | `0.1807` | **`0.09463`** | `0.00001` | `0.00025` | `0.14546` (`1`) | **`+0.19`** | **`+7.78`** |
| **16K** | Nat: `nat_after_tok0` (`7`) | `0.0002` | `0.0387` | `0.0343` | `0.3154` | **`0.19567`** | `0.00000` | `0.00001` | `0.00784` (`1`) | **`+1.90`** | **`+10.70`** |
| **32K** | Prompt: `last_question_pos` (`8`) | `0.1168` | `0.6354` | `0.0313` | `0.0000` | `0.00084` | `0.00000` | `0.00005` | `0.00007` (`5`) | **`-0.78`** | **`+6.77`** |
| **32K** | Prompt: `last_prompt_pos` (`8`) | **`0.1701`** | `0.0157` | `0.0006` | `0.0000` | `0.00053` | `0.00025` | `0.00123` | `0.00129` (`5`) | `-2.58` | `+0.73` |
| **32K** | TF: `tf_gold_after_tok0` (`8`) | `0.0002` | `0.0315` | `0.0298` | `0.0295` | **`0.12619`** | `0.00001` | `0.00001` | `0.00074` (`5`) | **`+0.38`** | **`+9.69`** |
| **32K** | Nat: `nat_first_uuid_pred` (`6`) | `0.0070` | `0.0097` | `0.0005` | **`0.5091`** | **`0.00002`** | `0.00003` | `0.00033` | `0.00132` (`5`) | **`-4.16`** | `+0.47` |
| **32K** | Nat: `nat_after_tok0` (`6`) | `0.0010` | `0.0008` | `0.0002` | **`0.7990`** | **`0.00001`** | `0.00000` | `0.00001` | **`0.02409`** (`5`) | **`-8.14`** | `+1.23` |
| **64K** | Prompt: `last_question_pos` (`8`) | `0.1067` | `0.4553` | `0.0062` | `0.0000` | `0.00016` | `0.00000` | `0.00007` | `0.00006` (`5`) | **`-1.99`** | **`+4.87`** |
| **64K** | Prompt: `last_prompt_pos` (`8`) | **`0.1468`** | `0.0058` | `0.0003` | `0.0000` | `0.00025` | `0.00016` | `0.00048` | `0.00049` (`5`) | `-3.04` | `+0.37` |
| **64K** | TF: `tf_gold_after_tok0` (`8`) | `0.0002` | `0.0096` | `0.0078` | `0.0277` | `0.01609` | `0.00009` | `0.00001` | `0.00001` (`5`) | **`-1.09`** | `+6.37` |
| **64K** | Nat: `nat_first_uuid_pred` (`5`) | `0.0190` | `0.0131` | `0.0002` | **`0.6492`** | `0.00010` | `0.00002` | `0.00300` | `0.00300` (`5`) | `-3.66` | `+1.14` |
| **64K** | Nat: `nat_after_tok0` (`5`) | `0.0030` | `0.0002` | `0.0000` | **`0.8483`** | `0.00000` | `0.00000` | **`0.07233`** | **`0.07233`** (`5`) | `-11.22` | `+0.84` |
| **128K** | Prompt: `last_question_pos` (`8`) | `0.0952` | `0.1877` | `0.0018` | `0.0000` | `0.00006` | `0.00001` | `0.00004` | `0.00001` (`1`) | **`-2.55`** | **`+3.02`** |
| **128K** | Prompt: `last_prompt_pos` (`8`) | **`0.0840`** | `0.0031` | `0.0002` | `0.0000` | `0.00010` | `0.00010` | `0.00015` | `0.00015` (`1`) | `-3.56` | `+0.14` |
| **128K** | TF: `tf_gold_after_tok0` (`8`) | `0.0003` | `0.0018` | `0.0007` | `0.0115` | **`0.00187`** | `0.00006` | `0.00002` | `0.00000` (`1`) | **`-1.67`** | `+4.14` |
| **128K** | Nat: `nat_first_uuid_pred` (`1`) | `0.0132` | `0.0047` | `0.0002` | `0.3857` | `0.00022` | `0.00004` | `0.00030` | `0.00030` (`1`) | `-2.33` | `+1.36` |
| **128K** | Nat: `nat_after_tok0` (`1`) | `0.0042` | `0.0000` | `0.0000` | `0.5344` | `0.00000` | `0.00000` | **`0.16608`** | **`0.16608`** (`1`) | `-13.13` | `+0.20` |

*(Note: `first_distinguishing_token_idx == 0` on all four matched tables, so `nat_first_distinguish_pred` coincided with `nat_first_uuid_pred` and `last_prompt_pos` predicted both the first and first distinguishing direct UUID token. In `tf_alt_after_tok0`, `req_val_mass` remained well above `alt_val_mass` at `16K` (`0.0445` vs `0.0008`) and `32K` (`0.0137` vs `0.0006`), then fell below `alt_val_mass` at `64K` (`0.00096` vs `0.00140`) and `128K` (`0.00015` vs `0.00039`).)*

**How often the requested value led.** At the last question token, the six-head median requested-minus-alternative margin was positive on **8/8, 8/8, 7/8 and 6/8** prompts at 16K, 32K, 64K and 128K, respectively. The median across prompts remained positive at each length. Against the strongest competing value, the median fell below zero starting at 32K.

**Attention and the 32K responses.** At the last prompt token, median BOS/header mass was 0.1701 and final-question mass was 0.0157. After one supplied gold token, median requested-value mass was 0.12619 across eight prompts. At the corresponding step of the six traceable natural responses it was 0.000006 before display rounding. The one correct 32K response assigned 0.9401 of its median attention mass to the generated prefix at that step. High prefix mass therefore also occurred on a success. No intervention here tested whether header attention caused the preambles or whether preambles caused errors.

### 5.2 All 16 heads per global layer

Using the median over all 16 heads per prompt, then over prompts, the requested-minus-alternative value margin at the last question token was largest in Layer 14. It fell from +6.68 at 16K to +2.30 at 128K. For Layer 10 it fell from +3.63 to +1.61 and for Layer 22 from +3.47 to +0.68. At 64K and 128K every global layer had a negative median value margin against its strongest competing value.

At the last prompt token, median final-question mass fell from 0.0536 to 0.0044 in Layer 10, 0.0333 to 0.0040 in Layer 14 and 0.0216 to 0.0093 in Layer 22. These declines differ substantially by layer. They do not isolate distance from the number of distractors.

---

## 6. Compute, Elapsed Time, Cloud Spend, & Omissions

- **Modal Promotional Credits (Phase 1B):** **`$0.00`** (zero Modal runs; the 6 omitted Phase 1 Modal shards `shard_002–007` remain untouched).
- **Local Apple M1 Max MPS (`$0.00`):**
  - Section B.3 multi-seed repeatability (`64` generations): `seed43 = 17.3 min` (`1,035.6s`, max sampled MPS `3,544.9 MB`), `seed44 = 14.3 min` (`859.0s`, max sampled MPS `3,544.9 MB`) → **`31.6 min`** active MPS.
  - Partial local MPS pilot before owner-authorized RunPod switch (`short + 16K + 32K + 64K + ~4 min of 128K`): `~7 min` active MPS (paused cleanly, no partial files retained).
  - Total local active MPS time: **`~39 min`** (`~0.65 h`).
- **Owner-Authorized RunPod `NVIDIA RTX PRO 4500 Blackwell` (Section C):**
  - Setup + checkpoint download (`5s`): `~2 min`.
  - CUDA pilot (`short + 16K + 32K + 64K + 128K`): **`55.5s`** (`0.9 min`).
  - `32`-prompt matched query-switch eval (`32` free gens + `32` 2-cand comparisons): **`1,267.5s`** (`21.1 min`, peak CUDA alloc `7,410.6 MiB`, reserved `19,870.0 MiB`).
  - `32`-prompt extended 6-global-layer streaming probe: **`230.9s`** (`3.8 min`).
  - Total active RunPod GPU compute: **`25.9 min`** (`~0.43 GPU-hours`; total wall time from SSH connect to final rsync `~39 min`). Exact RunPod dollar charge depends on the owner's billed pod rate and pod termination timestamp (the saved records do not establish the final invoice or termination time).
- **Total Phase 1B Elapsed Wall Time (Audit + Coding + MPS + RunPod + Analysis + Report):** **`~1.75 hours`**.

### Explicit List of Omissions & Experimental Limitations
1. **Owner-authorized hardware switch for Section C:** `todo_retrieval_phase1b.md` originally specified local M1 Max MPS only (`$0` cloud). During the local 128K MPS pilot, the owner explicitly paused M1 Max execution and provided a RunPod RTX PRO 4500 pod for Section C so all four nested lengths (`16K/32K/64K/128K`) could run cleanly on one device without omitting 128K. All Section C results are reported strictly as RunPod CUDA and never pooled with MPS or prior Modal L4 CUDA results.
2. **One-line post-freeze probe bugfix (transparently logged):** `scripts/run_retrieval_v3_phase1b_probe.py` initially raised `KeyError: 'variant'` when passing Phase 1B items to frozen `grade_phase1_item_offline` (which expects `item_meta["variant"]`). Passing `{**it, "variant": it["query_tag"]}` changed only the script SHA256 (`7f9d13d8...0eca1e` → `6e20a5d3...45ea4719`) before any probe record was written; model weights, prompts, frozen scorer, and full-vocab logit parity (`0.0`) were unaffected.
3. **Exploratory small sample (`n = 4` tables per length) & nested confound:** Four tables cannot support deployment or statistical-significance claims, and symmetric nesting increases distractor count (`280 → 2,240`) alongside context length (`16K → 128K`), so distance and distractor crowding are jointly varied.
4. **Direct-continuation scope & missing Phase 1 per-row scores:** Candidate likelihoods test direct UUID continuations immediately after `</think>`, not general open-ended comprehension. In Section B.1, Probe v2 records store only top-1 competitors and fixed landmarks, so per-row attention scores for non-top-1 non-landmark wrong rows (`g002_B, g004_A, g004_B, g002_A, g009_B`) are unavailable and marked as such.
5. **Unchanged exclusions:** Reserved `v2_confirm` / `v2_transfer` splits and the 6 omitted Phase 1 Modal shards (`shard_002–007`) were left completely untouched.

---

## 7. Reproducibility: Exact Commands, Test Output, & Artifact Checksums

### Recorded commands from the original run
```sh
# 1. Phase 1 hash/pin audit, 204-grade reproduction, and 16-group trace analysis (local CPU)
.venv/bin/python scripts/audit_retrieval_v3_phase1b.py

# 2. Section B.3 multi-seed repeatability on Apple M1 Max MPS (seeds 43 and 44)
.venv/bin/python scripts/run_retrieval_v3_phase1b_seeds.py --out-dir results/retrieval_v3/phase1b/multiseed_ab/seed43 --run-seeds 43
.venv/bin/python scripts/run_retrieval_v3_phase1b_seeds.py --out-dir results/retrieval_v3/phase1b/multiseed_ab/seed44 --run-seeds 44

# 3. Section C isolated nested dataset generation & collision audit (local CPU)
.venv/bin/python scripts/prepare_retrieval_v3_phase1b.py

# 4. Section C CUDA pilot, matched query-switch eval, and extended probe (RunPod RTX PRO 4500)
python3 -u scripts/run_retrieval_v3_phase1b_pilot.py --device cuda --lengths 16k 32k 64k 128k --out-file results/retrieval_v3/phase1b/pilot/cuda_pilot_report.json
python3 -u scripts/run_retrieval_v3_phase1b_eval.py --device cuda --lengths 16k 32k 64k 128k --out-dir results/retrieval_v3/phase1b/eval_cuda
python3 -u scripts/run_retrieval_v3_phase1b_probe.py --device cuda --lengths 16k 32k 64k 128k --eval-responses results/retrieval_v3/phase1b/eval_cuda/raw/responses.jsonl --out-dir results/retrieval_v3/phase1b/probe_cuda

# 5. Offline analysis, CSVs, length comparison figure, and full unit test suite (local CPU)
.venv/bin/python scripts/analyze_retrieval_v3_phase1b.py --seed-dirs results/retrieval_v3/phase1b/multiseed_ab/seed43 results/retrieval_v3/phase1b/multiseed_ab/seed44 --eval-responses results/retrieval_v3/phase1b/eval_cuda/raw/responses.jsonl --probe-records results/retrieval_v3/phase1b/probe_cuda/probe_records.jsonl --out-json results/retrieval_v3/phase1b/analysis/phase1b_summary.json --reports-dir reports/retrieval_v3/phase1b
.venv/bin/python -m unittest discover -s tests -q
```

### Unit Test Verification
`Ran 78 tests in 5.985s — OK` (`72` existing tests + `6` new Phase 1B tests in `tests/test_retrieval_v3_phase1b.py` covering prompt isolation & nested symmetry, paired seed derivation, cache-order invariance & non-mutation on tiny `Lfm3ForCausalLM`, query-switch labels & ties, span mapping / full causal softmax / natural UUID locator, and hook parity + exception-safe hook cleanup).

### Phase 1B artifact SHA256 checksums

The table records the files present at review. The original audit digest (`0cd766cc…aaf2e3`) differs from the local audit JSON. A separate rerun reproduced all 204 grades with zero differences. Comparing the rerun to the current audit JSON showed only a different `generated_at_utc`. The file behind the original digest was unavailable for comparison. The analysis rerun reproduced all four original CSVs and the figure byte for byte. To preserve these hashes, direct any future rerun to an isolated copy or temporary output paths.

| Artifact | Path | SHA256 |
| --- | --- | --- |
| Original Phase 1B report | `reports/retrieval_v3/phase1b/phase1b_original_20261215.md` | `7129ba5c4511c663eb786b3d8d435451200b1dbc98d9b72477fc3185db6eb49b` |
| Frozen Phase 1B protocol | `protocols/retrieval_v3_phase1b.md` | `6221689685b8094763deaf39be74babb4573744a345c440bce1a3af375046697` |
| Archived original Phase 1 report | `reports/retrieval_v3/phase1b/phase1_original_20261215.md` | `7da56d83cfa11b2b081a3dbc8765733d730fdbe016d2793f99b10bda3d96374f` |
| Corrected Phase 1 report | `reports/retrieval_v3/phase1.md` | `b8eb379556097bdbf253063b7dfb2e0dce9ea1ac1679299b3835a96bccbb2d6b` |
| Phase 1 audit & 16g trace JSON | `results/retrieval_v3/phase1b/audit/phase1_audit_and_traces.json` | `ae87d2f1fefa582bcccb21c5678fca1aa07299d3aab5f39c766ef26746a72f19` |
| Multi-seed A/B `seed43` responses | `results/retrieval_v3/phase1b/multiseed_ab/seed43/raw/responses.jsonl` | `6832c56879ad1ac4acac9d8ccdf9cfd4d43c0293e13fc6b64f0dc0da5da873e7` |
| Multi-seed A/B `seed44` responses | `results/retrieval_v3/phase1b/multiseed_ab/seed44/raw/responses.jsonl` | `a82364433a3d73f06d7cb8076a901581f9175fa419462d249da1729e03d863ec` |
| Multi-seed A/B item-level CSV (`96` rows) | `reports/retrieval_v3/phase1b/multiseed_ab_items.csv` | `70af50ddd72e8077ff25869e3167f6ae348fcc818615365522d9998d934d1a7d` |
| RunPod CUDA pilot report | `results/retrieval_v3/phase1b/pilot/cuda_pilot_report.json` | `da2db3ce8e77faa6207187de11e90c083d6baba1f9e7e3b9573cea566c3dd6c5` |
| Query-switch eval responses (`32` rows) | `results/retrieval_v3/phase1b/eval_cuda/raw/responses.jsonl` | `f73b6d277a5d0906182bca2afd957740587d2286e22b5d943111e87c73051c63` |
| Extended streaming probe records (`32` rows) | `results/retrieval_v3/phase1b/probe_cuda/probe_records.jsonl` | `59ad0fcf2b3199520c88f0415c92b3608b45875d5246b05723b7886f4ece6fea` |
| Extended probe Layer-14 medians CSV | `results/retrieval_v3/phase1b/probe_cuda/layer14_medians.csv` | `586e3d538ccd5d32f84f7e663eb3a3e0c29921fba62b09820e81764c90e9ab43` |
| Query-switch item-level CSV (`32` rows) | `reports/retrieval_v3/phase1b/query_switch_items.csv` | `e998dfdefb8379cf04c1d7c70e17ae0896fe913ebab2ac8a3fc73edaed952f7d` |
| Exploratory prefix scores (32 prompts) | `reports/retrieval_v3/phase1b/candidate_prefix_scores.csv` | `1db2b52bbff605a9d8f595e4dc5ce6fb133bc27e098449580f0b119752d8a8a1` |
| Query-switch table-level CSV (`16` pairs) | `reports/retrieval_v3/phase1b/query_switch_tables.csv` | `c1c3cc469dbc843b7d0f736c26f51b36ba1207641570785702f31869b4615b9f` |
| Probe step-level CSV (`205` rows) | `reports/retrieval_v3/phase1b/probe_layer14_steps.csv` | `9aa643087a59e5099b163e97456e20e63726027625d3ac8710772beb1fa25c6e` |
| Length comparison figure | `reports/retrieval_v3/phase1b/figures/phase1b_length_comparison.png` | `2381f6d6485f0f2b02f66dd85eeaaf430a766a5e3678135e4356e46b90ca0595` |
| Phase 1B summary JSON | `results/retrieval_v3/phase1b/analysis/phase1b_summary.json` | `a85666427096a2b6d6693f9840ba098c93969aaaa754f7200f8c9bc5a5ebeaa3` |
| Extended probe script (post-1-line fix) | `scripts/run_retrieval_v3_phase1b_probe.py` | `6e20a5d3ea8d6c11d6f6b7aab06742a2f73c77d658431709daa18d1245ea4719` |
| Phase 1B analysis script | `scripts/analyze_retrieval_v3_phase1b.py` | `b3301a817ab27fcbdebb47785ded455ea742d171c1b8c8713332b3bea430ee47` |
| Phase 1B unit tests | `tests/test_retrieval_v3_phase1b.py` | `bde8330e1ee255692929f5988a11b61c42ca6b3774dfeee02ea0d55828a6dbd0` |

# Retrieval v3 — Phase 1B Diagnostic Report: Audit, Repeatability, Matched Query-Switch, and Generation Tracing in LFM3-1.7B

**Date:** 2026-12-15  
**Scope:** Phase 1B diagnostic ONLY (**STOPPED for owner review**; no Phase 2 interventions, attention/RoPE edits, LoRA/adapter training, or Modal jobs launched).  
**Protocol:** [protocols/retrieval_v3_phase1b.md](../../../protocols/retrieval_v3_phase1b.md) (`sha256: 6221689685b8...6697`, frozen prior to all Section C scored inference).  
**Pinned Model:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751` (`checkpoint_fingerprint = 877972c76376710f377f06b5`), baseline only (`0` intervention hooks), BF16, `sdpa`, `prefill_chunk = 4096`, `enable_thinking = False`, `temperature = 0.6`, `top_p = 0.95`, `max_new_tokens = 4096`.  
**Execution Hardware (Explicitly Separated):**
- **Sections A & B** (Audit, existing-trace analysis, and 64-generation 16K multi-seed repeatability at `run_seed ∈ {43, 44}`): local Apple M1 Max MPS (`$0.00` cloud).
- **Section C** (Matched query-switch `16K / 32K / 64K / 128K` pilot, `32` free generations + two-candidate likelihoods, and `32` extended 6-global-layer streaming probes): single owner-provisioned RunPod **NVIDIA RTX PRO 4500 Blackwell (32,623 MiB)** CUDA (explicitly authorized by the owner mid-pilot so all four nested lengths ran device-matched; kept strictly separate from both M1 Max MPS and the partial Phase 1 Modal L4 128K run).

---

## Executive Answer & Single Evidence-Based Recommendation

> **Primary Diagnostic Finding (Two-Stage Failure Mechanism Across Context Length):**  
> `LiquidAI/LFM3-1.7B` does **not** suffer from a single monolithic bottleneck across context lengths; instead, Phase 1B isolates a sharp **two-stage breakdown**:
> 1. **At `16K–32K` (Generation & Decoding Failure *Despite* Intact Retrieval and Copying):** At `16K`, `4/4` tables switch candidate preference in both directions (`8/8` right preference, `6/8` free correct), and at `32K`, **`3/4` tables still switch in both directions (`7/8` right preference; the 4th table misses by `0.02` nats; `D(q1)−D(q2)` median `+11.53` nats) and teacher-forced UUID tail copying (`tok[5:]`) remains 100% intact (`−0.00` to `−0.01` nats)** — yet free generation collapses to **`1/8`** (`mean 2,736` tokens, `2/8` cap hits, `2/8` row-1 fallbacks, `2/8` other-row values). At `32K`, `last_prompt_pos` (`</think>`) puts `11×` more Layer-14 attention on the prompt header (`0.170`) than on the final question (`0.016`), causing free decoding to launch into a long header-driven preamble whose generated tokens absorb `51%–80%` of Layer-14 attention and extinguish the target signal (`req_val_mass: 0.126` teacher-forced vs. `0.00001` natural). Furthermore, the Phase 1 16K A→B drop (`14/16 → 7/16` at seed 42) did **not** replicate on seeds 43 (`8/16 → 7/16`, `p=1.0`) or 44 (`9/16 → 9/16`, `p=1.0`), revealing substantial `temperature=0.6` sampling instability (`11/16` groups varied on identical Variant A prompts).
> 2. **At `64K–128K` (Progressive Distractor Crowding, Query-to-Prompt Attenuation, and Induction-Copying Collapse):** Across `16K → 32K → 64K → 128K`, Layer 14 never loses local discrimination between the two matched middle pairs at `last_question_pos` (`req_minus_alt_val = +9.07 → +6.77 → +4.87 → +3.02`, and `D(q1)−D(q2) > 0` on **`16/16` table-length pairs**, including `4/4` at `64K` and `4/4` at `128K`, with `1/4` table still switching both ways at `128K`). **However**, against all `1,119–2,239` distractors, global Layer-14 value margin crosses zero (`+0.75 → −0.78 → −1.99 → −2.55` at `last_question_pos`, and `+1.70 → +0.38 → −1.09 → −1.67` at `tf_gold_after_tok0`), `last_prompt_pos` attention to the final question drops `10×` (`0.030 → 0.003`), first-token UUID log-probs collapse (`−12.9` to `−20.8` nats), and **teacher-forced induction copying (`tok[5:]`) itself breaks down** (`−20` to `−32` nats asymmetrically at `64K`, producing `0/4` two-way switches via fixed offsets; `−8` to `−65` nats across `6/8` sequences at `128K`), while free generation collapses to `0/8` (`5/8` row-1 fallback at `64K`; `5/8` clarification requests + `2/8` no-UUID prose at `128K`).
>
> **Single Evidence-Based Recommendation (STOP Before Any Intervention or Training):**  
> **Do not proceed directly to row-1 suppression, global scaling, or blind Q/K LoRA premised on Layer-14 key loss.** Instead, in the next owner-approved diagnostic/intervention phase, **prioritize response-initiation / decoding-boundary and distractor-crowding diagnostics in two decoupled steps**: (i) first test at **`32K`** (where retrieval preference and teacher-forced copying are already intact, `3/4` tables / `7/8` prompts, yet free generation is `1/8`) whether controlling response initiation / decoding formatting (e.g., deterministic greedy vs. `temp=0.6` and structured answer-prefix control, avoiding Variant F's ambiguous wording) rescues free generation without weight changes; and (ii) separately investigate why **teacher-forced induction copying (`tok[5:]`) and `last_prompt_pos → final_question` routing degrade between `32K` and `64K–128K`** under a length-vs-distractor-count disentangled design before considering any attention-level or parameter-level intervention.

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
- **Key/Value Mention Tabulation & Five Audited Corrections Applied to [../phase1.md](../phase1.md) and [../../../STATUS.md](../../../STATUS.md):**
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

- **Zero `value_margin` sign flips across the 7 baseline losses (`0/7`):** None of the 7 baseline A→B losses (`g001, g002, g009, g010, g011, g012, g013`) flipped sign in `lq_value_margin` (or `lq_uuid_margin` or `lq_key_margin`) between A and B (group medians: `lq_key +0.85 → +0.77`, `lq_val +0.49 → +0.38`, `lq_any +0.65 → +0.48`; `0/16` baseline and `0/16` scaled groups flipped sign in `lq_value_margin`). The 7 baseline losses were therefore **not** driven by a Layer-14 margin sign collapse under the A/B swap.
- **Row-1 mass increases equally on correct answers (`21/21`):** Moving from `last_question_pos` to `first_answer_pred_pos` (= last rendered prompt token `</think>`, which does not necessarily predict the first UUID digit), Layer-14 frozen-head `first_value_mass` increased on **`21/21` (`100%`) correct baseline passes** (`0.0001 → 0.0053`) identically to **`11/11` incorrect baseline passes** (`0.0001 → 0.0050`), and similarly on scaled (`21/21` correct `0.0001 → 0.0066` vs. `11/11` incorrect `0.0001 → 0.0055`). Within-group A→B `first_value_mass` at `first_answer_pred_pos` increased on `4/7` `both_correct` baseline groups and `4/7` `loss_A1_to_B0` groups. Thus the `first_answer_pred_pos` row-1 mass bump is a general structural property of `<|im_start|>assistant\n<think></think>`, not an error-specific signature.

---

## 3. Section B.3 — 16K Multi-Seed Repeatability on M1 Max MPS

Reusing the existing Phase 1 `run_seed = 42` baseline A/B generations (`32` gens) and adding `run_seed = 43` and `run_seed = 44` (`64` fresh baseline A/B generations via `scripts/run_retrieval_v3_phase1b_seeds.py`, exact prompt bytes, `derive_group_seed(base_group_id, run_seed)` shared across A/B, verified on every saved row; item-level CSV in [multiseed_ab_items.csv](multiseed_ab_items.csv)):

| `run_seed` | A Correct | B Correct | Net `B − A` (pp) | Losses (`A=1→B=0`) | Rescues (`A=0→B=1`) | Both 1 / Both 0 | A / B Cap Hits | Row-1 Switches | Exact McNemar `p` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **42** (Phase 1) | **14/16 (87.5%)** | 7/16 (43.8%) | **−7 (−43.8 pp)** | 7 (`3` B caps) | 0 | 7 / 2 | 0 / 3 | **0/16** | `0.0156` |
| **43** (Phase 1B) | **8/16 (50.0%)** | 7/16 (43.8%) | **−1 (−6.2 pp)** | 4 (`1` B cap) | **3** | 4 / 5 | 1 / 2 | **0/16** | `1.0000` |
| **44** (Phase 1B) | **9/16 (56.2%)** | 9/16 (56.2%) | **0 (0.0 pp)** | 2 (`0` B caps) | **2** | 7 / 5 | 1 / 1 | **0/16** | `1.0000` |
| **Pooled (Clustered, `16` Base Groups)** | **31/48 (64.6%)** | **23/48 (47.9%)** | **−16.7 pp** | 13 | 5 | 18 / 12 | 2 / 6 | **0/48** | Group-clustered 95% CI `[-31.25, -2.08]` |

**Key Repeatability Finding — Sampling Instability Explains Most of the Seed-42 A→B Drop:**
- The Phase 1 seed-42 A→B drop (`−7`, `7L / 0R`, `p = 0.0156`) **did not replicate** on seed 43 (`−1`, `4L / 3R`, `p = 1.0`) or seed 44 (`0`, `2L / 2R`, `p = 1.0`). Across seeds 43+44 combined (`32` pairs), A (`17/32 = 53.1%`) and B (`16/32 = 50.0%`) are virtually identical!
- **`11/16` base groups varied in Variant A correctness** across the three seeds on the **exact same prompt bytes** (Variant A swung `37.5 pp` from `14/16` on seed 42 to `8/16` on seed 43 and `9/16` on seed 44), and `7/16` varied on Variant B. Only `g005` (`6/6`) and `g014` (`6/6`) were consistently correct across all 3 seeds and both layouts, while `g003` (`0/6`, `other_value` every time) was consistently wrong. Across all `48` group-seed pairs, **zero** (`0/48`) followed the swapped row-1 value.

---

## 4. Section C.1–C.5 — Matched Query-Switch Experiment (`16K / 32K / 64K / 128K`, RunPod RTX PRO 4500 CUDA)

Four independent, isolated, nested tables (`phase1b_eval_t000..t003`, seeds `311100–311103`, `0` collisions with `1,447` prior prompt hashes and `197,116` prior UUIDs) evaluated on a single `NVIDIA RTX PRO 4500 Blackwell` (`32,623 MiB`, BF16, SDPA, `prefill_chunk=4096`, `temp=0.6`, `top_p=0.95`, `cap=4096`, group-shared seed `42`). All `32` items graded offline with frozen `final_answer_correct_v1` passing original prompt text (zero post-hoc exclusions; item-level CSVs in [query_switch_items.csv](query_switch_items.csv) and [query_switch_tables.csv](query_switch_tables.csv)).

### 4.1 Summary Across Nested Context Lengths (`n = 4` Independent Tables / `8` Prompts per Length)

| Length (Rows / Mean Tok) | Tables Switching Both Dirs (`D(q1)>0 & D(q2)<0`) | Ties | Prompts w/ Right Cand. Pref. | Median `D(q1)` / `D(q2)` / `D(q1)−D(q2)` | **Free-Gen Exact Accuracy** | Tables Both Free Correct | Free Cap Hits | Clarif. Requests | Free Quotes Req. Key | Mean Out Tok |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **16K** (`280` / `16,032`) | **4 / 4** | 0 | **8 / 8** | `+9.44 / -5.20 / +17.76` | **6 / 8** | 3 / 4 | 0 | 1 | 4 / 8 | 481.2 |
| **32K** (`560` / `31,918`) | **3 / 4** | 0 | **7 / 8** | `+7.02 / -2.90 / +11.53` | **1 / 8** | 0 / 4 | 2 | 1 | 4 / 8 | **2,735.8** |
| **64K** (`1,120` / `63,862`) | **0 / 4** (`3` fix-v1, `1` fix-v2) | 0 | **4 / 8** | `+19.73 / +10.36 / +8.47` | **0 / 8** | 0 / 4 | 0 | 2 | 0 / 8 | 752.5 |
| **128K** (`2,240` / `127,810`) | **1 / 4** (`2` fix-v1, `1` fix-v2) | 0 | **5 / 8** | `+13.18 / +4.20 / +6.07` | **0 / 8** | 0 / 4 | 0 | **5** | 0 / 8 | 201.8 |

### 4.2 All Four Independent Tables Shown Individually at Every Length

| Len | Table (`p1` Order) | `D(q1)` | `D(q2)` | `D(q1)−D(q2)` | `D_mean` Diff | Switch Status | `q1` Free (`mode` / `source`) | `q2` Free (`mode` / `source`) | `tok[5:]` Tail Copying (`v1 / v2` on `q1`, `q2`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| **16K** | `t000` (`p1` early) | `+13.16` | `-4.94` | `+18.10` | `+0.82` | **switched_both** | **1** (`explicit` / `target_val`) | **1** (`explicit` / `target_val`) | `q1: -0.0/-0.0` ; `q2: -0.0/-0.0` |
| **16K** | `t001` (`p1` late) | `+0.25` | `-17.23` | `+17.48` | `+0.76` | **switched_both** | **1** (`explicit` / `target_val`) | **1** (`explicit` / `target_val`) | `q1: -0.0/-0.0` ; `q2: -0.0/-0.0` |
| **16K** | `t002` (`p1` early) | `+12.58` | `-5.47` | `+18.05` | `+0.86` | **switched_both** | **1** (`explicit` / `target_val`) | **1** (`explicit` / `target_val`) | `q1: -0.0/-0.0` ; `q2: -0.0/-0.0` |
| **16K** | `t003` (`p1` late) | `+6.30` | `-2.00` | `+8.30` | `+0.38` | **switched_both** | 0 (`explicit` / `other_key` r112) | 0 (`clarif` / `none`) | `q1: -0.0/-0.0` ; `q2: -0.0/-0.0` |
| **32K** | `t000` (`p1` early) | `+5.71` | `-2.22` | `+7.93` | `+0.36` | **switched_both** | 0 (`clarif` / `other_key` r486) | 0 (`explicit` / `other_val` r519) | `q1: -0.0/-0.01` ; `q2: -0.0/-0.0` |
| **32K** | `t001` (`p1` late) | `+0.05` | `-14.71` | `+14.76` | `+0.64` | **switched_both** | 0 (`explicit` / `first_val` r1) | 0 (`cap4096` / `none`) | `q1: -0.0/-0.0` ; `q2: -0.0/-0.0` |
| **32K** | `t002` (`p1` early) | `+12.79` | `-3.59` | `+16.38` | `+0.78` | **switched_both** | **1** (`explicit` / `target_val`) | 0 (`explicit` / `first_val` r1) | `q1: -0.0/-0.0` ; `q2: -0.01/-0.0` |
| **32K** | `t003` (`p1` late) | `+8.32` | `+0.02` | `+8.31` | `+0.38` | fixed_v1 (by `0.02`) | 0 (`cap4096` / `none`) | 0 (`explicit` / `other_val` r547) | `q1: -0.0/-0.0` ; `q2: -0.0/-0.0` |
| **64K** | `t000` (`p1` early) | `+30.72` | `+17.40` | `+13.33` | `+0.61` | fixed_value1 | 0 (`explicit` / `first_val` r1) | 0 (`explicit` / `first_val` r1) | `q1: -0.3/-20.3` ; `q2: -1.5/-13.7` |
| **64K** | `t001` (`p1` late) | `-6.38` | `-10.28` | `+3.90` | `+0.17` | fixed_value2 | 0 (`abandoned` / `none`) | 0 (`clarif` / `none`) | `q1: -0.4/-0.01` ; `q2: -0.4/-0.0` |
| **64K** | `t002` (`p1` early) | `+8.73` | `+3.33` | `+5.40` | `+0.26` | fixed_value1 | 0 (`explicit` / `first_val` r1) | 0 (`explicit` / `first_val` r1) | `q1: -0.0/-0.01` ; `q2: -0.01/-0.01` |
| **64K** | `t003` (`p1` late) | `+42.72` | `+31.18` | `+11.54` | `+0.52` | fixed_value1 | 0 (`explicit` / `first_val` r1) | 0 (`clarif` / `none`) | `q1: -0.9/-32.3` ; `q2: -1.3/-25.9` |
| **128K** | `t000` (`p1` early) | `+21.79` | `+11.24` | `+10.55` | `+0.48` | fixed_value1 | 0 (`no_uuid_prose` / `none`) | 0 (`no_uuid_prose` / `none`) | `q1: -42.7/-64.9` ; `q2: -46.6/-61.3` |
| **128K** | `t001` (`p1` late) | `-16.36` | `-16.55` | `+0.18` | `+0.01` | fixed_value2 | 0 (`clarif` / `none`) | 0 (`clarif` / `none`) | `q1: -20.2/-7.9` ; `q2: -19.0/-7.2` |
| **128K** | `t002` (`p1` early) | `+4.58` | `-2.83` | `+7.41` | `+0.35` | **switched_both** | 0 (`clarif` / `none`) | 0 (`clarif` / `none`) | `q1: -3.3/-0.36` ; `q2: -8.5/-0.35` |
| **128K** | `t003` (`p1` late) | `+25.95` | `+21.22` | `+4.73` | `+0.22` | fixed_value1 | 0 (`explicit` / `first_key` r1) | 0 (`clarif` / `none`) | `q1: -46.3/-61.8` ; `q2: -49.7/-61.2` |

**Three Unexpected & Decisive Findings in Section C.4–C.5:**
1. **At `32K`, likelihood preference switches cleanly while free generation collapses (`7/8` right preference, `3/4` two-way switches, 4th misses by `0.02` nats, `tok[5:] ≈ 0.00` exact tail copying — yet `1/8` free correct!):** Even on `16K` `t003`, both `q1` and `q2` preferred the right candidate (`+6.30 / -2.00`) while both free generations failed.
2. **At `64K` and `128K`, `D(q1)−D(q2)` stays positive on `8/8` tables, but teacher-forced tail copying (`tok[5:]`) breaks down!** At `64K`, `v2` loses induction copying (`tok[5:] = −20.3 / −13.7` on `t000` and `−32.3 / −25.9` on `t003`) while `v1` still copies (`−0.3` to `−1.5`), creating `+24` to `+37`-nat fixed offsets that overwhelm the `+5` to `+13`-nat query switch! At `128K`, `6/8` candidate tails lose induction copying (`−7.2` to `−64.9` nats) and `tok0` log-probs sink to `−12.9` to `−20.8` nats (`~0.1–0.5` nat query sensitivity).
3. **Free-generation failure modes transition sharply across length:** `16K` (`6/8` correct) → `32K` (long `2,736`-tok header-driven haystack dumps, `2` caps, `2` row-1, `2` other-row, `1/8` correct) → `64K` (`5/8` explicit `first_value` row-1 fallbacks, `2/8` clarifications, `0/8` key quotes) → `128K` (`5/8` clarification requests + `2/8` no-UUID prose + `1/8` `first_key`, `0/8` key quotes, `mean 202` tokens).

---

## 5. Section C.6 — Extended 6-Global-Layer Streaming Probe (`probe_cuda`)

Verified **`0.0`** max absolute full-vocabulary logit diff (`top1_agree = True`, `top10_agree = True`) before capture; full causal softmax normalization preserved across all `6` global layers `[2, 6, 10, 14, 18, 22]` (step-level CSV in [probe_layer14_steps.csv](probe_layer14_steps.csv)).

### 5.1 Frozen Layer-14 Head `(15, 12, 9, 2, 5, 14)` Medians — Prompt vs. Teacher-Forced vs. Natural Generation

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

### 5.2 All Six Global Layers (`[2, 6, 10, 14, 18, 22]`, 16-Head Medians)

- **Key-to-value lookup concentrates in `L10`, `L14`, and `L22` at `last_question_pos`:** `req_minus_alt_val` stays positive through `128K` in `L10` (`+3.63 → +3.10 → +2.42 → +1.61`), `L14` (`+6.68 → +5.01 → +3.96 → +2.30`), and `L22` (`+3.47 → +2.49 → +1.65 → +0.68`), while `L2, L6, L18` remain near `0.0`. Across all six layers, however, global `uuid_val_margin` against all distractors turns deeply negative by `64K–128K` (`L14: +0.18 → -0.86 → -1.92 → -2.63`; `L22: -0.33 → -1.70 → -2.22 → -3.09`).
- **Header-over-question dominance at `last_prompt_pos` spans `L6–L22`:** At `last_prompt_pos`, `final_question_mass` drops `~10×` across `L10` (`0.054 → 0.004`), `L14` (`0.033 → 0.004`), and `L22` (`0.022 → 0.009`), while `L14` `bos_header_mass` remains `0.162–0.242` (`40×` larger than `final_question_mass` at `128K`!).

---

## 6. Compute, Elapsed Time, Cloud Spend, & Omissions

- **Modal Promotional Credits (Phase 1B):** **`$0.00`** (zero Modal runs; the 6 omitted Phase 1 Modal shards `shard_002–007` remain untouched).
- **Local Apple M1 Max MPS (`$0.00`):**
  - Section B.3 multi-seed repeatability (`64` generations): `seed43 = 17.3 min` (`1,035.6s`, max sampled MPS `3,544.9 MB`), `seed44 = 14.3 min` (`859.0s`, max sampled MPS `3,545.6 MB`) → **`31.6 min`** active MPS.
  - Partial local MPS pilot before owner-authorized RunPod switch (`short + 16K + 32K + 64K + ~4 min of 128K`): `~7 min` active MPS (paused cleanly, no partial files retained).
  - Total local active MPS time: **`~39 min`** (`~0.65 h`).
- **Owner-Authorized RunPod `NVIDIA RTX PRO 4500 Blackwell` (Section C):**
  - Setup + checkpoint download (`5s`): `~2 min`.
  - CUDA pilot (`short + 16K + 32K + 64K + 128K`): **`55.5s`** (`0.9 min`).
  - `32`-prompt matched query-switch eval (`32` free gens + `32` 2-cand comparisons): **`1,267.5s`** (`21.1 min`, peak CUDA alloc `7,410.6 MiB`, reserved `19,870.0 MiB`).
  - `32`-prompt extended 6-global-layer streaming probe: **`230.9s`** (`3.8 min`).
  - Total active RunPod GPU compute: **`25.9 min`** (`~0.43 GPU-hours`; total wall time from SSH connect to final rsync `~39 min`). Exact RunPod dollar charge depends on the owner's billed pod rate and pod termination timestamp (no estimated or fabricated balance claimed; RunPod pod ready for immediate owner shutdown).
- **Total Phase 1B Elapsed Wall Time (Audit + Coding + MPS + RunPod + Analysis + Report):** **`~1.75 hours`**.

### Explicit List of Omissions & Experimental Limitations
1. **Owner-authorized hardware switch for Section C:** `todo_retrieval_phase1b.md` originally specified local M1 Max MPS only (`$0` cloud). During the local 128K MPS pilot, the owner explicitly paused M1 Max execution and provided a RunPod RTX PRO 4500 pod for Section C so all four nested lengths (`16K/32K/64K/128K`) could run cleanly on one device without omitting 128K. All Section C results are reported strictly as RunPod CUDA and never pooled with MPS or prior Modal L4 CUDA results.
2. **One-line post-freeze probe bugfix (transparently logged):** `scripts/run_retrieval_v3_phase1b_probe.py` initially raised `KeyError: 'variant'` when passing Phase 1B items to frozen `grade_phase1_item_offline` (which expects `item_meta["variant"]`). Passing `{**it, "variant": it["query_tag"]}` changed only the script SHA256 (`7f9d13d8...0eca1e` → `6e20a5d3...45ea4719`) before any probe record was written; model weights, prompts, frozen scorer, and full-vocab logit parity (`0.0`) were unaffected.
3. **Exploratory small sample (`n = 4` tables per length) & nested confound:** Four tables cannot support deployment or statistical-significance claims, and symmetric nesting increases distractor count (`280 → 2,240`) alongside context length (`16K → 128K`), so distance and distractor crowding are jointly varied.
4. **Direct-continuation scope & missing Phase 1 per-row scores:** Candidate likelihoods test direct UUID continuations immediately after `</think>`, not general open-ended comprehension. In Section B.1, Probe v2 records store only top-1 competitors and fixed landmarks, so per-row attention scores for non-top-1 non-landmark wrong rows (`g002_B, g004_A, g004_B, g002_A, g009_B`) are unavailable and marked as such.
5. **Unchanged exclusions:** Reserved `v2_confirm` / `v2_transfer` splits and the 6 omitted Phase 1 Modal shards (`shard_002–007`) were left completely untouched.

---

## 7. Reproducibility: Exact Commands, Test Output, & Artifact Checksums

### Exact Commands Executed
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

### Phase 1B Artifact SHA256 Checksums

| Artifact | Path | SHA256 |
| --- | --- | --- |
| Frozen Phase 1B protocol | `protocols/retrieval_v3_phase1b.md` | `6221689685b8094763deaf39be74babb4573744a345c440bce1a3af375046697` |
| Archived original Phase 1 report | `reports/retrieval_v3/phase1b/phase1_original_20261215.md` | `7da56d83cfa11b2b081a3dbc8765733d730fdbe016d2793f99b10bda3d96374f` |
| Corrected Phase 1 report | `reports/retrieval_v3/phase1.md` | `b8eb379556097bdbf253063b7dfb2e0dce9ea1ac1679299b3835a96bccbb2d6b` |
| Phase 1 audit & 16g trace JSON | `results/retrieval_v3/phase1b/audit/phase1_audit_and_traces.json` | `0cd766cc77ca056c0eb37cbe9c66eefb2acec579935d62b1a33beb1e85aaf2e3` |
| Multi-seed A/B `seed43` responses | `results/retrieval_v3/phase1b/multiseed_ab/seed43/raw/responses.jsonl` | `6832c56879ad1ac4acac9d8ccdf9cfd4d43c0293e13fc6b64f0dc0da5da873e7` |
| Multi-seed A/B `seed44` responses | `results/retrieval_v3/phase1b/multiseed_ab/seed44/raw/responses.jsonl` | `a82364433a3d73f06d7cb8076a901581f9175fa419462d249da1729e03d863ec` |
| Multi-seed A/B item-level CSV (`96` rows) | `reports/retrieval_v3/phase1b/multiseed_ab_items.csv` | `70af50ddd72e8077ff25869e3167f6ae348fcc818615365522d9998d934d1a7d` |
| RunPod CUDA pilot report | `results/retrieval_v3/phase1b/pilot/cuda_pilot_report.json` | `da2db3ce8e77faa6207187de11e90c083d6baba1f9e7e3b9573cea566c3dd6c5` |
| Query-switch eval responses (`32` rows) | `results/retrieval_v3/phase1b/eval_cuda/raw/responses.jsonl` | `f73b6d277a5d0906182bca2afd957740587d2286e22b5d943111e87c73051c63` |
| Extended streaming probe records (`32` rows) | `results/retrieval_v3/phase1b/probe_cuda/probe_records.jsonl` | `59ad0fcf2b3199520c88f0415c92b3608b45875d5246b05723b7886f4ece6fea` |
| Extended probe Layer-14 medians CSV | `results/retrieval_v3/phase1b/probe_cuda/layer14_medians.csv` | `586e3d538ccd5d32f84f7e663eb3a3e0c29921fba62b09820e81764c90e9ab43` |
| Query-switch item-level CSV (`32` rows) | `reports/retrieval_v3/phase1b/query_switch_items.csv` | `e998dfdefb8379cf04c1d7c70e17ae0896fe913ebab2ac8a3fc73edaed952f7d` |
| Query-switch table-level CSV (`16` pairs) | `reports/retrieval_v3/phase1b/query_switch_tables.csv` | `c1c3cc469dbc843b7d0f736c26f51b36ba1207641570785702f31869b4615b9f` |
| Probe step-level CSV (`205` rows) | `reports/retrieval_v3/phase1b/probe_layer14_steps.csv` | `9aa643087a59e5099b163e97456e20e63726027625d3ac8710772beb1fa25c6e` |
| Length comparison figure | `reports/retrieval_v3/phase1b/figures/phase1b_length_comparison.png` | `2381f6d6485f0f2b02f66dd85eeaaf430a766a5e3678135e4356e46b90ca0595` |
| Phase 1B summary JSON | `results/retrieval_v3/phase1b/analysis/phase1b_summary.json` | `a85666427096a2b6d6693f9840ba098c93969aaaa754f7200f8c9bc5a5ebeaa3` |
| Extended probe script (post-1-line fix) | `scripts/run_retrieval_v3_phase1b_probe.py` | `6e20a5d3ea8d6c11d6f6b7aab06742a2f73c77d658431709daa18d1245ea4719` |
| Phase 1B analysis script | `scripts/analyze_retrieval_v3_phase1b.py` | `b3301a817ab27fcbdebb47785ded455ea742d171c1b8c8713332b3bea430ee47` |
| Phase 1B unit tests | `tests/test_retrieval_v3_phase1b.py` | `bde8330e1ee255692929f5988a11b61c42ca6b3774dfeee02ea0d55828a6dbd0` |

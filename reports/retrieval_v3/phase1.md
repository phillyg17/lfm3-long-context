# Retrieval v3 — Phase 1 Report: Positional Bias, Query Recognition, and Key–Value Binding in LFM3-1.7B

**Date:** 2026-12-15 (audited & corrected 2026-12-15 under Phase 1B; original archived at [phase1b/phase1_original_20261215.md](phase1b/phase1_original_20261215.md), `sha256: 7da56d83cfa11b2b081a3dbc8765733d730fdbe016d2793f99b10bda3d96374f`)  
**Scope:** Phase 1 ONLY (STOPPED for owner review before Phase 2; baseline `LiquidAI/LFM3-1.7B` retained as default throughout).  
**Protocols:** [protocols/retrieval_v3_phase1_20261215.md](../../protocols/retrieval_v3_phase1_20261215.md) (`sha256: 6934d1560b94...68a0`) and [protocols/retrieval_v3_phase1_probe_v2.md](../../protocols/retrieval_v3_phase1_probe_v2.md) (`sha256: a99c767c4ae5...5893`).  
**Pinned Model:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751` (`checkpoint_fingerprint = 877972c76376710f377f06b5`), BF16, `sdpa`, `prefill_chunk = 4096`, `enable_thinking = False`, `temperature = 0.6`, `top_p = 0.95`, `max_new_tokens = 4096`, `run_seed = 42`.

> **Dated Review & Correction Note (2026-12-15, Phase 1B Audit):** All `14/14` artifact hashes in §8, `11/11` frozen protocol pins in `protocols/retrieval_v3_phase1_20261215.md` §4, and `204/204` offline grades were independently re-verified with `0` diffs against `phase1_source_rows.csv` (`results/retrieval_v3/phase1b/audit/phase1_audit_and_traces.json`). Historical Phase 1 data remain preserved verbatim below, with the following interpretive and provenance corrections applied:
> 1. **Partial 128K coverage (`2/8` groups, `12/48` planned CUDA generations):** 128K results are explicitly partial; the 8-group Variant F prompt-remedy criterion remains unresolved, and the `4` baseline A/B clarification requests came from only `2` independent groups (`g000, g001`).
> 2. **Correction of `"0/12"` key-citation claim:** Scaled `phase1_l4_128k_g001_A` quotes the exact requested key `d13be69e-47cd-4f32-9008-e258c7e24b12` (`1/12` overall, `0/6` baseline, `1/6` scaled; target on row `1,141`) while proposing `e5e77d2e-d18d-4e78-a20c-17459b401f51b` / `...b7` (beginning with the value UUID from row `1,929` plus extra characters) — quoting the key yet failing the lookup (`0/12` quote the target value).
> 3. **Key-mention dissociation at 16K:** `39/108` correct 16K generations omit the full requested key (`11/51` baseline, `28/57` scaled), while `36/84` incorrect generations quote it (`19/45` baseline, `17/39` scaled). Key repetition is neither necessary nor sufficient for correctness; query recognition, value association, copying, and response formatting remain competing explanations.
> 4. **16K A/B swap & Variant F:** No A/B pair followed row 1 in both layouts (`0/16` baseline, `0/16` scaled), while baseline dropped from `14/16` (A) to `7/16` (B) with `3` capped B outputs and `[-5, +5]` token shifts — reflecting sensitivity to an irrelevant swap (or sampling variance) rather than consistently copying row 1. The matching `14/16 → 7/16` drop in Variant F does not by itself prove why F hurt.
> 5. **Layer-14 legacy vs. UUID-only margins (`41/64` sign disagreements):** Preserving the legacy trigger alongside Probe v2 and separating explicit wrong **values from other rows** (`5` passes / `3` groups baseline; `4` passes / `3` groups scaled) from key echoes, other keys, fabricated strings, ambiguous responses, and cap hits shows that the combined `uuid_any` peak hides a negative `value_margin` on `g004_A`/`g004_B` (`4/5` baseline wrong-value passes and `2/3` groups have `value_margin <= 0`, median `-0.53`).
> 6. **Provenance & billing:** Direct Python execution of `scripts/modal_retrieval_v3.py` is an offline dry-run check only; exact host-side Modal CLI invocations were not saved in artifacts and are marked unavailable in §8. In §7, estimated wall cost (`$0.5244`) is separated from the last recorded billing snapshot in `ledger.json` (`2026-12-15T20:41:11Z`; no live balance claim).

---

## 1. Executive Summary & Phase 1 Decision

> **Single Phase 1 Decision: STOP BEFORE PHASE 2 (Do not launch Phase 2 attention interventions or Phase 3 Q/K LoRA training under the current hypotheses).**

None of the position-specific or Phase 2 ranking triggers was met as predeclared, the 128K CUDA transfer remained **partial** (`12/48` planned generations across `2/8` independent groups), and competing explanations (query recognition, value association, copying, response formatting, and sampling instability) remain open:

1. **Position-Specific Trigger — NOT MET (`0/16` local, `0/2` partial 128K):**
   - In the A vs. B counterfactual swap (exchanging only row 1 and the 75% distractor while holding target and query fixed), **zero** groups followed the changed first value in both layouts in either arm or length: **`0/16` (`0.0%`)** local 16K baseline, **`0/16` (`0.0%`)** local 16K scaled, **`0/2` (`0.0%`)** partial 128K baseline, and **`0/2` (`0.0%`)** partial 128K scaled (matched 75%-row control = `0` in all four; 16K tight censoring upper bound = **`0/16`** in both arms).
   - Although 6 of 8 planned 128K L4 shards (`shard_002–007`) were omitted under the `$1.75` Phase 1 promotional-credit 25% contingency gate, the local 16K requirement (`>= 4/16`) already failed with `0/16`, falsifying the joint local+transfer position trigger.
   - **16K A→B sensitivity vs. row-1 copying:** Baseline A scored `14/16` and B scored `7/16`. The seven baseline losses (`g001, g002, g009, g010, g011, g012, g013`) include **`3` capped B outputs** (`g001_B, g009_B, g013_B`), `1` other-row value (`g002_B`, row 115), `1` fabricated/absent UUID (`g010_B`), `1` query-key echo (`g011_B`), and `1` other-key (`g012_B`), alongside measured `[-5, +5]` token shifts between A and B. This reflects sensitivity to an irrelevant swap (or sampling variance) rather than consistently copying row 1.

2. **Prompt-Intervention Trigger (Variant F) — UNRESOLVED AT 128K (Partial `2/8` Groups) AND HARMFUL AT 16K:**
   - Because only `2/8` independent CUDA groups ran, the predeclared 8-group 128K prompt-remedy criterion (`>= 2` net extra correct over 8 baseline groups) remains **unresolved**. On the `2` completed 128K baseline groups, Variant F produced **`0` net extra correct answers** (`0/2` vs `0/2`) while inflating mean output length from `144.0` to `1,823.0` tokens (`12.7×`; `1` refusal + `1` explicit first-value fallback).
   - On local 16K baseline (`n = 16`), Variant F **significantly degraded accuracy by `-7` net correct (`-43.75 pp`, 95% bootstrap CI `[-68.75, -18.75]`, exact McNemar `p = 0.0156`)**, dropping accuracy from `14/16` (`87.5%`) to `7/16` (`43.75%`) alongside shorter outputs (`574.8` → `58.8` tokens). However, observing the same `14/16 → 7/16` drop in Variant F as in Variant B does **not** prove why Variant F hurt.

3. **Query-Recognition & Key-Mention Findings (Partial 128K `2/8` Groups; 16K Key-Mention Dissociation):**
   - At **128K (`130,162` input tokens, partial `2/8` groups)**, baseline A/B produced **`0/4` explicit answers** and **`4/4` clarification requests** from the **two completed groups** (`g000, g001`; `mean 144–195` tokens, `0` caps), quoting the initial prompt header and asking the user to share the text.
   - **Correction to prior `"0/12"` assertion:** Across the `12` completed 128K generations (both arms, variants A, B, and F), **`1/12` (`0/6` baseline, `1/6` scaled)** quotes the exact requested key UUID: scaled `phase1_l4_128k_g001_A` explicitly quotes `d13be69e-47cd-4f32-9008-e258c7e24b12` (target on row `1,141`), while proposing `e5e77d2e-d18d-4e78-a20c-17459b401f51b` / `...b7` — which begins with the value UUID from row `1,929` (`e5e77d2e-d18d-4e78-a20c-17459b401f51`) plus extra characters. This response quotes the key and fails the lookup (`0/12` quote the target value). Scaling (`c = 0.10`) yielded `3/6` 4,096-token cap hits, `2/6` `ambiguous_conflict`, `1/6` `other_key`, and `0/6` correct.
   - **16K Key-Mention Dissociation:** At 16K (`192` generations), **`39/108` correct generations omit the full requested key** (`11/51` baseline, `28/57` scaled), while `36/84` incorrect generations quote it (`19/45` baseline, `17/39` scaled) and `9/84` incorrect generations mention the target value (`6` baseline, `3` scaled). Key repetition is therefore neither necessary nor sufficient for correctness; query recognition, value association, copying, and response formatting must be treated as competing explanations.

4. **Ranking-Signal Trigger (Frozen Layer-14 Heads `(15, 12, 9, 2, 5, 14)`) — LEGACY/UUID DISAGREEMENT & SEPARATED ERROR CATEGORIES:**
   - Across all `16` local groups (`64` passes, exact `0.0` full-vocab logit parity), original legacy and supplemental UUID-only (`uuid_any`) margins disagreed in sign on **`41/64` (`64.1%`)** passes at `last_question_pos` (`20/32` baseline, `21/32` scaled; `12/24 = 50%` on the scheduled first 6 groups).
   - Under the **original legacy margin** (preserved as predeclared, though confounded by non-UUID question/template competitors), **`8/8` (`6/6` groups = `100%`)** of baseline explicit wrong A/B passes were nonpositive (`median = -1.90`), **but `17/21` (`81.0%`, `12/14` groups) of CORRECT baseline passes were also nonpositive (`median = -0.46`)**.
   - Under the **supplemental UUID-only Probe v2 metric**, pooling all explicit wrong A/B outputs (`8` passes / `6` groups baseline; `8` passes / `7` groups scaled) conflates distinct failure types. Separating **explicit wrong values from other rows** from key echoes, other keys, fabricated strings, ambiguous responses, and cap hits (reporting groups and passes separately):
     - **Baseline A/B (`11` incorrect passes / `9` groups):** `5` passes / `3` groups are explicit wrong values from other rows (`g002_B`, `g003_A`, `g003_B`, `g004_A`, `g004_B`): **`2/5` passes (`1/3` groups) have nonpositive `uuid_any` (`median = +0.48`), whereas `4/5` passes (`2/3` groups: `g003, g004`) have nonpositive `uuid_val` (`median = -0.53`)** — showing that the combined key/value `uuid_any` peak hides a weak/negative value margin on `g004_A` (`any=+0.72, val=-0.53`) and `g004_B` (`any=+0.74, val=-0.45`). The remaining `6` baseline incorrect passes (`3` cap hits with `2/3` `uuid_val <= 0`, `1` query-key echo, `1` other-key, `1` fabricated UUID) represent distinct failure modes.
     - **Scaled A/B (`11` incorrect passes / `7` groups):** `4` passes / `3` groups are explicit wrong values from other rows (`g002_A`, `g003_A`, `g003_B`, `g009_B`): **`3/4` passes (`2/3` groups: `g003, g009`) are nonpositive on `uuid_any`, `uuid_key`, and `uuid_val` (`median val = -0.71`)**. The remaining `7` incorrect passes are `3` query-key echoes, `2` cap hits, `1` other-key, and `1` `no_uuid_prose`.
   - Per [protocols/retrieval_v3_phase1_probe_v2.md](../../protocols/retrieval_v3_phase1_probe_v2.md), a negative legacy margin alone cannot establish wrong-key preference, and only `3` independent baseline groups (`< 4` predeclared threshold) produced explicit wrong other-row values in A/B. Both legacy and supplemental UUID-only results are reported side-by-side.

![Retrieval v3 Phase 1 Position, Counterfactual, and Layer-14 Margin Diagnostics](figures/phase1_positions.png)

**Largest Limitations:**
1. Modal L4 128K transfer is **partial** (`2/8` groups, `12/48` planned CUDA generations; `shard_002–007` omitted after observed pace `$0.190/shard` caused the remaining 6 shards with mandatory 25% contingency, `$1.425`, to exceed `$1.2256` remaining under the `$1.75` ceiling). With `n = 2` independent 128K groups, the 8-group Variant F prompt-remedy criterion remains unresolved, and the 128K observations (`4/4` baseline A/B clarification requests from 2 groups; `1/12` exact requested-key quote in scaled `g001_A`) carry wide statistical uncertainty.
2. Frozen `final_answer_correct_v1` exhibited `4/192` (`2.1%`) multiline cue-extraction misses at 16K (audited below; preserved unchanged per locked protocol; none affect A/B switches or any Phase 1 decision gate).

---

## 2. Step 1 — Reproduction of v2 UUID Position Audit & Raw Inspection

Re-running `scripts/audit_v2_uuid_positions.py` locally matched [reports/validation_v2/uuid_positions.csv](../validation_v2/uuid_positions.csv) bit-for-bit (`0` diffs; `sha256` identical; historical v2 grades preserved untouched).

Direct raw-text audit of the `20` scaled 128K screen outputs from v2 (`niah_multikey_3`, cap `4096`):
- **Output-length censoring at 1,024 tokens:** **`12/20` (`60.0%`)** scaled outputs were `>= 1,024` tokens, including **`4/7` (`57.1%`)** of the first-value matches (`0000`, `0001`, `0007`, `0014`) and **`0/2`** of the key mentions (`0005`, `0008`). Thus, a 1,024-token diagnostic cap would censor over half of the v2 signal, validating the 4,096-token cap used throughout Phase 1.
- **Pragmatic breakdown of the 7 first-value matches and 2 key mentions:**
  - `0001`, `0002`, `0004`, `0007`, `0011`, `0014` (`6/7`): explicitly proposed the first row's value UUID.
  - `0000` (`1/7`): ended in a refusal/clarification mentioning the first value as context rather than an explicit final answer.
  - `0005` (`other_key`, row 1): cited row 1's key only as an example inside a clarification request.
  - `0008` (`query_key`, row 58): hallucinated the queried key itself as both key and value.
- **Model head verification (`models/LFM3-1.7B/config.json`):** `num_attention_heads = 16` (`0..15`), `num_key_value_heads = 4`, `head_dim = 128`, `partial_rotary_factor = 0.5`, global attention layers `[2, 6, 10, 14, 18, 22]`. Frozen Layer-14 heads `(15, 12, 9, 2, 5, 14)` verified valid before viewing any Phase 1 data.

---

## 3. Data Isolation, Span Audit, & Measured Token Shifts

Four fresh, disjoint Phase 1 splits were generated deterministically under `data/retrieval_v3/` (`phase1_isolation_audit.json`: **`audit_passed = True`, `0` UUID or prompt-hash collisions** with v1/v2 or across v3 splits; `v2_confirm` and `v2_transfer` preserved untouched):

| Split | Seed Range | Groups | Variants | Rows / Prompt | Input Tokens (min / mean / max) | `items_manifest.jsonl` SHA256 (prefix) |
| --- | --- | ---: | --- | ---: | --- | --- |
| `phase1_pilot_16k` | `310000` | 1 | A, B | 280 | `16,051 / 16,051.0 / 16,051` | `b4778bb96ebe` |
| `phase1_local_16k` | `310100–310115` | 16 | A, B, C, D, E, F | 280 | `15,946 / 16,045.9 / 16,147` | `8e65d680702d` |
| `phase1_pilot_128k` | `310500` | 1 | A, B | 2,280 | `130,140 / 130,140.0 / 130,140` | `2040a9992bc0` |
| `phase1_l4_128k` | `310600–310607` | 8 | A, B, F | 2,280 | `130,001 / 130,190.5 / 130,390` | `57698220ab43` |

### Measured Token Shifts from Span Audit ([probe_v2_span_audit.json](probe_v2_span_audit.json))

Because BPE merges vary slightly by UUID hex bytes, fixed row indices experience small token-offset shifts when earlier distractors are swapped or shuffled. Verified via `.venv/bin/python scripts/run_retrieval_v3_probe_v2.py --audit-only` (exact match to saved `probe_v2_span_audit.json`):

| Split | Variant A (`target_key` shift vs A) | Variant B (`swap 1 ↔ 75%`) | Variant C (`target → 10%`) | Variant D (`target → 90%`) | Variant E (`shuffle distractors`) | Variant F (`+18 tok` instruction) |
| --- | --- | --- | --- | --- | --- | --- |
| `phase1_pilot_16k` (`n=1`) | `[0, 0]` | `[+2, +2]` | — | — | — | — |
| `phase1_local_16k` (`n=16`) | `[0, 0]` | **`[-5, +5]`** | `[-6,448, -6,313]` | `[+6,293, +6,390]` | **`[-61, +67]`** | `0` (prompt `+18` tok) |
| `phase1_l4_128k` (`n=8`) | `[0, 0]` | **`[-6, +5]`** | — | — | — | `0` (prompt `+18` tok) |

- Landmark rows verified in Variant B: at 16K, physical `first = 1`, `position75 = 210`, `target = 141`, while `original_first = 210` and `original75 = 1`; at 128K, physical `first = 1`, `position75 = 1710`, `target = 1141`, while `original_first = 1710` and `original75 = 1`.
- Original pilot competitor audit (`results/retrieval_v3/phase1_pilot_16k/probe_attempt01/probe_records.jsonl`): across 24 frozen Layer-14 head observations at `last_question_pos`, the legacy strongest competitor fell in the **question** (`12/24 = 50%`), **template boilerplate** (`8/24 = 33.3%`), and an actual **distractor UUID** only `4/24` (`16.7%`) of the time — confirming why Probe v2's UUID-only pools were essential.

---

## 4. Local 16K Behavioral Results (Apple M1 Max MPS — `16` Groups × `6` Variants × `2` Arms = `192` Requests)

*Reported completely separately from 128K CUDA. All 192 requests verified via `verify_saved_v3_shard` (exact prompt hashes, counterbalanced arm order, 0/6 hook layers verified, zero live-score leakage in operational summaries). Arm-order balance check: baseline `25/48` (`52.1%`) vs `26/48` (`54.2%`); scaled `27/48` (`56.2%`) vs `30/48` (`62.5%`).*

### 4.1 Per-Variant Behavioral & Censoring Summary (Local 16K, `n = 16` Groups per Cell)

| Arm | Variant | Primary `final_answer_correct` | Secondary Official / Strict | Matches 1st Val | Explicit Ans / Wrong | Clarif. / Refusal | `cap4096` Hits | Derived `cap1024` Hits (Acc / 1st-Val) | Mean Out Tok | Mean Sec / Req |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **Baseline** | **A** (50%) | **14/16 (87.5%)** | 87.5% / 87.5% | 0/16 (0.0%) | 15 / 2 | 0 / 0 | 0 (0.0%) | 3 (11/16 / 0) | 574.8 | 30.73 |
| **Baseline** | **B** (Swap 1/75) | **7/16 (43.8%)** | 50.0% / 43.8% | 0/16 (0.0%) | 13 / 6 | 0 / 0 | 3 (18.8%) | 3 (7/16 / 0) | 863.6 | 38.14 |
| **Baseline** | **C** (10%) | **8/16 (50.0%)** | 56.2% / 56.2% | 0/16 (0.0%) | 15 / 7 | 0 / 0 | 1 (6.2%) | 1 (8/16 / 0) | 336.4 | 24.41 |
| **Baseline** | **D** (90%) | **7/16 (43.8%)** | 50.0% / 50.0% | 0/16 (0.0%) | 11 / 4 | 0 / 0 | 1 (6.2%) | 1 (7/16 / 0) | 399.3 | 26.20 |
| **Baseline** | **E** (Shuffle) | **8/16 (50.0%)** | 62.5% / 62.5% | 0/16 (0.0%) | 15 / 7 | 0 / 0 | 0 (0.0%) | 1 (8/16 / 0) | 214.5 | 21.06 |
| **Baseline** | **F** (+Instr) | **7/16 (43.8%)** | 43.8% / 43.8% | 0/16 (0.0%) | 14 / 7 | 0 / 0 | 0 (0.0%) | 0 (7/16 / 0) | 58.8 | 17.25 |
| **Scaled** | **A** (50%) | **11/16 (68.8%)** | 75.0% / 75.0% | 0/16 (0.0%) | 15 / 4 | 0 / 0 | 1 (6.2%) | 1 (11/16 / 0) | 348.8 | 24.90 |
| **Scaled** | **B** (Swap 1/75) | **10/16 (62.5%)** | 62.5% / 62.5% | 0/16 (0.0%) | 14 / 4 | 0 / 0 | 1 (6.2%) | 1 (10/16 / 0) | 322.3 | 23.96 |
| **Scaled** | **C** (10%) | **9/16 (56.2%)** | 68.8% / 62.5% | 0/16 (0.0%) | 15 / 6 | 0 / 0 | 1 (6.2%) | 2 (9/16 / 0) | 421.1 | 26.72 |
| **Scaled** | **D** (90%) | **11/16 (68.8%)** | 68.8% / 68.8% | 0/16 (0.0%) | 15 / 4 | 0 / 0 | 0 (0.0%) | 0 (11/16 / 0) | 89.1 | 17.97 |
| **Scaled** | **E** (Shuffle) | **8/16 (50.0%)** | 50.0% / 50.0% | 1/16 (6.2%) | 14 / 6 | 0 / 0 | 0 (0.0%) | 2 (7/16 / 1) | 398.5 | 25.95 |
| **Scaled** | **F** (+Instr) | **8/16 (50.0%)** | 50.0% / 50.0% | 0/16 (0.0%) | 16 / 8 | 0 / 0 | 0 (0.0%) | 0 (8/16 / 0) | 54.5 | 17.04 |

- **MPS memory footprint:** Max sampled MPS allocated memory = `3,545.4 MB` (baseline) and `3,544.9 MB` (scaled).
- **16K Query Recognition:** Unlike 128K, the model generated `0/192` clarification requests and `0/192` refusals at 16K (`85.4%` baseline and `92.7%` scaled outputs were explicit answers).

### 4.2 A vs. B Position-Bias Counterfactual (Local 16K, `n = 16` Groups)

| Metric | Baseline (All Extracted) | Scaled (All Extracted) |
| --- | ---: | ---: |
| Followed current row-1 value in both A & B and switched identity | **0 / 16 (0.0%)** | **0 / 16 (0.0%)** |
| Matched control: followed current 75% row in both A & B and switched | 0 / 16 (0.0%) | 0 / 16 (0.0%) |
| Same UUID twice — original row-1 value (identity-following) | 0 / 16 (0.0%) | 0 / 16 (0.0%) |
| Same UUID twice — original 75% value | 0 / 16 (0.0%) | 0 / 16 (0.0%) |
| Same UUID twice — target value (both correct) | 7 / 16 (43.8%) | 9 / 16 (56.2%) |
| Same UUID twice — same other distractor value (`g003` row 55) | 1 / 16 (6.2%) | 1 / 16 (6.2%) |
| A/B `cap4096` rate (`> 25%` censoring flag) | 3/32 (9.4%, **No**) | 2/32 (6.2%, **No**) |
| Censoring bounds for first-value switches (Lower / Tight Upper / Loose Any-Cap Upper) | **0 / 0 / 3** | **0 / 0 / 2** |
| First-switch vs. 75%-control diff (`95%` Tango score CI / exact McNemar `p`) | `0.0 pp` (`[-19.4, +19.4]`, `p=1.0`) | `0.0 pp` (`[-19.4, +19.4]`, `p=1.0`) |

*(Identical `0/16` switch counts obtain when restricted to `explicit_answer` only.)*

### 4.3 Predeclared Paired Contrasts (Local 16K, 10,000 Group-Clustered Bootstrap Draws, Seed 42)

| Contrast (Accuracy `final_answer_correct`) | Baseline Net (W/L) | Baseline Diff (`95%` Boot CI, McNemar `p`) | Scaled Net (W/L) | Scaled Diff (`95%` Boot CI, McNemar `p`) |
| --- | ---: | --- | ---: | --- |
| **B − A** (Row 1 ↔ 75% swap) | **−7** (0W / 7L) | **−43.8 pp** (`[-68.8, -18.8]`, `p=0.0156`) | −1 (1W / 2L) | −6.2 pp (`[-25.0, +12.5]`, `p=1.000`) |
| **C − A** (Target 10% vs 50%) | **−6** (0W / 6L) | **−37.5 pp** (`[-62.5, -12.5]`, `p=0.0312`) | −2 (2W / 4L) | −12.5 pp (`[-43.8, +25.0]`, `p=0.727`) |
| **D − A** (Target 90% vs 50%) | **−7** (1W / 8L) | **−43.8 pp** (`[-68.8, -12.5]`, `p=0.0391`) | 0 (2W / 2L) | 0.0 pp (`[-25.0, +25.0]`, `p=1.000`) |
| **D − C** (Target 90% vs 10%) | −1 (3W / 4L) | −6.2 pp (`[-43.8, +31.2]`, `p=1.000`) | +2 (4W / 2L) | +12.5 pp (`[-18.8, +43.8]`, `p=0.688`) |
| **E − A** (Distractor shuffle) | **−6** (0W / 6L) | **−37.5 pp** (`[-62.5, -12.5]`, `p=0.0312`) | −3 (2W / 5L) | −18.8 pp (`[-50.0, +12.5]`, `p=0.453`) |
| **F − A** (`+18 tok` lookup instruction) | **−7** (0W / 7L) | **−43.8 pp** (`[-68.8, -18.8]`, `p=0.0156`) | −3 (1W / 4L) | −18.8 pp (`[-43.8, +6.2]`, `p=0.375`) |
| **Scaled − Baseline** (Pooled all 6 variants, `n=96` pairs, `16` clusters) | — | — | **+6** (57 vs 51) | **+6.25 pp** (`[-5.21, +18.75]`, inconclusive) |

### 4.4 Blinded Raw-Generation Audit & Failure Modes at 16K

All `204` combined Phase 1 outputs (`192` local 16K + `12` L4 128K) were exported without arm, variant, or gold metadata into `results/retrieval_v3/phase1_blinded_raw_audit.jsonl`, and all `30` non-`explicit_answer` outputs plus all `8` `official_score != final_answer_correct` disagreements and a stratified sample of explicit errors were audited directly:

1. **Variant F (`14/16 → 7/16`) vs. Variant B (`14/16 → 7/16`) — Observational Correlate, Not Proven Mechanism:** In Variant A (`14/16`), baseline wrote longer outputs (`mean 574.8` tok) that sometimes revised an initial guess (e.g., `g001_A`), whereas Variant F's `"output only its paired value uuid"` reduced mean length to `58.8` tokens (`7/16` `other_value`, `2/16` malformed UUID). However, because Variant B also dropped from `14/16` to `7/16` without adding an instruction (`3` cap hits, `4` wrong explicit answers, `[-5, +5]` token shifts), the Variant F accuracy drop alone does **not** prove why F hurt. Additionally, across all `192` local 16K generations, `39/108` correct outputs omit the full requested key (`11/51` baseline, `28/57` scaled), showing key repetition is neither necessary nor sufficient for correctness.
2. **Identity-Locked Distractor Competition (NOT Row-1 Bias):** Several errors repeatedly selected the **exact same distractor UUID** across variants and arms — even after Variant E shuffled all distractors! E.g., `g003` returned distractor `e18af9cf-... → e5a52161-...` (`row 55` in A/B/F) **six times** (Baseline A/B/F, Scaled A/B/F) and **followed that exact distractor to `row 147`** after shuffling in Baseline E; `g012` returned distractor `521d3b6d-...` at `row 97` (Baseline B) and followed it to `row 199` (Baseline E). Probe v2 confirmed `row 55` (`g003`) was the literal top competitor in Layer-14 heads 2, 5, and 9 (`margin = -2.94` on Head 5)!
3. **Key-Echoing at 10% Depth (Variant C):** Moving the target early (`row 29`) induced **key echoing**: `6/16` baseline (`4/16` scaled) errors explicitly returned `query_key` as the answer (e.g., `g001_C`: *"This is the special magic UUID listed in the text for the key `<query_key>`"*), with `0/16` `other_value` errors in baseline C.
4. **Malformed Hex UUID Typos:** `4/6` `no_uuid_prose` rows (`0cb9e73e6251`, `aaa3b0f42d38`, `ca8c1e186ca6`, `e5f7a1fa5916`) were bare 23–24 token UUID attempts with a 1-character hex insertion/deletion in the first 8-hex group (e.g., `d23adfa16-...` — 9 hex chars).
5. **Audit of Frozen `final_answer_correct_v1` (4/192 = 2.1% extraction nuances, preserved untouched):** Among the `8` rows where `official_score = 1.0` and `final_answer_correct = 0`, `4` were verified true failures (`2` cap hits dumping tables, `1` explicit conclusion choosing the key, `1` wrong primary answer + hedging), while `4` (`g011_C base`, `g013_A scaled`, `g010_E base`, `g013_E base`) wrote the correct UUID after a double newline (`is:\n\n**<val>**`) that missed the frozen single-line regex. Correcting those `4` in a sensitivity check changes neither any A/B switch (`0/16` unchanged) nor any Phase 1 decision gate. Also, `1/2` automated `example_mention` rows (`93f78a7743f7`, `g012_A base`) was actually an explicit correct answer containing `"e.g.,"` earlier in its preamble.

---

## 5. Partial Modal L4 128K Transfer Results (CUDA — `2/8` Completed Groups = `12/48` Planned Requests; Behavior-Only)

*Reported completely separately from 16K MPS. This 128K transfer is **partial** (`2/8` independent groups): shards `shard_000` and `shard_001` (`g000`, `g001` × `A, B, F` × `2` arms) were verified via `verify_saved_v3_shard`; peak CUDA allocated `7,827.6–8,026.9 MB`, reserved `19,862.0 MB`, decode `20.8–21.4 tok/s`. Shards `shard_002–007` (`6/8` groups) were **omitted** after billing reconciliation showed observed pace (`$0.190/shard` due to 1,823-token baseline Variant F outputs) would exceed the `$1.75` Phase 1 promotional ceiling with mandatory 25% contingency (`$1.425 > $1.2256` remaining). The 8-group Variant F prompt-remedy criterion therefore remains unresolved.*

| Arm | Variant | Completed Groups | `final_answer_correct` | Matches 1st Val | Explicit Ans | Clarification / Refusal | `cap4096` Hits | Derived `cap1024` Hits | Mean Out Tok | Mean Sec / Req |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | **A** | 2 / 8 | 0/2 (0.0%) | 0/2 | 0/2 | **2 / 0** | 0/2 (0.0%) | 0/2 | 144.0 | 40.81 |
| **Baseline** | **B** | 2 / 8 | 0/2 (0.0%) | 0/2 | 0/2 | **2 / 0** | 0/2 (0.0%) | 0/2 | 195.0 | 42.04 |
| **Baseline** | **F** | 2 / 8 | 0/2 (0.0%) | 1/2 (50%) | 1/2 | 0 / **1** | 0/2 (0.0%) | 2/2 | **1,823.0** | 116.80 |
| **Scaled** | **A** | 2 / 8 | 0/2 (0.0%) | 0/2 | 0/2 | 0 / 0 (`1` conflict) | **1/2 (50.0%)** | 2/2 | 2,860.0 | 168.35 |
| **Scaled** | **B** | 2 / 8 | 0/2 (0.0%) | 0/2 | 0/2 | 0 / 0 (`1` conflict) | **1/2 (50.0%)** | 2/2 | 2,702.0 | 162.67 |
| **Scaled** | **F** | 2 / 8 | 0/2 (0.0%) | 0/2 | 1/2 (`other_key`) | 0 / 0 | **1/2 (50.0%)** | 1/2 | 2,082.5 | 130.26 |

- **128K A/B Censoring Bounds:**
  - **Baseline:** `0/4` (`0.0%`) A/B cap hits → observed first-value switches = **`0/2`**, tight/loose upper bound = **`0/2`**.
  - **Scaled:** `2/4` (`50.0% > 25%` threshold!) A/B cap hits → observed lower bound = **`0/2`**, tight compatible upper bound = **`0/2`** (the non-capped side of each pair was `ambiguous_conflict`, not row 1), loose any-cap upper bound = `2/2`. Per protocol, a position intervention may proceed only on the observed lower bound (`0/2`).
- **Qualitative Observations at Partial 128K (All 12 Generations Audited Directly across `2` Independent Groups):**
  - **Baseline A/B (`4/4` across `2` groups `g000, g001`):** Every generation explicitly states it cannot see the text or requested key and asks the user to share the text (*"Since I don't see the text yet, I cannot extract the UUID. Please provide the text!"*).
  - **Baseline F (`2/2`):** Reads `"matching the requested key uuid below"` literally as searching for the literal word `"uuid"`, loops for ~1,800 tokens, and either refuses (`g000_F`) or falls back to row 1 (`g001_F`: *"(Note: This is based on the first line of the text.)"*).
  - **Scaled A/B/F (`6/6`):** **`1/6` quotes the exact requested key** (`phase1_l4_128k_g001_A` quotes `d13be69e-47cd-4f32-9008-e258c7e24b12`, target on row `1,141`, yet proposes `e5e77d2e-d18d-4e78-a20c-17459b401f51b` / `...b7`, beginning with the value UUID from row `1,929` plus extra characters — quoting the key while failing the lookup). Across all `6/6` scaled outputs, `0/6` quote the target value, `3/6` hit the `4,096`-token cap, `2/6` are `ambiguous_conflict`, and `1/6` returns an `other_key`.

---

## 6. Corrected Mechanistic Probe v2 Diagnostics (M1 Max MPS)

All mechanistic captures used [scripts/run_retrieval_v3_probe_v2.py](../../scripts/run_retrieval_v3_probe_v2.py) (`sha256: 0e7f400f201b...dbbd`) per [protocols/retrieval_v3_phase1_probe_v2.md](../../protocols/retrieval_v3_phase1_probe_v2.md).
- **Scheduled 6-group run (`results/retrieval_v3/phase1_probe_v2`):** `4` pilot + `24` local passes (`g000–g005`, A & B, both arms).
- **Full 16-group extension (`results/retrieval_v3/phase1_probe_v2_g16`):** `4` pilot + `64` local passes (`g000–g015`, A & B, both arms) collected per `todo_retrieval_followup.md` (*"Collect the remaining local traces as needed"*) so all `6/6` baseline and `7/7` scaled independent local error groups are covered with zero unprobed error groups.
- **Verification:** Full-vocab logit parity passed with **`max_abs_diff = 0.0`**, **`top1_agree = True`**, **`top10_agree = True`** on both arms in both pilot and local stages. Reproducibility between `phase1_probe_v2` and `phase1_probe_v2_g16` on `g000–g005` was exact (**`max_abs_diff = 0.00000000`** across all columns of `layer14_medians.csv`).

### 6.1 Primary Ranking Diagnostic at `last_question_pos` — Legacy vs. Supplemental UUID-Only Margins (Frozen Layer-14 Heads `(15, 12, 9, 2, 5, 14)`)

| Subset (`last_question_pos`, All `16` Probed Groups) | `n` Passes (`n` Groups) | Legacy Margin `<= 0` (Median) | **Supp. `uuid_any` `<= 0` (Median)** | **Supp. `uuid_key` `<= 0` (Median)** | **Supp. `uuid_val` `<= 0` (Median)** | Sign Disagreement (Legacy vs `uuid_any`) |
| --- | ---: | --- | --- | --- | --- | ---: |
| **Baseline — Explicit Wrong A/B Errors** | 8 (6g) | **8/8 [6/6g = 100%]** (`-1.90`) | **2/8 [1/6g = 16.7%]** (`+0.73`) | 2/8 [1/6g = 16.7%] (`+0.75`) | 4/8 [2/6g = 33.3%] (`-0.03`) | **6/8 passes (5/6g)** |
| **Baseline — Correct A/B Passes** | 21 (14g) | **17/21 [12/14g = 85.7%]** (`-0.46`) | 4/21 [2/14g = 14.3%] (`+1.10`) | 1/21 [0/14g = 0.0%] (`+1.03`) | 4/21 [3/14g = 21.4%] (`+1.21`) | 13/21 passes |
| **Baseline — All Probed A/B Passes** | 32 (16g) | 28/32 [14/16g = 87.5%] (`-1.38`) | 8/32 [3/16g = 18.8%] (`+0.75`) | 3/32 [1/16g = 6.2%] (`+0.93`) | 10/32 [5/16g = 31.2%] (`+1.13`) | **20/32 (62.5%)** |
| **Scaled — Explicit Wrong A/B Errors** | 8 (7g) | **8/8 [7/7g = 100%]** (`-1.88`) | **3/8 [2/7g = 28.6%]** (`+0.66`) | 3/8 [2/7g = 28.6%] (`+0.86`) | 4/8 [3/7g = 42.9%] (`-0.04`) | **5/8 passes (5/7g)** |
| **Scaled — Correct A/B Passes** | 21 (12g) | **18/21 [10/12g = 83.3%]** (`-0.38`) | 5/21 [3/12g = 25.0%] (`+1.22`) | 1/21 [1/12g = 8.3%] (`+1.19`) | 5/21 [3/12g = 25.0%] (`+1.36`) | 13/21 passes |
| **Scaled — All Probed A/B Passes** | 32 (16g) | 29/32 [14/16g = 87.5%] (`-1.13`) | 8/32 [4/16g = 25.0%] (`+0.85`) | 4/32 [2/16g = 12.5%] (`+0.91`) | 10/32 [5/16g = 31.2%] (`+1.18`) | **21/32 (65.6%)** |

*(Scheduled first-6-group `g000–g005` slice showed the identical pattern: `5/5` (`3/3g`) baseline errors negative on legacy vs. `2/5` (`1/3g`) negative on `uuid_any`, with `12/24 = 50.0%` sign disagreement.)*

**Per-Pass Breakdown of All `8` Baseline Explicit A/B Errors (`last_question_pos`, Frozen Layer-14 Median):**

| Item | Error Source Kind | Legacy Margin | `uuid_any` (rot / nope) | `uuid_any` Rank | `uuid_key` | `uuid_val` | Legacy vs `uuid_any` Disagree? |
| --- | --- | ---: | --- | ---: | ---: | ---: | :---: |
| `g002_B` | `other_value` (row 115) | `-1.42` | **`+0.48`** (`-0.07` / `+0.69`) | **1.0** | `+0.93` | `+0.38` | **YES** |
| `g003_A` | `other_value` (row 55) | `-2.51` | `-0.39` (`-0.01` / `-0.15`) | 2.0 | `-0.53` | `-0.87` | No |
| `g003_B` | `other_value` (row 55) | `-2.32` | `-0.13` (`-0.02` / `+0.04`) | 2.0 | `-0.28` | `-0.73` | No |
| `g004_A` | `other_value` (row 93) | `-2.25` | **`+0.72`** (`-0.07` / `+0.88`) | **1.0** | `+0.72` | `-0.53` | **YES** |
| `g004_B` | `other_value` (row 255) | `-2.29` | **`+0.74`** (`-0.11` / `+0.85`) | **1.0** | `+0.74` | `-0.45` | **YES** |
| `g010_B` | `absent_uuid` | `-1.56` | **`+1.11`** (`-0.23` / `+1.32`) | **1.0** | `+1.20` | `+1.16` | **YES** |
| `g011_B` | `query_key` (row 141) | `-0.13` | **`+1.70`** (`-0.08` / `+1.80`) | **1.0** | `+1.77` | `+1.58` | **YES** |
| `g012_B` | `other_key` (row 97) | `-1.24` | **`+0.77`** (`-0.03` / `+0.87`) | **1.0** | `+0.77` | `+1.80` | **YES** |

### 6.2 Attention at two prompt positions (16K, six preselected Layer 14 heads, 16 groups)

For each prompt, we averaged attention mass across the six heads and took the median across heads for each margin and rank. The table reports means of those masses and medians of those margins and ranks across the 16 groups. Variant B swaps rows 1 and 210 (the 75% position). The physical columns track fixed positions, while the ID columns follow the values that occupied those positions in A.

| Role | Arm / Var | BOS/Header Mass | Legacy Margin | `uuid_any` (rot / nope) | Target Rank | Target Val Mass | Physical Row-1 Val Mass | Physical Row-210 Val Mass | Orig Row-1 ID Mass | Orig Row-210 ID Mass |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`last_question_pos`** | Base A | `0.0894` | `-1.39` | **`+0.91`** (`-0.06` / `+0.99`) | **1.0** | **`0.02247`** | `0.00030` | `0.00008` | `0.00030` | `0.00008` |
| **`last_question_pos`** | Base B | `0.0891` | `-1.38` | **`+0.75`** (`-0.07` / `+0.86`) | **1.0** | **`0.02255`** | `0.00027` | `0.00008` | `0.00008` | `0.00027` |
| **`last_question_pos`** | Scal A | `0.0948` | `-1.15` | **`+1.05`** (`-0.06` / `+1.11`) | **1.0** | **`0.02685`** | `0.00025` | `0.00007` | `0.00025` | `0.00007` |
| **`last_question_pos`** | Scal B | `0.0954` | `-1.11` | **`+0.80`** (`-0.06` / `+0.84`) | **1.0** | **`0.02696`** | `0.00021` | `0.00008` | `0.00008` | `0.00021` |
| **`first_answer_pred_pos`** | Base A | `0.1458` | `-3.26` | `-2.38` (`-0.03` / `-2.41`) | 86.2 | `0.00341` | **`0.00800`** | `0.00083` | `0.00800` | `0.00083` |
| **`first_answer_pred_pos`** | Base B | `0.1456` | `-3.30` | `-2.47` (`-0.04` / `-2.45`) | 89.2 | `0.00329` | **`0.00791`** | `0.00067` | `0.00067` | **`0.00791`** |
| **`first_answer_pred_pos`** | Scal A | `0.1643` | `-3.29` | `-2.35` (`-0.02` / `-2.43`) | 56.0 | `0.00414` | **`0.01046`** | `0.00073` | `0.01046` | `0.00073` |
| **`first_answer_pred_pos`** | Scal B | `0.1674` | `-3.31` | `-2.48` (`+0.01` / `-2.48`) | 57.0 | `0.00399` | **`0.01023`** | `0.00062` | `0.00062` | **`0.01023`** |

**At the end of the question (`last_question_pos`).** In baseline A, all six global layers had negative median `uuid_any` margins when measured across all 16 heads per layer. Layer 14 came closest to zero (`−0.01975`), followed by L10 (`−0.15`), L22 (`−0.75`), L18 (`−1.04`), L6 (`−2.19`) and L2 (`−3.44`). Layer 14’s separate key-only and value-only medians were `+0.11` and `+0.20`.

Restricting Layer 14 to the six preselected heads gave a positive median `uuid_any` margin of **`+0.91002`** in baseline A. The unrotated (NoPE) and rotated components had medians of `+0.99` and `−0.06`. These medians were computed separately and need not sum to the total. Mean attention mass on the target value was `0.02247`, compared with `0.00030` on the first value.

**At the final prompt token (`first_answer_pred_pos`).** This position predicts the first generated token, which may precede the answer UUID. In baseline A and B, the six heads assigned similar mean mass to the physical first value (`0.00800` and `0.00791`). After the swap, the original first value received only `0.00067` at row 210. With scaling (`c = 0.10`), mean mass on the physical first value rose to `0.01046` in A and `0.01023` in B.

**What the outputs establish.** At 16K, **`0/16` A/B pairs in each arm** followed the changed first value in both layouts. The probes do not establish how first-row attention influenced the final answer or whether a preamble affected that relationship. The partial 128K run measured behavior only (`12/48` generations across `2/8` groups). It cannot establish whether the same attention pattern occurred at 128K or whether failures began with query recognition.

### 6.3 Layer 14 by head (16K baseline, 32 A/B passes across 16 groups)

An asterisk marks a preselected head. Masses are means across passes. Margins and ranks are medians across passes. `p75_v` denotes the value at row 210.

| Head | `last_question_pos`: BOS Mass | Legacy Margin | `uuid_any` (rot / nope) | Rank | `tgt_v` Mass | `first_answer_pred_pos`: `r1_v` Mass | `p75_v` Mass | `tgt_v` Mass |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| H0 | 0.0101 | -0.61 | +1.51 (-0.05 / +1.54) | 1.0 | 0.01778 | 0.00159 | 0.00009 | 0.00061 |
| H1 | 0.1359 | -2.77 | -0.35 (-0.06 / -0.24) | 3.0 | 0.00884 | 0.00284 | 0.00004 | 0.00016 |
| **H2\*** | 0.0416 | +0.29 | **+0.82** (-0.06 / +0.84) | **1.0** | **0.05934** | **0.02266** | 0.00016 | 0.00159 |
| H3 | 0.7496 | -3.97 | -0.30 (+0.02 / -0.32) | 2.0 | 0.00122 | 0.00073 | 0.00001 | 0.00002 |
| H4 | 0.4320 | -5.91 | -1.93 (-0.07 / -1.84) | 125.5 | 0.00016 | 0.00042 | 0.00001 | 0.00001 |
| **H5\*** | 0.2212 | -1.20 | -0.47 (-0.07 / -0.44) | 2.0 | 0.01412 | 0.00227 | 0.00165 | 0.00336 |
| H6 | 0.2689 | -2.15 | -0.04 (-0.15 / +0.12) | 2.0 | 0.00487 | 0.00223 | 0.00042 | 0.00089 |
| H7 | 0.7996 | -4.93 | -1.60 (+0.23 / -1.91) | 44.5 | 0.00026 | **0.02544** | 0.00084 | 0.00203 |
| H8 | 0.0634 | -1.70 | -0.05 (-0.20 / +0.21) | 2.0 | 0.01257 | 0.00471 | 0.00037 | 0.00119 |
| **H9\*** | 0.0127 | -1.26 | **+0.44** (+0.06 / +0.32) | **1.0** | **0.03709** | **0.00788** | 0.00046 | 0.00291 |
| H10 | 0.0108 | -0.88 | +0.56 (-0.26 / +0.92) | 1.0 | 0.02511 | 0.00436 | 0.00029 | 0.00127 |
| H11 | 0.1234 | -3.77 | -0.48 (-0.13 / -0.33) | 3.0 | 0.00312 | 0.00101 | 0.00017 | 0.00057 |
| **H12\*** | 0.0318 | -2.48 | **+1.33** (-0.12 / +1.55) | **1.0** | 0.00458 | 0.00294 | 0.00035 | 0.00302 |
| H13 | 0.0881 | -2.28 | -0.04 (-0.17 / +0.26) | 2.0 | 0.00424 | 0.00327 | 0.00073 | 0.00153 |
| **H14\*** | 0.2206 | -2.85 | **+0.54** (-0.20 / +0.75) | **1.0** | 0.00368 | **0.01102** | 0.00068 | 0.00228 |
| **H15\*** | 0.0079 | +0.17 | **+1.57** (+0.00 / +1.48) | **1.0** | 0.01626 | 0.00097 | 0.00120 | 0.00694 |

Two heads outside the preselected set, H0 and H10, also had positive median `uuid_any` margins at the end of the question. At that position, H7, H3 and H4 had the highest mean attention mass on the BOS/header region. At the final prompt token, H7, H2, H14 and H9 had the highest mean attention mass on the first value.

---

## 7. Reconciled Compute, Elapsed Time, & Budget Audit

- **Planned & Actual Cash Spend:** **`$0.00`** (zero RunPod usage, zero paid overages, zero top-ups).
- **Modal L4 Promotional Credits (`results/retrieval_v3/ledger.json` — Estimated Wall Cost vs. Historical Billing Snapshot):**
  - **Estimated wall-time cost (`wall_seconds × $0.00026772/s`):**
    - Phase 1 pilot (`shard_000` failed setup attempt `$0.0088`, `32.7s` + completed `shard_000` `$0.1354`, `505.9s`): `$0.1442`.
    - Phase 1 L4 128K transfer (`shard_000` `$0.2127`, `794.5s` + `shard_001` `$0.1675`, `625.8s`): `$0.3802`.
    - **Total Phase 1 estimated wall cost:** **`$0.5244`** (`$0.5156` completed + `$0.0088` failed) vs. **`$1.75`** Phase 1 ceiling (`$1.2256` remaining under Phase 1 ceiling; `$7.7256` remaining under `$8.25` overall v3 ceiling).
  - **Last recorded Modal billing snapshot (`2026-12-15T20:41:11Z` after `shard_001`, historical record only — no live balance claim):**
    - Pre-v3 recorded monthly snapshot (`2026-12-15T19:59:54Z`): `$11.2823` monthly billed (`$18.7177` remaining promo credits at that snapshot).
    - Post-`shard_001` recorded snapshot (`2026-12-15T20:41:11Z`): `$11.7986` monthly billed (`$0.5162` sum across the three `lfm3-retrieval-v3` app entries: `$0.007487 + $0.136517 + $0.372205`), pending `$0.00`, and **`$18.2014`** remaining promo credits **as of that recorded snapshot** (`$4.00` safety reserve preserved; current live balance is not claimed without a fresh CLI query).
  - **Omitted Cloud Work:** `shard_002–007` (`6/8` L4 128K transfer groups = `36` requests) omitted cleanly under the mandatory 25% contingency ceiling check (`6 × $0.190 × 1.25 = $1.425 > $1.2256`).
- **Local Apple M1 Max MPS Compute (`$0.00`):**
  - 16K behavioral pilot (`4` reqs): `~1.1 min`; Batch 0 (`g00–07`, `96` reqs): `38.0 min` (`2,279.1s`); Batch 1 (`g08–15`, `96` reqs): `40.5 min` (`2,430.3s`).
  - Probe v1 16K pilot (`4` passes): `~1.2 min`; Probe v2 scheduled 6-group (`4` pilot + `24` local passes): `~9.1 min`; Probe v2 full 16-group (`4` pilot + `64` local passes): `20.3 min` (`1,219.4s`).
  - Total M1 Max active inference/probe time: **`~110 min` (`1.84 h`)**.

---

## 8. Reproducibility: Exact Commands & Artifact Provenance

### Exact Commands Executed
```sh
# 1. v2 position audit reproduction
.venv/bin/python scripts/audit_v2_uuid_positions.py

# 2. Isolated Phase 1 dataset generation & Modal shard build
.venv/bin/python scripts/prepare_retrieval_v3_phase1.py

# 3. Local 16K behavioral batches (Apple M1 Max MPS, BF16, SDPA, cap 4096)
.venv/bin/python scripts/run_retrieval_v3_local.py --dataset-dir data/retrieval_v3/phase1_local_16k --out-dir results/retrieval_v3/phase1_local_16k/batch_00_g00_07 --group-start 0 --group-end 8 --device mps --dtype bfloat16 --max-new-tokens 4096 --temperature 0.6 --top-p 0.95 --prefill-chunk 4096 --suppress-live-scores
.venv/bin/python scripts/run_retrieval_v3_local.py --dataset-dir data/retrieval_v3/phase1_local_16k --out-dir results/retrieval_v3/phase1_local_16k/batch_01_g08_15_attempt02 --group-start 8 --group-end 16 --device mps --dtype bfloat16 --max-new-tokens 4096 --temperature 0.6 --top-p 0.95 --prefill-chunk 4096 --suppress-live-scores

# 4. Modal L4 128K pilot and transfer checkpoint shards (CUDA BF16, serial, retries=0)
# UNAVAILABLE FROM SAVED ARTIFACTS: The exact host-side Modal CLI invocation (`modal run
# scripts/modal_retrieval_v3.py ...`) was not logged in saved manifests or ledger files and
# is not reconstructed here. Note: direct Python execution of `scripts/modal_retrieval_v3.py`
# runs an offline dry-run budget check only (not remote GPU execution). The remote container
# invoked `/opt/lfm3/scripts/run_retrieval_v3_local.py` with `--device cuda --dtype bfloat16
# --attn-impl sdpa --max-new-tokens 4096 --temperature 0.6 --top-p 0.95 --prefill-chunk 4096
# --suppress-live-scores` (verified in `results/retrieval_v3/ledger.json` and shard manifests).

# 5. Corrected Probe v2 span audit, scheduled 6-group run, and full 16-group error-coverage run
.venv/bin/python scripts/run_retrieval_v3_probe_v2.py --audit-only
.venv/bin/python scripts/run_retrieval_v3_probe_v2.py
.venv/bin/python scripts/run_retrieval_v3_probe_v2.py --groups 16 --out-dir results/retrieval_v3/phase1_probe_v2_g16

# 6. Strictly offline grading, statistical analysis, figure generation, and unit tests
.venv/bin/python scripts/analyze_retrieval_v3_phase1.py --probe-v2-dir results/retrieval_v3/phase1_probe_v2_g16 --overwrite
.venv/bin/python -m unittest discover -s tests -q
```

### Key Artifact SHA256 Hashes (All Predecessor v1/v2 Protocols Verified Unchanged)

| Artifact | Path | SHA256 |
| --- | --- | --- |
| Locked Phase 1 protocol | `protocols/retrieval_v3_phase1_20261215.md` | `6934d1560b9446d55bec94962444a1c291eedfcb458923a7d03640a467d468a0` |
| Probe v2 measurement addendum | `protocols/retrieval_v3_phase1_probe_v2.md` | `a99c767c4ae59db4595601e42f1683773ce880e264c8e612568d116dfc5f5893` |
| Probe v2 span audit | `reports/retrieval_v3/probe_v2_span_audit.json` | `614f6a3cc0904ce9d5b3556f915e9776fba03f8cfd51fd25afe0d78449cb5484` |
| Source-row CSV (`204` scored rows) | `reports/retrieval_v3/phase1_source_rows.csv` | `f5f19119325451f285df278101539641ccd50f7c309f4b9441ffb51d5676c48e` |
| Position & margin figure | `reports/retrieval_v3/figures/phase1_positions.png` | `ad26e824d44b3a3dbc1004cf246343755b74fa3dd1d18ed03444601bed0c5669` |
| Phase 1 analysis summary JSON | `results/retrieval_v3/phase1_analysis_summary.json` | `824a44d701fbe80fd684d4080de80834c5b6bede53d7f0fe3db06e5a17813095` |
| Per-head mechanistic diagnostics JSON | `results/retrieval_v3/phase1_mechanistic_diagnostics.json` | `cbe4ed76d5f269e10bbac9286239aaa13f58558c814c4916458597f7d2263a3f` |
| Blinded raw-generation audit JSONL | `results/retrieval_v3/phase1_blinded_raw_audit.jsonl` | `0a446e4ac28825b83be373e10932b101b9ea9c60e416e7234e72d1d10532583d` |
| Scheduled 6g Probe v2 medians CSV | `results/retrieval_v3/phase1_probe_v2/local/layer14_medians.csv` | `3b1312659e33b85494d0efa5081a256d2415a72e4c872ecd191a3f94cfb7400f` |
| Full 16g Probe v2 medians CSV | `results/retrieval_v3/phase1_probe_v2_g16/local/layer14_medians.csv` | `402953a198869b58e9ea50a9b7987a082e8675c1c6ab51b9a5ebfab4f5a08f6b` |
| Local 16K Batch 0 responses | `results/retrieval_v3/phase1_local_16k/batch_00_g00_07/raw/responses.jsonl` | `75d6db43fecfac15ed8f565b79d48f38f04574857961a459be1268ce97be3cc4` |
| Local 16K Batch 1 responses | `results/retrieval_v3/phase1_local_16k/batch_01_g08_15_attempt02/raw/responses.jsonl` | `76fc6b3b3b2fcdf7bcec7f2fa4cd3b527d2da99466f83d0c4eba643c3f1a47f6` |
| L4 128K `shard_000` responses | `results/retrieval_v3/phase1_l4_128k/modal_l4/cap4096/shard_000/raw/responses.jsonl` | `f96d15431c7679f3dde005fb74d7696f55c36966c5e68043704291d8dba05111` |
| L4 128K `shard_001` responses | `results/retrieval_v3/phase1_l4_128k/modal_l4/cap4096/shard_001/raw/responses.jsonl` | `ad4d4817e78ffeea185be147bfdb07ebb6476c5e9d1bc8fe22111980415ccdbe` |

---

## 9. Handoff & Next-Step Recommendation (Stopped Pending Owner Review)

Phase 1 is **complete and stopped** prior to Phase 2. Across the completed local 16K split (`192/192` generations) and **partial** 128K transfer (`12/48` planned generations across `2/8` independent groups), zero pairs followed the swapped first value in both layouts (`0/16` local, `0/2` partial 128K), the 8-group 128K Variant F criterion remains unresolved, `1/12` completed 128K generations (`phase1_l4_128k_g001_A`, scaled) quoted the exact requested key yet failed the lookup, `39/108` correct 16K generations omitted the full requested key, and separating explicit wrong other-row values from other error types reveals weak/negative Layer-14 `value_margin` on `4/5` baseline wrong-value passes (`2/3` groups) masked by `uuid_any`. Neither early-row suppression nor Q/K LoRA is justified yet; the empirically motivated next diagnostic (Phase 1B) is to test multi-seed stability at 16K and run a matched query-switch + candidate-likelihood + extended-probe diagnostic across context lengths to distinguish whether LFM3 loses the requested information, selects the wrong associated value, or retrieves the right value and fails during generation.

# LFM3-1.7B Phase 2B | Retrieval in dense tables and prose at 64K

**Reviewed 2026-12-16 UTC.** This corrected report describes the original 40 generations on four tables, five conditions and two queries per condition. The [original report](phase2b_original_20261216.md) is archived. No generation, prompt, score or frozen protocol was changed. The filler construction violated the planned separation of prose passages. Treat these results as exploratory.

**Frozen Protocol:** [`protocols/retrieval_v3_phase2b.md`](../../../protocols/retrieval_v3_phase2b.md) (`sha256: 9732c66bb38924d9c315194819069910c8f526f50fcbb1a2b12e5f607248afd8`, frozen before any scored Phase 2B inference).

## 1. Findings and decision

**At the same context length and approximately the same target distance, LFM3 answered both queries correctly on every table surrounded by prose and neither query correctly on any dense table.** At both the middle and far positions this was 8/8 versus 0/8. Moving the targets closer in the dense context still yielded 0/8 correct at a mean distance of 6,414 tokens. All eight dense-near responses failed.

The comparison establishes sensitivity to the surrounding text in this sample. Replacing 1,118 UUID records with prose changed the number of competing bindings, repeated syntax, token distribution and how distinctive the remaining records were. Overlapping prose passages further limit interpretation. This study cannot isolate which factor mattered, locate a failure in a particular layer or rule out positional effects.

**Decision.** Keep the unchanged baseline. [Phase 2B.1](../../../archive/todos/todo_retrieval_phase2b1.md) should replicate the comparison with corrected inputs, vary record count and add a structured control. Defer attention interventions and training until those results are reviewed.

---

## 2. Experimental Design, Span Audit, & Pilot Verification

### 2.1 Matched 64K Construction & Isolation
- **Four Fresh 64K Tables (`data/retrieval_v3/phase2b/dev_64k`, seeds `321100–321103`):** Each table has `2` token-length-matched key/value bindings (`first_distinguishing_token_idx == 0`, 7 slots strictly apart, counterbalanced physical order `t000/t002` `pair1` first, `t001/t003` `pair2` first) and `1,118` unique distractor UUID rows (`1,120` total rows = Phase 1B 64K layout).
  - `dense_far`, `dense_mid`, and `dense_near` reuse the **exact same `1,118` distractor rows and `2` target rows** (`±0` total token difference within every table), shifting only the 9-row target pair block to 0-based start `108` (`~10%` depth, `~57.5K` distance), `556` (`~50%` depth, `~32.0K` distance), or `1004` (`~90%` depth, `~6.4K` distance).
- `filler_mid` and `filler_far` replace the 1,118 other rows with prose from `PaulGrahamEssays.json`. Each body retains two key–value pairs. Their four UUID strings are distinct. The question repeats one key.

**Construction deviation.** The original [generator](../../../src/lfm3_lc/phase2b.py#L427) placed two prose starts 52,000 tokens apart, with a gap passage at offset 102,000 and a table stride of 105,000. A far-position suffix could exceed 57,000 tokens. The 2,000-token offset for the far condition did not prevent reuse. The planned disjoint sections were not enforced.

| Far prompt | Segments sharing consecutive words | Verified shared words |
| --- | --- | ---: |
| t000 | Between targets and after the second target | 318 |
| t001 | Before the first and after the second target | 4,404 |
| t002 | Between targets and after the second target | 329 |
| t003 | Before the first and after the second target | 4,078 |

We split each saved body around the two target records, split the remaining segments on whitespace and verified matching consecutive word sequences. Far suffixes also shared 3,336 consecutive words between t000 and t001 and 3,459 between t002 and t003. These are verified examples of overlap. Both questions used the same body. The effect of the repeated text on accuracy is unknown.

**Order limitation.** The first query alternated between q1 and q2 in step with the physical order of the bindings. Consequently, the earlier binding was queried first in all four tables. The design cannot independently estimate physical order and execution order effects.

- **Verified Span & Budget Matching (`dataset_meta.json["span_audit"]`):**

| Table (`filler order`) | Dense Total Tok | `filler_mid` Total | `filler_far` Total | `dense_near` Dist (`q1`) | `dense_mid` vs. `filler_mid` Dist (`q1`) | `dense_far` vs. `filler_far` Dist (`q1`) |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| `t000` (`A_pre / B_post`) | `63,869` | `63,870` (`+1`) | `63,870` (`+1`) | `6,609` | `32,090` vs. `32,091` (`+1`) | `57,629` vs. `57,630` (`+1`) |
| `t001` (`B_pre / A_post`) | `64,052` | `64,052` (`0`) | `64,052` (`0`) | `6,223` | `31,852` vs. `31,852` (`0`) | `57,435` vs. `57,435` (`0`) |
| `t002` (`A_pre / B_post`) | `64,034` | `64,035` (`+1`) | `64,034` (`0`) | `6,656` | `32,240` vs. `32,240` (`0`) | `57,795` vs. `57,795` (`0`) |
| `t003` (`B_pre / A_post`) | `63,908` | `63,908` (`0`) | `63,909` (`+1`) | `6,156` | `31,697` vs. `31,697` (`0`) | `57,264` vs. `57,265` (`+1`) |

- **What the original isolation audit checked.** It recorded no prompt-hash or UUID collisions against 1,497 prior prompts and 225,116 prior UUIDs, or between timing and development. It did not check for overlapping prose. Independent checks of both queries confirm total token counts and target distances match the corresponding dense prompts to within one token. This does not repair the overlap.

### 2.2 Pre-Scoring CUDA Pilot (`cuda_pilot_report.json`)
On unscored `phase2b_timing_t000` (`63,989` tokens on both `dense_mid` and `filler_mid`, `36.82s`):
- Preserved-cache candidate order reversal (`[v1, v2]` vs. `[v2, v1]`): **`max_abs_diff = 0.0`** on both `dense_mid` and `filler_mid`.
- Preserved-cache vs. independent full prefills: **`max_abs_diff = 0.0`** on both `dense_mid` and `filler_mid`.
- Measured speed & memory: `3.62s` mean prefill, `0.153s` 2-candidate scoring, `39.19 tok/s` decode, peak `5,404.4 MiB` allocated / `7,828.0 MiB` reserved (`<< 49,140 MiB`).

---

## 3. Main Quantitative Results

![Phase 2B Distance vs Competing UUID Distractors at 64K](figures/phase2b_distance_vs_distractors.png)

### 3.1 Per-Condition Free Accuracy, Multi-Prefix Candidate Switching (`k=1, 2, 5, all`), & Operations

| Condition | Dist (Mean Tok) | Extra UUID rows | Free Correct (`FAC v1`) | Both-Q Correct | Cap Hits | 2-Cand Switch (`/4`: `k1 / k2 / k5 / all`) | Correct Pref (`/8`: `k1 / k2 / k5 / all`) | Median Table `D_k(q1)−D_k(q2)` (`k1 → k2 → k5 → all` nats) | Mean / Med Output Tok | Mean Gen / Cand (s) |
| --- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense_far`** | `57,534` | `1,118` | **0/8 (0.0%)** | 0/4 | 0 | `0 / 0 / 0 / 0` | `4 / 4 / 4 / 4` | `+1.01 → +3.32 → +6.99 → +8.32` | 543.0 / 510.5 | 16.79 / 3.78 |
| **`dense_mid`** | `31,973` | `1,118` | **0/8 (0.0%)** | 0/4 | 3 | `0 / 0 / 0 / 0` | `4 / 4 / 4 / 4` | `+0.18 → +1.79 → +3.70 → +6.34` | 1,948.9 / 1,259.0 | 51.81 / 3.77 |
| **`dense_near`** | `6,414` | `1,118` | **0/8 (0.0%)** | 0/4 | 0 | `0 / 0 / 0 / 0` | `4 / 4 / 4 / 4` | `+0.34 → +1.90 → +3.43 → +5.34` | 485.5 / 235.0 | 15.44 / 3.80 |
| **`filler_mid`** | `31,973` | **`0`** | **8/8 (100.0%)** | **4/4** | **0** | **`4 / 4 / 4 / 4`** | **`8 / 8 / 8 / 8`** | **`+36.79 → +36.93 → +36.93 → +36.94`** | **24.5 / 25.0** | **4.26 / 3.82** |
| **`filler_far`** | `57,535` | **`0`** | **8/8 (100.0%)** | **4/4** | **0** | **`4 / 4 / 4 / 4`** | **`8 / 8 / 8 / 8`** | **`+30.75 → +30.78 → +30.78 → +30.79`** | **24.5 / 25.0** | **4.27 / 3.83** |

*(Peak CUDA memory across all 5 conditions: `5,426.3 MiB` allocated, `7,828.0 MiB` reserved; zero candidate ties across all 40 prompts and all 4 prefix lengths.)*

### 3.2 Paired contrasts by position and background (`10,000` Whole-Table Bootstraps, Seed 42)

| Contrast | Comparison | Counts (`hi` vs. `lo`) | Net Gain | Diff (pp) | 95% Boot CI (pp) | Table W / L / T |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **`filler_mid − dense_mid`** | **Prose versus dense rows (`0` vs. `1,118`) at fixed `~32.0K` dist** | **8/8 vs. 0/8** | **+8** | **+100.0** | `[+100.0, +100.0]` | **4 / 0 / 0** |
| **`filler_far − dense_far`** | **Prose versus dense rows (`0` vs. `1,118`) at fixed `~57.5K` dist** | **8/8 vs. 0/8** | **+8** | **+100.0** | `[+100.0, +100.0]` | **4 / 0 / 0** |
| `dense_near − dense_mid` | Distance (`6.4K` vs. `32.0K`) at fixed `1,118` distractors | 0/8 vs. 0/8 | 0 | 0.0 | `[0.0, 0.0]` | 0 / 0 / 4 |
| `dense_near − dense_far` | Distance (`6.4K` vs. `57.5K`) at fixed `1,118` distractors | 0/8 vs. 0/8 | 0 | 0.0 | `[0.0, 0.0]` | 0 / 0 / 4 |
| `dense_mid − dense_far` | Distance (`32.0K` vs. `57.5K`) at fixed `1,118` distractors | 0/8 vs. 0/8 | 0 | 0.0 | `[0.0, 0.0]` | 0 / 0 / 4 |
| `filler_mid − filler_far` | Distance (`32.0K` vs. `57.5K`) at `0` distractors | 8/8 vs. 8/8 | 0 | 0.0 | `[0.0, 0.0]` | 0 / 0 / 4 |

*(Note: Degenerate `[100.0, 100.0]` and `[0.0, 0.0]` bootstrap intervals arise because all `n = 4` tables gave identical paired differences (`+2/2` or `0/2`); with only 4 tables these represent consistent development-screen effects rather than narrow population confidence bounds.)*

### 3.3 Complete Table-by-Condition Breakdown (`reports/retrieval_v3/phase2b/phase2b_tables.csv`)

| Table | Condition | Mean Dist | Free (`q1,q2`) | Caps | `k1` `D_diff` (sw) | `k2` `D_diff` (sw) | `k5` `D_diff` (sw) | `all` `D_q1` / `D_q2` | `all` `D_diff` (status) | Mean Out Tok |
| --- | --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `t000` | `dense_far` | 57,401 | 0, 0 | 0 | +1.12 (0) | +3.28 (0) | +3.73 (0) | +72.39 / +65.81 | +6.59 (`fixed_v1`) | 722.5 |
| `t001` | `dense_far` | 57,671 | 0, 0 | 0 | +0.84 (0) | +1.96 (0) | +3.92 (0) | −6.26 / −10.24 | +3.98 (`fixed_v2`) | 492.5 |
| `t002` | `dense_far` | 57,570 | 0, 0 | 0 | +1.83 (0) | +3.37 (0) | +10.06 (0) | −7.35 / −17.40 | +10.05 (`fixed_v2`) | 712.5 |
| `t003` | `dense_far` | 57,495 | 0, 0 | 0 | +0.90 (0) | +3.81 (0) | +10.15 (0) | −1.58 / −11.79 | +10.21 (`fixed_v2`) | 244.5 |
| `t000` | `dense_mid` | 31,862 | 0, 0 | 1 | −0.06 (0) | +1.75 (0) | +3.86 (0) | +44.05 / +33.08 | +10.97 (`fixed_v1`) | 2,390.5 |
| `t001` | `dense_mid` | 32,088 | 0, 0 | 0 | +0.19 (0) | +2.27 (0) | +3.54 (0) | −3.94 / −7.46 | +3.53 (`fixed_v2`) | 50.0 |
| `t002` | `dense_mid` | 32,015 | 0, 0 | 0 | +0.36 (0) | +1.84 (0) | +9.14 (0) | −6.49 / −15.64 | +9.15 (`fixed_v2`) | 1,259.0 |
| `t003` | `dense_mid` | 31,928 | 0, 0 | 2 | +0.17 (0) | +1.60 (0) | +3.06 (0) | −7.46 / −10.63 | +3.17 (`fixed_v2`) | 4,096.0 |
| `t000` | `dense_near` | 6,381 | 0, 0 | 0 | +0.28 (0) | +1.75 (0) | +3.57 (0) | +21.22 / +13.87 | +7.35 (`fixed_v1`) | 396.0 |
| `t001` | `dense_near` | 6,459 | 0, 0 | 0 | +0.72 (0) | +2.06 (0) | +3.29 (0) | −1.93 / −5.26 | +3.33 (`fixed_v2`) | 50.0 |
| `t002` | `dense_near` | 6,431 | 0, 0 | 0 | +0.39 (0) | +2.18 (0) | +7.95 (0) | −6.32 / −14.29 | +7.96 (`fixed_v2`) | 1,261.0 |
| `t003` | `dense_near` | 6,387 | 0, 0 | 0 | −0.06 (0) | +1.25 (0) | +2.79 (0) | −6.20 / −9.01 | +2.81 (`fixed_v2`) | 235.0 |
| `t000` | `filler_mid` | 31,863 | **1, 1** | 0 | **+31.69 (1)** | **+31.96 (1)** | **+31.96 (1)** | +22.44 / −9.52 | **+31.96 (`switched`)** | 25.0 |
| `t001` | `filler_mid` | 32,088 | **1, 1** | 0 | **+41.88 (1)** | **+41.91 (1)** | **+41.91 (1)** | +13.53 / −28.39 | **+41.91 (`switched`)** | 26.0 |
| `t002` | `filler_mid` | 32,015 | **1, 1** | 0 | **+29.75 (1)** | **+31.36 (1)** | **+31.37 (1)** | +13.42 / −17.95 | **+31.37 (`switched`)** | 22.0 |
| `t003` | `filler_mid` | 31,928 | **1, 1** | 0 | **+45.19 (1)** | **+45.19 (1)** | **+45.19 (1)** | +20.66 / −24.54 | **+45.19 (`switched`)** | 25.0 |
| `t000` | `filler_far` | 57,402 | **1, 1** | 0 | **+31.00 (1)** | **+31.06 (1)** | **+31.06 (1)** | +20.76 / −10.31 | **+31.07 (`switched`)** | 25.0 |
| `t001` | `filler_far` | 57,671 | **1, 1** | 0 | **+32.61 (1)** | **+32.63 (1)** | **+32.64 (1)** | +9.40 / −23.24 | **+32.64 (`switched`)** | 26.0 |
| `t002` | `filler_far` | 57,570 | **1, 1** | 0 | **+22.63 (1)** | **+28.03 (1)** | **+28.04 (1)** | +16.97 / −11.08 | **+28.05 (`switched`)** | 22.0 |
| `t003` | `filler_far` | 57,496 | **1, 1** | 0 | **+30.50 (1)** | **+30.50 (1)** | **+30.50 (1)** | +10.25 / −20.25 | **+30.50 (`switched`)** | 25.0 |

---

## 4. Interpretation and limitations

### 4.1 Candidate preference and free answers

For each question, `D_k` is the log probability of the first k tokens of value 1 minus that of value 2, with previous candidate tokens supplied. A successful switch requires `D_k(q1) > 0` and `D_k(q2) < 0`. A positive difference between those scores can occur without a switch. Neither candidate is supplied during unrestricted generation.

- **Dense contexts.** For each table the same candidate led for both questions at every tested depth and prefix length. The first-token difference `D_1(q1) − D_1(q2)` was positive in **10/12** table–condition comparisons. It was slightly negative for t000 middle and t003 near (both approximately −0.06 nats). The full-sequence difference was positive in 12/12, but no preference switched. These 12 comparisons reuse four tables.
- **Prose contexts.** All four tables switched correctly at each measured prefix length at both depths. All 16 free responses supplied the requested value. The median full-sequence difference was +36.94 nats at the middle and +30.79 at the far position. This difference cannot be attributed solely to distance because the surrounding text also changed.
- **Error counts.** Of the 24 dense responses, 7 were tagged explicit answers, 6 clarification requests, 7 prose without an extracted UUID, 3 cap hits and 1 abandoned guess. The source labels describe a separate dimension. Four outputs yielded the first value, three another wrong value and one the requested key. One first-value extraction was also labeled a clarification. Two dense responses mentioned the correct value but ended with an incorrect extracted answer (t002 middle q1 and far q2). Mentioning a binding and answering correctly are different outcomes.

### 4.2 What remains open

All dense conditions were at the accuracy floor and both prose conditions were at the ceiling. This can conceal distance effects. There was no near-prose condition or intermediate density, and the four tables used one prose source with the overlap described in §2.1. The bootstrap intervals in §3.2 reflect resampling those same four tables. They cannot certify population accuracy.

There were no attention probes, interventions, RoPE changes or training comparisons in this run. Interference among similar records is a plausible explanation. A specific mechanism or training remedy remains untested.

---

## 5. Verification, Commands, Spend, & Provenance Checksums

### 5.1 Independent Verification & Unit Tests
- **Independent raw re-grading & gap verification:** Re-loaded `results/retrieval_v3/phase2b/eval_cuda/raw/responses.jsonl` and `candidate_scores.jsonl` directly alongside `dev_64k/prompts.jsonl.gz`, re-ran frozen `score_final_answer_item` independently across all `40/40` responses (`0` diffs vs. `phase2b_items.csv`), and independently recomputed all `k ∈ {1, 2, 5, all}` candidate gaps (`< 1e-6` exact match) and all 5 condition aggregates.
- **Unit Test Suite:** `.venv/bin/python -m unittest discover -s tests -q` → **`Ran 91 tests ... OK`** (`86` prior + `5` new Phase 2B tests in `tests/test_retrieval_v3_phase2b.py`).
- **Protocol review.** All 15 file hashes in the protocol table matched. The code used for the historical run was preserved, including the prose allocation defect described in §2.1. File integrity and compliance with the experimental design are separate checks. The corrected inputs require new inference. The original outputs cannot be rescored as corrected runs.

### 5.2 Compute, Spend, & Confirmed Termination
- **Pod:** `u0qiadwca4lxs5` (`worthwhile_black_sparrow`), `NVIDIA RTX 6000 Ada Generation (49,140 MiB)`, live GraphQL rate `$1.09/hr` GPU + `50 GB` container disk (`0 GB` volume; conservative rate `$1.10/hr`, operational cap `$1.25`).
- **Active GPU Time:** `36.82s` CUDA pilot + `740.47s` generation + `151.94s` candidate scoring = **`929.23s` (`15.49 min`)**.
- **Total Pod Uptime at Termination:** **`2,005s` (`33.42 min`)** (queried live via RunPod GraphQL immediately before `podTerminate`).
- **Estimated RunPod Spend:** **`$0.6071`** GPU (`2005/3600 × $1.09`) / **`$0.6126`** conservative all-in (`2005/3600 × $1.10`), well under the `$1.25` safety cap. *Billing note:* Container API key is pod-scoped (`myself` query unavailable), so final settled invoice is marked **pending owner console verification**.
- **Termination Confirmed:** GraphQL `podTerminate(input: {podId: "u0qiadwca4lxs5"})` succeeded (`{"data": {"podTerminate": null}}`) **after** local verification of all 40 response + 40 candidate hashes; subsequent SSH probe (`195.26.233.44:57802`) returned `Connection refused`.
- **Modal Spend:** **`$0.00`**.

### 5.3 Exact Commands Executed
```bash
# 1. Local dataset preparation & unit tests (M1 Max CPU, $0)
.venv/bin/python scripts/prepare_retrieval_v3_phase2b.py
.venv/bin/python -m unittest discover -s tests -q

# 2. RunPod RTX 6000 Ada setup, watchdog arming, & unscored 64K CUDA pilot
python3 scripts/arm_phase2a_watchdog.py --authorized-limit-usd 1.25 --rate-per-hr 1.10 --safety-margin-seconds 60 --receipt-path /tmp/phase2b_watchdog_receipt.json
python3 -u scripts/run_retrieval_v3_phase2b_pilot.py --device cuda --max-new-tokens 128 \
  --authorized-limit-usd 1.25 --rate-per-hr 1.10 --elapsed-pod-seconds 740 \
  --out-file results/retrieval_v3/phase2b/pilot/cuda_pilot_report.json

# 3. 40-prompt Phase 2B eval after freezing protocols/retrieval_v3_phase2b.md
source /etc/rp_environment && python3 -u scripts/run_retrieval_v3_phase2b_eval.py \
  --dataset-dir data/retrieval_v3/phase2b/dev_64k --model-dir models/LFM3-1.7B \
  --protocol protocols/retrieval_v3_phase2b.md --out-dir results/retrieval_v3/phase2b/eval_cuda \
  --device cuda --dtype bfloat16 --attn-impl sdpa --max-new-tokens 4096 --prefill-chunk 4096 \
  --authorized-limit-usd 1.25 --rate-per-hr 1.10 --export-buffer-seconds 180 --initial-elapsed-pod-seconds 920

# 4. Sync locally, verify hashes, terminate pod via GraphQL podTerminate, confirm SSH refused

# 5. Offline grading, prefix-gap analysis, plot, & post-write test check (local CPU, $0)
.venv/bin/python scripts/analyze_retrieval_v3_phase2b.py \
  --dataset-dir data/retrieval_v3/phase2b/dev_64k --run-dir results/retrieval_v3/phase2b/eval_cuda \
  --reports-dir reports/retrieval_v3/phase2b --out-json results/retrieval_v3/phase2b/analysis/phase2b_summary.json
.venv/bin/python -m unittest discover -s tests -q
```

### 5.4 Final Artifact Checksums (SHA256)

| Artifact | Path | SHA256 |
| --- | --- | --- |
| Original report before review | `reports/retrieval_v3/phase2b/phase2b_original_20261216.md` | `e2faccfa98ad6696b6bb3bab97f79d77442453d29e4263568213b7f20e8f3004` |
| Frozen Phase 2B protocol | `protocols/retrieval_v3_phase2b.md` | `9732c66bb38924d9c315194819069910c8f526f50fcbb1a2b12e5f607248afd8` |
| Isolation audit (`0` collisions) | `data/retrieval_v3/phase2b/phase2b_isolation_audit.json` | `119eeef7c9f553058a5b02bf1651ec0cc6ec2503ae04b84deb2d359b60e15c3b` |
| Timing 64K manifest (`10` items) | `data/retrieval_v3/phase2b/timing_64k/items_manifest.jsonl` | `d897abbda3442422e900285df9ff0ad3484dbbe9478f4ded38e3fbcb657fe512` |
| Timing 64K prompts | `data/retrieval_v3/phase2b/timing_64k/prompts.jsonl.gz` | `bfbb04edf43141d3ca5ba00b3f4c309d3186f1e7905f2caeedf25bb144ffc4de` |
| Dev 64K manifest (`40` items) | `data/retrieval_v3/phase2b/dev_64k/items_manifest.jsonl` | `ba0174862bf4b8e63326b7a642aaa0dbe17fa3b82e0f835906890edd1709924b` |
| Dev 64K prompts (`40` items) | `data/retrieval_v3/phase2b/dev_64k/prompts.jsonl.gz` | `0a1316c9685ada48e446058fd3f1f99ae53b82632d46ce1437c6cf141af90b1f` |
| Dev 64K meta & span audit | `data/retrieval_v3/phase2b/dev_64k/dataset_meta.json` | `18e393762d8c394e229399fa3f8f343806c7e3cce40eb5c5ddb2af967ef1681e` |
| CUDA pilot report | `results/retrieval_v3/phase2b/pilot/cuda_pilot_report.json` | `0ad7ecbe5fbd82102b6105c80d12922426223e3dc6e1c3916023c3f447379862` |
| Eval run manifest | `results/retrieval_v3/phase2b/eval_cuda/run_manifest.json` | `3833503f28dc2f00785066527abca9ed5be9032a340c9979749cfdcfd671fd91` |
| Eval operational summary | `results/retrieval_v3/phase2b/eval_cuda/summary.json` | `2feec299589a44d3ea49cc66114200506bd5f45938779da79641bec9f11ee237` |
| Raw generations (`40` prompts) | `results/retrieval_v3/phase2b/eval_cuda/raw/responses.jsonl` | `4e0b4e6cfd951ad9f401390c0f065426112fea7168b29bb676adc9b5431fc56f` |
| Candidate prefix scores (`40` prompts) | `results/retrieval_v3/phase2b/eval_cuda/raw/candidate_scores.jsonl` | `22f831a58a4be1e3bc0c15ca75b16e98d4bff4abcd50d84ae0c9ced1073cebbf` |
| Machine-readable analysis JSON | `results/retrieval_v3/phase2b/analysis/phase2b_summary.json` | `0fb3fde27aaef6a8bf87f5acf67077e77ebfd6e9ab29436ed124fb61343cc0a4` |
| Item-level CSV (`40` rows) | `reports/retrieval_v3/phase2b/phase2b_items.csv` | `2f161ae354821b1d365cc46d238fe30c51a33c3e5a9ae2e134c42164ff0c76e7` |
| Table-by-condition CSV (`20` rows) | `reports/retrieval_v3/phase2b/phase2b_tables.csv` | `cb5994e8d79b1dcff76e1e9fc6901974fceabbec0a2590577a1595fd032bcf1a` |
| Distance vs. distractors figure | `reports/retrieval_v3/phase2b/figures/phase2b_distance_vs_distractors.png` | `5bf760e8f6ec17f7937e97a5d024c19f92d887db3d509088e1288630ee0420e2` |
| Phase 2B library | `src/lfm3_lc/phase2b.py` | `2405ac864ff1d25bafea229f4d3eee5f96bf439e2f48b571bd8fa59b412223b2` |
| Frozen scorer (unchanged) | `src/lfm3_lc/final_answer_scorer.py` | `c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23` |
| Dataset prep script | `scripts/prepare_retrieval_v3_phase2b.py` | `247968e2818d32f07595b3776c4b59da8c3f2b758b386b85477e5a72dbc743f8` |
| CUDA pilot script | `scripts/run_retrieval_v3_phase2b_pilot.py` | `d3f51ec2099c20700323676f4f60f21cf2393f7e15e772e9226d33f7341d6f52` |
| Eval runner | `scripts/run_retrieval_v3_phase2b_eval.py` | `735d5251c7f56acac71d75a816b5dc9ac73a66954730bf32a33bf7452fcda472` |
| Offline analyzer & plotter | `scripts/analyze_retrieval_v3_phase2b.py` | `2d254a904ac8ff4dcd67ec7f125913be16d04d244a91bd5b09e36869fc9f347b` |
| Phase 2B unit tests | `tests/test_retrieval_v3_phase2b.py` | `8b20a81b75cdc88f627bdfe606c6cfd49e45f4717afecb2dcf212b54b84b74ed` |

---

## 6. Decision

Archive this run as exploratory. Replicate the prose control and test intermediate densities before selecting a model intervention. The revised inputs have not been scored.

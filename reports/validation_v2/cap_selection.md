# LFM3-1.7B Validation v2: Output-Budget Sensitivity & Cap Selection (`Modal-2`)

**Date:** 2026-12-14  
**Locked Protocol:** `protocols/output_budget_v2.md` (`sha256 = fe08cea90a2a47d0592a7c19f2077a95e88a52916acb7d7fdc1185ed2273a1fb`)  
**Dataset:** `data/validation_v2/v2_cap_dev_128k` (`70` fresh source-stratified 128K prompts; `items_manifest_sha256 = 89da339b...`; `0` overlap with v1 or v2 screen/confirm/transfer)  
**Hardware & Settings:** Modal `NVIDIA L4` (`torch==2.15.0`, `transformers==5.27.1`, BF16, `sdpa`, `prefill_chunk=4096`, `enable_thinking=False`, `temperature=0.6`, `top_p=0.95`, `seed=42`, direct `max_new_tokens=4096` with `--save-token-ids`)  
**Final billing.** Modal-1 used $0.5774 and Modal-2 used $2.3744 in promotional credit ($2.9518 combined). The earlier $2.9368 total and $26.7550 balance were the pre-screen snapshot. See the [reconciled costs](report.md#6-reconciled-compute-expenses--budget-compliance). RunPod spend was $0.
**Canonical Data & Plot:** `results/validation_v2/modal_cap_dev/cap_selection_analysis.json`, `reports/validation_v2/figures/fig1_cap_sensitivity.png`

---

## 1. Pre-Cap-View Equivalence Verification (`Modal-1`)

Before deriving `512` and `2048` views from the `140` direct `4096`-token Modal-2 generations, we ran separate direct `cap=512`, `cap=2048`, and `cap=4096` jobs on `v2_timing_128k` `shard_000` (`6` pairs = `12` requests per cap, both arms) with `--save-token-ids`.

| Check (`shard_000`) | `n_items` | Early EOS (`< cap`) | Truncated (`>= cap`) | Coverage Satisfied | Exact Token/Text/Stop/3-Score Match |
| --- | ---: | ---: | ---: | :---: | :---: |
| `cap=512` baseline | 6 | 5 | 1 (`qa_2`) | **Pass** | **100% (0 mismatches)** |
| `cap=512` scaled | 6 | 5 | 1 (`qa_2`) | **Pass** | **100% (0 mismatches)** |
| `cap=2048` baseline | 6 | 5 | 1 (`qa_2`) | **Pass** | **100% (0 mismatches)** |
| `cap=2048` scaled | 6 | 5 | 1 (`qa_2`) | **Pass** | **100% (0 mismatches)** |

Verification record: `results/validation_v2/modal_timing/cap_view_equivalence_report.json` (`all_verified = true`). Derived `512` and `2048` Modal-2 views are explicitly labeled (`is_derived_cap_view = true`), are never counted as independent samples, and all latency/memory telemetry below comes exclusively from direct `4096` runs.

---

## 2. Cap-Selection Decision on the 5 Difficult Tasks (`n = 50`)

Per locked `protocols/output_budget_v2.md` §4, we evaluate `{512, 2048, 4096}` strictly on the **50 difficult prompts** (`cwe`, `niah_multikey_2`, `niah_multikey_3`, `qa_1`, `qa_2`, `10` each), selecting the smallest common cap where **each arm** has `<= 2` cap hits (`<= 4%`) and is within `<= 2.0 pp` of its own `4096` `strict_completion_score` and `final_answer_correct`. Otherwise select **`4096`** and flag residual truncation.

| Cap (View Type) | Base Caps (`/50`) | Scaled Caps (`/50`) | Base Strict | Scaled Strict | Strict Gap vs 4096 (B / S) | Base FAC | Scaled FAC | FAC Gap vs 4096 (B / S) | Meets Rule? |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| `512` *(derived)* | 9 | 18 | 36.00% | 32.00% | 2.00 / 6.20 pp | 20.00% | 26.00% | 2.00 / 0.00 pp | **No** (caps & 6.2 pp gap) |
| `2048` *(derived)* | 5 | 10 | 38.00% | 38.20% | 0.00 / 0.00 pp | 22.00% | 26.00% | 0.00 / 0.00 pp | **No** (caps `5 > 2`, `10 > 2`) |
| `4096` *(direct)* | 5 | 9 | 38.00% | 38.20% | 0.00 / 0.00 pp | 22.00% | 26.00% | 0.00 / 0.00 pp | **Selected (Residual Truncation Flagged)** |

**Decision:** **`selected_common_cap = 4096`**, **`residual_truncation_flagged = True`**.

![Output-Budget Sensitivity at 128K](figures/fig1_cap_sensitivity.png)

### Paired Macro Bootstrap Summary on the 5 Difficult Tasks (`n = 50`, 10,000 task-stratified source-clustered draws, seed 42)

| Cap | Metric | Baseline | Scaled (`c=0.10`) | Paired Diff | 95% Bootstrap CI | Wins / Losses |
| --- | --- | ---: | ---: | ---: | :---: | :---: |
| `512` *(derived)* | Official RULER | 38.00% | 39.00% | `+1.00 pp` | `[-12.800, +13.805]` | 9 / 5 |
| `512` *(derived)* | Strict Completion | 36.00% | 32.00% | `-4.00 pp` | `[-16.00, +8.00]` | 4 / 6 |
| `512` *(derived)* | Final-Answer Correct | 20.00% | 26.00% | `+6.00 pp` | `[-4.00, +16.00]` | 5 / 2 |
| `2048` *(derived)* | Official RULER | 38.00% | 40.40% | `+2.40 pp` | `[-11.40, +15.60]` | 9 / 5 |
| `2048` *(derived)* | Strict Completion | 38.00% | 38.20% | `+0.20 pp` | `[-13.80, +12.80]` | 6 / 5 |
| `2048` *(derived)* | Final-Answer Correct | 22.00% | 26.00% | `+4.00 pp` | `[-6.00, +16.00]` | 5 / 3 |
| `4096` *(direct)* | Official RULER | 38.00% | 41.60% | `+3.60 pp` | `[-10.20, +17.20]` | 9 / 5 |
| `4096` *(direct)* | Strict Completion | 38.00% | 38.20% | **`+0.20 pp`** | `[-13.80, +12.80]` | 6 / 5 |
| `4096` *(direct)* | Final-Answer Correct | 22.00% | 26.00% | **`+4.00 pp`** | `[-6.00, +16.00]` | 5 / 3 |

---

## 3. Fate of Every `512`-Capped Item When Given Up to `4096` Tokens

Only one baseline response and no scaled responses that hit 512 tokens became correct by 4,096. Cap hits doubled at 512 in this development sample. The screen at 4,096 later recorded 16 hits per arm. These comparisons do not isolate a cause of failure.

| Arm | Hit `512` Cap | Resolved to Correct Final Answer (`FAC=1`) | Resolved to Partial / Wrong Conclusion | Still Capped at `4096` (Repetition Loop) | Still Capped at `4096` (Non-Loop Rambling) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Baseline (`none`)** | **9** | **1** (`qa_2_0001` at 525 tok) | 3 | 2 | 3 |
| **Scaled (`c=0.10`)** | **18** | **0** | 9 (`4` partial `cwe`, `5` wrong) | 4 | 5 |

- **Zero of 18 scaled items capped at `512`** became correct final answers when given `4096` tokens (`FAC` remained flat at `26.0%` across `512`, `2048`, and `4096`).
- On `niah_multikey_3`, scaling triggered **`5` cap hits at `4096`** (mean `2,700.6` output tokens, `153.7s/req` vs. baseline `0` cap hits, `152.6` output tokens, `39.0s/req`) while solving only `1/10` (`niah_multikey_3_0004`).
- On `cwe`, both arms hit `4/10` caps at `4096` (`~1,860` mean output tokens), producing **`0.0%` `final_answer_correct`** in both arms; scaled's `+18.0 pp` official RULER edge (`0% → 18%`) came almost entirely from capped/rambling word lists containing partial substring hits (`strict_completion_score`: `0.0% → 1.0%`).

---

## 4. Per-Task Breakdown at Direct `cap = 4096` (Hard-5 & Controls Kept Separate)

### 4A. 5 Difficult Tasks (`n = 50`, Exploratory Development Split)

| Task (`n=10`) | Official (B → S) | Strict Completion (B → S) | Final-Answer Correct (B → S) | Cap Hits at 4096 (B → S) | Mean Out Tok (B / S) | Mean Latency s/req (B / S) | Max CUDA Reserved MiB |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `cwe` | 0.0% → 18.0% | 0.0% → 1.0% | 0.0% → 0.0% | 4 → 4 | 1852 / 1872 | 116.5 / 118.3 | 20,854 |
| `niah_multikey_2` | 50.0% → 50.0% | 50.0% → 50.0% | 50.0% → 50.0% | 0 → 0 | 22.8 / 27.0 | 33.9 / 34.1 | 20,850 |
| `niah_multikey_3` | 0.0% → 10.0% | 0.0% → 10.0% | 0.0% → 10.0% | 0 → 5 | 152.6 / 2700.6 | 39.0 / 153.7 | 20,846 |
| `qa_1` | 90.0% → 80.0% | 90.0% → 80.0% | 30.0% → 40.0% | 0 → 0 | 130.4 / 83.6 | 38.1 / 36.2 | 20,840 |
| `qa_2` | 50.0% → 50.0% | 50.0% → 50.0% | 30.0% → 30.0% | 1 → 0 | 682.7 / 172.3 | 62.7 / 39.9 | 19,870 |
| **Hard-5 Macro** | **38.0% → 41.6%** | **38.0% → 38.2%** | **22.0% → 26.0%** | **5 → 9** | **568 / 971** | **58.1 / 76.4** | **20,854** |

### 4B. 2 Control Tasks (`n = 20`, Reported Separately)

| Task (`n=10`) | Official (B → S) | Strict Completion (B → S) | Final-Answer Correct (B → S) | Cap Hits at 4096 (B → S) | Mean Out Tok (B / S) | Mean Latency s/req (B / S) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `niah_single_1` | 100.0% → 100.0% | 100.0% → 100.0% | 100.0% → 100.0% | 0 → 0 | 3.0 / 3.0 | 32.9 / 32.9 |
| `niah_multivalue` | 100.0% → 97.5% | 100.0% → 97.5% | 100.0% → 90.0% | 0 → 0 | 50.8 / 39.8 | 35.0 / 34.7 |

### 4C. Raw-Generation Audit of Discordant Items (`cap = 4096`)
Direct inspection of all 9 FAC-discordant items across the 70 prompts shows:
- **Genuine Scaled Rescues (`3`):** `niah_multikey_2_0004` (`6013856 → 6274801`), `niah_multikey_3_0004` (exact UUID `d0167460-...` in 252 tok), `qa_2_0005` (`1,693`).
- **Genuine Baseline Wins / Scaled Regressions (`3`):** `niah_multikey_2_0001` (`5863203 → 4436534`), `qa_2_0001` (baseline self-corrected to `Boston, Massachusetts` at 525 tok; scaled output `London, United Kingdom`), and **control regression `niah_multivalue_0001`** (baseline returned all 4 magic numbers; scaled dropped `1975827`).
- **QA Conciseness/Formatting Differences (`3` — both arms retrieved the right answer):** `qa_1_0004` (scaled bare span vs. baseline sentence quote, `+1` mechanical FAC for scaled), `qa_2_0008` (`Odorama` bare vs. baseline sentence explanation, `+1` mechanical FAC for scaled), `qa_2_0009` (`more than 100 million copies` vs. baseline concluding `100 million`, `+1` mechanical FAC for baseline).

---

## 5. Operational Notes & Transition to `Mac-3`
- Operational deviation disclosure: Modal-2 `shard_000–007` ran in app `ap-T5iW6dPxfyTj9Y7amTfIOU` (`timeout=3600s`; all 8 shards actually finished in `742–1026s`, well under `1800s`; `shard_008` was preempted with exit `143` during startup and logged at `$0.016`). Final shards `shard_008–009` ran under the reconciled `MODAL_JOB_TIMEOUT_SECONDS = 1800` in app `ap-6eKrd8RRXPCviDHFzhbuiN`. Zero inference parameters differed.
- **Forecast at the time of `Mac-3`.** At `selected_common_cap = 4096`, the full **`13 × 20` balanced screen (`260` pairs = `520` generations)** on Modal L4 forecasts **`$7.54–$8.52` raw (`$9.43–$10.64` with 25% contingency)** — fitting comfortably inside our **`$17.02` remaining additional promotional credit headroom** (`$26.755` total remaining promo credits). Per `todo_compute_plan.md` Mac-3, we ran the entire `13 × 20` screen on **Modal L4 promotional credits** and **skipped paid RunPod entirely (`$0.00` spent)**.

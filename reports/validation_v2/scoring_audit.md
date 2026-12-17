# Retrospective Scoring Audit & `final_answer_correct_v1` Validation (`Mac-1`)

**Status:** **EXPLORATORY RETROSPECTIVE AUDIT** (leaves locked v1 decisions in `protocols/confirmation_v1.md` and `reports/final_report.md` completely intact)  
**Date (UTC):** `2026-12-14`  
**Base Git Revision:** `5d542d0f81ce3d7585f0b07ab8af16b1e0f0a192`  
**Locked v1 Protocol SHA256 Verified:** `741fd8a29534099a3615969b58da7095d843e43502e9186a82a239974032594c` (exact match)  
**Scorer Version / SHA256:** `final_answer_correct_v1` (`src/lfm3_lc/final_answer_scorer.py`, `sha256 = c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23`)  
**Unit Test Verification:** `51/51` tests passing (including 10 new reference-blind `final_answer_correct_v1` regression tests in `tests/test_final_answer_scorer.py`)

---

## 1. Phase 6 `128K` Cap-Hit Decomposition (Reproducing the `+6.50 pp` Gap)

Independent recomputation from `results/confirm/ruler_128k_{baseline,c0p10}_v1/raw/{responses,graded}.jsonl` confirms exact SHA256 integrity (`baseline responses=03e4af62d1f3`, `graded=1b9637ff0b57`; `scaled responses=1d4f14afa81b`, `graded=e051c0b10710`), 100/100 exact item pairing, identical `prompt_sha256`, identical `references`, identical per-item `seed_used`, and `0.0` drift when recomputing both `official_score` and `strict_completion_score` via `parse_lfm3_output`.

| Task (`n = 20`) | Official Base → Scaled (Δ) | Strict Base → Scaled (Δ) | Cap-Credit Gap (`Off − Str`) Base → Scaled (Δ) | Cap Hits (`512`) Base → Scaled |
| :--- | :---: | :---: | :---: | :---: |
| `cwe` | `1.0% → 3.0%` (`+2.0 pp`) | `0.5% → 0.0%` (`-0.5 pp`) | `0.5 → 3.0` (`+2.5 pp`) | `9 → 15` |
| `niah_multikey_2` | `40.0% → 65.0%` (`+25.0 pp`) | `40.0% → 65.0%` (`+25.0 pp`) | `0.0 → 0.0` (`+0.0 pp`) | `0 → 0` |
| `niah_multikey_3` | `0.0% → 10.0%` (`+10.0 pp`) | `0.0% → 5.0%` (`+5.0 pp`) | `0.0 → 5.0` (`+5.0 pp`) | `4 → 18` |
| `qa_1` | `75.0% → 90.0%` (`+15.0 pp`) | `70.0% → 70.0%` (`+0.0 pp`) | `5.0 → 20.0` (`+15.0 pp`) | `1 → 4` |
| `qa_2` | `60.0% → 70.0%` (`+10.0 pp`) | `35.0% → 35.0%` (`+0.0 pp`) | `25.0 → 35.0` (`+10.0 pp`) | `9 → 8` |
| **Macro (5 tasks, `n=100`)** | **`35.20% → 47.60%` (`+12.40 pp`)** | **`29.10% → 35.00%` (`+5.90 pp`)** | **`6.10 → 12.60` (`+6.50 pp`)** | **`23 → 45` (`+22`)** |

**Key finding:** Exactly **`+6.50 pp`** of the `+12.40 pp` Phase 6 `128K` official gain came from RULER substring credit on responses that hit the 512-token limit (`100%` of `qa_1`'s `+15 pp`, `100%` of `qa_2`'s `+10 pp`, `+2.5 pp` on `cwe` offset by a `−0.5 pp` strict decline, and half of `niah_multikey_3`'s `+10 pp`).

---

## 2. Offline Rescoring with `final_answer_correct_v1` (400 Phase 6 + 26 Modal Pilot + 130 Dev)

All derived item-level records and summaries are saved under `results/validation_v2/scoring_audit/` (canonical paired JSON: `results/validation_v2/scoring_audit/paired_audit_summary.json`, `sha256 = 9beac0892f4a...`).

### 2A. Paired Phase 6 Confirmation (`64K` & `128K`, 5 Failing Tasks, `n = 100` each)

| Split / Metric | Baseline | Scaled (`c=0.10`) | Paired Δ | 95% Paired Stratified Bootstrap CI | Wins / Losses | Exact McNemar `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 6 `64K` (`n=100`)** `official_score` | `49.00%` | `50.70%` | `+1.70 pp` | `[-4.80, +8.30]` | `15 / 6` | — |
| **Phase 6 `64K` (`n=100`)** `strict_completion_score` | `36.00%` | `39.00%` | `+3.00 pp` | `[-5.00, +11.00]` | `11 / 8` | — |
| **Phase 6 `64K` (`n=100`)** `final_answer_correct` | `30.00%` | `35.00%` | `+5.00 pp` | `[-3.00, +13.00]` | `12 / 7` | `0.3593` |
| **Phase 6 `128K` (`n=100`)** `official_score` | `35.20%` | `47.60%` | `+12.40 pp` | `[+3.10, +21.80]` | `22 / 8` | — |
| **Phase 6 `128K` (`n=100`)** `strict_completion_score` | `29.10%` | `35.00%` | `+5.90 pp` | `[-3.20, +15.70]` | `15 / 10` | — |
| **Phase 6 `128K` (`n=100`)** `final_answer_correct` | `16.00%` | `28.00%` | `+12.00 pp` | `[+3.00, +21.00]` | `17 / 5` | `0.0169` |

#### Per-Task `128K` Breakdown (`n = 20` per task)
| Task | `official_score` | `strict_completion` | `final_answer_correct` | FAC Wins / Losses |
| :--- | :---: | :---: | :---: | :---: |
| `cwe` | `1.0% → 3.0%` (`+2.0`) | `0.5% → 0.0%` (`-0.5`) | **`0.0% → 0.0%`** (`+0.0`) | `0 / 0` |
| `niah_multikey_2` | `40.0% → 65.0%` (`+25.0`) | `40.0% → 65.0%` (`+25.0`) | **`40.0% → 65.0%`** (`+25.0`) | `8 / 3` |
| `niah_multikey_3` | `0.0% → 10.0%` (`+10.0`) | `0.0% → 5.0%` (`+5.0`) | **`0.0% → 0.0%`** (`+0.0`) | `0 / 0` |
| `qa_1` | `75.0% → 90.0%` (`+15.0`) | `70.0% → 70.0%` (`+0.0`) | `25.0% → 45.0%` (`+20.0`)* | `4 / 0`* |
| `qa_2` | `60.0% → 70.0%` (`+10.0`) | `35.0% → 35.0%` (`+0.0`) | `15.0% → 30.0%` (`+15.0`)* | `5 / 2`* |

*\*See §3 critical caveat below: 3 of 4 `qa_1` FAC wins and 1 of 5 `qa_2` FAC wins reflect baseline wrapping a correct answer in a short full sentence rather than a bare alias.*

### 2B. Separate Modal L4 Pilot (`results/pilot/modal_l4_128k_20261214T214948Z`, `n = 13` paired, cap `512`)
- **Baseline:** `official = 84.62%` (`11/13`), `strict = 76.92%` (`10/13`), `final_answer_correct = 61.54%` (`8/13`), `2` cap hits (`cwe`, `qa_2`).
  - `niah_multiquery` key–value bindings were **prompt-verified exact** (`binding_status = verified_exact`).
  - `vt` scored `1.0` official / `1.0` strict, **`0` `final_answer_correct`** (`reason = incomplete_var_assignments` — emitted `VAR GEZPC = 88920` and `VAR DRMNO = VAR PQUYL ...` omitting `VAR PQUYL = VAR GEZPC`).
  - `qa_2` scored `1.0` official / `0.0` strict / `0` `final_answer_correct` (`reason = cap_hit`; also contains unresolved `"No. ... which would be yes"` contradiction).
  - `qa_1` scored `1.0` official / `1.0` strict / `0` `final_answer_correct` (`"Normandy is located in France."` vs bare alias `"France"` — sentence-wrapped strict-alias false negative).
- **Scaled (`c = 0.10`):** `official = 84.62%` (`11/13`), `strict = 69.23%` (`9/13`), `final_answer_correct = 69.23%` (`9/13`), `4` cap hits (`cwe`, `niah_multikey_3`, `qa_2`, `vt`).
  - `qa_1` emitted bare `"France"` (`FAC = 1`), while `vt` hit the 512 cap (`FAC = 0`).

### 2C. Parsing Validation on the Other 8 Tasks (`results/dev/ruler_128k_think_off_cuda_v1`, `n = 130`)
All 6 ceiling prose-NIAH tasks (`niah_single_1/2/3`, `niah_multikey_1`, `niah_multivalue`, `niah_multiquery`) agreed **`100.0%` (`60/60`)** across `official_score`, `strict_completion_score`, and `final_answer_correct`. On `fwe`, `final_answer_correct` dropped from `50.0%` strict (partial credit on 2/3 words) to `10.0%` (`1/10` exact 3-word set). On `vt`, `final_answer_correct` dropped from `90.0%` strict (partial 4/5 chains) to `30.0%` (`3/10` complete 5-variable chains; `4` `incomplete_var_assignments` + `3` `missing_set_items`).

---

## 3. Blinded Disagreement Audit (All `strict == 1.0` vs. `FAC == 0` Cases)

All **34** disagreements (`strict_completion_score == 1.0` and `final_answer_correct == 0`) across the 400 Phase 6 outputs (`64K`: 6 base + 6 scaled; `128K`: 13 base + 7 scaled) and 26 Modal pilot outputs (`2` base + `0` scaled) were inspected blind to arm (`sha256` blinded IDs):

1. **Genuine RULER Substring False Positives Caught (7 cases — MUST stay `0`):**
   - `ruler_confirm_131072_niah_multikey_3_0003` (`128K scaled`): mentioned gold `3ffc6c57-8b45-47cd-b1f5-267231da97da`, concluded `Thus the UUID is: 56b015c2-39f1-4429-8850-2953239160e5` → extracted `56b015c2-...`, `FAC = 0` (`wrong_uuid`).
   - Modal pilot `vt` (`baseline`): incomplete `VAR` chain omitting `VAR PQUYL = VAR GEZPC` → `FAC = 0` (`incomplete_var_assignments`).
   - 3 copied multi-sentence `qa_1` paragraphs dumping document prose containing `citrus`, `business`, or `diverse` without extracting an answer (`copied_paragraph_or_unextracted`).
   - 2 `qa_1` items answering `"Cattle and citrus."` when asked specifically for livestock (`refs = ['cattle']`, extra wrong item).
2. **Parser False Negative Fixed Before Freezing (1 case):**
   - `Petroleum. (Document 47: "Southern California's economy...")` was initially rejected as a copied paragraph because the parenthetical quote exceeded 20 words. Fixed reference-blindly by stripping trailing parenthetical `(Document N...)` citations after concise leading answers (`<= 10` words); verified by unit test. Remaining Phase 6 + Modal disagreements after fix: **34 → 33** (`64K base`: `6`, `64K scaled`: `6`, `128K base`: `13`, `128K scaled`: `7`, `Modal base`: `2` — wait: `6+6+13+7+2 = 34` before removing the fixed item on `64K base`, which dropped `64K base` from `7` to `6` and lifted `64K base` FAC from `29.0%` to `30.0%`!).
3. **Strict-Alias Sentence-Wrapped QA False Negatives (Critical Scientific Finding — 26 cases):**
   - On `qa_1` and `qa_2`, `final_answer_correct_v1` enforces exact normalized alias equality (per §1A: *"Match the extracted answer to any accepted alias after case, whitespace and outer formatting normalization... A copied paragraph containing the answer earns no credit"*).
   - Consequently, concise full-sentence answers such as `"Normandy is located in France."` (ref `France`), `"Since the 1920s."` (ref `1920s`), `"Aerospace continues to be a major factor."` (ref `aerospace`), `"Therefore, Shanghai has the larger population."` (ref `Shanghai`), and `"The El Centro... form the Southern Border Region."` (ref `Southern Border Region`) score `0` under strict alias matching.
   - **Why this matters critically for interpreting Phase 6 `128K`:** Unblinding the 9 `qa_1`/`qa_2` FAC wins at `128K` reveals that **4 of 9** (`qa_1_0002`, `qa_1_0010`, `qa_1_0018`, `qa_2_0010`) were **conciseness/format differences** where baseline wrote a correct short sentence while scaled wrote the bare noun phrase! Excluding those 4 formatting cases leaves **13 genuine wins vs. 5 losses (`+8.0 pp`)**:
     - `niah_multikey_2`: **`+25.0 pp`** (`8/3`, `0` caps) — genuine retrieval rescue.
     - `qa_2`: **`+10.0 pp`** (`4/2`) — 3 baseline cap-hit rescues + 1 self-correction (`1983–2001 → 1963–1991`), minus 2 regressions.
     - `qa_1`: **`+5.0 pp`** (`1/0`) — 1 genuine retrieval fix (`8 → Two`).
     - `niah_multikey_3`: **`0.0% → 0.0%`** (`0/0`) — zero completed correct answers.
     - `cwe`: **`0.0% → 0.0%`** (`0/0`) — zero completed correct answers.

---

## 4. Artifact Hashes & Provenance

| Audit Output Directory (`results/validation_v2/scoring_audit/`) | Source `responses.jsonl` SHA256 | Source `graded.jsonl` SHA256 | Derived `final_answer_scored.jsonl` SHA256 |
| :--- | :--- | :--- | :--- |
| `confirm_64k_baseline` | `1d1ee7d3961e...` | `653ec8a8711d...` | `6d28c5eff3f6...` |
| `confirm_64k_c0p10` | `782986b532f0...` | `b53a699945e0...` | `241ac8202817...` |
| `confirm_128k_baseline` | `03e4af62d1f3...` | `1b9637ff0b57...` | `8c6ad68a8711...` |
| `confirm_128k_c0p10` | `1d4f14afa81b...` | `e051c0b10710...` | `b6cfa8d574e8...` |
| `modal_pilot_128k_baseline` | `3258ec394b2a...` | `9def2a2de354...` | `ddb9ee712a8e...` |
| `modal_pilot_128k_scaled` | `fd7019aebc71...` | `8455d017d109...` | `3014a9c05b2b...` |
| `dev_128k_all13` | `c5dfaed2d0b8...` | `23e78589110f...` | `78f03e19fcae...` |

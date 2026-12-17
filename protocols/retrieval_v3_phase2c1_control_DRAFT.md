# Protocol — Retrieval v3 Phase 2C-1 Matched Prose Control (DRAFT — NOT FROZEN)

> **STATUS: DRAFT — DO NOT USE FOR SCORED INFERENCE.**
> Local preparation only (`$0.00` cloud spend). No Modal deployment, GPU rental, paid job, fine-tuning, dataset search, or Phase 2C-2 work is authorized by this draft. Freeze to `protocols/retrieval_v3_phase2c1_control.md` **only after** fresh explicit owner approval, live verification of Modal pricing/pending charges/promo balance, AND a passing unscored `timing_64k` (`seed=322000`) A10 pilot meeting all parity, cache-integrity, active-path, and budget-forecast criteria in §5.

---

## 1. Question, Design & Locked Settings

### 1.1 Single Diagnostic Question

> **Does the same extreme restriction on global attention break retrieval even when the two targets were embedded in ordinary prose?**

In the preceding Phase 2C-1 study (`reports/retrieval_v3/phase2c1/report.md`, reviewed summary `results/retrieval_v3/phase2c1/analysis_summary.json`, status `INVALID_OR_INCOMPLETE` with descriptive outcome `NO_DEMONSTRATED_RESCUE`), masking all 1,118 dense distractors across the six global full-attention layers from `question_start` onward yielded `0/8` free-answer accuracy on dense UUID tables. Historical unmasked Phase 2B.1 `mid_0` prose scored `8/8` on a different GPU (RTX PRO 4500). This matched control measures **both** prose arms anew on the same backend; historical Phase 2B.1 and reviewed Phase 2C-1 outputs are **context only** and are never paired numerically with fresh arms.

### 1.2 Paired Arms & Evaluation Scope

- **Inputs:** Original Phase 2B.1 `dev_64k` middle prose prompts (`condition="mid_0"`, seeds `322100–322103`, 4 tables × 2 queries = 8 prompts).
- **Workload:** Two arms per prompt = **16 free generations + 16 two-candidate prefix-gap evaluations**, executed sequentially across two complete-table shards (`shard_0: t000, t001`; `shard_1: t002, t003`).
- **Strictly excluded:** Zero dense `mid_1118` prompts sent to the model, zero new dense generations, zero six-layer read-only replay, zero confirmation or training split reads (sealed), zero RunPod, zero paid overages, zero fine-tuning or Phase 2C-2 work.

| Arm | Body Prefill | Global Attention (`[2, 6, 10, 14, 18, 22]`) from `question_start` Onward |
| --- | --- | --- |
| `baseline_unhooked` | Original `mid_0` prose | Normal inference with zero hooks |
| `mask_prose_keep_two` | Identical `mid_0` prose | Keep the exact visible token positions of the matching `mid_1118` full mask (`mask_all_1118`) |

### 1.3 Locked Model, Decoding, Seed & Ordering Parameters

| Parameter | Locked Value |
| --- | --- |
| Model & revision | `LiquidAI/LFM3-1.7B` (`f382538cba9c99c6706a608e91c567c7b530b751`) |
| Checkpoint fingerprint | `877972c76376710f377f06b5` |
| Backend / dtype / attention | Single backend (`cuda` Modal A10) / `bfloat16` / `sdpa` (`torch==2.15.0`, `transformers==5.27.1`) |
| Prefill chunk size | `4,096` tokens |
| Global full-attention layers | `[2, 6, 10, 14, 18, 22]` (Option A in unchanged `src/lfm3_lc/phase2c.py`) |
| Chat / thinking / priming | Original chat template (`enable_thinking=False`), empty assistant prefix (`""`), zero answer priming |
| Sampling & token cap | `do_sample=True`, `temperature=0.6`, `top_p=0.95`, `max_new_tokens=4096` |
| Query & candidate ordering | Exact original Phase 2B.1 manifest `query_order` and `candidate_score_order` preserved per table/query |
| Paired seeds | Shared saved group seed across both arms, verified against `derive_group_seed(base_group_id, 42)` |
| Arm execution order | First arm alternates by table parity (`t000, t002`: baseline first; `t001, t003`: masked first) and reverses on each table's second query |
| Cache & RNG isolation | Cache and RNG explicitly reset before every request; two-candidate scoring runs on independent deep copies of a fresh matched-arm cache (`score_candidates_from_preserved_cache`) |
| Operational logging | Strictly score-blind (`suppress_live_scores=True`); all grading and candidate-gap analysis performed offline |
| Offline grader | Frozen `final_answer_correct_v1` (`src/lfm3_lc/final_answer_scorer.py` + `grade_phase2b1_item_offline`) against the original `mid_0` prose prompt and references |

---

## 2. Mask Construction, 10/10 Alignment Proof & Option A Reuse

1. **Dense Reference Index Derivation:** Pair every `mid_0` prose prompt with its matching `mid_1118` dense prompt by `(split, table_id, query_tag)` across `timing_64k` (2 pairs, seed `322000`) and `dev_64k` (8 pairs, seeds `322100–322103`). Call pinned `build_phase2c_line_mask_spec` (`src/lfm3_lc/phase2c.py`) strictly on the **dense reference** with `arm="mask_all_1118"`. Reuse its sorted blocked token indices on the matching `mid_0` prose prompt. Never pass prose to the 1,120-line dense parser, never relabel prose metadata as dense, and never send a dense prompt to the model.
2. **Independent Prose Target-Line Mapping & Retained Token-ID Proof:** Independently map the two complete target lines (including terminating `\n`) in each `mid_0` prose prompt via tokenizer `offset_mapping`. Verify on all 10/10 pairs:
   - Exact equal `input_tokens`, `bos_header_end`, `question_start`, `last_prompt_pos`, both key and value spans, and target identities (`key1/value1/key2/value2`, `target_key`, `references`, `alt_value`).
   - Exact set equality between the dense blocked index set and `(prose body tokens) \ (prose complete target line 1 ∪ prose complete target line 2)`.
   - Exact token-ID equality at **every retained absolute position** (`0` mismatches across header, target line 1, target line 2, and `pos >= question_start`).
   - Zero masked positions in either target line, BOS/header, question, chat template, or generated continuation (`>= input_tokens`).
   - Exact `q1 == q2` mask SHA256 equality within each table while preserving `q1 != q2` query differences (`prompt_sha256`, `rendered_sha256`, `target_key`, `references`).
   - Exact match to all five full 64-character dense mask SHA256 hashes from parent Phase 2C-1 §5.
3. **Unchanged Option A Implementation:** Reuse pinned `src/lfm3_lc/phase2c.py` unchanged on layers `[2, 6, 10, 14, 18, 22]`. Preserve absolute positions, full unmodified stored KV cache, original body outputs in mixed chunks, private causal mask composition on eligible multi-token rows, temporary `index_select` K/V on eligible unpadded single-token decode (`q_len == 1`, `attention_mask is None`), and untouched convolution (`13`) and sliding-window (`5`) paths without materializing a full prompt-by-prompt matrix.

### 2.1 Verified 10/10 Table Alignment & Full 64-Character Mask Hashes

The visible prompt token count is measured at the final prompt position (`last_prompt_pos`) and grows by +1 per generated decode token.

| Split | Table (Seed) | Pairs | `input_tokens` | Blocked Tokens | Visible Prompt Tokens | Target Line Token Spans | Full 64-Character `mask_sha256` (Parent §5 Exact Match) |
| --- | --- | :---: | ---: | ---: | ---: | --- | --- |
| `timing_64k` | `t000` (`322000`) | 2 (`q1, q2`) | 63,789 | 63,599 | **190** | `[31659, 31717)`, `[32102, 32159)` | `af024ddf1d55783c11754d0fc7c5fce4ac36cf74d0e5ef7fe013dc66c9a2309a` |
| `dev_64k` | `t000` (`322100`) | 2 (`q1, q2`) | 63,874 | 63,684 | **190** | `[31730, 31787)`, `[32178, 32236)` | `bffd67b1612998fb4c819b9d3245806e2f75218fa69a9204e4a77cee676010ce` |
| `dev_64k` | `t001` (`322101`) | 2 (`q1, q2`) | 63,929 | 63,746 | **183** | `[31720, 31775)`, `[32182, 32237)` | `1fdd7cc9c7e12b3043247bdb63a213259fdaec001b19be8ad3b9322bcc3403c5` |
| `dev_64k` | `t002` (`322102`) | 2 (`q1, q2`) | 63,918 | 63,716 | **202** | `[31704, 31766)`, `[32162, 32224)` | `2008917a2dbf71b8c03232f947a4e0e3b4ff7fef02f2790466d0849e0b5c9f85` |
| `dev_64k` | `t003` (`322103`) | 2 (`q1, q2`) | 64,023 | 63,831 | **192** | `[31801, 31859)`, `[32255, 32314)` | `9145799f580bc3a8884749c14de34dcefa354eca4167b183e8d041e7fc358706` |

### 2.2 Complete Locked 16-Cell Schedule (`schedule_sha256`: `2c676df07c911db1dfab9228d51d6612affe9c12f5388dada8ef57c4e5038a91`)

| # | Shard | Cell ID | Seed (`derive_group_seed`) | `pair1_first` | Query Order | Cand Order | Visible Prompt Tok |
| ---: | --- | --- | ---: | :---: | :---: | :---: | ---: |
| 1 | `shard_0` | `phase2b1_dev_64k_t000_mid_0_q1__baseline_unhooked` | `99524272` | True | `q1, q2` | `v1, v2` | 63,874 |
| 2 | `shard_0` | `phase2b1_dev_64k_t000_mid_0_q1__mask_prose_keep_two` | `99524272` | True | `q1, q2` | `v1, v2` | 190 |
| 3 | `shard_0` | `phase2b1_dev_64k_t000_mid_0_q2__mask_prose_keep_two` | `99524272` | True | `q1, q2` | `v2, v1` | 190 |
| 4 | `shard_0` | `phase2b1_dev_64k_t000_mid_0_q2__baseline_unhooked` | `99524272` | True | `q1, q2` | `v2, v1` | 63,874 |
| 5 | `shard_0` | `phase2b1_dev_64k_t001_mid_0_q1__mask_prose_keep_two` | `57725569` | False | `q1, q2` | `v2, v1` | 183 |
| 6 | `shard_0` | `phase2b1_dev_64k_t001_mid_0_q1__baseline_unhooked` | `57725569` | False | `q1, q2` | `v2, v1` | 63,929 |
| 7 | `shard_0` | `phase2b1_dev_64k_t001_mid_0_q2__baseline_unhooked` | `57725569` | False | `q1, q2` | `v1, v2` | 63,929 |
| 8 | `shard_0` | `phase2b1_dev_64k_t001_mid_0_q2__mask_prose_keep_two` | `57725569` | False | `q1, q2` | `v1, v2` | 183 |
| 9 | `shard_1` | `phase2b1_dev_64k_t002_mid_0_q2__baseline_unhooked` | `492078089` | True | `q2, q1` | `v2, v1` | 63,918 |
| 10 | `shard_1` | `phase2b1_dev_64k_t002_mid_0_q2__mask_prose_keep_two` | `492078089` | True | `q2, q1` | `v2, v1` | 202 |
| 11 | `shard_1` | `phase2b1_dev_64k_t002_mid_0_q1__mask_prose_keep_two` | `492078089` | True | `q2, q1` | `v1, v2` | 202 |
| 12 | `shard_1` | `phase2b1_dev_64k_t002_mid_0_q1__baseline_unhooked` | `492078089` | True | `q2, q1` | `v1, v2` | 63,918 |
| 13 | `shard_1` | `phase2b1_dev_64k_t003_mid_0_q2__mask_prose_keep_two` | `1149432156` | False | `q2, q1` | `v1, v2` | 192 |
| 14 | `shard_1` | `phase2b1_dev_64k_t003_mid_0_q2__baseline_unhooked` | `1149432156` | False | `q2, q1` | `v1, v2` | 64,023 |
| 15 | `shard_1` | `phase2b1_dev_64k_t003_mid_0_q1__baseline_unhooked` | `1149432156` | False | `q2, q1` | `v2, v1` | 64,023 |
| 16 | `shard_1` | `phase2b1_dev_64k_t003_mid_0_q1__mask_prose_keep_two` | `1149432156` | False | `q2, q1` | `v2, v1` | 192 |

---

## 3. Predeclared Decision Rule & Secondary Outcomes

### 3.1 Primary Outcome

- **Primary estimand:** `masked_correct - baseline_correct` (`mask_prose_keep_two` minus `baseline_unhooked`) over all `8` paired `dev_64k` `mid_0` queries (`4` tables × `2` queries), graded offline with frozen `final_answer_correct_v1` against each item's original `mid_0` prose prompt and references.
- **Denominator discipline:** Every cap hit (`4,096` tokens), malformed output, refusal, and clarification stays in the denominator (`0` correct).
- **Reporting:** Report all 8 item pairs, all 4 table-level differences (`masked_sum - baseline_sum`), paired item wins / losses / both-correct / both-wrong, tables improved / declined / tied, and a descriptive 10,000-draw whole-table bootstrap 95% confidence interval (`seed=42`). These are development observations on four tables.

### 3.2 Predeclared Five-Outcome Diagnostic Decision Rule

Evaluated strictly in precedence order (`evaluate_phase2c1_control_decision`):

1. **`INVALID_OR_INCOMPLETE`** — Any failed provenance, dataset hash, mask, cache, parity, active-path, or schedule/coverage check; any budget stop (`stop_flag` or halt event); or an incomplete 16-cell schedule. Stop immediately and retain partial records. Any restart requires a separate dated decision and a new `run_id`.
2. **`BASELINE_INCONCLUSIVE`** — Fresh `baseline_unhooked` scores `< 7/8`. Report both arms without causal attribution.
3. **`SUBSTANTIAL_MASKING_HARM`** — Fresh baseline clears `>= 7/8`, `masked - baseline <= -4` (masked arm loses at least 4 net answers), AND `tables_declined >= 3` (at least 3 of 4 tables decline). Supports sensitivity to extreme global-attention restriction even in ordinary prose; retire the extreme mask as a general remedy.
4. **`PROSE_RETRIEVAL_PRESERVED`** — Both arms reach `>= 7/8` (`baseline >= 7` AND `masked >= 7`) with at most one paired item loss (`paired_losses <= 1`). Motivates investigating how earlier body context influences retrieval, while acknowledging it cannot separate cache representations, convolution, and sliding-window effects.
5. **`MIXED`** — Every other complete, valid outcome. Do not retune thresholds, select another seed, or launch another experiment.

**Every outcome stops for owner review.** No secondary metric can override the primary interpretation.

### 3.3 Secondary Outcomes

- Two-way candidate switching (`k=1, 2, 5, all`, recomputed offline across all `16 × 4 = 64` prefix gaps with zero tolerance vs. recorded gaps).
- Signed candidate prefix gaps (`D_k(q1) - D_k(q2)` across tables).
- Conditional suffix log probabilities (`tok[0]`, `tok[1..end]`, `tok[2..end]`, `all` for target and alternate candidates).
- Output lengths (mean / median / total), `4,096`-token cap hits, latency (generation & candidate), and peak CUDA memory.
- **Key mentions separated from answers:** Report exact case-insensitive queried-key mentions (`exact_key_mentions`) separately from frozen scorer `query_key` error labels (`scorer_query_key_labels`) and mutually exclusive error categories.
- **Manual missing-text judgments (optional):** Any manual qualitative inspection of missing-text claims must be stored separately, explicitly labeled as a manual diagnostic (`is_manual_diagnostic=true`), cite exact `item_id`/`cell_id` values, and never override the primary outcome.

---

## 4. Code, Dataset & Reference SHA256 Hashes

### 4.1 New Phase 2C-1 Control Code & Test Files

| File | SHA256 |
| --- | --- |
| `src/lfm3_lc/phase2c1_control.py` | `9f9129c163a92768ec3be96912d5b20a1645392d0706fff2c528541acc91b67a` |
| `scripts/run_retrieval_v3_phase2c1_control_pilot.py` | `513a8f47c14e86a8733f82a22126e1b4a939e996d226dc7f9edd6dfd390381a1` |
| `scripts/run_retrieval_v3_phase2c1_control_eval.py` | `82dd065c741938111c1fce98d9d24316566445d47a200e0dfb6680360d012f23` |
| `scripts/modal_phase2c1_control.py` | `b3b2eeb402e10feb7fadac2e1970e917fb29919d3046f72f6b73522e92e672f6` |
| `scripts/analyze_retrieval_v3_phase2c1_control.py` | `40551f8d3b7d0068f70c9e1bd7ceabadde40dc40fd003bc7bdb524046cc5cd34` |
| `tests/test_retrieval_v3_phase2c1_control.py` | `7d48fd996fd4362e0a698906e018fe2c0900469e9240f934df0e71da14ff2821` |

### 4.2 Unchanged Pinned Core Library & Scorer Files

| File | SHA256 |
| --- | --- |
| `src/lfm3_lc/phase2c.py` | `830f7d0468a93851de48c49024afe2878e3764ea23afe70c894b655d52032fdc` |
| `src/lfm3_lc/v3_budget.py` | `476297196ef3a464a5a75ae5b3637e92ba61f0a247f460c80ce83e5757bb65dc` |
| `src/lfm3_lc/runner.py` | `0b0635bd2105c40a5acd6d3e45044ea48a999c7d8b646d84cf08e37599b28fc1` |
| `src/lfm3_lc/final_answer_scorer.py` | `c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23` |
| `src/lfm3_lc/phase2b1.py` | `17664d6f3158d2ce0d642e2cca3b3bae41f788e758977c0ea2466d7108dcb79c` |

### 4.3 Pinned Input Datasets (Parent §4 `9/9` Hashes) & Historical Context Only

| File | SHA256 |
| --- | --- |
| `data/retrieval_v3/phase2b1/allocation_audit.json` | `062ef9eee00be568b9bc56911a0c9178db540a6b6933a05da5e77f73d6e3b1b9` |
| `data/retrieval_v3/phase2b1/timing_64k/items_manifest.jsonl` | `3a8c440424b735276191a3c035f739265465b09d677bdc7af17e04de3d259c6d` |
| `data/retrieval_v3/phase2b1/timing_64k/prompts.jsonl.gz` | `fb035984ed80852b1c4b79a168383202676232c87859d21d071f74284815b8a1` |
| `data/retrieval_v3/phase2b1/timing_64k/dataset_meta.json` | `c31d5bd05ea697db10bf0132898a1c1fa49870bb3331864d74d5240d39262ffd` |
| `data/retrieval_v3/phase2b1/dev_64k/items_manifest.jsonl` | `58d5cfb8cd31b078d4a90da512e7c88c460db69bba8f6ffc98b30d04ec5d2f72` |
| `data/retrieval_v3/phase2b1/dev_64k/prompts.jsonl.gz` | `9b4e72ca7fda591cf6bb5b0099d57d9760e32cb006df85fbbd9892f63455a8d1` |
| `data/retrieval_v3/phase2b1/dev_64k/dataset_meta.json` | `d2392882aa0acb22a172ec1c44e19565fa50d3a6ea97f73561865929f5e72af1` |
| `scripts/prepare_retrieval_v3_phase2b1.py` | `7c455cbb34bf212e42ea2fdc3ca21e7be1c55068d60aaff708ef8b1db8b90020` |
| `third_party/RULER/scripts/data/synthetic/json/PaulGrahamEssays.json` (prose source corpus) | `8d31e1b660e0f2180bcca6d238e18f77921df9d158611582b860da1762b6d3dd` |
| `results/retrieval_v3/phase2c1/analysis_summary.json` *(context only)* | `5b9125495a4f5f978db92fa6f9a29cc91fa3efe3fd53c2eda6a1ec85198a0aba` |
| `reports/retrieval_v3/phase2b1/phase2b1_items.csv` *(context only)* | `82e2757d855ee1863eb2fdbae8ed7df9c6aa25074e4afc05907f01485c44c478` |
| `protocols/retrieval_v3_phase2c1.md` *(parent, untouched)* | `405892ff77128b344c6fd6ecedfb7fc891b60ae3760d6dcce81fdd4f8dedfacb` |

---

## 5. Conditional Modal A10 Execution, Pilot & Budget Policy (Pending Fresh Owner Approval)

> Each launch requires explicit owner approval for this study. The protocol grants no spending authority.

### 5.1 Compute Topology & Locked Job Bounds

- **Separate Modal app:** `lfm3-retrieval-v3-phase2c1-control` (`scripts/modal_phase2c1_control.py`), single private NVIDIA `A10` (`cpu=2`, `memory=16384 MiB`, `max_containers=1`, `min_containers=0`, `scaledown_window=10`, `retries=0`), reusing cached `torch==2.15.0` / `transformers==5.27.1` / pinned `LiquidAI/LFM3-1.7B` image layers.
- **Sequential jobs (one container at a time, immediate teardown):**
  1. **Pilot (`timing_64k`, `seed=322000`):** hard timeout `<= 450s`.
  2. **Shard 0 (`dev_64k` tables `t000, t001`, 8 cells):** hard timeout `<= 720s`.
  3. **Shard 1 (`dev_64k` tables `t002, t003`, 8 cells):** hard timeout `<= 720s`.

### 5.2 Pilot Pass Criteria (`timing_64k` Only — Freeze Protocol After Pass)

- Non-bypass empty restriction (`masked_key_indices=[]`, `force_active_masked_path=True`) vs. unhooked on `mid_0 q1`: identical top-1 and max abs full-vocab logit diff `<= 1e-4` at prefill AND all `128` identical-prefix decode steps; candidate log-prob diff `<= 1e-4`; exact `0.0` candidate order-reversal diff in both arms; active path fired on all stages; clean hook restoration.
- Real mask (`mask_prose_keep_two`) pre-question cache integrity on `mid_0 q1`: exact `0.0` diff across all `13` conv states, `5` sliding-window KV layers, `6` global KV layers, and mixed-chunk body hidden states.
- Timed active generation + candidate scoring + `0.0` order-reversal check for both arms (`baseline_unhooked` and `mask_prose_keep_two`), verifying active-path coverage and actual costs.
- Freeze `protocols/retrieval_v3_phase2c1_control.md` with pilot receipt SHA256 before launching `shard_0`.

### 5.3 Predeclared Per-Arm Forecast, Budget Ceilings & Persistent Journal

- **Itemized proposed spend ceiling (promotional credits only — no RunPod, no top-ups, no paid overages):**
  - Historical A10 all-in rate (must be re-verified live before launch): `$0.00033672/s` (`$1.212192/hr`: `$0.000275` A10 + `2 × $0.0000131` CPU + `16 × $0.00000222` RAM).
  - Planning output lengths: `baseline_unhooked = 23.25` tok (historical Phase 2B.1 `mid_0` mean); `mask_prose_keep_two = 2,089.5` tok (historical Phase 2C-1 dense full-mask mean; masked prose length is unknown).
  - Planning active eval (16 cells): `149.47s` baseline + `653.54s` masked = `803.01s` (~13.4 min, `$0.2704`).
  - Planning 3-job total (pilot `175s` + 16 eval cells `803.01s` + `3 × 60s` startup/export/shutdown = `1,158.01s` raw; `× 1.25` contingency = `1,447.51s` ≈ 24.1 min) + `$0.06` (`3 × $0.02`) job overhead = **`$0.5474`**.
  - Worst-case 3-job timeout exposure: `(450s + 720s + 720s) × $0.00033672/s + 3 × $0.02 = $0.6364 + $0.06 = $0.6964 <= $0.75` proposed ceiling (`$0.0536` margin for any additional overhead strictly bounded inside `$0.75`).
  - Cumulative v3 ceilings (historical snapshot `2026-12-16T16:03:58Z`, to be re-verified live before launch):
    - Phase 2 cumulative ceiling: `$1.1503 + $0.75 = $1.9003 <= $2.75`
    - Overall v3 cumulative ceiling: `$1.6747 + $0.75 = $2.4247 <= $8.25`
    - Promotional balance safety reserve: `$4.00` (historical promo remaining `$17.0678`, spendable `$13.0678`; must be re-verified live including pending charges).
- **Predeclared per-arm forecast formula (`phase2c1_control_per_arm_v1`):**
  - Separate per-arm prefill, candidate, and decode rates (initialized from passing Option-A A10 pilot speeds and updated from the control pilot's measured per-arm speeds).
  - Effective length per arm: `max(planning_mean_arm, observed_mean_arm)` once observations exist within that arm.
  - Remaining projected cost: `1.25 × (remaining_active_seconds + remaining_lifecycle_seconds) × rate + n_remaining_jobs × $0.02`.
  - Gate requires: `elapsed_charges (including failed attempts & pending) + max(forecast_remaining_usd, next_job_timeout_exposure_usd)` fits strictly inside `$0.75`, Phase 2 `$2.75`, overall v3 `$8.25`, and remaining promo minus `$4.00` reserve, AND each shard's planned work (with 25% contingency) fits within `720s`.
- **Fail-closed & restart immutability:**
  - Decline to start if live pricing, pending charges, promo balance, or time bounds cannot be verified.
  - Persistent cumulative journal (`results/retrieval_v3/phase2c1_control/budget_journal.json`) binds `policy_sha256`, preserves an immutable dated billing baseline (`billing_baseline_YYYYMMDD.json`) and append-only cumulative job cost entries across restarts, and sets an irreversible `stop_flag=true` on any budget halt. A resumed launcher process cannot clear `stop_flag`, alter the forecast formula/timeouts, or drop earlier cost records.


### 5.4 Verification before and after scoring

- Use the approved launcher and the same journal throughout. A missing or failed prior attempt, unresolved billing, or changed shard requires a stop for review. Finalized job records cannot be revised. Preserve the original estimates and append billing reconciliations.
- At pilot and evaluation launch, supply the independently verified remaining promotional credit in USD using `--verified-remaining-promo-usd`. Save the dated account evidence locally. The monthly spending report measures changes in posted charges. It cannot establish credit entitlement. The launcher also checks pending costs, recorded jobs, the promotional reserve and the cumulative limits. The study cap cannot exceed $0.75.
- Freeze only after the owner authorizes execution and the unscored pilot, budget, coverage and parity checks pass. Replace the draft header above section 1 with a frozen title, UTC timestamp and a standalone line consisting of `Pilot SHA256 ` followed by the 64 lowercase hexadecimal characters of the SHA256 of the exported pilot JSON. Keep sections 1 through 5 unchanged. Preserve both files.
- The launcher verifies the 23 file pins, rechecks the pilot and validates original shard hashes before accepting output lengths. Each completed job records the SHA256 of the pilot JSON or shard summary. Assembly verifies the worker's original responses and candidate scores against these summaries. Keep both raw shard directories.
- The final analyzer requires the frozen protocol, pilot report and journal. It checks completed jobs, the dated billing baseline, final billing sync, original shard files and exact prefix gaps. Missing evidence or mismatches invalidate the run. Report pending and settled costs separately.

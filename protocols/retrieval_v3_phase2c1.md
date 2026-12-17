# Protocol — Retrieval v3 Phase 2C-1 (FROZEN — 2026-12-16)

> **STATUS: FROZEN BEFORE SCORED DEVELOPMENT INFERENCE.**
> Frozen after passing all local verification (`108/108` tests, `15/15` paired masks, `9/9` dataset hashes) AND passing the unscored Modal `A10` (`NVIDIA A10G`) Option-A 64K CUDA pilot across all four timing conditions (`0.00e+00` 6-layer probe parity, `0.00e+00` mixed-chunk/candidate/128-step-decode empty-mask parity, `0.00e+00` cache integrity, `$1.3291 <= $1.50` full-output 25%-contingency forecast). All scored Stage-1 and Stage-2 manifests are cryptographically bound to this file's SHA256.

---

## 1. Study Objective & Scope

Phase 2C-1 tests one bounded causal question on the existing four `phase2b1/dev_64k` tables (`63,874–64,023` tokens):

> After an unchanged dense body prefill in a 64K prompt (`mid_1118` and `mid_structured`), does restricting global full-attention layers (`[2, 6, 10, 14, 18, 22]`) during the question and generation (`pos >= question_start`) so that both candidate target records remain visible while distractor lines are masked improve free-answer retrieval and first-token (`k=1`) candidate switching relative to a contemporaneous unhooked baseline?

**Included:**
- **Stage 1 (`32` read-only six-layer prefills):** Layers `[2, 6, 10, 14, 18, 22]` on `mid_0`, `mid_560`, `mid_1118`, `mid_structured` (`4 tables × 2 queries`), capturing all 16 heads (declared layer summary), separate historical Layer 14 six-head summary `(15, 12, 9, 2, 5, 14)`, and `gate_proj` sigmoid outputs at `last_question_pos` and `last_prompt_pos`.
  - **Mandatory Stage-1 → Stage-2 Gate:** Immediately after Stage 1 completes, verify all `32` probe rows and run `compare_phase2c_with_phase2b1_layer14` against `results/retrieval_v3/phase2b1/probe_cuda/raw/layer14_probe.jsonl` at BOTH `last_question_pos` and `last_prompt_pos` **before launching Stage 2**. Stop on any unresolved discrepancy.
- **Stage 2 (`40` contemporaneous paired generations + `40` two-candidate prefix-gap evaluations):** Five `(condition, arm)` cells per `(table, query)`, executed as 4 per-table Modal `A10` shards (`t000..t003`, `10` cells each) and assembled into one verified run directory (`results/retrieval_v3/phase2c1/eval_modal_a10/`):
  1. `(mid_1118, baseline_unhooked)` — fresh unhooked baseline (`0` hooks)
  2. `(mid_1118, mask_all_1118)` — oracle all-6-layer complete-line mask hiding `1,118` distractor lines, keeping BOTH targets
  3. `(mid_1118, mask_558_keep_560)` — secondary nested partial mask hiding the exact `558` distractor lines absent from `mid_560`, keeping BOTH targets + `560` nested distractors
  4. `(mid_structured, baseline_unhooked)` — fresh unhooked baseline (`0` hooks)
  5. `(mid_structured, mask_all_1118)` — oracle all-6-layer complete-line mask hiding `1,118` distractor lines, keeping BOTH targets

**Explicitly Excluded / Deferred:** Layer-14-only mask, alternate-target-only control, `mask_558_keep_560` on `mid_structured`, donor activation patching, RunPod usage, paid overages, training dataset research, fine-tuning, and Phase 2C-2 implementation.

---

## 2. Locked Model, Compute, Decoding & Runtime Settings

| Parameter | Locked Value |
| --- | --- |
| Model & revision | `LiquidAI/LFM3-1.7B` (`f382538cba9c99c6706a608e91c567c7b530b751`) |
| Checkpoint fingerprint | `877972c76376710f377f06b5` |
| Compute platform & GPU | Modal single private **`A10`** (`NVIDIA A10G`, `24 GB`, `600 GB/s`), `cpu=2`, `memory=16384 MiB`, `max_containers=1`, `min_containers=0`, `scaledown_window=10`, `retries=0` |
| Verified Modal all-in rate | `$0.00033672 / sec` (`$1.212192 / hr`: `$0.000275` A10 + `2 × $0.0000131` CPU + `16 × $0.00000222` RAM) |
| Server-side hard timeouts | Pilot: `900s` (`max $0.323`); Stage 1 (`32` probes): `900s` (`max $0.323`); Stage 2 per-table shard (`10` cells): `1500s` (`max $0.525`) |
| Backend / dtype / attention | CUDA (`torch==2.15.0`, `transformers==5.27.1`) / `bfloat16` / `sdpa` |
| Global full-attention layers | `[2, 6, 10, 14, 18, 22]` (16 query heads, 4 KV heads, partial RoPE `0.5`, QK RMSNorm, per-head sigmoid `gate_proj`) |
| Prefill chunk size | `4096` (mixed final dev chunk `2,434–2,583` tokens kept intact; query tail `42/44/47` tokens on dev, `44` on timing) |
| Thinking / prefix / sampling | `enable_thinking=False`, no answer prefix, `do_sample=True`, `temperature=0.6`, `top_p=0.95`, `max_new_tokens=4096` |
| Paired seeds & ordering | Shared `derive_group_seed(base_group_id, 42)` across paired arms; manifest query & candidate order preserved; arm execution order rotated across `t000..t003` and reversed on each table's second query |
| Candidate scoring | `score_candidates_from_preserved_cache` using independent deep copies (`clone_hybrid_cache`) of each arm's preserved cache |
| Offline grading | Frozen `final_answer_scorer.py` (`final_answer_correct_v1`) + `grade_phase2b1_item_offline`; live logs strictly score-blind (`suppress_live_scores=True`) |

---

## 3. SDPA Mask Composition + Option A Decode, Cache Integrity & Replay Verification

1. **Complete-Line Token Mapping (`build_phase2c_line_mask_spec`):**
   - Covers every complete `\n`-delimited record line (`1,120` lines) via tokenizer `offset_mapping`, asserting exact contiguous disjoint union coverage over `[bos_header_end, question_start)` and zero overlap with BOS/header, BOTH target record lines, or `pos >= question_start`.
   - `mask_558_keep_560` asserts `mid_560_records ⊂ mid_1118_records`, `len(diff) == 558`, and raises `ValueError` on `mid_structured`.
   - Oracle global-attention masking does **not** recreate prose-filled background conditions (`recreates_prose_condition = False`).
2. **Global Attention Restriction (`compose_sdpa_oracle_mask` & `phase2c_query_kv_mask_context` with Option A Decode):**
   - Instruments ONLY global full-attention layers `[2, 6, 10, 14, 18, 22]` and validates contiguous absolute position alignment against `past_key_values.get_seq_length(layer_idx) + q_len`.
   - **Body-only chunks (`all(pos < start_query_pos)`):** Invoke untouched `bound_orig_fwd`.
   - **Mixed final chunk & multi-token candidates (`q_len > 1` or incoming `attention_mask is not None`):** Build a **private** 4D mask `[B, 1, Q, K]` (never mutating shared masks in place) enforcing `key_pos <= query_pos` AND excluding `blocked_key_vec` on `query_pos >= start_query_pos`, then call `bound_orig_fwd` ONCE.
   - **Option A Single-Token Decode (`q_len == 1`, `attention_mask is None`, `abs_pos >= start_query_pos`):** Preserves the exact original KV cache (calling `past_key_values.update` ONCE with unmodified `(K, V)`), selects kept keys/values via `key_states.index_select(2, keep_idx)` and `value_states.index_select(2, keep_idx)` where `keep_idx = cat([kept_body_idx, arange(start_q, k_len)])`, and passes `(query_states, k_sel, v_sel, attention_mask=None, is_causal=False)` into the model's exact `attention_interface` (FlashAttention-2). For the non-bypass empty restriction (`masked_key_indices=[]`, `force_active_masked_path=True`), `index_select` still executes over all `k_len` indices and calls the identical FlashAttention-2 kernel as `baseline_unhooked`.
   - **Unchanged Parity Thresholds:** Empty-mask parity requires `<= 1e-4` max absolute full-vocabulary logit diff and identical top-1 at final prompt position AND every one of `128` identical-prefix decode steps, `<= 1e-4` per-token candidate log-prob diff vs. baseline, and `0.0` reversed candidate-order diff.
   - All hooks restore unconditionally in `finally` (including on exceptions).
3. **Cache Integrity (`verify_phase2c_cache_integrity`):**
   - Dedicated prefix-only run ending immediately before `question_start`: `0.0` diff on all global KV, sliding-window KV, all `13` rolling convolution states, and logits.
   - Ordinary full mixed-chunk run under each real/empty mask: `0.0` diff on retained pre-question global KV `[0..question_start-1]`, retained in-window sliding-window body KV, and all pre-question body hidden outputs in the mixed chunk, plus verified single update count and exact sequence length per global layer.
4. **Six-Layer Read-Only Replay & Historical Layer-14 Join (`phase2c_six_layer_probe_context` & `compare_phase2c_with_phase2b1_layer14`):**
   - Full causal softmax normalized over **every causally visible token** before summing region masses; alternate target and non-hex values included in competing pool; peak token logits used for total/rot/nope margins; `gate_val = sigmoid(gate_proj(h))` and pre/post-gate norms saved per head.
   - Verified immediately after Stage 1 (and again during final offline analysis) against `results/retrieval_v3/phase2b1/probe_cuda/raw/layer14_probe.jsonl` (`mass_tol=1e-4`, `margin_tol=1e-3`).

---

## 4. Code, Dataset & Reference SHA256 Hashes

### Code & Frozen Core Files

| File | SHA256 |
| --- | --- |
| `src/lfm3_lc/phase2c.py` | `830f7d0468a93851de48c49024afe2878e3764ea23afe70c894b655d52032fdc` |
| `src/lfm3_lc/v3_budget.py` | `476297196ef3a464a5a75ae5b3637e92ba61f0a247f460c80ce83e5757bb65dc` |
| `scripts/modal_phase2c1.py` | `01e804988373dff383604420d0d2796f443d948a5f9205eafed107e22a227fb9` |
| `scripts/run_retrieval_v3_phase2c1_pilot.py` | `768fb68eb893ea8fd7dc64fbf4323a6e75367211048e21f82e74687d0ed53210` |
| `scripts/run_retrieval_v3_phase2c1_eval.py` | `5c28a6a8b09971fb3d26eae1d68488769f5ab0a8e70e93d07bc07136e2cff07e` |
| `scripts/analyze_retrieval_v3_phase2c1.py` | `cd2ca7feae47707cdcdaf84376f6d19ee60d2995b63ff1ee026538a80ba04de4` |
| `tests/test_retrieval_v3_phase2c.py` | `512f15081fb50fc1b4c24a4553fb1990ca2c885fc613a5c696e09dfb617b5585` |
| `src/lfm3_lc/runner.py` (untouched) | `0b0635bd2105c40a5acd6d3e45044ea48a999c7d8b646d84cf08e37599b28fc1` |
| `src/lfm3_lc/final_answer_scorer.py` (untouched) | `c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23` |
| `src/lfm3_lc/phase2b1.py` (untouched) | `17664d6f3158d2ce0d642e2cca3b3bae41f788e758977c0ea2466d7108dcb79c` |

### Input Datasets (`9/9` Phase 2B.1 Reference Hashes) & Historical Context Files

| File | SHA256 |
| --- | --- |
| `data/retrieval_v3/phase2b1/allocation_audit.json` | `062ef9eee00be568b9bc56911a0c9178db540a6b6933a05da5e77f73d6e3b1b9` |
| `data/retrieval_v3/phase2b1/timing_64k/items_manifest.jsonl` | `3a8c440424b735276191a3c035f739265465b09d677bdc7af17e04de3d259c6d` |
| `data/retrieval_v3/phase2b1/timing_64k/prompts.jsonl.gz` | `fb035984ed80852b1c4b79a168383202676232c87859d21d071f74284815b8a1` |
| `data/retrieval_v3/phase2b1/timing_64k/dataset_meta.json` | `c31d5bd05ea697db10bf0132898a1c1fa49870bb3331864d74d5240d39262ffd` |
| `data/retrieval_v3/phase2b1/dev_64k/items_manifest.jsonl` | `58d5cfb8cd31b078d4a90da512e7c88c460db69bba8f6ffc98b30d04ec5d2f72` |
| `data/retrieval_v3/phase2b1/dev_64k/prompts.jsonl.gz` | `9b4e72ca7fda591cf6bb5b0099d57d9760e32cb006df85fbbd9892f63455a8d1` |
| `data/retrieval_v3/phase2b1/dev_64k/dataset_meta.json` | `d2392882aa0acb22a172ec1c44e19565fa50d3a6ea97f73561865929f5e72af1` |
| `results/retrieval_v3/phase2b1/probe_cuda/raw/layer14_probe.jsonl` | `863ccfd3d02e77048ed36b17aee8b1b25497e1b064e4da093a03e5d4fd0fa598` |
| `reports/retrieval_v3/phase2b1/phase2b1_items.csv` | `82e2757d855ee1863eb2fdbae8ed7df9c6aa25074e4afc05907f01485c44c478` |

---

## 5. Exact Verified Paired Complete-Line Mask Hashes (`15/15` Pairs, `q1 == q2`)

**Combined Dev Mask Manifest SHA256:** `4a1346bd1bfb816da101139f5205150c544a099bb197c5298bb6e0b0fa42ffe3`

| Split / Table | Condition & Arm | Masked Lines | `mask_sha256` (`q1 == q2`) |
| --- | --- | ---: | --- |
| `dev_64k` `t000` | `mid_1118` / `mask_all_1118` | 1,118 | `bffd67b1612998fb4c819b9d3245806e2f75218fa69a9204e4a77cee676010ce` |
| `dev_64k` `t000` | `mid_1118` / `mask_558_keep_560` | 558 | `07d6f598a4d7114afcf82bf319a924920264d143fd329a5195e385b249346128` |
| `dev_64k` `t000` | `mid_structured` / `mask_all_1118` | 1,118 | `bffd67b1612998fb4c819b9d3245806e2f75218fa69a9204e4a77cee676010ce` |
| `dev_64k` `t001` | `mid_1118` / `mask_all_1118` | 1,118 | `1fdd7cc9c7e12b3043247bdb63a213259fdaec001b19be8ad3b9322bcc3403c5` |
| `dev_64k` `t001` | `mid_1118` / `mask_558_keep_560` | 558 | `e59fa05e23bebaf0b9b01d33d2ca73f3eaf4701bebe087bf9f180a55fb031801` |
| `dev_64k` `t001` | `mid_structured` / `mask_all_1118` | 1,118 | `1fdd7cc9c7e12b3043247bdb63a213259fdaec001b19be8ad3b9322bcc3403c5` |
| `dev_64k` `t002` | `mid_1118` / `mask_all_1118` | 1,118 | `2008917a2dbf71b8c03232f947a4e0e3b4ff7fef02f2790466d0849e0b5c9f85` |
| `dev_64k` `t002` | `mid_1118` / `mask_558_keep_560` | 558 | `612a822c3545cb3444ee282a9242ba14737ad40ad8bb697aa4cb4d16b6bb318f` |
| `dev_64k` `t002` | `mid_structured` / `mask_all_1118` | 1,118 | `2008917a2dbf71b8c03232f947a4e0e3b4ff7fef02f2790466d0849e0b5c9f85` |
| `dev_64k` `t003` | `mid_1118` / `mask_all_1118` | 1,118 | `9145799f580bc3a8884749c14de34dcefa354eca4167b183e8d041e7fc358706` |
| `dev_64k` `t003` | `mid_1118` / `mask_558_keep_560` | 558 | `55112182bb72e3e0257a1ac93b83fcaf6dbe7817ea451fdc30a8d7cc95d056b2` |
| `dev_64k` `t003` | `mid_structured` / `mask_all_1118` | 1,118 | `9145799f580bc3a8884749c14de34dcefa354eca4167b183e8d041e7fc358706` |
| `timing_64k` `t000` | `mid_1118` / `mask_all_1118` | 1,118 | `af024ddf1d55783c11754d0fc7c5fce4ac36cf74d0e5ef7fe013dc66c9a2309a` |
| `timing_64k` `t000` | `mid_1118` / `mask_558_keep_560` | 558 | `019e4ae93b79d193bc64fe279270b89eaf5815874e1e065c05bbf8e36b163582` |
| `timing_64k` `t000` | `mid_structured` / `mask_all_1118` | 1,118 | `af024ddf1d55783c11754d0fc7c5fce4ac36cf74d0e5ef7fe013dc66c9a2309a` |

---

## 6. Verified Option-A CUDA Pilot Receipts & Pre-Freeze Budget Forecast

- **Diagnostic Stop Receipt (Pre-Option-A):** `results/retrieval_v3/phase2c1/pilot/pilot_failure_diagnostic_20261216.json` (`ap-h9Z0XopPzwbwPHVENFEmR9`, `$0.0317` billed; caught `0.71875` FlashAttention-2 vs. Memory-Efficient decode drift; post-diagnostic baseline `$11.8377` monthly billed / `$18.1623` remaining promo credits).
- **Option-A Passing Pilot Receipt:**
  - **File & SHA256:** `results/retrieval_v3/phase2c1/pilot/cuda_pilot_report.json` (`fab9f2ff5dfb784c984c84333acc1719f262b36bf3c184d35ba8242e3e6279ae`)
  - **Modal App ID & Device:** `ap-COF7iFv6lrzpcnsyOEXXKS`, `NVIDIA A10G` (`24 GB`), `wall_seconds = 653.76s` (`subprocess = 561.04s`), `est_wall_usd = $0.2201`
  - **Live Verified Remaining Promo Balance Post-Pilot:** **`$17.9518`** (live monthly billed `$12.0482`, `$0.2105` additional billed vs. `$1.50` cap)
  - **All 4 Timing Conditions (`mid_0`, `mid_560`, `mid_1118`, `mid_structured`):**
    - 6-layer read-only replay parity: **`0.00e+00`** max abs diff, `top1 = True`, `9.02–9.86s`, `5,362.3 MiB` peak alloc / `7,830.0 MiB` peak reserved
    - Non-bypass Option-A empty-mask parity: **`pre = 0.00e+00`**, **`dec(128) = 0.00e+00`**, **`cand = 0.00e+00`**, **`rev = (0.0, 0.0)`**, `decode_key_select_calls = 128` on all 6 global layers, `cache_integrity = True` (`0.00e+00` on all 13 conv, 5 sliding, 6 global, and mixed body hidden rows)
    - Active masks (`mid_1118__mask_all_1118`, `mid_1118__mask_558_keep_560`, `mid_structured__mask_all_1118`): `cache_integrity = True` (`0.00e+00`), `rev = 0.00e+00`, `pre = 8.99s`, `dec = 32.53–33.12 tok/s`, `cand = 9.19–9.20s`, `peak_alloc = 5,473.2 MiB` / `peak_reserved = 7,830.0 MiB`
    - Unhooked baselines (`mid_1118`, `mid_structured`): `pre = 8.90s`, `dec = 33.70–33.78 tok/s`, `cand = 9.09–9.10s`, `rev = 0.00e+00`, `peak_alloc = 5,362.6 MiB`
- **Pre-Freeze Full-Output 25%-Contingency Budget Forecasts (Under `$1.50` Max Additional Cap):**
  - **Matched Phase 2B.1 Outputs (`47,410` tokens across 40 cells + 32 probes + 25% contingency + 240s export/shutdown + 60s freeze):** **`$1.3291 <= $1.50`** (`allowed = True`, headroom `$0.1709`)
  - **Extra `+4,096`-Token Cap-Hit Sensitivity (`51,506` tokens + 25% contingency):** **`$1.3815 <= $1.50`** (`allowed = True`, headroom `$0.1185`)
  - **Safety Reserve:** `$17.95` promo remaining vs. `$4.00` safety reserve (`$13.95` spendable, zero paid overages possible).

---

## 7. Predeclared Ordered Five-Outcome Decision Rule (`evaluate_phase2c1_decision`)

1. **`INVALID_OR_INCOMPLETE`:** Any failed parity check, cache check, historical Layer-14 join check, missing/corrupt row, or budget stop.
2. Evaluate `mask_all_1118` vs. contemporaneous `baseline_unhooked` separately on `mid_1118` (primary) and `mid_structured` (secondary) across three thresholds:
   - `net_gain >= +4` (`/8` free correct),
   - `tables_improved >= 3` (`/4`),
   - `k=1` two-way candidate switches `>= 3` (`/4`).
3. Assign outcome in strict order:
   - Both `mid_1118` and `mid_structured` pass all 3 → **`ORACLE_RESCUE_ON_DEV_TABLES`**
   - Exactly one passes all 3 (discordant) → **`CONDITION_SPECIFIC_ORACLE_RESCUE`**
   - Neither passes all 3, and `mid_1118` passes 1–2 of 3 → **`MIXED_ORACLE_RESULT`**
   - Neither passes all 3, and `mid_1118` passes 0 of 3 → **`NO_DEMONSTRATED_RESCUE`**

All outcomes stop for independent owner review (`stop_for_owner_review = True`, `authorizes_training_or_deployment = False`).

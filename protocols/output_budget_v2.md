# Locked Output-Budget Sensitivity Protocol — `output_budget_v2`

**Status:** **LOCKED IMMUTABLE SPECIFICATION** — written and hashed BEFORE running Modal-2 cap-selection comparisons (`todo_benchmark_validation.md` §3 & `todo_compute_plan.md` Modal-2).  
**Lock Date (UTC):** `2026-12-14`

---

## 1. Frozen Model, Scorer, & Conditions
- **Target Model:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751` (`checkpoint_fingerprint = 877972c76376710f377f06b5`)
- **Official RULER Source:** `NVIDIA/RULER` @ `db43f92ff634bbce1c33d1fb15858aec4bba509a`
- **Hardware & Runtime:** Private Modal `NVIDIA L4` (`cpu=2`, `memory=16384 MiB`, `max_containers=1`, `timeout=1800s`), `torch==2.15.0`, `transformers==5.27.1`, BF16, `sdpa`, `prefill_chunk=4096`, `enable_thinking=False`, `temperature=0.6`, `top_p=0.95`, `seed=42`.
- **Two Frozen Arms (Alternating Order by Shard):**
  - `baseline`: `--intervention-mode none`
  - `scaled`: `--intervention-mode global_logit_scale --logit-scale-c 0.10 --logit-scale-l0 8192` (global layers `[2, 6, 10, 14, 18, 22]` only; all other layers/gates/RoPE/KV/weights untouched)
- **Frozen Scorer (`final_answer_correct_v1`):** `src/lfm3_lc/final_answer_scorer.py`, `sha256 = c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23`, verified by `54/54` unit tests (`tests/test_final_answer_scorer.py`). Legacy `official_score` and `strict_completion_score` (`src/lfm3_lc/scoring.py`) remain untouched.

---

## 2. Frozen Input Manifest (`v2_cap_dev_128k`, Length `131072`)
- **Dataset Directory:** `data/validation_v2/v2_cap_dev_128k`
- **Shards Directory:** `data/validation_v2/shards_cap_dev_128k` (`10` balanced shards × `7` pairs/shard = `70` paired prompts)
- **Manifest Hashes:**
  - `items_manifest_sha256 = 89da339bcb6770ce34597edb7230a8476a05b464322ed20c62dc6f9005823c2a`
  - `prompts_gz_sha256 = 881a7b4f05bd8ee226841784951472d395520e3dece123ada04f582b80233fbc`
  - `qa_allocation_sha256 = a17372abd5b75343c56c7641d60338eda56567eaeb943945fd52af2b9b47e1e8`
- **Task Groups (Kept Separate in Summaries):**
  - **5 Difficult Tasks (`50` prompts, `10` each):** `niah_multikey_2`, `niah_multikey_3`, `cwe`, `qa_1` (5 distinct untouched SQuAD articles, 10 distinct paragraphs), `qa_2` (10 distinct untouched HotpotQA supporting-title components).
  - **2 Control Tasks (`20` prompts, `10` each):** `niah_single_1`, `niah_multivalue`.
- **Caps Compared:** `512`, `2048`, and `4096` new tokens on identical prompts and per-item sampling seeds (`post_template_input_tokens + 4096 <= 262144` verified for all 70 items).

---

## 3. Cap-View Cost Optimization Rule (Verified on Modal-1 Timing Items First)
- Before deriving `512` and `2048` views from direct `4096` generations (`140` direct generations saving ~67% of Modal L4 prefill cost), **Modal-1** compares direct `512` and direct `2048` runs against derived `512` and `2048` views from direct `4096` runs on the separate `v2_timing_128k` `shard_000` (`6` pairs = `12` generations across both arms, covering early EOS and truncation at each boundary).
- **Strict Gate:** Derived cap views are permitted ONLY if `verify_cap_view_equivalence` achieves **100% exact equality** on `generated_token_ids` prefixes, decoded `raw_generation` text, `stop_reason` / `hit_cap` flags (a prefix of length exactly equal to the cap counts as `hit_cap=True`), and all three scores (`official_score`, `strict_completion_score`, `final_answer_correct`) across BOTH arms. Otherwise direct runs are used.
- Derived views are explicitly labeled `is_derived_cap_view = True`; latency is reported strictly from direct runs; views are never treated as independent samples.

---

## 4. Predeclared Common-Cap Selection Rule
Evaluated **strictly on the 50 difficult prompts** (`niah_multikey_2`, `niah_multikey_3`, `cwe`, `qa_1`, `qa_2`; never selected to maximize candidate advantage):
- Choose the **smallest tested cap** in `{512, 2048, 4096}` where **EACH arm** (`baseline` AND `scaled`) satisfies ALL THREE conditions:
  1. At most **2 cap hits** across its 50 difficult prompts (`<= 4%` / `<= 5%`), AND
  2. Macro `strict_completion_score` (equal-weighted over the 5 difficult tasks) is within **2.0 percentage points** of its own `4096` value, AND
  3. Macro `final_answer_correct` (equal-weighted over the 5 difficult tasks) is within **2.0 percentage points** of its own `4096` value.
- If neither `512` nor `2048` satisfies all three conditions for both arms, select **`4096`** and flag any residual truncation explicitly in `reports/validation_v2/cap_selection.md`.

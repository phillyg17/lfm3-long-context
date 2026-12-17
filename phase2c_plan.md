# Phase 2C-1 | Oracle attention masking and six-layer retrieval measurements

**Neon handoff • 16 December 2026.** Use this plan for local implementation, tests and dry runs. **Stop after local verification and report readiness before renting a GPU.** Paid work requires separate owner authorization.
> **Owner Compute Amendment (16 Dec 2026):** Following RunPod balance depletion during an overnight approval pause on pod `4p5dqqxptk1eit` (prior to pilot/scoring), the owner authorized executing Phase 2C-1 on **Modal `A10`** (`24 GB`, `600 GB/s`, `2 CPU`, `16 GiB RAM`, `$0.00033672/s` = `$1.2122/hr` all-in) using existing Modal promotional credits under `v3_budget.py`'s Phase-2 ceiling (`$2.75`, `$4.00` promo safety reserve) via sharded server-side-timed jobs (`scripts/modal_phase2c1.py`, `timeout <= 1500s`, `retries=0`, `scaledown_window=10`, live billing reconciliation after every shard). All scientific scope, parity gates, cache checks, masking rules, decoding settings, full-output forecasting (`47,410` tokens), and five-outcome decision rules remain unchanged.

The experiment comprises 32 read-only prefills, 40 free generations and 40 candidate-pair evaluations. All outcomes stop for owner review. Activation patching, training data research, fine-tuning and Phase 2C-2 are deferred.

## Study objective

### Corrected Empirical Background (Phases 1 → 2B.1)

Using pinned baseline `LiquidAI/LFM3-1.7B` (`f382538cba9c99c6706a608e91c567c7b530b751`, `checkpoint_fingerprint = 877972c76376710f377f06b5`, `24` hybrid layers with `6` global `full_attention` layers `[2, 6, 10, 14, 18, 22]`, `5` sliding-window layers `W=256`, `13` gated short-conv layers, partial RoPE `0.5`, QK RMSNorm, and per-head sigmoid `gate_proj`), prior phases established (see reviewed [Phase 2B.1 report](reports/retrieval_v3/phase2b1/report.md) §§1–4):

1. **Decoding and prefixing did not resolve 32K dense-table failure (Phase 2A):** On four fresh 32K (`560`-row) tables, all four arms (sampling/greedy × empty/`Answer:`) scored `2/8` (`25.0%`), showing that shorter direct answers alone did not raise free accuracy.
2. **Competing-record contrast replicated at matched 64K length (`63,874–64,023` tokens, non-overlapping prose, crossed physical/query order; Phase 2B.1):**
   - Free-answer accuracy (`final_answer_correct_v1`) was **`8/8`** with prose surrounding the two target records at both matched distances (`mid_0` ~31.9K, `far_0` ~57.5K) versus **`0/8`** with `1,118` additional UUID records (`mid_1118`, `far_1118`; `4/4` tables improved at each depth).
   - At the middle distance, aggregate free accuracy decreased strictly across `0, 140, 280, 560, 1,118` additional UUID rows (**`8/8 → 7/8 → 5/8 → 3/8 → 0/8`**), while **two individual tables improved at an intermediate step** (`t002`: `1/2 → 2/2` at `140 → 280`; `t003`: `0/2 → 1/2` at `280 → 560`). First-token (`k=1`) two-way candidate switching fell `4/4 → 3/4 → 2/4 → 1/4 → 0/4`, whereas at `mid_560` complete-candidate preference remained `7/8` (`3/4` switches) even though unaided generation scored `3/8`.
   - The structured non-hex control (`mid_structured`, `1,118` rows preserving **both repeated sentence wording and UUID-shaped identifier form**, changing one character per distractor key and value to a non-hex letter) scored **`0/8`** (`0/4` `k=1` switches). Five of eight responses matched a non-hex distractor value in the offline diagnostic scan, and manual inspection found **two of eight** (`t002_q1`, `t002_q2`) clearly offered a matched non-hex value as the answer. Because repeated syntax and UUID-like shape are both preserved, their effects remain confounded.
3. **Observational Layer 14 measurements (Phase 2B.1, `48` middle prompts, preselected heads `15, 12, 9, 2, 5, 14`):**
   - At the final prompt token (`LP`), median requested-value attention mass fell from **`43.48%`** (`mid_0`) to **`0.0334%`** (`mid_1118`) and **`0.020%`** (`mid_structured`), while competing value pool mass rose to `36.6%–58.5%` and BOS/header mass rose from `0.0017` to `0.1346`.
   - At `mid_560`, the median strongest-competitor margin across the six preselected heads was **`+0.32`** at the last question token (`LQ`, `6/8` positive) and **`−2.21`** at `LP` (`0/8` positive), yet the model still produced `3/8` correct free answers — confirming that this Layer 14 statistic alone cannot determine retrieval success.
   - For the fixed-pair `Req−Alt` comparison at `LP`, the median total margin across the six preselected heads and eight prompts fell from `+2.99` (`mid_140`) to **`+0.38`** (`mid_1118`) and **`+0.18`** (`mid_structured`), with `4/8` positive prompt medians in each condition. These counts establish **neither chance performance nor simultaneous failure of all heads**. Reported token ranks (`target_rank_all_vals`, e.g., `797.75` and `1,164.25`) count competing **value tokens**, not distinct records. All Layer 14 measurements are observational and cannot establish where information was first lost or whether modifying attention will improve generation.

### Primary question

Phase 2C-1 asks one clean, bounded, causally interpretable question on the existing four `phase2b1/dev_64k` tables:

> **After an unchanged dense body prefill in a 64K prompt (`mid_1118` and `mid_structured`), does restricting global attention (`[2, 6, 10, 14, 18, 22]`) during the question and generation (`pos >= question_start`) so that both candidate target records remain visible while distractor lines are masked improve free-answer retrieval and first-token candidate switching relative to a contemporaneous unhooked baseline?**

Alongside this primary oracle test, Phase 2C-1 collects:
1. A **read-only six-layer observational replay** (`[2, 6, 10, 14, 18, 22]`, reporting **all 16 heads** as the declared layer summary plus the historical 6 Layer 14 heads separately, along with `gate_proj` values) across `mid_0`, `mid_560`, `mid_1118`, and `mid_structured` (`32` prefills), and
2. A **secondary nested partial-mask dose comparison** (`mask_558_keep_560`) on `mid_1118` that masks the exact `558` distractor lines absent from `mid_560`, leaving both targets and the exact `560` nested distractors visible.

### Interpretive Boundaries & Unified Decision Flow

- **What a rescue shows — and does NOT show:** Passing the primary oracle thresholds shows **only** that useful retrieval information remains accessible under this specific oracle restriction (which supplies exact record boundaries and removes most of the body). It **cannot** prove the entire KV cache is intact or pinpoint the initial layer/step of failure.
- **What a null shows — and does NOT show:** Failing to rescue under this mask can reflect query formation, attention normalization shifts, unmasked paths (conv, sliding-window attention, BOS/header, remaining target lines), generation behavior, or a failed intervention. It **cannot** prove prefill cache corruption, locate a necessary layer, or select fine-tuning.
- **Small-sample & observational limits:** Stage 1 layer and gate measurements are strictly observational. Four development tables cannot authorize training or deployment; every outcome stops for owner review.

```mermaid
flowchart TD
    S0["Phase 2B.1 Complete<br/>dev_64k 4 tables x 2 queries"] --> S1
    subgraph P2C1 ["Phase 2C-1: Reduced Scope (Proposed Ceiling: $0.90 all-in)"]
        S1["Stage 1: Read-Only 6-Layer Replay (Observational)<br/>Layers [2,6,10,14,18,22], all 16 heads + hist. 6 L14 + gate_proj<br/>mid_0, mid_560, mid_1118, mid_structured = 32 prefills"]
        S1 --> S2["Stage 2: Contemporaneous Paired Runs (40 gens + 40 cands)<br/>1) Fresh unhooked baseline: mid_1118 (8) + mid_structured (8)<br/>2) Oracle all-6-layer mask (hide 1,118 lines, keep both targets): mid_1118 (8) + mid_structured (8)<br/>3) Secondary nested partial mask (mask_558_keep_560): mid_1118 (8)"]
    end
    S2 --> V0{"1. Validity / Integrity Gate:<br/>Empty-mask parity, coverage,<br/>32/32 probes + 40/40 cells, budget OK?"}
    V0 -- "NO" --> INV["STOP: INVALID_OR_INCOMPLETE<br/>Report defect; no inference claims"]
    V0 -- "YES" --> G1{"2. Evaluate 3 Thresholds Separately on<br/>mid_1118 (Primary) & mid_structured (Secondary)<br/>vs. Fresh Baselines:<br/>net >= +4/8, >= 3/4 tables, >= 3/4 k=1 sw"}
    G1 -- "Both pass all 3" --> R1["ORACLE_RESCUE_ON_DEV_TABLES<br/>STOP FOR OWNER REVIEW"]
    G1 -- "Exactly one passes all 3<br/>(discordant)" --> R2["CONDITION_SPECIFIC_ORACLE_RESCUE<br/>STOP FOR OWNER REVIEW"]
    G1 -- "Neither passes all 3;<br/>mid_1118 passes 1-2/3" --> R3["MIXED_ORACLE_RESULT<br/>STOP FOR OWNER REVIEW"]
    G1 -- "Neither passes all 3;<br/>mid_1118 passes 0/3" --> R4["NO_DEMONSTRATED_RESCUE<br/>STOP FOR OWNER REVIEW"]
```

---

## Execution boundaries

- **Local work costs $0 in cloud spend.** Build only the Phase 2C-1 files and run the local verification checklist below. Send the owner the test results, manifest counts, mask hashes, projected costs and any unresolved issues. Wait for explicit rental authorization.
- **Conditional CUDA work.** If approved, use one RTX PRO 4500. Arm the detached watchdog against actual billed uptime, run the unscored pilot, and apply the cost gate below. Freeze the protocol only after pilot validation and before any scored development run. Stop and export on any failed gate. No Modal usage, automatic second rental, shorter generation cap or reduced schedule.
- **Preserve prior work.** Leave the historical protocols, raw logs, datasets, model weights, `runner.py`, `final_answer_scorer.py`, `v2_confirm`, `v2_transfer`, confirmation seeds `320200–320299` and Phase 3 seeds `330000+` untouched.
- **Scope exclusions.** Omit the Layer 14-only mask, alternate-target-only control, and donor patches. Both candidate rows must remain visible under both queries. The partial mask applies exclusively to `mid_1118`.

## Implementation

Use dedicated Phase 2C-1 modules, scripts, tests and new output directories under `results/retrieval_v3/phase2c1/` and `reports/retrieval_v3/phase2c1/`.

### Masking, replay and decision logic

#### `src/lfm3_lc/phase2c.py`

1. **Complete-Line Token Mapping & Nested Mask Construction (`build_phase2c_line_mask_spec`)**
   - Extend the [Phase 2B.1 layout](src/lfm3_lc/phase2b1.py#L420) using tokenizer `offset_mapping` to cover each entire record sentence, including the period and terminating newline.
     - Every line span `[line_lo, line_hi)` covers the full sentence plus its separating `\n`, with zero overlap across lines and exact contiguous union coverage of `[body_tok_start, question_start)` on `mid_1118` and `mid_structured`.
     - Asserts **zero masked tokens** intersect:
       1. `bos_header_span` (`[0, body_tok_start)`),
       2. **BOTH** target record lines (`requested_record_index` AND `alternate_record_index`),
       3. Any query or assistant-template token (`pos >= question_start`).
     - **`mask_all_1118`:** masks the exact `1,118` non-target distractor lines (`1,120 − 2 = 1,118`), keeping both targets visible under both `q1` and `q2`.
     - **`mask_558_keep_560`:** loads the same table's `mid_560` prompt, parses its exact `562` `(key, value)` record pairs, asserts `mid_560_records ⊂ mid_1118_records` and `len(mid_1118_records - mid_560_records) == 558`, and masks strictly those `558` distractor lines (leaving both targets and the exact `560` nested distractors visible).
     - Compute `mask_sha256` over a canonical serialization of sorted masked token indices. Require identical masks across `q1` and `q2` within each table, condition and arm. Verify exactly the two protected target lines remain under the full restriction.
     - Explicitly documents in metadata and outputs that restricting visibility in global attention does **not** recreate the prose-filled background (`mid_0` / `mid_560`).

2. **Global attention restriction (`phase2c_query_kv_mask_context`)**

   Use the model’s existing [SDPA attention implementation](models/LFM3-1.7B/modeling_lfm3.py#L213-L273). Apply a per-layer change to the attention mask before the existing forward call. The model handles projections, partial RoPE, 16 query heads grouped over four KV heads, cache updates, sigmoid gates and the output projection. Preserve the original dtype, chunk and head shapes. Avoid hand-written attention arithmetic. A local synthetic BF16 test found a maximum attention-output difference of 0.000488 with separate matrix multiplications and 0.0 with SDPA mask composition. CUDA parity still needs verification.

   - Instrument only full-attention layers `[2, 6, 10, 14, 18, 22]` or the actual full-attention indices on a tiny fixture. Bind each wrapper to its own layer. Call the original forward exactly once per layer invocation. Avoid any separate cache update. Restore all hooks and instance attributes in `finally`, including on exceptions, and verify the expected layers and affected query rows fired.
   - Determine absolute query positions from verified cache positions or position IDs. For contiguous, unpadded dynamic caches, the prior length for **that layer** plus the query offsets is also valid. Check alignment against the effective key length. Reject unsupported layouts. Body-only chunks use the untouched forward.
   - At 4,096 tokens per chunk, development chunk 16 contains 2,434–2,583 positions. Keep it intact. Only the last 42, 44 or 47 rows satisfy `query_position >= question_start` (44 for timing). Apply the same rule to all multi-token candidate and single-token generation steps. The body in the mixed chunk must retain ordinary attention.
   - Compose the original visibility with two conditions. Every key must obey `key_position <= query_position`. For rows at or after the question boundary, additionally exclude the fixed body indices in the oracle mask. Keep all originally permitted query, generated and target tokens. Preserve existing padding restrictions and bias values. The new mask must never re-enable a forbidden position.
   - Build a private mask with a broadcast head axis, ordinarily `[batch, 1, query_len, key_len]`. For a boolean visibility mask, intersect the allowed sets (`True` means visible under SDPA). For additive masks, preserve all permitted entries and fill blocked positions with negative infinity. For an absent mask, construct explicit causal visibility from absolute positions, including the cached prefix. Ensure the SDPA call uses the resulting explicit mask without a second, differently aligned causal mask. Never modify a shared mask in place or allocate a full prompt-by-prompt attention matrix.
   - **Empty-mask parity uses the same code path.** For the empty restriction run exactly the same eligibility, composition, masking and SDPA logic with an all-false blocked-key vector. Record evidence that the path ran on the mixed chunk, both candidate continuations and decode. The unhooked baseline remains a separate arm. On parity failure stop, preserve the diagnostics and report the discrepancy. Do not relax tolerance, switch kernels or silently bypass this check.

   **Cache checks.** In dedicated matched runs ending immediately before `question_start`, compare the pre-question KV and rolling convolution states bit for bit against baseline. Separately run the normal mixed chunk under each real mask. Compare pre-question outputs and retained KV entries at matching absolute body positions against the baseline, requiring zero difference. Check rolling/sliding state only where history is still available. After the question, new states may legitimately diverge. Record update counts and sequence lengths for each affected layer.

3. **Read-only six-layer replay (`phase2c_six_layer_probe_context`)**

   Capture only `last_question_pos` and `last_prompt_pos` on all six global layers. For each head normalize the softmax over **every causally visible token** at that position. Include header, prose, question, template and record tokens in the denominator where visible. Sum probabilities over the named regions only after normalization. Use peak token logits for margins. Include the alternate target and all non-hex values in the competing pool.

   - Save `gate_val = sigmoid(gate_proj(h))`, pre/post-gate norms, masses for BOS/header, final question, query key, requested key and value, alternate value and competing values. Save requested-minus-alternate and requested-minus-strongest-competitor total, rotated and unrotated margins, target token rank, winning competitor record index and hex validity. Use identical peak positions across components.
   - Report the median across all 16 heads per prompt, then the median across prompts per condition. Separately summarize Layer 14 heads `15, 12, 9, 2, 5, 14` with the same aggregation. Keep raw per-head values and report counts of positive prompt medians.
   - After export, match all 32 replay prompts to the [Phase 2B.1 raw replay](results/retrieval_v3/phase2b1/probe_cuda/raw/layer14_probe.jsonl) by item ID, prompt hash and position. Independently recompute the six-head summaries from both runs. Compare shared per-head fields at stored precision, log deltas and investigate any mismatch before interpreting results. Missing coverage or unresolved parity failures invalidate the run.

4. **Predeclared Phase 2C-1 Decision Evaluator (`evaluate_phase2c1_decision`)**
   - Implements the exact ordered decision rule (identical across plan, analyzer, and report):
     1. Return `INVALID_OR_INCOMPLETE` on any parity, coverage, missing-cell, or budget failure.
     2. Evaluate `mask_all_1118` vs. contemporaneous unhooked baseline on **`mid_1118` ONLY**:
        - `net_gain >= 4` (`/8` free correct), AND
        - `tables_improved >= 3` (`/4`), AND
        - `k1_switches >= 3` (`/4`).
     3. Evaluate the exact same three criteria separately on **`mid_structured` vs. contemporaneous `mid_structured` baseline**:
        - Both `mid_1118` (primary) and `mid_structured` pass all 3 criteria → `ORACLE_RESCUE_ON_DEV_TABLES`.
        - One condition passes all 3 criteria and the other does not (discordant across `mid_1118` vs. `mid_structured`) → `CONDITION_SPECIFIC_ORACLE_RESCUE` (explicitly reporting which condition passed and which failed).
        - Neither passes all 3 criteria, and `mid_1118` passes 1–2 of 3 primary criteria → `MIXED_ORACLE_RESULT`.
        - Neither passes all 3 criteria, and `mid_1118` passes 0 of 3 primary criteria → `NO_DEMONSTRATED_RESCUE`.

---

### CUDA pilot, evaluation and analysis

#### `scripts/run_retrieval_v3_phase2c1_pilot.py` (after rental authorization only)

Verify all nine Phase 2B.1 input hashes and the checkpoint fingerprint `877972c76376710f377f06b5` on the pod. Use only unscored `timing_64k`, query `q1`, for pilot inference. Do not inspect development scores.

| Timing condition | Read-only replay | Unhooked and empty-mask checks | Real masks to time |
| --- | --- | --- | --- |
| `mid_0` | Yes | Yes | None |
| `mid_560` | Yes | Yes | None. Also supplies the nested UUID set |
| `mid_1118` | Yes | Yes | `mask_all_1118`, `mask_558_keep_560` |
| `mid_structured` | Yes | Yes | `mask_all_1118` only |

1. Verify six-layer read-only replay against unhooked prefill. Require maximum absolute full-vocabulary logit difference ≤ 1e−4, identical top-1 and clean hook teardown.
2. Run the empty restriction through the mixed chunk, multi-token candidate scoring and 128 measured decode steps. Feed identical token prefixes at each step on both paths, using a fixed unscored continuation if needed. Compare full-vocabulary logits at the final prompt position and every tested decode step. Require maximum absolute difference ≤ 1e−4 and identical top-1. Require per-token candidate log-probability differences ≤ 1e−4 versus baseline and exactly zero change when reversing candidate order within each path. Give each candidate its own copy of the preserved cache.
3. Run the real masks listed above. Verify exact line coverage, causal visibility, per-layer hook counts, cache checks at the specified boundaries and teardown. Check candidate-order invariance with masks active. A real restriction can change logits. Compare against the baseline for parity only where equality is expected.
4. Measure synchronized wall times for six-layer replay, generation prefill, decode per token and complete candidate pair including any separate prefill and cache copies. Measure peak allocated and reserved CUDA MiB by condition and arm. Record the exact runtime, device, dtypes, intervention settings, software versions and input hashes.
5. Apply the live budget calculation below. Any failed pilot check or budget gate stops the run before scoring. Export the pilot and terminate within the ceiling.

#### `scripts/run_retrieval_v3_phase2c1_eval.py`
- Support `--dry-run`, exclusive writes, verified `--resume`, score-blind operational logs (`suppress_live_scores=True`), the frozen protocol binding and live budget checks. Key every evaluation by `(item_id, arm)` so the fresh baseline and masked rows cannot overwrite each other.
- Use BF16 SDPA, 4,096-token prefill chunks, thinking off, temperature 0.6, top-p 0.95, no answer prefix and `max_new_tokens=4096`. Preserve manifest query order and candidate order. Share `derive_group_seed(base_group_id, 42)` across paired arms. Reset cache and RNG per request. Score candidates on independent copies of the matching arm’s preserved cache. Execute each stage in table order `t000..t003`.
  - **Stage 1 (`raw/six_layer_probe.jsonl`, `32` prefills):** `mid_0`, `mid_560`, `mid_1118`, `mid_structured` × 4 tables × 2 queries.
  - **Stage 2 (`raw/responses.jsonl` & `raw/candidate_scores.jsonl`, `40` generations + `40` candidate pairs):** Per table, runs the 5 paired cells for both queries (`10` items/table):
    1. `(mid_1118, baseline_unhooked)` — fresh unhooked baseline (`0` hooks)
    2. `(mid_1118, mask_all_1118)` — oracle all-6-layer mask keeping both targets
    3. `(mid_1118, mask_558_keep_560)` — secondary nested partial mask keeping both targets + 560 nested distractors
    4. `(mid_structured, baseline_unhooked)` — fresh unhooked baseline (`0` hooks)
    5. `(mid_structured, mask_all_1118)` — oracle all-6-layer mask keeping both targets
  - Counterbalances arm execution order across the 4 tables (rotating arm order across `t000..t003`, reversing on each table's second query) and logs exact `arm`, `mask_sha256`, `n_masked_tokens`, `n_masked_lines`, peak CUDA allocated/reserved MiB, output tokens, and wall time on every row.

#### `scripts/analyze_retrieval_v3_phase2c1.py`
- Verify protocol and input hashes, binding integrity and score-blind logs. Require exactly 32 unique probe prompts, 40 unique `(item_id, arm)` generation rows and 40 matching candidate-pair rows. Verify paired mask hashes within each table, condition and arm. Check the historical Layer 14 comparison before assigning a valid outcome.
- Grades all `40` continuations offline via untouched frozen `final_answer_scorer.py` (`final_answer_correct_v1`) + `grade_phase2b1_item_offline`.
- Computes paired contrasts with 10,000 whole-table bootstrap draws (seed 42):
  - **Primary:** `(mid_1118, mask_all_1118) − (mid_1118, baseline_unhooked)`
  - **Secondary (structured):** `(mid_structured, mask_all_1118) − (mid_structured, baseline_unhooked)`
  - **Secondary (dose):** `(mid_1118, mask_558_keep_560) − (mid_1118, baseline_unhooked)` and `(mid_1118, mask_all_1118) − (mid_1118, mask_558_keep_560)`
  - Reports every paired win, loss, tie, cap hit, multi-prefix switching (`k=1, 2, 5, all`), `D_k(q1) − D_k(q2)`, and Phase 2B.1 historical `0/8` as context only.
- Summarizes Stage 1 across all `6` global layers (`[2, 6, 10, 14, 18, 22]`) using **all 16 heads** as the declared layer summary + `gate_proj` + separate reporting of the historical 6 Layer 14 heads `(15, 12, 9, 2, 5, 14)`.
- Applies `evaluate_phase2c1_decision`, writes `phase2c1_items.csv`, `phase2c1_tables.csv`, `phase2c1_six_layers.csv`, `analysis_summary.json`, and a 4-panel figure `reports/retrieval_v3/phase2c1/figures/phase2c1_oracle_and_six_layers.png`.

---

### Local tests and protocol freeze

#### `tests/test_retrieval_v3_phase2c.py`

Use saved inputs for tokenizer tests and a real tiny `Lfm3ForCausalLM` with convolution, sliding attention, full attention, partial RoPE 0.5, grouped-query attention and sigmoid gates for model tests. Include a multi-global-layer fixture to catch wrapper binding or shared-mask errors.

1. **Line coverage.** Check both queries on development and timing. Verify 12 development and 3 timing query-pair mask comparisons, full-line coverage through each newline, zero overlap with protected tokens, matching mask hashes and exactly 558 removed UUID rows for the partial arm. Reject a partial-mask request on `mid_structured`.
2. **Mixed chunk and empty restriction.** Exercise absent, boolean and additive masks, including existing blocked positions. Confirm original masks are unchanged, grouped heads are handled correctly and the empty restriction executes the same path as a real mask. Apply the pilot parity thresholds on a tiny model. Test absolute alignment with cached multi-token queries and single-token decode.
3. **Cache integrity.** Run the matched prefix-only and ordinary mixed-chunk checks separately. Verify convolution equality at the question boundary, unchanged body outputs and retained body KV entries under real masks, and exactly one cache update per affected layer per call.
4. **Candidate and generation behavior.** Verify both candidate orders with independent cache copies, repeat decode with identical prefixes, and compare the tiny fixture against an independently computed causal visibility matrix. Require zero attention probability on masked tokens in the reference and verify output agreement with the reference. Changing a future token must leave earlier logits unchanged.
5. **Replay.** Use a synthetic case where prose/header tokens carry nonzero probability to detect a record-only denominator. Verify per-head gate capture, non-hex competitor inclusion, historical Layer 14 joins, hook counts, parity and restoration after both normal completion and an exception.
6. **Runner and decisions.** Test all five decision labels, both directions of discordance, missing/duplicate cells, stale bindings, scoring blindness, resume behavior and budget cutoffs. Include a regression test where using 128 tokens for the output forecast would wrongly approve the rental schedule.

#### `protocols/retrieval_v3_phase2c1.md`

Prepare the draft locally. Freeze only after a successful authorized CUDA pilot and budget check, before any scored development inference. Lock the SDPA mask implementation, cache comparisons, replay normalization and verification, original decoding settings, all code and input hashes, schedule and arm definitions, exact masks and hashes, pilot receipts, budget calculation, watchdog receipt and five-outcome decision rule. Bind all run manifests to the frozen protocol hash.

---

## Cost and time limits

The historical RTX PRO 4500 rate of $0.73/hour buys about 74 minutes for $0.90. Use the actual all-in rate including disk and actual billed uptime for every decision.

| Planning estimate | Time | Estimated cost at historical rate |
| --- | ---: | ---: |
| 32 single-layer replay proxies, 40 generations and 40 candidate pairs | 30.7 min | $0.37 |
| Same proxy plus 25% contingency and four minutes for export and shutdown | 42.4 min | $0.52 |
| Indicative total including setup, pilot, freeze and extra instrumentation | 45–60 min | $0.55–$0.73 |

The first two rows exclude setup, pilot, protocol freeze and additional six-layer or masking overhead. The last row is a rough planning range. Use pilot measurements for the decision.

**Forecast the full outputs.** The 128-step pilot measures throughput. The [Phase 2B.1 item data](reports/retrieval_v3/phase2b1/phase2b1_items.csv) give mean output lengths of 1,249.75 tokens for `mid_1118` and 1,088.5 for `mid_structured`, including one 4,096-token cap hit in each group of eight. Use the saved output length for each matched prompt as the planning proxy for each arm, or a documented more conservative scenario. The full 24 UUID-dense and 16 structured cells project to 47,410 output tokens. Keep the 4,096-token cap per generation. Record a sensitivity case with an additional cap hit and update the projection if observed outputs run longer.

**Check the budget before freezing, immediately before scoring and before each table.**

1. Sum measured replay time for each remaining probe. For each remaining arm and prompt, add its measured generation prefill, projected output tokens times measured decode seconds per token, and complete candidate-pair time. Use matched pilot measurements and include any other remaining work such as protocol freeze or transfer. Avoid double-counting completed work.
2. Compute `projected_total_usd = billed_usd_so_far + rate_usd_per_hour × (1.25 × remaining_seconds + 180 + 60) / 3600`. Include setup and pilot in billed time. If the rate or uptime cannot be verified, stop safely. Keep 180 seconds for export and 60 seconds for shutdown.
3. Require the entire remaining schedule to fit under the authorized limit, at most $0.90. Maintain an independent watchdog and check remaining wall time during long generations. If the schedule no longer fits, stop, export partial evidence and terminate. Mark any partial run `INVALID_OR_INCOMPLETE`. Never drop cells or shorten outputs to declare completion.

---

## Deferred Work (Explicitly Excluded from Phase 2C-1)

1. **Conditional Phase 2C-2 (Deployable Label-Free Inference Screen — Deferred):**
   No Phase 2C-2 scripts, datasets, or interventions will be implemented until Phase 2C-1 finishes and passes owner review. Before any future Phase 2C-2 rental, a separate plan and frozen protocol must specify:
   - A strictly **input-token-only** deployable trigger (with an automated test proving removing all dataset annotations leaves behavior bit-identical);
   - Exact non-UUID control grader, primary comparison, tie-break rule, allowed control regression counts, and latency denominator;
   - Separate benchmarking of prefill, decode/token, end-to-end latency, and peak CUDA memory (recognizing neither full SDPA speed nor zero overfitting is guaranteed);
   - Explicit recognition that four fresh unseen tables (`seeds 323100–323103`) constitute a **screen only**, reserving confirmation seeds (`320200–320299`) for a separately frozen winner and stopping for review if none qualifies.
2. **Activation Patching (Deferred):** If ever revisited in a separate later diagnostic, must replace the invalid irrelevant-body control with a same-position identity sham and an alternate-query same-table donor using a prespecified key-alignment rule, measuring whether outputs follow the donor and treating it strictly as an oracle diagnostic.
3. **Training Dataset Research & Phase 3 Fine-Tuning (Deferred):** No online dataset search or training work is included in Phase 2C-1.

---

## Verification Plan

### Automated Tests (`$0` Cloud, Before Any Rental)
1. Run the new Phase 2C hermetic unit test suite verbosely:
   ```sh
   cd "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context" && .venv/bin/python -m unittest -v tests/test_retrieval_v3_phase2c.py
   ```
2. Run the full repository unit test suite (`0` skips, `0` failures):
   ```sh
   cd "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context" && .venv/bin/python -m unittest discover -s tests -q
   ```
3. Run `--dry-run` on `scripts/run_retrieval_v3_phase2c1_eval.py`. Confirm all nine dataset hashes, all 15 paired mask checks across development and timing, exact schedule order and binding hash. Run a synthetic end-to-end analysis in a temporary directory and visually inspect the four-panel figure.
4. **Stop here for owner review.** Report local verification, including test totals, dry-run counts, budget assumptions and any issues. Do not rent a GPU or run scored inference during this step.

### After separate rental authorization

1. Verify the watchdog, run the unscored CUDA pilot, check the cost forecast and freeze the protocol in that order. Run the full schedule only if all gates pass.
2. Export and verify raw hashes and expected IDs locally for `six_layer_probe.jsonl`, `responses.jsonl` and `candidate_scores.jsonl`. Terminate within the deadline, verify termination with the provider and retain the receipt. If export or verification fails, record the gap and prioritize shutdown.
3. Regrade the 40 original continuations with the frozen scorer. Independently recompute all 160 candidate gaps, switches, paired contrasts and 32 × 6 layer summaries from the raw files. Verify both positions for all 32 historical Layer 14 matches. Check the hashes, inspect the final figure and reconcile costs.
4. Write `reports/retrieval_v3/phase2c1/report.md` and update `STATUS.md` with the decision, per-condition results, limitations, omissions and spend. Stop for owner review regardless of outcome.

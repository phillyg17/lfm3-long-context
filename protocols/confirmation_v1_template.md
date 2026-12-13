# Locked Confirmation Protocol — `confirmation_v1` (**DRAFT TEMPLATE — LOCK ONLY AFTER GATE E**)

> **STATUS:** DRAFT TEMPLATE prepared locally before Phase 4–5 dev runs. Fill in `[FILL_AT_GATE_E]` fields immediately after Gate E selection, save as immutable `protocols/confirmation_v1.md`, commit + hash (`shasum -a 256 protocols/confirmation_v1.md`), and NEVER modify after viewing any `confirm` output (`todo.md` §10).

## 1. Study Identities (Frozen Before Opening Holdout)
- **Model:** `LiquidAI/LFM3-1.7B` (`checkpoint_fingerprint = 877972c76376710f377f06b5`)
- **Primary Backend / Precision:** PyTorch CUDA BF16 (`sdpa`, Triton `lfm3_conv_active=True`, `prefill_chunk_size=4096`) on matched RunPod GPU hardware (record exact GPU model & git HEAD SHA at lock time)
- **Reference (`baseline`):** `intervention_mode=none`, `enable_thinking=False`, `temperature=0.6`, `top_p=0.95`, `seed=42` (seed-conditional single-seed confirmation; stochastic multi-seed robustness explicitly marked untested)
- **Selected Candidate (`winner`):** `[FILL_AT_GATE_E: global_logit_scale with c = {0.05 | 0.10 | 0.20}, L0 = 8192, max_scale = 1.5, global layers [2, 6, 10, 14, 18, 22] ONLY — OR no_change if negative result]`
- **Gate E Selection Rationale:** `[FILL_AT_GATE_E: exact Phase 5 dev sweep summary & paired delta]`

## 2. Primary Confirmation Endpoint (`confirm` partition, strictly disjoint from `pilot`/`dev`)
- **Primary Context Length:** `[FILL_AT_GATE_E: 65536 and/or 131072]`
- **Primary Task Subset:** Dense-interference & long-context failing RULER tasks identified in Gate B (`niah_multikey_2`, `niah_multikey_3`, `cwe`, `qa_1`, `qa_2`) — `n = [FILL_AT_GATE_E: e.g., 20]` untouched `confirm` items per task (`PARTITION_SEED_BASE["confirm"] = 50000`, `qa_pre_samples = 400`, zero overlap with `dev`)
- **Primary Metric:** Equal-weighted macro Official RULER score across the 5 target tasks (`official_score`), with `strict_completion_score` reported separately
- **Primary Inference Method:** Paired, task-stratified bootstrap 95% CI (`n_boot = 10,000`, `seed = 42`) on candidate − baseline difference; single primary contrast (no extra multiplicity adjustment on the primary macro contrast; per-task CIs labeled exploratory)
- **Smallest Useful Gain:** `+3.0 pp` macro Official RULER improvement with 95% paired CI lower bound `> 0.0 pp`
- **Stopping Rule:** Run the exact locked count (`5 × n`) without interim peeking or significance-driven stopping; retry policy = max 1 retry for infrastructure OOM/crash, zero silent drops

## 3. Untouched Transfer Endpoints (Locked Together, Never Tuned On)
1. **Unseen-Template Dense-KV Transfer (`confirm_transfer_record_16k_64k`):** `10` disjoint `confirm` groups × `density in {0, 100}` at `64K` (`ARCHIVE_ENTRY | key=... | payload=... | status=verified`, `items_manifest_sha256 = 350009b9dbc1b3b8b2cdcfc04f4e44e1d7de2f93d329f95c81476a8513b78709`), cluster-bootstrapped over semantic `group_id`
2. **Long-Context Multi-Turn Agent Tool-History Transfer (`long_agent_tool_history`, `confirm`):** `30` untouched multi-turn agent histories (`~16.9K` tokens `> L0=8192`), exact executable `<tool_call>` schema + argument match, paired Tango (1998) score CI

## 4. Capability Preservation Guards & Non-Inferiority Criteria
- **Substantive Acceptable-Loss Margin (preselected on practical grounds):** **`2.0 pp` (`-0.02`)**, using **one-sided 95% Tango (1998) paired score lower bound** (`lower_bound > -0.02`), which handles sparse and zero discordance (`b=c=0`) cleanly without zero-width Wald collapse
- **Conjunction Rule:** Deployment claim of "general capability preservation" requires BOTH guards below to pass (intersection-union decision; no Bonferroni needed for conjunction). If an affordable sample cannot rule out `-2.0 pp`, report preservation as **inconclusive/descriptive**, never "confirmed preserved":
  1. **Official IFEval Strict Prompt-Level (`google/IFEval`, `n=541` or budgeted subset):** note that for `global_logit_scale` (`L0=8192`), all short prompts (`<8192` tokens) satisfy `s_t = 1.0` identically; verified empirically on paired runs (`b=0, c=0` at `n=541` yields Tango one-sided 95% lower bound `-0.50 pp > -2.0 pp`)
  2. **Short Executable Native Tool-Call Subset (`short_tool_preservation`, `n=60`):** explicitly labeled a custom executable tool subset (NOT full BFCL); verified identically on short context + paired with `long_agent_tool_history` (`>8192` tokens) for non-vacuous long-context tool-call preservation

## 5. Resource & Overhead Measurement
- Matched hardware, dtype, `prefill_chunk=4096`, and cache policy; hooks out of baseline timed runs; 3 alternating/counterbalanced timing repetitions on a fixed 5-item `64K` subset (`baseline` vs `winner`) reporting raw variation in prefill latency, decode tok/s, and CUDA peak allocated/reserved VRAM.

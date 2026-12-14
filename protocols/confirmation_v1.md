# Locked Confirmation Protocol — `confirmation_v1`

**Status:** **LOCKED IMMUTABLE SPECIFICATION** — written and committed BEFORE generating or inspecting any `confirm` RULER split or running any `confirm` inference (`todo.md` §4 & §10).  
**Lock Date (UTC):** `2026-12-14`  
**Pre-Lock Code Commit:** `fe13eb7` (Phase 5 dev sweep complete, `41/41` unit tests passing)

---

## 1. Frozen Study Identities
- **Target Model:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751` (`checkpoint_fingerprint = 877972c76376710f377f06b5`)
- **Official RULER Source:** `NVIDIA/RULER` @ `db43f92ff634bbce1c33d1fb15858aec4bba509a`
- **Primary Backend / Precision (Long-Context Primary & Transfer):** PyTorch CUDA BF16 (`sdpa`, Triton `lfm3_conv_active=True`, `prefill_chunk_size = 4096`) on matched RunPod RTX PRO 4500 Blackwell hardware (exact GPU/runtime recorded in each `run_manifest.json`)
- **Reference (`baseline`):** `intervention_mode = none`, `enable_thinking = False`, `max_new_tokens = 512` (RULER), `temperature = 0.6`, `top_p = 0.95`, `seed = 42` (single fixed decoding seed — seed-conditional confirmation; multi-seed stochastic variance explicitly labeled untested)
- **Locked Candidate (`c = 0.10`):** `intervention_mode = global_logit_scale`, `c = 0.10`, `L0 = 8192`, `max_scale = 1.5`, applied strictly on the 6 global attention layers `[2, 6, 10, 14, 18, 22]` AFTER QK-norm and partial RoPE and BEFORE softmax, leaving all 13 conv layers, 5 sliding-window layers, KV contents, RoPE frequencies, and sigmoid head-output gates untouched.
- **Gate E Selection Rationale (from `dev` sweeps `p5_64k_paired_sweep_v1.json` & `p5_128k_paired_sweep_v1.json`):** Across `c in {0, 0.05, 0.10, 0.20}` (`5 tasks × 10 = 50` dev items per length), `c = 0.10` achieved the highest combined macro Official RULER gain (`+8.70 pp`), strictly positive 95% paired bootstrap CIs at **both** `64K` (`+9.00 pp`, 95% CI `[+0.60, +17.80]`) and `128K` (`+8.40 pp`, 95% CI `[+2.20, +16.20]`), zero official task regressions at either length, and zero prefill latency (`-0.10%`) or VRAM (`0.0 MB`) overhead.

---

## 2. Primary Confirmation Endpoints (`confirm` Partition — Strictly Disjoint from `pilot`/`dev`)
- **Split Isolation:** Official RULER `confirm` partition uses `PARTITION_SEED_BASE["confirm"] = 50_000` (vs. `dev = 20_000`, `pilot = 10_000`) and disjoint QA offsets `qa_pre_samples = 400` (vs. `dev = 100`, `pilot = 0`).
- **Target Task Subset (5 failing long-context RULER tasks isolated in Gate B):** `niah_multikey_2`, `niah_multikey_3`, `cwe`, `qa_1`, `qa_2`.
- **Sample Size & Dev-Derived Power Plan:** `n = 20` untouched `confirm` items per task = **`100` paired items at `64K`** and **`100` paired items at `128K`**. From dev (`n = 50`, `SE = 3.8–4.5 pp`), doubling to `n = 100` reduces paired SE to `~2.7–3.2 pp` (95% CI half-width `~±5.5–6.2 pp`), giving `>80%` power for an `~+8–9 pp` macro effect.
- **Two Predeclared Primary Hypotheses (Holm-Bonferroni Adjusted across `m = 2` lengths):**
  - **H1 (`64K` Primary):** Equal-weighted macro Official RULER score (`official_score`) on `confirm_64k_primary` (`100` paired items).
  - **H2 (`128K` Primary):** Equal-weighted macro Official RULER score (`official_score`) on `confirm_128k_primary` (`100` paired items).
- **Secondary Transparency Endpoint (Never Substituted for Primary):** Macro `strict_completion_score` reported alongside `official_score`, plus per-task descriptive deltas (explicitly labeled exploratory, not simultaneous coverage).
- **Inference & Decision Rule:** Paired, task-stratified bootstrap (`n_boot = 10,000`, `seed = 42`). **Smallest useful gain:** `+3.0 pp` macro Official RULER with two-sided 95% paired CI strictly `> 0.0 pp` (and Holm-Bonferroni adjusted two-sided bootstrap/paired p-value `< 0.05` across `{H1, H2}`).
- **Stopping & Retry Policy:** Complete the exact locked `100` items at `64K` and `100` items at `128K` without interim peeking or significance-driven stopping. Max 1 retry on infrastructure crash/OOM; zero silent drops.

---

## 3. Untouched Transfer Endpoints (Locked With Primary; Never Tuned On)
1. **Transfer A — Unseen-Template Dense-KV Record Lookup (`data/probes/confirm_transfer_record_16k_64k`):**
   - Pre-generated untouched `confirm` split (`items_manifest_sha256 = 350009b9dbc1b3b8b2cdcfc04f4e44e1d7de2f93d329f95c81476a8513b78709`, verified zero overlap with all `dev` probes), `10` semantic groups × `{16K, 64K}` × `{0%, 100%}` density + short/missing controls (`60` items), new `ARCHIVE_ENTRY | key=... | payload=... | status=verified` template.
   - Metric: `primary_score` (and raw `grader_score`), paired **cluster bootstrap** resampling whole semantic `group_id` clusters (`n_boot = 10,000`, `seed = 42`).
2. **Transfer B / Long-Context Agent Tool-History (`long_agent_tool_history`, `confirm`):**
   - `30` untouched multi-turn native LFM3 `<tool_call>`/`<tool_response>` agent histories (`90` turns, `~16.9K` tokens `> L0 = 8192`, so `c = 0.10` genuinely activates), greedy `temp = 0.0`, `max_new_tokens = 256`.
   - Metric: exact schema-valid executable `archive_record` call (`passed`), evaluated with **Tango (1998) paired proportion score CI** (`non_inferiority_margin = 0.02`, one-sided 95% lower bound).

---

## 4. Capability Preservation Guards & Non-Inferiority Criteria
- **Preselected Substantive Acceptable-Loss Margin:** **`-2.0 pp` (`-0.02`)**, tested via **one-sided 95% Tango (1998) paired score lower bound** (`lower_bound > -0.02`), which handles sparse and zero discordance (`b = c = 0`) cleanly without zero-width Wald collapse.
- **Intersection-Union Conjunction Rule:** General short-context preservation requires BOTH guards below to pass (`lower_bound > -0.02`); if sample size cannot rule out `-2.0 pp`, report that guard explicitly as **inconclusive/descriptive**, never "confirmed preserved":
  1. **Official Google IFEval Strict Prompt-Level (`data/ifeval/input_data.jsonl`, `sha256 = 67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49`, `n = 541` prompts, `think = off`, `temp = 0.0`, `max_new_tokens = 1024`, local M1 Max MPS BF16 paired baseline vs. `c = 0.10`).** Note: because `N_t <= 8192` on all IFEval prompts, `s_t = 1.0` mathematically; empirical verification confirms zero hook regression (`b = c = 0` at `n = 541` gives Tango one-sided 95% lower bound `-0.50 pp > -2.0 pp`).
  2. **Short Executable Native LFM3 Tool-Call Subset (`short_tool_preservation`, `partition = confirm`, `n = 140` items, `~930` tokens, `think = off`, `temp = 0.0`, `max_new_tokens = 256`, local M1 Max MPS BF16 paired baseline vs. `c = 0.10`).** Explicitly labeled a custom executable tool subset (not full BFCL). At `n = 140`, zero discordance (`b = c = 0`) achieves Tango one-sided 95% lower bound `-1.89 pp > -2.0 pp`, giving full statistical power at the preselected `-2.0 pp` margin alongside `n = 541` IFEval and the `n = 30` long-context `long_agent_tool_history` transfer check (`> L0 = 8192`).

---

## 5. Matched Resource & Latency Verification
- 3 alternating/counterbalanced repetitions (`base, cand, base, cand, base, cand`) on 5 fixed `64K` prompts on the matched RTX PRO 4500 GPU (`ch = 4096`, hooks absent from baseline), reporting raw per-repetition prefill latency, decode tok/s, and per-request CUDA peak allocated/reserved VRAM.

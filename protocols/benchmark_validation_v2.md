# LFM3-1.7B Validation v2: Locked 13-Task Balanced Screen Protocol (`benchmark_validation_v2`)

**Locked At (UTC):** 2026-12-15T01:51:00Z  
**Status:** LOCKED BEFORE ANY SCREEN INFERENCE (Immutable — never modify or enlarge after lock)  
**Predecessor Protocol:** `protocols/output_budget_v2.md` (`sha256 = fe08cea90a2a47d0592a7c19f2077a95e88a52916acb7d7fdc1185ed2273a1fb`)  
**Historical v1 Protocol (Preserved Untouched):** `protocols/confirmation_v1.md` (`sha256 = 741fd8a29534099a3615969b58da7095d843e43502e9186a82a239974032594c`)

---

## 1. Frozen Scope, Provider, & Budget Decision (`Mac-3`)

- **Screen Size:** **`20` fresh pairs per task × all `13` official RULER tasks = `260` paired items (`520` generations)**. This is an affordable descriptive 13-task screen (not a full 500-item/task RULER confirmation) and will never be enlarged based on its scores.
- **Provider:** **`Modal L4` (promotional credits ONLY; RunPod skipped completely — `$0.00` paid spend)**. All `260` paired screen items run exclusively on Modal `NVIDIA L4` (`cpu=2`, `memory=16384 MiB`, `max_containers=1`, `timeout=1800s`, `scaledown_window=10s`) to maintain strict hardware/runtime homogeneity.
- **Forecast Justification (from empirical Modal-2 `cap=4096` timing):**
  - Task-weighted empirical forecast: **`7.83 hr` (`$7.54` raw, `$9.43` with 25% contingency)**.
  - Ultra-conservative upper bound (using Modal-2's 5/7-hard mean across all 13 tasks): **`8.84 hr` (`$8.52` raw, `$10.64` with 25% contingency)**.
  - Verified remaining Modal promotional credits after Modal-2 (`modal billing report` sync `after_modal_2_complete`): **`$26.7550`** (`$22.7550` above `$4.00` safety reserve). Remaining additional v2 credit headroom inside `$20.00` ceiling: **`$17.0197`**.
  - Because `$10.64 <= $17.02`, per `todo_compute_plan.md` Mac-3, the entire `13 × 20` screen runs on free Modal promotional credits and skips paid RunPod completely.
- **Hard Spending Ceiling & Wave Reconciliation:**
  - Hard cumulative v2 Modal ceiling: **`$19.50`** (`<= min($20.00 additional, verified_remaining_promo - $4.00)`), enforced BEFORE every single shard via `src/lfm3_lc/modal_budget.py` (`enforce_timeout_fit=True`, persistent ledger accounting for completed, failed, interrupted, and orphaned in-progress GPU jobs).
  - Run in 4 clean 10-shard waves (`shard_000..009`, `shard_010..019`, `shard_020..029`, `shard_030..039`), reconciling live `modal billing report --for "this month" --json` after each wave.

---

## 2. Frozen Model, Intervention, Generation, & Operational Settings

- **Model:** `LiquidAI/LFM3-1.7B` @ revision `f382538cba9c99c6706a608e91c567c7b530b751`, `checkpoint_fingerprint = 877972c76376710f377f06b5`.
- **Runtime:** `torch==2.15.0`, `transformers==5.27.1`, `dtype=bfloat16`, `attn_implementation=sdpa`, `prefill_chunk=4096`.
- **Arms:**
  - `baseline`: `--intervention-mode none` (verified 0 active hooks).
  - `scaled`: `--intervention-mode global_logit_scale --logit-scale-c 0.10 --logit-scale-l0 8192` on exact 6 global attention layers `[2, 6, 10, 14, 18, 22]`.
- **Decoding & Cap:** `enable_thinking=False`, `temperature=0.6`, `top_p=0.95`, `seed=42`, **`max_new_tokens=4096`** (selected by locked `protocols/output_budget_v2.md` §4 rule; `residual_truncation_flagged=True` — see `reports/validation_v2/cap_selection.md`).
- **Operational Blinding:** Run with `--suppress-live-scores` during screen inference (operational progress, latency, memory, and cap-hit monitoring only; full scoring runs offline after all shards merge).

---

## 3. Pinned Data, Shard, & Code Provenance (SHA256)

| Artifact | Path | SHA256 |
| --- | --- | --- |
| Screen items manifest (`260` items) | `data/validation_v2/v2_screen_128k/items_manifest.jsonl` | `84e463cbfd61186c22747ebe1a00db779735834fef5050cfe6e84155a788fa3b` |
| Screen prompts (`260` prompts) | `data/validation_v2/v2_screen_128k/prompts.jsonl.gz` | `8fa7d423eb6dfeb796d63e1fc815d550626141e80ba773108182e46100ebe22b` |
| Balanced shards manifest (`40` shards × `6–7` pairs) | `data/validation_v2/shards_screen_128k/shards_manifest.json` | `c3ffcd01356a841273a33868fc3ed38b6fcfc56cf119d1de5771df045372deaa` |
| Reference-blind binary scorer (`final_answer_correct_v1`) | `src/lfm3_lc/final_answer_scorer.py` | `c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23` |
| Modal worker launcher (`timeout=1800s`) | `scripts/modal_validation.py` | `ebf22e6a4a8bbafceb8ff0048e79c3b6711e90c7c3df82680c4a04ffa3d62cec` |
| Persistent Modal budget ledger & gate | `src/lfm3_lc/modal_budget.py` | `b085eca2d91260f870c3ab8b4ebd41a205efa1823456379c63b71f95ea7958d7` |
| Modal-2 cap-selection analysis | `results/validation_v2/modal_cap_dev/cap_selection_analysis.json` | `141854aa7bce3f9209a263e0436bddcbbc1e66982875902b0937d630e6a17516` |
| Output-budget protocol | `protocols/output_budget_v2.md` | `fe08cea90a2a47d0592a7c19f2077a95e88a52916acb7d7fdc1185ed2273a1fb` |

- Data isolation verified (`data/validation_v2/data_isolation_audit.json`): `audit_passed = True`, `0` collisions with v1 (`753` prompt hashes, `489` synthetic bindings), `v2_timing_128k`, `v2_cap_dev_128k`, and reserved `v2_confirm`/`v2_transfer`. QA source groups: `qa_1` spans `5` SQuAD articles / `20` paragraphs (max share `20%`), `qa_2` spans `20` disjoint HotpotQA supporting-title connected components.
- Sharding layout: `40` alternating-arm balanced sub-shards (`6–7` pairs each; every consecutive pair covers all 13 tasks once while separating `cwe` and `niah_multikey_3` across halves so every shard completes in ~11–14 min, well below `timeout=1800s`).

---

## 4. Frozen Endpoints & Statistical Analysis Plan (`Mac-5`)

1. **Primary Descriptive Endpoint:** 13-task equal-weight macro **`strict_completion_score`** paired delta (`scaled − baseline`), evaluated via `10,000` paired task-stratified, source-group-clustered bootstrap draws (`seed = 42`). Practical screen benchmark: `>= +3.0 pp` with two-sided 95% bootstrap CI lower bound `> 0`.
2. **Sequential Gated Secondary Endpoint:** 13-task equal-weight macro **`final_answer_correct`** (`final_answer_correct_v1`, with `v2_screen_128k` prompts loaded for `niah_multiquery` binding verification), two-sided 95% bootstrap CI lower bound `> 0`, plus exact McNemar p-value and Tango paired score CI.
3. **Required Benchmark & Subgroup Views:**
   - Official RULER macro **`official_score`** (benchmark comparison only — never sufficient alone).
   - Separate summaries for the **5 hard tasks** (`cwe`, `niah_multikey_2`, `niah_multikey_3`, `qa_1`, `qa_2`, `n=100`) vs. the **8 remaining tasks** (`n=160`).
   - Direct latency, output length, cap-hit rate, CUDA peak allocated/reserved VRAM, cost per completed correct answer, and direct raw-generation audit of wins, losses, QA formatting differences, and observable failure taxonomy.
4. **Interpretation Discipline:** Exploratory/descriptive screen results will not be presented as statistically confirmed full-RULER improvements. Negative or null results are accepted equally and govern the final evidence-based recommendation (scaling vs. decoding vs. targeted training vs. baseline — without initiating training).

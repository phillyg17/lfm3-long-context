# Retrieval v3 — Phase 1 Locked Protocol (`retrieval_v3_phase1_20261215`)

**Locked At (UTC):** 2026-12-15T20:17:00Z  
**Status:** LOCKED BEFORE ANY SCORED PHASE 1 INFERENCE (Immutable — Phase 1 ONLY; stop for owner review before Phase 2)  
**Predecessor Protocols (Preserved Untouched):**
- `protocols/confirmation_v1.md` (`sha256 = 741fd8a29534099a3615969b58da7095d843e43502e9186a82a239974032594c`)
- `protocols/output_budget_v2.md` (`sha256 = fe08cea90a2a47d0592a7c19f2077a95e88a52916acb7d7fdc1185ed2273a1fb`)
- `protocols/benchmark_validation_v2.md` (`sha256 = 9fa4dcb650608422ed299627cbb6807f9cd3e4da1ad83f93827e84795ffcd922`)

---

## 1. Research Question & Scope (Phase 1 Only)

When `LiquidAI/LFM3-1.7B` answers a dense UUID lookup (`niah_multikey_3`) incorrectly, does it:
1. Follow the first row positionally (**A vs. B** swap),
2. Miss or misunderstand the query / lookup instruction (**A vs. F** prompt intervention), or
3. Lose key-to-value association / suffer negative Q·K margin (**A/C/D** distance, **A/E** distractor order, and streaming 6-global-layer attention/margin probes)?

Phase 1 covers **Phase 1 alone** (no Phase 2 interventions or Phase 3 training). Baseline remains the default model throughout.

---

## 2. Pinned Model, Runtime, Software, & Generation Settings

- **Model:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751`, `checkpoint_fingerprint = 877972c76376710f377f06b5`, `num_attention_heads = 16`, `num_key_value_heads = 4`, `head_dim = 128`, `partial_rotary_factor = 0.5`, global attention layers `[2, 6, 10, 14, 18, 22]`.
- **Precision & Attention:** `BF16`, `sdpa`, `prefill_chunk = 4096`, `enable_thinking = False`.
- **Software Versions:**
  - Local Apple M1 Max (MPS): Python `3.14.3`, `torch==2.15.0`, `transformers==5.27.1`, `numpy==2.5.5`, `safetensors==0.8.0`.
  - Modal L4 (CUDA): Python `3.11`, `torch==2.15.0`, `transformers==5.27.1`, private `NVIDIA L4` (`cpu=2`, `memory=16384 MiB`, `max_containers=1`, `retries=0`, `timeout <= 1800s`).
- **Sampling & Seeding:** `temperature = 0.6`, `top_p = 0.95`, `max_new_tokens = 4096`, `run_seed = 42`. Per-group sampling seed derived deterministically from `base_group_id` via `derive_group_seed(base_group_id, 42)` so all paired variants (`A–F`) and both arms share identical RNG seed; KV/conv cache and RNG explicitly reset per request.
- **Arms:**
  - Arm `B` (`baseline`): `--intervention-mode none` (verified 0 hooked layers).
  - Arm `S` (`scaled`): `--intervention-mode global_logit_scale`, `c = 0.10`, `L0 = 8192` on exact 6 global layers `[2, 6, 10, 14, 18, 22]`.
  - Arm order counterbalanced **within** variant and group (`arm_order` alternates `["baseline", "scaled"]` and `["scaled", "baseline"]`).
- **Operational Logging:** `--suppress-live-scores` enforced on all runners (zero scores printed during execution; raw responses & `generated_token_ids` saved for offline grading after all frozen shards finish).

---

## 3. Prompt Templates & Counterfactual Variants

- **Header:** `"A special magic uuid is hidden within the following text. Make sure to memorize it. I will quiz you about the uuid afterwards.\n"`
- **Row template (`N = 280` rows at 16K; `N = 2,280` rows at 128K):** `"One of the special magic uuids for <key_uuid> is: <val_uuid>.\n"`
- **Final question (Variants A–E):** `"What is the special magic uuid for <target_key> mentioned in the provided text?"`
- **Variant F (prompt intervention):** Prepends `"Find the exact line matching the requested key uuid below and output only its paired value uuid.\n"` immediately before the final question (`token_offset_vs_A` recorded for every item; treated explicitly as a prompt intervention).
- **Variant Definitions:**
  - **A:** Target at ~50% (`row 141/280` at 16K; `row 1141/2280` at 128K); original question.
  - **B:** Swap ONLY row 1 (first row) and designated 75% distractor (`row 210` at 16K; `row 1710` at 128K); target and query fixed.
  - **C:** Swap ONLY target and designated 10% distractor (`row 29` at 16K); first row fixed.
  - **D:** Swap ONLY target and designated 90% distractor (`row 252` at 16K); first row fixed.
  - **E:** Shuffle all distractors except row 1 (first row); target fixed at exact A location.
  - **F:** Identical rows and target location to A, with concise lookup instruction immediately before final question.

---

## 4. Pinned Dataset, Code, & Frozen Head Provenance (SHA256)

| Artifact | Path | SHA256 |
| --- | --- | --- |
| Local 16K items (`16` groups × `6` variants = `96` pairs / `192` reqs) | `data/retrieval_v3/phase1_local_16k/items_manifest.jsonl` | `8e65d680702dc573cc3991749e820b7b5c4b15b66289a43ecf88d75725a0a80a` |
| Local 16K prompts (`15,946–16,147` tok, mean `16,045.9`) | `data/retrieval_v3/phase1_local_16k/prompts.jsonl.gz` | `6461d5bd9939ec4bfabd159dc64925f2d99fe477cc137376e5ff33df72b5b5a6` |
| L4 128K items (`8` groups × `A/B/F` = `24` pairs / `48` reqs) | `data/retrieval_v3/phase1_l4_128k/items_manifest.jsonl` | `57698220ab43030be37763f0413fe4f1983318e9c75c9b898ab5149e0af110a7` |
| L4 128K prompts (`130,001–130,390` tok, mean `130,190.5`) | `data/retrieval_v3/phase1_l4_128k/prompts.jsonl.gz` | `468065106b79e00a647739461131bab92186d69e8263d23703d4e2e08b6fcb60` |
| L4 128K shards (`8` shards × `1` group = `6` reqs/shard) | `data/retrieval_v3/shards_l4_128k/shards_manifest.json` | `b04606901c592ff60284d2ce58a6a93e0e89298283eb828b7baad46134bfcd57` |
| Frozen scorer (`final_answer_correct_v1`) | `src/lfm3_lc/final_answer_scorer.py` | `c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23` |
| Phase 1 generator & classifier | `src/lfm3_lc/retrieval_v3.py` | `35c0e4c5fe992e0fd8b957ae5e1207a7225dc3ff9e9df2cdda6aa2280efc615d` |
| v3 budget gate & ledger | `src/lfm3_lc/v3_budget.py` | `1fd117aa4e96aa9b8952d831c2538e4ef881c050a8459ffd7d10c5bd7c892301` |
| Local & worker behavioral runner | `scripts/run_retrieval_v3_local.py` | `9db537bf78301ab16a21f4f32070092614bed1ad3e21cea3d5500b65854c7867` |
| Modal L4 v3 shard runner | `scripts/modal_retrieval_v3.py` | `3b4c324d0a19bc5d74f03a7c33876a91b7cc6021391760203b2a11fa51225794` |
| Streaming mechanistic probe runner | `scripts/run_retrieval_v3_probe.py` | `44543206d6e46205153be64c5bfee98a2644a9b9c262d99a6bebbf8147849c16` |

- **Data Isolation (`data/retrieval_v3/phase1_isolation_audit.json`):** Generator seeds `310000` (pilot 16K), `310100..310115` (local 16K), `310500` (pilot 128K), `310600..310607` (L4 128K). Verified **`0` collisions** across all v1/v2 prompt hashes, v1/v2 synthetic UUIDs, and all v3 splits; `v2_confirm` and `v2_transfer` remain completely untouched.
- **Frozen Mechanistic Heads (Layer 14, Primary Diagnostic):** **`(15, 12, 9, 2, 5, 14)`** (frozen before viewing any Phase 1 results; verified valid within `[0..15]`; probed on first 6 local 16K groups `g000..g005`, variants `A` & `B`, both arms).

---

## 5. Measured Timing Pilots, Forecasts, & Hard Budget Limits

- **Local M1 Max 16K Pilot (`phase1_pilot_16k`, separate synthetic group, `$0`):**
  - Behavioral (`4` reqs): `14.2s` prefill, `38.6 tok/s` decode, `~17.0s/req`, `3,497 MB` sampled MPS → forecast **`~55–75 min`** for all `192` local 16K requests (split into two `< 2h` restartable batches: `groups 0..7` and `groups 8..15`).
  - Streaming Probe (`4` passes): **exact `0.0` max abs diff full-vocab logit parity** (both `baseline` and `scaled`), `17.9s/pass` → forecast **`~7.2 min`** for all `24` probe passes (`6` groups × `A/B` × `2` arms).
- **Modal L4 128K Pilot (`phase1_pilot_128k`, separate synthetic group, `timeout=600s`):**
  - Completed in `505.9s` (`$0.135` est.; prior setup bug attempt logged at `$0.0088`; reconciled live Phase 1 spent = **`$0.1442` / `$1.75`**, verified remaining promo balance = **`$18.5893`**).
  - Measured `7,905.6 MB` peak CUDA allocated, `19,862.0 MB` peak CUDA reserved; baseline `41.07s/req` (`0/2` caps), scaled `188.57s/req` (`1/2` caps, `3,381` mean out tok).
  - **128K labeled behavior-only** (no 128K probe instrumentation inside Phase 1 `$1.75` budget).
  - Pooled empirical 128K forecast (`20` v2 screen pairs + `2` v3 pilot pairs = `172.78s/pair`): `24` pairs across `8` shards (`timeout=1200s`, full timeout cost `$0.341`) + `320s` setup = `4,467s` (`1.24 hr`) = **`$1.196` raw (`$1.495` with 25% contingency)** <= **`$1.606` remaining Phase 1 ceiling**.
  - **Hard Budget Stop & Checkpoints:** Reconcile live `modal billing report` after EVERY shard (`results/retrieval_v3/ledger.json`). Run `shard_000,shard_001` first to verify observed transfer pace against `$1.75` ceiling before launching `shard_002..shard_007`. Planned cash spend = **`$0.00`**.

---

## 6. Predeclared Comparisons, Exclusions, & Phase 1 Decision Rules

- **Primary Accuracy Metric:** Frozen `final_answer_correct_v1` (reference-blind extraction before accessing references). Retain `official_score` and `strict_completion_score` as secondary. Include ALL assigned prompts in denominators (zero post-hoc exclusions). Report `16K` (MPS) and `128K` (CUDA) completely separately.
- **Predeclared Behavioral Contrasts (10,000 paired group-clustered bootstrap draws, seed `42`, plus exact McNemar for binary pairs):**
  1. **A vs. B (Position Bias):** Count groups returning current first value in both layouts and switching identity when it moves, vs. following the 75% row in both layouts and vs. returning the same UUID twice; report unconditional first-value rate, correct rate, and clarification/refusal rates.
  2. **A vs. C vs. D (Distance):** 50% vs. 10% vs. 90% target positions (first row fixed).
  3. **A vs. E (Distractor Order):** Original vs. shuffled non-first distractors (target and first row fixed).
  4. **A vs. F (Query/Instruction Sensitivity):** Original question vs. concise lookup instruction prefix (recording exact token offset).
  5. **Censoring Bounds:** Report shorter `1024`-token prefix censoring diagnostics separately. If `> 25%` of one arm's A/B outputs hit `4096`, report lower bound (observed switches only) and upper bound (all unresolved pairs switching); position intervention may proceed ONLY on the observed lower bound (capped outputs cannot justify training).
- **Predeclared Phase 1 Triggers (Decision Gate — Stop After Report):**
  - **Position-specific trigger:** `>= 4/16` local groups AND `>= 2/8` 128K transfer groups follow the changed first value in the same arm, more often than the matched control (evaluated on observed lower bound if censored).
  - **Prompt-remedy trigger (F):** `>= 2` net extra correct answers in the `8` 128K baseline groups.
  - **Query-recognition trigger:** If the model rarely supplies an explicit answer, prioritize query recognition before interpreting misbinding.
  - **Ranking-signal trigger for Phase 2:** `>= 4` independent local groups show explicit wrong values AND median full target-minus-competitor Q·K margin across the frozen Layer-14 heads `(15, 12, 9, 2, 5, 14)` is nonpositive (`<= 0`) in at least half of those errors (collecting remaining local probe traces if needed).
  - **Stop Rule:** If none of these triggers is met, stop and report uncertainty. Deliver `reports/retrieval_v3/phase1.md` and stop for owner review before Phase 2.

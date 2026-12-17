# Retrieval v3 — Phase 2B Distance vs. Competing-UUID Dissociation Protocol (`retrieval_v3_phase2b`)

**Frozen At (UTC):** 2026-12-16T02:35:00Z  
**Status:** FROZEN BEFORE ANY SCORED PHASE 2B INFERENCE (Diagnostic dissociation study ONLY — stop for owner review after deliverables and independent verification; do not proceed to Phase 2C, model edits, attention hooks, RoPE changes, fine-tuning, or Modal jobs).  
**Predecessor Protocols (Preserved Byte-Identical):**
- `protocols/confirmation_v1.md` (`sha256 = 741fd8a29534099a3615969b58da7095d843e43502e9186a82a239974032594c`)
- `protocols/output_budget_v2.md` (`sha256 = fe08cea90a2a47d0592a7c19f2077a95e88a52916acb7d7fdc1185ed2273a1fb`)
- `protocols/benchmark_validation_v2.md` (`sha256 = 9fa4dcb650608422ed299627cbb6807f9cd3e4da1ad83f93827e84795ffcd922`)
- `protocols/retrieval_v3_phase1_20261215.md` (`sha256 = 6934d1560b9446d55bec94962444a1c291eedfcb458923a7d03640a467d468a0`)
- `protocols/retrieval_v3_phase1_probe_v2.md` (`sha256 = a99c767c4ae59db4595601e42f1683773ce880e264c8e612568d116dfc5f5893`)
- `protocols/retrieval_v3_phase1b.md` (`sha256 = 6221689685b8094763deaf39be74babb4573744a345c440bce1a3af375046697`)
- `protocols/retrieval_v3_phase2a.md` (`sha256 = f4b1b8c29ba5e26f844119bd7d9f4e24e5d9de666ab985ba88f126dface24a1f`)

---

## 1. Research Question & Scope

Separate **target-to-query positional distance** from **competing UUID distractor crowding** at a **matched 64K total token budget** (`~64,000` rendered input tokens, `1,120` row-equivalents) on baseline `LiquidAI/LFM3-1.7B` (`checkpoint_fingerprint = 877972c76376710f377f06b5`).

Phase 1B observed complete free-answer collapse (`0/8` free, `0/4` two-way candidate switches) at 64K (`1,120` rows, `~32K` distance) versus strong performance at 16K (`6/8` free, `4/4` switches at `280` rows, `~8K` distance), while Phase 2A showed that greedy decoding and `Answer:` prefixing did not rescue 32K 560-row retrieval (`2/8` across all arms). Because Phase 1B's length sweep increased distance and distractor count simultaneously, Phase 2B holds total rendered context length fixed at `64K` and independently manipulates:
1. **Target-to-query distance** at fixed `1,118` competing UUID distractors (`dense_far ~57.6K` vs. `dense_mid ~32.0K` vs. `dense_near ~6.4K`), and
2. **Competing UUID distractors (`1,118` vs. `0`)** at fixed target distance (`filler_mid` vs. `dense_mid` at `~32.0K`; `filler_far` vs. `dense_far` at `~57.6K`), replacing distractor rows with pure-ASCII, UUID-free, token-matched neutral prose (`PaulGrahamEssays.json`).

**Strict Scope Invariants:**
- **Baseline model ONLY (`zero` forward hooks, `zero` RoPE/attention edits, `zero` fine-tuning).**
- **Single backend throughout (`cuda`, RunPod `NVIDIA RTX 6000 Ada Generation`).** Do not mix MPS and CUDA.
- **Reserved splits untouched:** `v2_confirm`, `v2_transfer`, and Phase 2 confirmation seeds `320200–320299` remain sealed.

---

## 2. Five Matched Conditions & Span Matching Invariants (`64K` Total Budget)

Four fresh independent tables (`seeds 321100–321103`, `phase2b_dev_t000` through `phase2b_dev_t003`), each supplying `q1` and `q2` targeting the same two token-length-matched bindings `(key1, val1)` and `(key2, val2)` (`first_distinguishing_token_idx == 0`, 7 slots strictly between them, physical order counterbalanced: `t000/t002` `pair1` first, `t001/t003` `pair2` first):

| Condition | Target Depth | Target-to-Query Distance (Mean Tok) | Competing UUID Distractors | Neutral Prose Filler | Total Rendered Tokens (Mean / Range) |
| --- | :---: | ---: | ---: | --- | :---: |
| **`dense_far`** | ~10% (`rows 109/117`) | `57,534.1` | `1,118` | `0` | `63,965.8` (`63,869–64,052`) |
| **`dense_mid`** | ~50% (`rows 557/565`) | `31,973.1` | `1,118` | `0` | `63,965.8` (`63,869–64,052`) |
| **`dense_near`** | ~90% (`rows 1005/1013`) | `6,414.4` | `1,118` | `0` | `63,965.8` (`63,869–64,052`) |
| **`filler_mid`** | ~50% (matched) | `31,973.2` (`±0–1` tok vs. `dense_mid`) | **`0`** (`2` target UUID rows only) | Counterbalanced `PaulGrahamEssays.json` | `63,966.2` (`63,870–64,052`) |
| **`filler_far`** | ~10% (matched) | `57,534.5` (`±0–1` tok vs. `dense_far`) | **`0`** (`2` target UUID rows only) | Counterbalanced `PaulGrahamEssays.json` | `63,966.2` (`63,870–64,052`) |

**Verified Controls (`data/retrieval_v3/phase2b/phase2b_isolation_audit.json`):**
- **Identical distractor identities across dense positions:** `dense_far`, `dense_mid`, and `dense_near` contain the exact same `1,118` distractor UUID rows and `2` target rows (`±0` tokens total difference within every table).
- **Exact neutral-filler budget & distance matching:** `filler_mid` and `filler_far` match `dense_mid` and `dense_far` within **`0–1` token** on both total prompt length and `distance_requested_to_query_tokens`, contain **strictly 4 UUIDs** (`key1, val1, key2, val2`, `0` competing UUIDs), and use disjoint non-overlapping pure-ASCII essay slices per table with counterbalanced pre/post region ordering (`regionA_pre__regionB_post` on `t000/t002`, `regionB_pre__regionA_post` on `t001/t003`).
- **Exact `q1`/`q2` parity within every `(table, condition)`:** byte-identical body, identical `input_tokens`, identical `query_key_span`, identical `last_question_pos` and `last_prompt_pos`, and verified exact response-boundary tokenization for `val1` and `val2`.
- **Isolation Audit:** **PASSED** — `0` collisions against ALL prior splits (`1,497` prior prompts & `225,116` prior UUIDs across `11` prior files including Phase 1B & Phase 2A), `0` timing-vs-dev collisions.

---

## 3. Pinned Model, Execution Schedule, Seeds, & Metrics

- **Model & Runtime:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751`, `checkpoint_fingerprint = 877972c76376710f377f06b5`, `BF16`, `sdpa`, `prefill_chunk_size = 4096`, `enable_thinking = False`, `temperature = 0.6`, `top_p = 0.95`, `max_new_tokens = 4096`, EOS `<|im_end|>` (`124900`), zero hooks.
- **Hardware & Software:** RunPod pod `u0qiadwca4lxs5` (`worthwhile_black_sparrow`), `NVIDIA RTX 6000 Ada Generation` (`49,140 MiB` VRAM, driver `595.112.07`), CUDA, Python `3.12.3`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `safetensors 0.8.0`.
- **Latin-Square Counterbalancing & Shared Seeds:** Sampling seed `derive_group_seed(f"{table_id}_64k", 42)` shared across `q1`/`q2` and all 5 conditions within each table (`t000: 323096397`, `t001: 985664938`, `t002: 1823420557`, `t003: 1624194736`), with explicit KV/conv cache clear and RNG reset before every call. Condition execution order rotates across tables with alternating first query (`q1, q2, q1, q2`) and reversed condition order on the second query. Candidate scoring order (`[v1, v2]` vs. `[v2, v1]`) alternates across items.
- **Metrics (All Graded Strictly Offline; `--suppress-live-scores` Enforced):**
  1. **Unrestricted Free-Answer Accuracy:** frozen `final_answer_correct_v1` (`src/lfm3_lc/final_answer_scorer.py`, original prompt text, zero post-hoc exclusions).
  2. **Multi-Prefix Two-Candidate Likelihood Gaps (`k ∈ {1, 2, 5, all}`):** cache-safe `score_candidates_from_preserved_cache` (independent deep-copied hybrid cache per candidate), reporting per-prompt `D_k(q) = sum_{t<k} [log P(v1_t|q) − log P(v2_t|q)]`, two-way switch counts (`D_k(q1) > 0 and D_k(q2) < 0`), exact ties separately, and median table separation `D_k(q1) − D_k(q2)` across all 5 conditions.
  3. **Paired Whole-Table Contrasts (10,000 bootstrap draws, seed 42):**
     - Distance effect (fixed `1,118` distractors): `dense_near − dense_mid`, `dense_near − dense_far`, `dense_mid − dense_far`
     - Distractor crowding (fixed `~32K` distance): `filler_mid − dense_mid`
     - Distractor crowding (fixed `~57.6K` distance): `filler_far − dense_far`
     - Distance effect (`0` extra distractors): `filler_mid − filler_far`
  4. **Error & Operational Diagnostics:** cap hits, dense Row-1 (`first_value`) errors, alternate-binding errors, wrong-row values, gold-value mentions before wrong final answers, output tokens, latency, and peak CUDA allocated/reserved MiB.

---

## 4. CUDA Pilot Verification, Budget Envelope, & Safeguards

Executed on unscored `phase2b_timing_t000` (`results/retrieval_v3/phase2b/pilot/cuda_pilot_report.json`, `63,989` tokens on both `dense_mid` and `filler_mid`, `36.82s`):
- **Preserved-cache candidate order reversal (`[v1, v2]` vs. `[v2, v1]`):** **`max_abs_diff = 0.0`** on both `dense_mid` and `filler_mid`.
- **Preserved-cache vs. independent full prefills:** **`max_abs_diff = 0.0`** on both `dense_mid` and `filler_mid`.
- **Measured RTX 6000 Ada 64K Performance:** mean prefill `3.62s`, 2-candidate prefill+score `4.37s`, decode `39.19 tok/s`, peak CUDA memory `5,404.4 MiB` allocated / `7,828.0 MiB` reserved (`<< 49,140 MiB`).
- **Budget & Safeguards:** Live RunPod GraphQL rate `$1.09/hr` GPU + `50 GB` container disk (`0 GB` volume); conservative all-in rate `$1.10/hr`. Operational safety cap **`$1.25`** (`max_total_uptime = 4,090.9s` ≈ `68.2 min`), enforced by BOTH:
  1. Pre-table live GraphQL budget cutoff gate (`180s` export buffer) in `scripts/run_retrieval_v3_phase2b_eval.py`, AND
  2. Independent detached pod-side watchdog (`PID 512`, exclusive OS `flock` verified, armed at `2026-12-16T02:31:42Z`, `uptime_at_arm = 684s`, remaining `3,346s`, hard deadline `2026-12-16T03:27:28Z`).
  - Reforecast: `1,200` avg tokens with `+25%` contingency = **`$0.8823 <= $1.25`** (`allowed = True`); `2,000` avg tokens raw = **`$1.0139 <= $1.25`** (`allowed = True`).
- **Stop & Export Rules:** Verify all 40 generation rows and 40 candidate rows locally against `summary.json` SHA256 hashes **before** terminating pod `u0qiadwca4lxs5`, confirm termination via SSH probe, and mark final settled RunPod invoice pending console verification (`myself` query unavailable to pod-scoped key).

---

## 5. Pinned Code & Dataset Provenance (SHA256)

| Artifact | Path | SHA256 |
| --- | --- | --- |
| Phase 2B library | `src/lfm3_lc/phase2b.py` | `2405ac864ff1d25bafea229f4d3eee5f96bf439e2f48b571bd8fa59b412223b2` |
| Phase 1B cache scorer (unchanged) | `src/lfm3_lc/phase1b.py` | `2fa98fb47d04867e697f172db34e6aee2f8e6430bbaccf5e5e362f7551fb4bbd` |
| Frozen scorer (unchanged) | `src/lfm3_lc/final_answer_scorer.py` | `c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23` |
| Shared local runner (unchanged) | `src/lfm3_lc/runner.py` | `0b0635bd2105c40a5acd6d3e45044ea48a999c7d8b646d84cf08e37599b28fc1` |
| Dataset prep script | `scripts/prepare_retrieval_v3_phase2b.py` | `247968e2818d32f07595b3776c4b59da8c3f2b758b386b85477e5a72dbc743f8` |
| CUDA pilot script | `scripts/run_retrieval_v3_phase2b_pilot.py` | `d3f51ec2099c20700323676f4f60f21cf2393f7e15e772e9226d33f7341d6f52` |
| Phase 2B eval runner | `scripts/run_retrieval_v3_phase2b_eval.py` | `735d5251c7f56acac71d75a816b5dc9ac73a66954730bf32a33bf7452fcda472` |
| Offline analyzer & plotter | `scripts/analyze_retrieval_v3_phase2b.py` | `2d254a904ac8ff4dcd67ec7f125913be16d04d244a91bd5b09e36869fc9f347b` |
| Phase 2B unit tests (`91/91` total) | `tests/test_retrieval_v3_phase2b.py` | `8b20a81b75cdc88f627bdfe606c6cfd49e45f4717afecb2dcf212b54b84b74ed` |
| Isolation audit (`0` collisions) | `data/retrieval_v3/phase2b/phase2b_isolation_audit.json` | `119eeef7c9f553058a5b02bf1651ec0cc6ec2503ae04b84deb2d359b60e15c3b` |
| Timing 64K manifest (`10` items) | `data/retrieval_v3/phase2b/timing_64k/items_manifest.jsonl` | `d897abbda3442422e900285df9ff0ad3484dbbe9478f4ded38e3fbcb657fe512` |
| Timing 64K prompts | `data/retrieval_v3/phase2b/timing_64k/prompts.jsonl.gz` | `bfbb04edf43141d3ca5ba00b3f4c309d3186f1e7905f2caeedf25bb144ffc4de` |
| Dev 64K manifest (`40` items) | `data/retrieval_v3/phase2b/dev_64k/items_manifest.jsonl` | `ba0174862bf4b8e63326b7a642aaa0dbe17fa3b82e0f835906890edd1709924b` |
| Dev 64K prompts (`40` items) | `data/retrieval_v3/phase2b/dev_64k/prompts.jsonl.gz` | `0a1316c9685ada48e446058fd3f1f99ae53b82632d46ce1437c6cf141af90b1f` |
| Dev 64K meta | `data/retrieval_v3/phase2b/dev_64k/dataset_meta.json` | `18e393762d8c394e229399fa3f8f343806c7e3cce40eb5c5ddb2af967ef1681e` |
| Model checkpoint fingerprint | `LiquidAI/LFM3-1.7B @ f382538cba9c99c6706a608e91c567c7b530b751` | `877972c76376710f377f06b5` |

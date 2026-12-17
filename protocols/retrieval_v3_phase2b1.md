# Retrieval v3 — Phase 2B.1 Competing-Record Density, Structured Control, & 64K Replication Protocol (`retrieval_v3_phase2b1`)

**Frozen At (UTC):** 2026-12-16T03:35:00Z  
**Status:** FROZEN BEFORE ANY SCORED PHASE 2B.1 INFERENCE (Diagnostic replication, density-curve, structured-control, and optional Layer-14 streaming replay ONLY — stop for owner review after deliverables and independent verification; do not proceed to Phase 2C, model/attention edits, RoPE changes, fine-tuning, 128K transfer, full RULER, Modal spend, or a second rental).  
**Predecessor Protocols (Preserved Byte-Identical):**
- `protocols/confirmation_v1.md` (`sha256 = 741fd8a29534099a3615969b58da7095d843e43502e9186a82a239974032594c`)
- `protocols/output_budget_v2.md` (`sha256 = fe08cea90a2a47d0592a7c19f2077a95e88a52916acb7d7fdc1185ed2273a1fb`)
- `protocols/benchmark_validation_v2.md` (`sha256 = 9fa4dcb650608422ed299627cbb6807f9cd3e4da1ad83f93827e84795ffcd922`)
- `protocols/retrieval_v3_phase1_20261215.md` (`sha256 = 6934d1560b9446d55bec94962444a1c291eedfcb458923a7d03640a467d468a0`)
- `protocols/retrieval_v3_phase1_probe_v2.md` (`sha256 = a99c767c4ae59db4595601e42f1683773ce880e264c8e612568d116dfc5f5893`)
- `protocols/retrieval_v3_phase1b.md` (`sha256 = 6221689685b8094763deaf39be74babb4573744a345c440bce1a3af375046697`)
- `protocols/retrieval_v3_phase2a.md` (`sha256 = f4b1b8c29ba5e26f844119bd7d9f4e24e5d9de666ab985ba88f126dface24a1f`)
- `protocols/retrieval_v3_phase2b.md` (`sha256 = 9732c66bb38924d9c315194819069910c8f526f50fcbb1a2b12e5f607248afd8`)

---

## 1. Research Objective & Strict Scope

Phase 2B showed `0/8` free-answer accuracy on 64K dense tables (`1,118` competing UUID rows) vs. `8/8` on 64K prose-filler prompts at both ~32K and ~57.5K distance, but post-hoc audit identified prose passage reuse and physical-order/first-query coupling (`reports/retrieval_v3/phase2b/report.md`, `STATUS.md §14–§15`). Phase 2B.1 uses a freshly generated, non-overlapping-prose, fully counterbalanced 64K benchmark (`data/retrieval_v3/phase2b1/`) to determine:
1. Whether the `0`-vs-`1,118` background contrast replicates cleanly at both matched middle (~32K) and far (~57.5K) distances with fresh paired baselines;
2. Whether performance falls progressively across nested competing-UUID densities (`0 -> 140 -> 280 -> 560 -> 1,118` additional UUID rows at matched ~64K length and ~32K distance);
3. Whether `mid_structured` (`1,118` rows keeping exact repeated sentence syntax and token count, changing 1 character per distractor key and value to a non-hex letter so only 2 valid UUID pairs remain) behaves more like prose (`mid_0`) or dense UUIDs (`mid_1118`);
4. Via a separate read-only Layer-14 streaming attention replay on all `48` middle prompts (predeclared **INCLUDED** below after passing pilot logit parity and budget checks), how frozen Layer-14 retrieval heads `(15, 12, 9, 2, 5, 14)` behave across density and the structured control over **all record values** (including non-hex fields).

**Exclusions & Non-Scope Invariants:**
- **Zero model or decoding modifications:** weights, decoding (`temp=0.6`, `top_p=0.95`, `max_new_tokens=4096`, `enable_thinking=False`, no assistant prefix), RoPE, KV/conv caches, and attention behavior remain completely unchanged.
- **Zero hooks during scored generation or candidate scoring:** Layer-14 measurement executes strictly as a separate read-only replay (`scripts/run_retrieval_v3_phase2b1_probe.py`) on unchanged inputs after the 64-prompt primary evaluation completes.
- **Single hardware backend (`cuda`, RunPod `NVIDIA RTX PRO 4500 Blackwell`):** no MPS substitution or backend mixing.
- **Reserved splits untouched:** `v2_confirm`, `v2_transfer`, and Phase 2 confirmation seeds `320200–320299` remain sealed; no historical artifacts or protocols are modified; no Modal usage (`$0` Modal); no Phase 2C, attention edits, fine-tuning, 128K transfer, full RULER, or second rental.

---

## 2. Eight Matched Conditions & Verified Input Properties (`dev_64k`, `n = 64`)

Four fresh independent tables (`seeds 322100–322103`: `phase2b1_dev_64k_t000`–`t003`), two queries (`q1`, `q2`) × eight conditions = **`64` scored prompts**.

| Condition | Target Distance Mean (Range) | Additional UUID Rows | Structured Non-Hex Rows | Background | Total Tokens Mean (Range) |
| --- | :---: | ---: | ---: | --- | :---: |
| **`mid_0`** | `31,927.5` (`31,654–32,181`) | `0` | `0` | Non-overlapping prose + 2 target UUID rows | `63,936.0` (`63,874–64,023`) |
| **`mid_140`** | `31,927.5` (`31,654–32,181`) | `140` | `0` | Prose + nested 140 UUID rows + 2 targets | `63,936.0` (`63,874–64,023`) |
| **`mid_280`** | `31,927.5` (`31,654–32,181`) | `280` | `0` | Prose + nested 280 UUID rows + 2 targets | `63,936.0` (`63,874–64,023`) |
| **`mid_560`** | `31,927.5` (`31,654–32,181`) | `560` | `0` | Prose + nested 560 UUID rows + 2 targets | `63,936.0` (`63,874–64,023`) |
| **`mid_1118`** | `31,927.5` (`31,654–32,181`) | `1,118` | `0` | Dense 1,120 UUID rows | `63,936.0` (`63,874–64,023`) |
| **`mid_structured`** | `31,927.5` (`31,654–32,181`) | `0` | `1,118` | 1,118 non-hex UUID-shaped rows + 2 valid UUID rows | `63,936.0` (`63,874–64,023`) |
| **`far_0`** | `57,486.2` (`57,191–57,790`) | `0` | `0` | Non-overlapping prose + 2 target UUID rows | `63,936.0` (`63,874–64,023`) |
| **`far_1118`** | `57,486.2` (`57,191–57,790`) | `1,118` | `0` | Dense 1,120 UUID rows | `63,936.0` (`63,874–64,023`) |

**Verified Input Audits (Completed Locally Prior to Rental and Re-Verified on Pod):**
- All 9 reference SHA256 hashes from `todo_retrieval_phase2b1.md §1` match exactly on Mac and after transfer to RunPod.
- `q1`/`q2` share byte-identical bodies, distinct target keys, identical rendered lengths, identical question offsets, and `<= 1` token distance parity vs. same-depth dense reference for BOTH requested and alternate targets.
- Rendered prompt hashes, binding identities, and response-boundary candidate tokenizations verified exact across all 64 dev items and 16 timing items.
- **Prose duplication audit:** `PaulGrahamEssays.json` (`source_sha256 = 8d31e1b660e0f2180bcca6d238e18f77921df9d158611582b860da1762b6d3dd`; historical essay corpus retained and disclosed) uses disjoint half-open token ranges per `(table, depth)`. Consecutive **128-word window audit** on all `10` zero-distractor backgrounds (header, question, target lines stripped; each body counted once; `515,865` unique windows): **`0` within-body duplicates, `0` cross-body duplicates**.
- `mid_structured` verified to contain strictly `4` valid hex UUID strings (`key1, val1, key2, val2`) and `1,120` record lines; `build_phase2b1_all_record_layout` maps all `1,120` records cleanly to non-overlapping token spans across all `48/48` middle `dev_64k` prompts.
- **Fully crossed `(pair1_first_in_body, first_query)` schedule (manifest order grouped by table, shared `derive_group_seed(base_group_id, 42)`):**
  - `phase2b1_dev_64k_t000`: `(pair1_first=True, first_query=q1)`, seed `99524272`
  - `phase2b1_dev_64k_t001`: `(pair1_first=False, first_query=q1)`, seed `57725569`
  - `phase2b1_dev_64k_t002`: `(pair1_first=True, first_query=q2)`, seed `492078089`
  - `phase2b1_dev_64k_t003`: `(pair1_first=False, first_query=q2)`, seed `1149432156`

---

## 3. Model, Runtime, Candidate Scoring, & Predeclared Layer-14 Probe Scope

- **Model:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751`, `checkpoint_fingerprint = 877972c76376710f377f06b5`.
- **Hardware & Software:** RunPod pod `su9xxgsi6fshzr` (`inevitable_harlequin_marten`), `NVIDIA RTX PRO 4500 Blackwell` (`32,623 MiB`, driver `595.112.07`), CUDA, `torch 2.15.0+cu132`, `transformers 5.27.1`, `safetensors 0.8.0`.
- **Primary Evaluation (`scripts/run_retrieval_v3_phase2b1_eval.py`):** BF16, SDPA, 4,096-token prefill chunks, `enable_thinking=False`, `temperature=0.6`, `top_p=0.95`, `max_new_tokens=4096`, no assistant prefix, zero hooks, explicit cache + RNG reset per generation, exact manifest order (never regrouped by condition), score-blind operational logs only (`suppress_live_scores=True`). Followed per prompt by separate preserved-cache 2-candidate likelihood scoring in manifest `candidate_score_order`, recording full token log-probabilities and prefix gaps at `k ∈ {1, 2, 5, all}`.
- **Optional Layer-14 Streaming Attention Replay — PREDECLARED `INCLUDED` (`scripts/run_retrieval_v3_phase2b1_probe.py`):**
  - Separate read-only replay on unchanged inputs across all **`48` middle `dev_64k` prompts** (`mid_0`, `mid_140`, `mid_280`, `mid_560`, `mid_1118`, `mid_structured` × 4 tables × 2 queries), executed ONLY after the 64-prompt primary evaluation completes and passes all integrity and budget checks.
  - Captures Layer 14 ONLY at `last_question_pos` and `last_prompt_pos` with full causal softmax normalization across all keys.
  - Reports frozen retrieval heads `(15, 12, 9, 2, 5, 14)`: requested-minus-alternate margins (`total`, `rot`, `nope`), requested value mass, and requested-minus-maximum-competitor margins over **all record values** (including all `1,118` non-hex rows in `mid_structured`).
  - Interpretive constraint predeclared: changing the number of competitors changes the expected maximum even without a model change; Layer-14 attention patterns are observational and do **not** establish causality.

---

## 4. CUDA Pilot Results, Measured Budget Forecast, & Safeguards

Executed on unscored `timing_64k` (`phase2b1_timing_64k_t000` `q1`: `mid_0`, `mid_1118`, `mid_structured`; `63,789` input tokens; `results/retrieval_v3/phase2b1/pilot/cuda_pilot_report.json`, `90.48s`):
- **Remote hash & fingerprint verification:** `9/9` data/audit hashes + `checkpoint_fingerprint = 877972c76376710f377f06b5` verified exact.
- **Candidate scoring parity:** `order_reversal_max_diff = 0.0`, `independent_prefill_max_diff = 0.0` across all 3 pilot conditions.
- **Layer-14 probe parity & teardown:**
  - `mid_1118` (`1,120` records): `max_abs_diff = 0.0 <= 1e-4`, `top1_agree = True`, `hooks_restored = True`, `4.818s/prompt`.
  - `mid_structured` (`1,120` records incl. `1,118` non-hex): `max_abs_diff = 0.0 <= 1e-4`, `top1_agree = True`, `hooks_restored = True`, `4.779s/prompt`.
- **Measured 64K RTX PRO 4500 Speeds & Memory:** mean prefill `4.73s`, 2-candidate prefill+score `5.344s`, decode `32.29 tok/s` (`36.4–36.6 tok/s` steady-state), peak CUDA VRAM `5,362.1 MiB` allocated / `7,828.0 MiB` reserved (`<< 32,623 MiB`).
- **Live Billing, Forecast (+25% Contingency), & Budget Safeguards:**
  - Live GraphQL rate: `$0.72/hr` GPU + `50 GB` container disk (`0 GB` volume); conservative all-in rate **`$0.73/hr`**. Pod-scoped `RUNPOD_API_KEY` cannot query `myself { clientBalance }` (`UNAUTHORIZED`, recorded transparently; final settled invoice remains pending owner console confirmation).
  - Authorized RunPod limit: **`$1.25`** (`max_total_uptime = 6,104s` with `60s` shutdown margin).
  - Independent detached OS-`flock`-verified watchdog armed (`PID 402`, `uptime_at_arm = 275s`, `watchdog_rem_seconds = 5,829s`, `hard_deadline_utc = 2026-12-16T05:09:18Z`, saved to `results/retrieval_v3/phase2b1/pilot/watchdog_receipt.json`).
  - Reforecast at `365.5s` elapsed (`$0.0741` accrued) with **`+25%` contingency on ALL remaining work + `180s` export + `60s` shutdown**:
    - 64 primary prompts only: base **`$0.6353`** (`allowed = True`), heavy **`$0.7484`** (`allowed = True`).
    - **64 primary prompts + 48 Layer-14 middle probes:** base **`$0.6980`** (`$0.5520` headroom, `allowed = True`), heavy **`$0.8110`** (`$0.4390` headroom, `allowed = True`).
  - Pre-table budget gate (`25%` contingency, `180s` export, `60s` shutdown, `250s` probe reserve during primary eval) enforces hard cutoff before every table without reducing caps or cherry-picking conditions. Local hash and ID verification of all raw JSONL files is required before normal termination.

---

## 5. Offline Analysis & Predeclared Decision Rule

- **Offline Grading (`src/lfm3_lc/phase2b1.py` + frozen `final_answer_correct_v1`):** Extract candidate before reading references on original user prompts; keep caps, malformed answers, refusals, and clarifications in the denominator. Target priority strictly supersedes first-row labels when `requested_row_1based == 1`. Detect structured non-hex copies via exact lookup in saved structured records (validating strictly `4` hex UUID strings and `1,120` lines). Separately tabulate `gold_mention_then_explicit_wrong`, `gold_mention_then_cap`, and `gold_mention_then_absent_final`.
- **Contrasts (10,000 paired whole-table bootstrap draws, seed 42):**
  - **Primary:** `mid_0 − mid_1118` in free accuracy.
  - **Secondary:** `far_0 − far_1118`, all 4 adjacent middle density changes (`mid_140 − mid_0`, `mid_280 − mid_140`, `mid_560 − mid_280`, `mid_1118 − mid_560`), `mid_structured − mid_1118`, and `mid_0 − mid_structured`.
  - Report per-condition free correct (`/8`), both queries correct (`/4` tables), all 4 source tables, exact ties separately, full two-way switches (`D_k(q1) > 0 and D_k(q2) < 0`), and signed `D_k(q1) − D_k(q2)` at `k ∈ {1, 2, 5, all}`.
- **Predeclared Decision Rule:**
  1. Call the original `0`-vs-`1,118` contrast **replicated** ONLY if the zero-distractor condition gains **`>= 4/8`** correct answers AND improves **`>= 3/4`** tables at **each** matched depth (`mid_0 − mid_1118` AND `far_0 − far_1118`).
  2. Call the middle density trend **supportive** ONLY if **`>= 3/4`** adjacent changes (`0 -> 140 -> 280 -> 560 -> 1,118`) are strict decreases AND **no increase exceeds `+1`** answer. Report all reversals.
  3. If replication fails -> retain baseline and inspect counterexamples. If replication succeeds -> identify the largest loss step and whether `mid_structured` behaves closer to `mid_0`, closer to `mid_1118`, or intermediate/uncertain. Recommend a single focused, testable Phase 2C attention hypothesis ONLY if there is a reproducible failure and a specific measurable prediction (without inferring causality from attention or inferring a particular layer from answer accuracy alone).

---

## 6. Pinned Code & Input Provenance (SHA256)

| Artifact | Path | SHA256 |
| --- | --- | --- |
| Frozen scorer (unchanged) | `src/lfm3_lc/final_answer_scorer.py` | `c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23` |
| Shared local runner (unchanged) | `src/lfm3_lc/runner.py` | `0b0635bd2105c40a5acd6d3e45044ea48a999c7d8b646d84cf08e37599b28fc1` |
| Mechanistic utilities (unchanged) | `src/lfm3_lc/mechanistic.py` | `ad5bbe8b0ed8e573ecce44c9cdbdc9f47e3e4a6b4b25af369fceb6848db9363a` |
| Phase 1B cache scorer (unchanged) | `src/lfm3_lc/phase1b.py` | `2fa98fb47d04867e697f172db34e6aee2f8e6430bbaccf5e5e362f7551fb4bbd` |
| Phase 2B dataset/prefix helpers | `src/lfm3_lc/phase2b.py` | `2405ac864ff1d25bafea229f4d3eee5f96bf439e2f48b571bd8fa59b412223b2` |
| Phase 2B.1 core library | `src/lfm3_lc/phase2b1.py` | `b8ded3993239444cb67a07f59951b5220a162f57ce9cadfe969801d67ff48395` |
| Phase 2B.1 input generator (Codex) | `scripts/prepare_retrieval_v3_phase2b1.py` | `7c455cbb34bf212e42ea2fdc3ca21e7be1c55068d60aaff708ef8b1db8b90020` |
| Phase 2B.1 CUDA pilot | `scripts/run_retrieval_v3_phase2b1_pilot.py` | `8664c3c16f873318102c443f3a2323a397b84411295890d517899896e18a7e91` |
| Phase 2B.1 primary 64-item runner | `scripts/run_retrieval_v3_phase2b1_eval.py` | `edff3711ef5d05573a598de3f27877a4dc324014841b1059d55a765b6518ecb1` |
| Phase 2B.1 Layer-14 48-item replay | `scripts/run_retrieval_v3_phase2b1_probe.py` | `d81688538a2eae45697461f44cef98a8bf77551b5db7331ed260f379b2bf498e` |
| Phase 2B.1 offline analyzer/plotter | `scripts/analyze_retrieval_v3_phase2b1.py` | `8251b2de4ed36249987332a7128b4566ea2fa3fb0f71a27588bf2fcdc493cb19` |
| Watchdog arming script | `scripts/arm_phase2a_watchdog.py` | `12a44938c064e0d84267c007b69e3d89d07c33ed29cbc7f514c0898f993da6ae` |
| Phase 2B.1 dataset regression tests | `tests/test_retrieval_v3_phase2b1.py` | `f1f625212b382b287537a6a2d7013800fd56fab0c207755c3a0fc0b0eb229834` |
| Phase 2B.1 pipeline tests (`102/102` OK) | `tests/test_retrieval_v3_phase2b1_pipeline.py` | `35b84a013e17c5f0486094a539cbd36ae3afb773d708d73a65b7fb3e06800118` |
| Allocation & prose audit (`0` dup) | `data/retrieval_v3/phase2b1/allocation_audit.json` | `062ef9eee00be568b9bc56911a0c9178db540a6b6933a05da5e77f73d6e3b1b9` |
| Timing 64K manifest (`16` items) | `data/retrieval_v3/phase2b1/timing_64k/items_manifest.jsonl` | `3a8c440424b735276191a3c035f739265465b09d677bdc7af17e04de3d259c6d` |
| Timing 64K prompts | `data/retrieval_v3/phase2b1/timing_64k/prompts.jsonl.gz` | `fb035984ed80852b1c4b79a168383202676232c87859d21d071f74284815b8a1` |
| Timing 64K meta | `data/retrieval_v3/phase2b1/timing_64k/dataset_meta.json` | `c31d5bd05ea697db10bf0132898a1c1fa49870bb3331864d74d5240d39262ffd` |
| Dev 64K manifest (`64` items) | `data/retrieval_v3/phase2b1/dev_64k/items_manifest.jsonl` | `58d5cfb8cd31b078d4a90da512e7c88c460db69bba8f6ffc98b30d04ec5d2f72` |
| Dev 64K prompts (`64` items) | `data/retrieval_v3/phase2b1/dev_64k/prompts.jsonl.gz` | `9b4e72ca7fda591cf6bb5b0099d57d9760e32cb006df85fbbd9892f63455a8d1` |
| Dev 64K meta | `data/retrieval_v3/phase2b1/dev_64k/dataset_meta.json` | `d2392882aa0acb22a172ec1c44e19565fa50d3a6ea97f73561865929f5e72af1` |
| Model checkpoint fingerprint | `LiquidAI/LFM3-1.7B @ f382538cba9c99c6706a608e91c567c7b530b751` | `877972c76376710f377f06b5` |

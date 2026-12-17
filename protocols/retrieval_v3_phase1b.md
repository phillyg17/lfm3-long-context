# Retrieval v3 — Phase 1B Exploratory Diagnostic Protocol (`retrieval_v3_phase1b`)

**Frozen At (UTC):** 2026-12-15T23:47:30Z  
**Status:** FROZEN BEFORE ANY SCORED PHASE 1B SECTION C INFERENCE (Exploratory diagnostic study ONLY — stop for owner review after Phase 1B report; do not launch Phase 2 interventions, attention/RoPE changes, adapter training, or Modal jobs).  
**Predecessor Protocols (Preserved Byte-Identical):**
- `protocols/confirmation_v1.md` (`sha256 = 741fd8a29534099a3615969b58da7095d843e43502e9186a82a239974032594c`)
- `protocols/output_budget_v2.md` (`sha256 = fe08cea90a2a47d0592a7c19f2077a95e88a52916acb7d7fdc1185ed2273a1fb`)
- `protocols/benchmark_validation_v2.md` (`sha256 = 9fa4dcb650608422ed299627cbb6807f9cd3e4da1ad83f93827e84795ffcd922`)
- `protocols/retrieval_v3_phase1_20261215.md` (`sha256 = 6934d1560b9446d55bec94962444a1c291eedfcb458923a7d03640a467d468a0`)
- `protocols/retrieval_v3_phase1_probe_v2.md` (`sha256 = a99c767c4ae59db4595601e42f1683773ce880e264c8e612568d116dfc5f5893`)

---

## 1. Research Question & Exploratory Scope

Determine whether baseline `LiquidAI/LFM3-1.7B` on dense UUID lookups (`niah_multikey_3`):
1. Loses the requested key / query information across increasing table lengths (`16K → 32K → 64K → 128K`),
2. Selects the wrong associated value (fixed preference that fails to flip when only the queried key changes), or
3. Correctly retrieves and prefers the requested value in likelihood space (`D(q1) > 0` and `D(q2) < 0`) yet fails during free autoregressive generation.

**Scope & Separation Invariants:**
- **Exploratory diagnostic study** (`n = 4` independent nested tables per length). Keep completely separate from the completed local Phase 1 16K MPS study and from the incomplete Phase 1 Modal L4 128K CUDA study (`2/8` groups); NEVER pool Section C with prior CUDA or MPS results.
- **Explicit Hardware & Budget Amendment (Owner-Authorized):** Sections A and B (including the 64 new baseline A/B multi-seed generations at `run_seed ∈ {43, 44}`) were executed locally on Apple M1 Max MPS (`$0` cloud). During the local 128K MPS pilot, the owner explicitly paused local MPS execution and authorized running all Section C matched query-switch inference and extended probing on an owner-provisioned RunPod **NVIDIA RTX PRO 4500 Blackwell (32,623 MiB)** so that all four nested lengths (`16K, 32K, 64K, 128K`) run cleanly on **one single device** (`cuda`). Modal spend remains **`$0.00`** for Phase 1B.
- **Interpretive Confound Disclosure:** Nesting `16K → 32K → 64K → 128K` adds equal distractor blocks before and after the same 280-row core, increasing both target-to-query distance AND distractor count simultaneously (`280 → 560 → 1,120 → 2,240` rows); this length sweep therefore cannot isolate positional distance from distractor crowding alone. Candidate likelihood scoring tests preference for **direct UUID continuations** after `<|im_start|>assistant\n<think></think>`, not general comprehension.

---

## 2. Pinned Model, Runtime, Software, & Generation Settings

- **Model (Baseline ONLY — Zero Interventions/Hooks during generation & candidate scoring):**
  - `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751`
  - `checkpoint_fingerprint = 877972c76376710f377f06b5` (verified on both local M1 Max and RunPod RTX PRO 4500)
  - Architecture: `16` Q heads / `4` KV heads, `head_dim = 128`, `partial_rotary_factor = 0.5`, global attention layers `[2, 6, 10, 14, 18, 22]`, frozen Layer-14 heads `(15, 12, 9, 2, 5, 14)`.
- **Precision & Inference Settings:** `BF16`, `sdpa`, `prefill_chunk = 4096`, `enable_thinking = False`, `temperature = 0.6`, `top_p = 0.95`, `max_new_tokens = 4096`, `run_seed = 42` (`derive_group_seed(f"{table_id}_{length_label}", 42)` shared across `q1` and `q2`; KV/conv cache and RNG explicitly reset per request).
- **Execution Device (Section C):** Single RunPod `NVIDIA RTX PRO 4500 Blackwell` (`32,623 MiB`, driver `595.112.07`), Python `3.12.3`, `torch==2.15.0+cu132`, `transformers==5.27.1`, `safetensors==0.8.0`.
- **Operational Logging:** Strict `--suppress-live-scores` during all inference (operational latency/token/memory telemetry only; zero scores or `D(q)` printed until offline analysis after all frozen runs finish).

---

## 3. Experimental Design, Planned Groups, & Frozen Lengths

- **Four Independent Nested Evaluation Tables:** Seeds `311100, 311101, 311102, 311103` (`phase1b_eval_t000` through `phase1b_eval_t003`). Separate pilot seed range `311000–311009` (`311000` nested pilot, `311001` short cache/parity pilot, `311009` unit test).
- **Symmetric Nesting across All 4 Frozen Lengths (`16K, 32K, 64K, 128K` — all verified feasible in CUDA pilot):**
  - `16K`: `280` rows (`15,949–16,148` tok, mean `16,032.0`) — core table
  - `32K`: `560` rows (`31,782–32,125` tok, mean `31,917.5`) — `+140` prefix + exact `16K` core + `+140` suffix
  - `64K`: `1,120` rows (`63,733–64,129` tok, mean `63,862.2`) — `+280` prefix + exact `32K` table + `+280` suffix
  - `128K`: `2,240` rows (`127,639–128,126` tok, mean `127,810.2`) — `+560` prefix + exact `64K` table + `+560` suffix
- **Matched Key/Value Pairs & Counterbalancing:**
  - Two distinct, token-length-matched key/value pairs `(key1, val1)` and `(key2, val2)` placed at 0-based core slots `136` and `144` (7 rows strictly between them, centered at every nested length).
  - Physical order counterbalanced across the 4 tables: `t000, t002` place `pair1` earlier (`core 136`); `t001, t003` place `pair2` earlier (`core 136`). Query execution order (`q1->q2` vs `q2->q1`) and candidate likelihood scoring order (`[v1, v2]` vs `[v2, v1]`) are also counterbalanced across prompts.
  - Within every `(table, length)` pair, `q1` and `q2` use the exact original header, row syntax, and final question, have **byte-identical body bytes**, **identical rendered prompt token length**, **identical `query_key_span`**, **identical `last_question_pos` and `last_prompt_pos`**, and verified exact response-boundary tokenization (`tok(rendered + val) == tok(rendered) + tok(val)`).
- **Planned Generation Budget:** `4 tables × 4 lengths × 2 queries = 32` unrestricted free generations (meeting the exact `<= 32` maximum), plus `32` separate two-candidate likelihood comparisons and `32` extended 6-global-layer streaming probe captures.

---

## 4. Pilot Verification & Resource Limits

Measured on RunPod `NVIDIA RTX PRO 4500 Blackwell` (`results/retrieval_v3/phase1b/pilot/cuda_pilot_report.json`, `55.5s` total):
- **Short Cache/Parity Pilot (`1,431` tok, seed `311001`):**
  - Response-boundary tokenization exact: **`True`**
  - Preserved-cache candidate log-probs vs. independent full prefills: **`max_diff = 0.0`** (`v1` and `v2`)
  - Candidate order reversal `[v1, v2]` vs `[v2, v1]` on same cache: **`max_diff = 0.0`** (`v1` and `v2`; zero cache mutation/contamination; also verified `0.0` at `16K`)
  - Extended 6-global-layer probe full-vocab logit parity: **`max_abs_diff = 0.0`**, `top1_agree = True`, `top10_agree = True`, `hooks_restored = True`
- **Length Feasibility Pilot (`phase1b_pilot_t000`, seed `311000`):**
  - `16K` (`16,041` tok): `0.81s` prefill+probe, `0.09s` 2-cand score, `27.0 tok/s`, peak CUDA alloc `4,020.6 MiB` (reserved `4,274 MiB`) — **FEASIBLE**
  - `32K` (`32,041` tok): `1.91s` prefill+probe, `0.09s` 2-cand score, `34.6 tok/s`, peak CUDA alloc `4,553.9 MiB` (reserved `5,090 MiB`) — **FEASIBLE**
  - `64K` (`63,982` tok): `5.03s` prefill+probe, `0.11s` 2-cand score, `36.7 tok/s`, peak CUDA alloc `5,414.2 MiB` (reserved `7,828 MiB`) — **FEASIBLE**
  - `128K` (`127,908` tok): `14.94s` prefill+probe, `0.23s` 2-cand score, `36.0 tok/s`, peak CUDA alloc `7,410.6 MiB` (reserved `19,862 MiB`) — **FEASIBLE**
- **Resource Limits & Forecast:** Estimated total RunPod runtime for all `32` free generations + `32` candidate comparisons + `32` extended probes is `~10–25 minutes` (`<< 2 hours`), well within the `32,623 MiB` GPU VRAM limit (`max ~19.9 GiB` reserved). Abort immediately if any OOM, parity error (`> 1e-4`), or missing pair occurs.
- *(Historical M1 Max partial pilot note before owner-authorized pause: short validation `0.0` diff passed; `16K = 14.5s`, `32K = 34.3s`, `64K = 92.2s` feasible; `128K` paused cleanly by owner before completion.)*

---

## 5. Predeclared Analysis, Metrics, & Exclusions

- **Primary Diagnostic per Table (Section C.5):**
  - Let `D(q) = sum_logp(value1 | q) − sum_logp(value2 | q)` using full UUID sequence log-probability sums under the unchanged prompt from independent cache copies (keeping candidate values out of the question).
  - A table **correctly switches in both directions** iff `D(q1) > 0` AND `D(q2) < 0`.
  - Count exact ties (`D(q1) == 0` or `D(q2) == 0`) separately. Report `D(q1)`, `D(q2)`, `D(q1) − D(q2)`, and length-normalized `mean_logp` differences for all four tables individually at every length.
- **Free-Generation Scoring:** Grade all `32` unrestricted responses offline with frozen `final_answer_correct_v1` (`src/lfm3_lc/final_answer_scorer.py`) passing **original prompt text**. **Zero post-hoc exclusions:** keep malformed UUIDs, cap hits, clarifications, refusals, and unrelated answers in all denominators.
- **Extended 6-Global-Layer Probe (Section C.6):**
  - Stream selected rows across all six global layers `[2, 6, 10, 14, 18, 22]` (no full attention matrices; full causal softmax normalization; full-vocab logit parity verified before capture).
  - Preserve frozen Layer-14 heads `(15, 12, 9, 2, 5, 14)` for primary medians.
  - **Strictly separate:** (a) prompt positions (`last_question_pos`, `last_prompt_pos`), (b) teacher-forced direct UUID prefixes (`tf_gold_after_tok0`, `tf_alt_after_tok0`, and `tf_shared_distinguish_pred` when `first_distinguishing_token_idx > 0`), and (c) natural generation replays (`nat_first_uuid_pred`, `nat_first_distinguish_pred`, `nat_after_tok0`, replaying saved `generated_token_ids` only when a proposed UUID is present).
  - Track `bos_header`, `final_question`, `query_key`, `requested` key/value, `alternate` key/value, `first` row, and `actual_wrong` row where traceable (marking untraceable rows unavailable).
- **Statistical Reporting:** Use paired counts and show all four tables per length. Never treat repeated seeds, heads, or token positions as independent observations. Keep causal claims tentative.

---

## 6. Pinned Code, Dataset, & Isolation Provenance (SHA256)

| Artifact | Path | SHA256 |
| --- | --- | --- |
| Phase 1B library | `src/lfm3_lc/phase1b.py` | `2fa98fb47d04867e697f172db34e6aee2f8e6430bbaccf5e5e362f7551fb4bbd` |
| Dataset preparation script | `scripts/prepare_retrieval_v3_phase1b.py` | `2593037b4271468b699b0202771dc402211fa725dad7e5115c889efef0ca5d1f` |
| Pilot runner | `scripts/run_retrieval_v3_phase1b_pilot.py` | `e1bd3a5588e31f3536ac19dd607f62c21cfc84b672f8d13dab62086887dd9951` |
| Query-switch eval runner | `scripts/run_retrieval_v3_phase1b_eval.py` | `48cae2899bbd77793135a9c2beb2e098a5cf0e6db220e1399121e65b1e2aef04` |
| Extended probe runner | `scripts/run_retrieval_v3_phase1b_probe.py` | `7f9d13d8022199d3a0f80dd54bc0160b4dc8fb0019960c8a71bced55410eca1e` |
| Multi-seed A/B runner | `scripts/run_retrieval_v3_phase1b_seeds.py` | `7e0abc540387f4fac9ce2ada00537c456ab20a37ea0d43e475bb6da0796e8236` |
| Pilot nested manifest | `data/retrieval_v3/phase1b/pilot_nested/items_manifest.jsonl` | `2b776c85675f9477e5dbe5aedeb27ac211656b6b3f68264e7571e1c422282bd5` |
| Pilot nested prompts | `data/retrieval_v3/phase1b/pilot_nested/prompts.jsonl.gz` | `951002a66088b41027c89f7dd40befa02eeb5dce8d553d8c9f33aa5c981f2de8` |
| Eval nested manifest (`32` prompts) | `data/retrieval_v3/phase1b/eval_nested/items_manifest.jsonl` | `064fc248b1b61cea9d074e3729aaae0f2d02c614e4c4ee1c815ea818c99b58f3` |
| Eval nested prompts (`32` prompts) | `data/retrieval_v3/phase1b/eval_nested/prompts.jsonl.gz` | `f4f562613b62506c4554fe53e8084f2b5e9898267544fc15d0843f73c16adb72` |
| Isolation audit (`0` collisions) | `data/retrieval_v3/phase1b/phase1b_isolation_audit.json` | `9a8c87663bf64fa93e3a8bb5aeee9dd9bff4f0021b4aff4e5f68b01162b5451a` |
| Frozen scorer (unchanged) | `src/lfm3_lc/final_answer_scorer.py` | `c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23` |

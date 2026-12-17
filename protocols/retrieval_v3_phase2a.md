# Retrieval v3 — Phase 2A Paired 2 × 2 Development Screen Protocol (`retrieval_v3_phase2a`)

**Frozen At (UTC):** 2026-12-16T01:30:00Z  
**Status:** FROZEN BEFORE ANY SCORED PHASE 2A INFERENCE (Phase 2A development screen ONLY — stop for owner review after deliverables and independent verification; do not proceed to Phase 2B, Phase 2C, fresh confirmation, model edits, attention hooks, RoPE changes, LoRA/training, or Modal jobs).  
**Predecessor Protocols (Preserved Byte-Identical):**
- `protocols/confirmation_v1.md` (`sha256 = 741fd8a29534099a3615969b58da7095d843e43502e9186a82a239974032594c`)
- `protocols/output_budget_v2.md` (`sha256 = fe08cea90a2a47d0592a7c19f2077a95e88a52916acb7d7fdc1185ed2273a1fb`)
- `protocols/benchmark_validation_v2.md` (`sha256 = 9fa4dcb650608422ed299627cbb6807f9cd3e4da1ad83f93827e84795ffcd922`)
- `protocols/retrieval_v3_phase1_20261215.md` (`sha256 = 6934d1560b9446d55bec94962444a1c291eedfcb458923a7d03640a467d468a0`)
- `protocols/retrieval_v3_phase1_probe_v2.md` (`sha256 = a99c767c4ae59db4595601e42f1683773ce880e264c8e612568d116dfc5f5893`)
- `protocols/retrieval_v3_phase1b.md` (`sha256 = 6221689685b8094763deaf39be74babb4573744a345c440bce1a3af375046697`)

---

## 1. Research Question & Scope

Test on four fresh 32K development tables (`560` UUID rows, `2` matched middle queries per table) whether changing how `LiquidAI/LFM3-1.7B` decodes its answer (`greedy argmax` vs. baseline sampling) and/or how it starts its assistant turn (appending the exact 7-byte ASCII prefix `Answer:` immediately after `</think>`) improves **free-answer accuracy at 32K** (`final_answer_correct_v1`) relative to the fresh paired baseline Arm A.

**Strict Scope Invariants:**
- **Development screen ONLY (`n = 4` tables, `32` scored generations).** Do not use historical Phase 1B accuracy as the control; compare exclusively against paired Arm A run on the exact same prompts and device.
- **No model modifications:** zero attention hooks, RoPE edits, forced UUID digits, constrained decoding/choices, early truncation, reranking, tools, or training. Skip candidate scoring and attention probes in Phase 2A.
- **No mixing backends:** complete all 32 scored cells on one single device (`cuda`, RunPod `NVIDIA RTX PRO 4500 Blackwell`). If interrupted during CUDA scoring, preserve partial outputs, label the run incomplete, and do NOT mix MPS results.
- **Reserved splits sealed:** `v2_confirm`, `v2_transfer`, and Phase 2 confirmation seeds `320200–320299` remain untouched.

---

## 2. Exact Chat Template, Assistant Prefix Bytes, & 2 × 2 Arm Definitions

### Chat Template (Unchanged from Phase 1 / Phase 1B)
Applied via `tokenizer.apply_chat_template([{"role": "user", "content": raw_prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)`:
```text
<|startoftext|><|im_start|>user\n{raw_prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>
```
- **EOS token:** `<|im_end|>` (`eos_token_id = 124900`), unchanged across all four arms.

### Assistant Prefix Specification (Arms C and D ONLY)
- **Literal string:** `Answer:` (exact 7 ASCII bytes, NO leading or trailing spaces, NO line breaks).
- **ASCII byte values:** `[65, 110, 115, 119, 101, 114, 58]` (UTF-8 hex: `416e737765723a`).
- **Exact token IDs appended after `</think>`:** `[39630, 34]` (`['Answer', ':']`).
- **Verified tokenization invariant:** For every item in `timing_32k` and `dev_32k`,
  1. `tok(rendered + "Answer:") == tok(rendered) + [39630, 34]` (pre-prefix rendered token sequence is byte- and token-identical across all arms; total input tokens increase by exactly `+2`).
  2. `tok(rendered + "Answer:" + val) == tok(rendered) + [39630, 34] + tok(val)` for both `value1` and `value2` (avoiding BPE merge between `:` and leading characters such as `'e'`).
- **Separation & neutrality:** User message is never modified and the chat template is never reapplied. The prefix never contains any candidate, key hint, or value. `assistant_prefix` (`""` or `"Answer:"`) and `assistant_prefix_token_ids` (`[]` or `[39630, 34]`) are saved separately from `generated_token_ids` and `raw_generation`.

### Paired 2 × 2 Factorial Arms

| Arm | Decoding Rule | Sampling Parameters | Assistant Prefix after `</think>` |
| --- | --- | --- | --- |
| **A (baseline)** | Stochastic sampling | `do_sample=True`, `temperature=0.6`, `top_p=0.95` | Empty `""` (`[]`) |
| **B** | Greedy argmax | `do_sample=False` | Empty `""` (`[]`) |
| **C** | Stochastic sampling | `do_sample=True`, `temperature=0.6`, `top_p=0.95` | Literal `Answer:` (`[39630, 34]`) |
| **D** | Greedy argmax | `do_sample=False` | Literal `Answer:` (`[39630, 34]`) |

---

## 3. Pinned Model, Hardware, Software, & Generation Settings

- **Model Checkpoint:** `LiquidAI/LFM3-1.7B`, Hugging Face commit `f382538cba9c99c6706a608e91c567c7b530b751`, verified `checkpoint_fingerprint = 877972c76376710f377f06b5` (verified locally on M1 Max and remotely on RunPod pod `emk9bbi8dnjyzz`).
- **Inference Settings (Every Scored Cell):**
  - `dtype = bfloat16`, `attn_implementation = sdpa`, `prefill_chunk_size = 4096`, `enable_thinking = False`
  - `max_new_tokens = 4096` **newly generated** tokens in every scored condition (prefix tokens are part of the input, never subtracted from the 4,096 new-token budget).
  - Explicit KV/conv cache clear (`gc.collect()`, `torch.cuda.empty_cache()`) and deterministic RNG reset (`torch.manual_seed`, `torch.cuda.manual_seed_all`, `random.seed`) before every single request.
  - Zero forward hooks (`hook_call_counts = {}`).
  - Operational logging ONLY (`suppress_live_scores = True`; zero accuracy scores or gold references printed during inference).
- **Execution Hardware & Software (Single Backend):**
  - RunPod pod `emk9bbi8dnjyzz` (`marvellous_apricot_moose`), `NVIDIA RTX PRO 4500 Blackwell` (`32,623 MiB` VRAM), CUDA
  - Python `3.12.3`, `torch==2.15.0+cu132`, `transformers==5.27.1`, `safetensors==0.8.0`

---

## 4. Datasets, Counterbalancing, Execution Order, & Seeds

- **Timing Table (Unscored):** `data/retrieval_v3/phase2a/timing_32k` — seed `320000`, `1` table (`560` rows), `2` items (`31,997` base tokens / `31,999` prefixed tokens). Used solely for smoke, parity, determinism, prefix-boundary, and speed/budget pilot checks.
- **Development Tables (Scored):** `data/retrieval_v3/phase2a/dev_32k` — seeds `320100, 320101, 320102, 320103`, `4` fresh 32K tables (`560` rows each, `8` items, `32` scored generations):
  - Same 560-row UUID table layout, header, two middle bindings (0-based slots `276` and `284`, i.e., 1-based rows `277` and `285`), and final question as Phase 1B.
  - Within every table, `q1` and `q2` have byte-identical table body bytes (`body_sha256`), identical question offsets, identical rendered input token lengths (`32,018–32,064`, mean `32,044.2`; prefixed `32,020–32,066`), and verified clean token boundaries.
  - Physical binding order counterbalanced: `t000, t002` place `pair1` at row `277` (`pair2` at row `285`); `t001, t003` place `pair2` at row `277` (`pair1` at row `285`).
- **Isolation Audit (`phase2a_isolation_audit.json`):** **PASSED** — `0` prompt hash collisions and `0` UUID collisions against `1,487` prior prompts and `219,516` prior UUIDs across `9` prior dataset files (explicitly including Phase 1B `pilot_nested` and `eval_nested`), `0` timing-vs-dev collisions, and `0` cross-table UUID collisions.

### Deterministic Latin-Square Arm Schedule & Group-Shared Seeds

Sampling seed derived strictly via `derive_group_seed(base_group_id, 42)` and shared by both queries (`q1`, `q2`) and both sampled arms (`A`, `C`) within each table (greedy arms `B`, `D` ignore the sampling seed deterministically):

| Table | Seed (`gen`) | `base_group_id` | `sampling_seed` | Physical First | Base Tokens | First Query & Arm Order | Second Query & Reversed Arm Order |
| --- | ---: | --- | ---: | --- | ---: | --- | --- |
| `phase2a_dev_t000` | `320100` | `phase2a_dev_t000_32k` | `1129442010` | `pair1` (row 277) | `32,050` | `q1`: `A → B → C → D` | `q2`: `D → C → B → A` |
| `phase2a_dev_t001` | `320101` | `phase2a_dev_t001_32k` | `110591623` | `pair2` (row 277) | `32,045` | `q2`: `B → C → D → A` | `q1`: `A → D → C → B` |
| `phase2a_dev_t002` | `320102` | `phase2a_dev_t002_32k` | `968167024` | `pair1` (row 277) | `32,018` | `q1`: `C → D → A → B` | `q2`: `B → A → D → C` |
| `phase2a_dev_t003` | `320103` | `phase2a_dev_t003_32k` | `1181865927` | `pair2` (row 277) | `32,064` | `q2`: `D → A → B → C` | `q1`: `C → B → A → D` |

---

## 5. CUDA Pilot Verification, Budget Envelope, & Stop Rules

Executed on `phase2a_timing_t000_32k_q1` (`results/retrieval_v3/phase2a/pilot/cuda_pilot_report.json`, `max_new_tokens = 128`, `29.66s`):
- **All parity & boundary checks PASSED:**
  - `baseline_arm_A_exact_parity = True` (bit-for-bit match against direct `Lfm3LocalRunner.render_prompt` + `generate_one` on same seed/prompt/device)
  - `greedy_arm_B_deterministic_across_seeds = True` (bit-for-bit identical across `seed` and `seed + 999`)
  - `prefix_token_boundary_exact = True` (`C` and `D` input tokens `31,999 = 31,997 + 2`, `assistant_prefix_token_ids = [39630, 34]`)
- **Measured RTX PRO 4500 32K Performance:**
  - Prefill: `1.746–1.757s` (mean **`1.751s`**)
  - Decode throughput: `37.27–38.92 tok/s` (mean **`38.10 tok/s`**)
  - Peak CUDA memory: `4,537.7–4,539.0 MiB` allocated, `5,088.0 MiB` reserved (`<< 32,623 MiB`)
  - Pilot output lengths: Arm A `128` (cap), Arm B `128` (cap), Arm C `27` (EOS), Arm D `27` (EOS)

### Authorized Resource Limits & Safeguards
- **Owner-Authorized Spend Limit:** **`$0.75` total RunPod spending** on pod `emk9bbi8dnjyzz` (`$0.00` Modal, no top-ups, no other cloud jobs).
- **Verified Live Pod Pricing (RunPod GraphQL `pod` query):** GPU rate `$0.72/hr`, container disk `50 GB`, volume `0 GB`. Planning & enforcement use a conservative all-in rate of **`$0.73/hr`** (`max_total_uptime = 3,698.6s` ≈ `61.6 min`).
  - *Billing API Scope Disclosure:* The container's pod-scoped `RUNPOD_API_KEY` cannot query the account-level `myself` balance/invoice endpoint (`UNAUTHORIZED`). Live pod `uptimeInSeconds` and `costPerHr` are queried directly from `pod(input: {podId})`. Final settled RunPod invoice charges will be marked pending owner console verification alongside exact elapsed uptime cost.
- **Pilot Budget Reforecast (at `uptime = 879.7s` = `$0.1784` conservative elapsed):**
  - Realistic split (~`1,500` avg tokens across 32 cells, e.g., unprefixed near Phase 1B `2,736` avg + prefixed short EOS) **with `+25%` contingency** + `180s` export buffer: projected total **`$0.5484 <= $0.75`** (**ALLOWED**).
  - Phase 1B full `2,736`-token average across all 32 cells + `180s` export buffer (raw): projected total **`$0.6922 <= $0.75`** (**ALLOWED**).
  - Absolute worst-case 4,096-token cap on all 32 cells: `$0.9238 > $0.75` (guarded by pre-table cutoff & hard watchdog).
- **Dual Independent Budget Safeguards:**
  1. **Pre-table live GraphQL budget cutoff gate** inside `scripts/run_retrieval_v3_phase2a_eval.py`: before starting each table batch, queries live `uptimeInSeconds` and halts cleanly (`incomplete_budget_stop.json`, exit code `2`) if `elapsed + projected_next_table + 180s_export_buffer` would exceed `$0.75` at `$0.73/hr`.
  2. **Independent detached pod-side watchdog** (`scripts/arm_phase2a_watchdog.py`): armed at `2026-12-16T01:27:40Z` (`PID 1065`, exclusive OS `flock` verified, `uptime_at_arm = 841s`, remaining `2,797s`, hard deadline **`2026-12-16T02:14:17Z`** = `3,638s` total uptime, `60s` inside the `$0.75` ceiling), dispatching GraphQL `podTerminate` independently of SSH or worker state.
- **Stop & Export Rules:**
  - Verify all 32 cells present and verify exported local SHA256 of `raw/responses.jsonl` matches `summary.json["responses_jsonl_sha256"]` **before** terminating pod `emk9bbi8dnjyzz`.
  - Confirm pod termination and record exact final uptime and estimated charge.
  - If interrupted or budget-stopped before 32/32 cells, preserve partial raw data, label the run incomplete, and do NOT fill missing cells on MPS or drop prompts/seeds.

---

## 6. Metrics, Grading Protocol, Exclusions, & Frozen Screening Rule

### Grading & Exclusions
- **Frozen Scorer:** `final_answer_correct_v1` in `src/lfm3_lc/final_answer_scorer.py` (`sha256 = c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23`), passing original prompt text (`raw_prompt`). Extraction runs strictly before looking at gold references.
- **Primary Evaluation Mode (Continuation-Only):** Grade `raw_generation` (model-generated continuation alone, excluding `Answer:`) in every arm A, B, C, D.
- **Sensitivity Check (Displayed Answer):** Also grade `assistant_prefix + raw_generation` in every arm and list **every single disagreement** between continuation-only and displayed grading. **A score gain caused solely by the supplied `Answer:` marker does not qualify.**
- **Zero Post-Hoc Exclusions:** Keep all cap hits, refusals, clarifications, malformed UUIDs, and wrong answers in all denominators (`/8` items, `/4` tables).

### Contrasts, Uncertainty, & Per-Item Diagnostics
- **Primary Contrast:** `D − A` on continuation-only `final_answer_correct_v1`. Report `D − A` prominently even if a different arm qualifies/ranks highest.
- **Arm Summaries:** Report `A`, `B`, `C`, `D` correct `/8`, both-queries-correct `/4` tables, wins/losses/ties per table against `A`, and percentage-point changes.
- **Exploratory Contrasts (explicitly labeled exploratory):**
  - Decoding main contrasts: `B − A` (unprefixed), `D − C` (prefixed)
  - Prefixing main contrasts: `C − A` (sampled), `D − B` (greedy)
  - Interaction: `(D − C) − (B − A)`
- **Bootstrap Uncertainty:** 10,000 paired bootstrap draws resampled over **whole tables** (`n = 4` tables, seed `42`). Explicitly state that `n = 4` tables yields wide, coarse uncertainty estimates and supports development screening only — never general benchmark claims.
- **Per-Item Diagnostics:** Extracted UUID and source row (requested / alternate / row 1 / other table row / invented), first-value errors, key echoes, wrong values, invented UUIDs, mentions of the correct value prior to an incorrect final answer, cap hits, character offset of first UUID, mean & median output tokens, latency, and peak CUDA allocated/reserved memory. Explicitly separate shorter/faster outputs from accuracy improvements.

### Frozen Screening & Ranking Rule (Guides Follow-Up Spending Only)
An alternative arm `X ∈ {B, C, D}` **qualifies for fresh confirmation** if and only if ALL four criteria hold against paired baseline `A`:
1. **Net gain:** `correct_cont(X) − correct_cont(A) >= +2` (out of 8 items),
2. **Table breadth:** `X` achieves strictly more correct items than `A` on **at least 2 distinct tables** (`table_wins >= 2`),
3. **No cap-hit regression:** `cap_hits(X) <= cap_hits(A)`, AND
4. **Displayed-answer robustness:** `correct_disp(X) − correct_disp(A) >= +1` (a gain disappearing when grading `prefix + continuation`, or arising solely from the `Answer:` marker, does not qualify).

**Ranking among qualifying arms:**
1. Higher continuation-only net gain over `A` (descending),
2. Fewer table losses against `A` (ascending),
3. Lower median per-request latency in seconds (ascending),
4. Deterministic arm tie-break order: `B`, then `C`, then `D`.

If **no arm** satisfies all four criteria, **retain baseline A** (do not proceed to confirmation for decoding/prefixing).

---

## 7. Pinned Code, Dataset, & Provenance Hashes (SHA256)

| Artifact | Path | SHA256 |
| --- | --- | --- |
| Phase 2A library | `src/lfm3_lc/phase2a.py` | `b15844f30d973a1077b72a27d1e5bbb4b5ba40bea9b5a3daf9ef077d5ef920e4` |
| Shared local runner (unchanged) | `src/lfm3_lc/runner.py` | `0b0635bd2105c40a5acd6d3e45044ea48a999c7d8b646d84cf08e37599b28fc1` |
| Frozen scorer (unchanged) | `src/lfm3_lc/final_answer_scorer.py` | `c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23` |
| Retrieval v3 helpers (unchanged) | `src/lfm3_lc/retrieval_v3.py` | `35c0e4c5fe992e0fd8b957ae5e1207a7225dc3ff9e9df2cdda6aa2280efc615d` |
| Dataset preparation script | `scripts/prepare_retrieval_v3_phase2a.py` | `1839aa3b8f42725893c7cd5e5d466e502f9dc4b2f48e58ebcb71fe0cf422dae2` |
| CUDA/MPS pilot script | `scripts/run_retrieval_v3_phase2a_pilot.py` | `54c0401e1d6c8acb5237157647148ccf6bfad03b7ba7f0c22a48981973c06111` |
| Paired 2 × 2 eval runner | `scripts/run_retrieval_v3_phase2a_eval.py` | `4a6274d07acf11ec608036afb3e070c84ce6f0ded108e1edad6aa3a0a4ea45fd` |
| Offline analyzer & plotter | `scripts/analyze_retrieval_v3_phase2a.py` | `f52c2e16d3a6a82278fea7b0db8d5ae7e1bef12bcea254e99544faaa24a0886b` |
| Pod hard-deadline watchdog script | `scripts/arm_phase2a_watchdog.py` | `12a44938c064e0d84267c007b69e3d89d07c33ed29cbc7f514c0898f993da6ae` |
| Phase 2A unit tests (`86/86` total) | `tests/test_retrieval_v3_phase2a.py` | `62b2b655e25069d0c3fa590b49419d15b00017a66707c27e2e78ab24ca50d87d` |
| Isolation audit (`0` collisions) | `data/retrieval_v3/phase2a/phase2a_isolation_audit.json` | `d34216187469e2a805503e0a4c3dd3f9388782215cb25dfe3754eaacfe56ce38` |
| Timing 32K manifest (`2` items) | `data/retrieval_v3/phase2a/timing_32k/items_manifest.jsonl` | `a77428237c6a2959f94ba7d5002cc217e87f558d496ba5ced5ac44cf5437b25d` |
| Timing 32K prompts | `data/retrieval_v3/phase2a/timing_32k/prompts.jsonl.gz` | `1a7d01f195ef30f7278041a291ecb70eec898e08c5c32afdb3c173655f623d9d` |
| Timing 32K meta | `data/retrieval_v3/phase2a/timing_32k/dataset_meta.json` | `16e28850d672eaa07e178fda323db2233704c788d63c255d77bb1c3defeb6c85` |
| Dev 32K manifest (`8` items / `32` cells) | `data/retrieval_v3/phase2a/dev_32k/items_manifest.jsonl` | `25f1688b70f97c02f36c0c78163b91cf20a349244eaf38e58e9c2523080b32f1` |
| Dev 32K prompts | `data/retrieval_v3/phase2a/dev_32k/prompts.jsonl.gz` | `81c16453d77bb037c5d19461d2c4391b324ab2a51cb2c2cff182031f77ed1024` |
| Dev 32K meta | `data/retrieval_v3/phase2a/dev_32k/dataset_meta.json` | `6d7b18bfc1a912ce6109271fae8f0339354b827c109d157cee67a25407c8df09` |
| Model checkpoint fingerprint | `LiquidAI/LFM3-1.7B @ f382538cba9c99c6706a608e91c567c7b530b751` | `877972c76376710f377f06b5` |

*Any deviation after freezing must be documented in a separate deviation note in `reports/retrieval_v3/phase2a/report.md` without editing this frozen protocol file.*

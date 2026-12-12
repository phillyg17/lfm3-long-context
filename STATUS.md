# Study Status, Budget, and Decisions (`STATUS.md`)

**Last Updated:** 2026-12-12  
**Project Root:** `/Users/phillyg/Desktop/Gemma 4/lfm3_long_context` (independent Git repository, cleanly separated from `wsp_scaling`)  
**Current Gate:** **Phase 2 16K Exploratory Screen Done (matched-cap think=off & larger-cap check still pending) — Phase 3–4 Tooling Audited & Hardened; Ready for Gate B Resource/Scope Decision & Gate C Behavioral Contrasts**

---

## 1. Hardware & Environment Inventory
- **Machine:** Apple Silicon MacBook Pro (`10` CPU cores: `8P + 2E`, `64 GB` unified memory, `213 GiB` free SSD)
- **OS:** macOS `27.0.1` (`26A434`)
- **Isolated Runtime (`.venv`):** `CPython 3.14.3`, `torch 2.15.0` (MPS `bfloat16`, `sdpa`), `transformers 5.27.1` (`>= 5.12.1`), `safetensors 0.8.0`, `scipy 1.18.1`, `numpy 2.5.5`, `matplotlib 3.11.2`, `wonderwords 3.0.1`, `nltk 3.10.4`, `tenacity 9.2.1`, `beautifulsoup4 4.15.0`, `html2text 2025.4.15`, `certifi 2026.11.20`

## 2. Pinned Sources & Exact Architecture
- **Target Model:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751` (`checkpoint_fingerprint = 877972c76376710f377f06b5`, `3.46 GB` BF16)
  - `6` `full_attention` layers: **`[2, 6, 10, 14, 18, 22]`** (`16` Q / `4` KV heads, `head_dim=128`, QK RMSNorm, per-head sigmoid `gate_proj`, `partial_rotary_factor=0.5`, `rope_theta=1,000,000`; verified rotated dims **`[0..31, 64..95]`**, unrotated NoPE dims **`[32..63, 96..127]`**).
  - `5` `sliding_attention` layers: `[4, 8, 12, 16, 20]` (`sliding_window=256`, `rope_theta=10,000`).
  - `13` gated short `conv` layers: `[0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23]` (`conv_L_cache=7`).
- **Official RULER Source:** `NVIDIA/RULER` @ `db43f92ff634bbce1c33d1fb15858aec4bba509a` (assets SHA256-verified in `data/ruler_assets_manifest.json`, including Git LFS `english_words.json`).
- **`16K` Dev Split (`data/ruler/dev_16k`):** `13 tasks × 20 = 260` items (`items_manifest_sha256 = f1c5bcbe...`, `prompts_gz_sha256 = 8492fd80...`, QA `pre_samples = 100` disjoint from `pilot`/`confirm`).

## 3. Gate A Summary & Post-Review Tooling Hardening
- **`25/25` unit tests OK** (`tests/test_harness.py`, `tests/test_intervention_math.py`, `tests/test_ruler_adapter.py`, `tests/test_probes_and_mechanistic.py`), including hermetic tiny-`Lfm3ForCausalLM` end-to-end verification of full-vocab hook parity, exact multi-token teacher-forced likelihood (`sum_logp`) with preserved patched caches, multi-hop chain decomposition, frozen custom grader v2 edge cases, factorial background isolation, early-diverging VT counterfactuals, and hash-verified dataset loading.
- Thinking ON/OFF delimiters, cross-request state reset, chunked vs. unchunked prefill parity, logit-scale hook verification (`noop=0.0`, `c0=0.0`, `c0.2=6.53125`, loud fail), and `4K → 64K` BF16 MPS memory/latency profiling passed (`results/pilot/smoke_v1`, `results/pilot/policy_64k_v1`).

## 4. Phase 2 Exploratory Results — Official 13-Task RULER `16K` Dev Subset
> **Scope note:** Small exploratory diagnostic subset (`16K` only, `n=20` per task, single seed `42`, local MPS BF16). This does **not** reproduce Liquid AI's published `128K` vLLM aggregate (`65.56`) or explain `128K` behavior.

### 4A. `16K` `think=on` Screen (`260` items, `max_new=2048`, `temp=0.6`, `top_p=0.95`, `seed=42`)
- **Artifacts:** `results/dev/ruler_16k_think_on_v1/{run_manifest.json,summary.json,summary_v2.json}` (`3.11 hrs` local MPS BF16, `38.5 tok/s`, peak MPS alloc `3520.7 MB`, driver `8288.6 MB`, RSS `793.0 MB`; note `summary_v2.json` regenerates the memory fields from immutable `raw/responses.jsonl` without altering `summary.json`).
- **Overall (`16K`, `n=260`):** **Macro Official RULER = `65.67%`** | **Macro Strict Completion = `65.29%`**

| Task (`n=20`) | Official RULER | Strict | Closed & OK | Closed & Wrong / Part | Unclosed (`hit_any` / `hit_all` in `<think>`) | Unclosed (Miss) | Repetition | Mean Out |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `niah_single_1` | `100.0%` | `100.0%` | 20 | 0 | 0 | 0 | 0% | 234 |
| `niah_single_2` | `95.0%` | `95.0%` | 19 | 0 | 1 (`1/1`) | 0 | 5% | 436 |
| `niah_single_3` | `60.0%` | `60.0%` | 12 | 0 | 7 (`7/7`) | 1 | 30% | 1,227 |
| `niah_multikey_1` | `95.0%` | `95.0%` | 19 | 0 | 1 (`1/1`) | 0 | 10% | 532 |
| `niah_multikey_2` | `100.0%` | `100.0%` | 20 | 0 | 0 | 0 | 0% | 211 |
| `niah_multikey_3` | `90.0%` | `90.0%` | 18 | 1 wrong | 0 | 1 | 0% | 381 |
| `niah_multivalue` | `25.0%` | `25.0%` | 5 | 0 | 15 (`15/15`) | 0 | 65% | 1,883 |
| `niah_multiquery` | `93.75%` | `93.75%` | 18 | 1 partial | 0 | 1 | 25% | 859 |
| `vt` | `60.0%` | `60.0%` | 12 | 2 wrong | 6 (`6/6`) | 0 | 15% | 1,678 |
| `cwe` | `0.0%` | `0.0%` | 0 | 0 | 18 (`18 any / 7 all`) | 2 | 15% | 2,048 |
| `fwe` | `0.0%` | `0.0%` | 0 | 0 | 20 (`20 any / 16 all`) | 0 | 95% | 2,048 |
| `qa_1` | `70.0%` | `65.0%` | 14 (1 hit cap) | 4 wrong | 2 (`2/2`) | 0 | 50% | 1,161 |
| `qa_2` | `65.0%` | `65.0%` | 13 | 4 wrong | 2 (`2/2`) | 1 | 40% | 919 |

### 4B. Exploratory `16K` `think=off` Check (`6 tasks × 10 = 60` paired items, **`max_new=512`** — **cap-confounded**)
- **Artifacts:** `results/dev/ruler_16k_think_off_ctrl_v1/{run_manifest.json,summary.json,summary_v2.json}` (`0.33 hrs` local MPS BF16, peak MPS alloc `3504.4 MB`, driver `8288.6 MB`, RSS `794.2 MB`).
- **Explicit Confound Disclosure:** This run reduced `max_new_tokens` from `2048` (`think=on`) to `512` (`think=off`) simultaneously, which caused high cap-hit rates on `cwe` (`80%`, collapsing strict score to `4.0%`), `qa_2` (`30%`), and `fwe` (`10%`). A strictly matched-cap (`max_new=2048`) `think=off` control and a bounded larger-cap (`>2048`) `think=on` sensitivity have **not** yet been run (item unchecked in `todo.md` §6).

| Task (Paired `n=10`, seed=42) | `think=on` (`max=2048`) | `think=off` (`max=512`) | Delta (confounded by cap) | `think=on` Mean Out | `think=off` Mean Out | `think=off` Cap / Spur `<think>` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `niah_single_3` | `70.0%` | `100.0%` | `+30.0 pp` | `996 tok` | `25 tok` | `0%` / `0%` |
| `niah_multivalue` | `20.0%` | `100.0%` | `+80.0 pp` | `1,937 tok` | `42 tok` | `0%` / `0%` |
| `vt` (4-hop chain) | `70.0%` | `50.0%` | `-20.0 pp` | `1,642 tok` | `115 tok` | `0%` / `0%` |
| `cwe` | `0.0%` | `49.0%` (`4.0%` strict) | `+49.0 pp` | `2,048 tok` | `450 tok` | **`80%`** / `0%` |
| `fwe` | `0.0%` | `60.0%` (`50.0%` strict) | `+60.0 pp` | `2,048 tok` | `95 tok` | **`10%`** / `10%` |
| `qa_2` (HotpotQA) | `60.0%` | `70.0%` (`60.0%` strict) | `+10.0 pp` | `1,112 tok` | `213 tok` | **`30%`** / **`40%`** |

### 4C. Bounded Exploratory Observations at `16K` (Hypotheses for Phase 3–4, NOT Confirmed Root Causes)
1. **Unclosed `<think>` / repetition loops strongly depress `16K` `think=on` scores on several tasks:** On the `n=10` `16K` subset, disabling thinking raised `niah_single_3` (`70% -> 100%`) and `niah_multivalue` (`20% -> 100%`) with `0%` cap hits, and lifted `cwe`/`fwe` from `0%` to `49%`/`60%` official score (even under the tighter `512` cap). Note that in the full `n=20` `niah_single_3` run, 1/20 remained an unclosed miss, and `n=10` at `16K` does not rule out retrieval failures at longer lengths (`32K–128K`).
2. **Multi-hop pointer tracking (`vt`) degraded under `think=off` on this `n=10` subset (`70% -> 50%`):** Under `think=off`, `6/10` items scored `0.20` (retrieving only the anchor variable without completing the 4 pointer hops) and `0/10` hit the 512 cap. This motivates testing `vt_multihop` with explicit root vs. downstream-hop decomposition (and matched caps).
3. **Aggregation (`cwe = 49%`, `fwe = 60%`) and multi-hop QA (`qa_2 = 65–70%`, `qa_1 = 70%`) remain well below ceiling even at `16K`:** `cwe`/`fwe` performance under `think=off` is confounded by the `512` cap; `qa_2` also exhibited `40%` spurious `<think>` tags when thinking was requested off.

## 5. Affected Runs, Superseded Smokes, & Audit Fixes (2026-12-12)
Per `todo.md` §3, immutable run directories were **never overwritten**:
- **`results/dev/ruler_16k_think_on_v1` & `results/dev/ruler_16k_think_off_ctrl_v1`:** Original `summary.json` recorded `0.0` for `peak_mps_allocated_mb`, `peak_mps_driver_mb`, `peak_rss_mb` due to a summary key-name bug fixed in `cb41b0c`. Derived `summary_v2.json` files were generated from immutable `raw/responses.jsonl` and `raw/graded.jsonl`, retaining `summary.json` untouched.
- **`results/pilot/mech_smoke_v1` (superseded plumbing smoke, 2 variants from 1 group at ~1.9K tokens):** Used the pre-fix mechanistic runner (`sum_logp` duplicated `first_token_logp`, parity checked 1 token's logp instead of full vocab logits, in-sample per-item head selection, no `run_manifest.json`). Treated as obsolete plumbing only; **never** cited as mechanistic evidence.
- **`results/pilot/bounded_think_smoke_v1` (plumbing smoke, `n=2` `niah_multivalue` items):** Confirms the bounded-thinking loop-closer hook runs end-to-end; `n=2` is plumbing only, not a candidate comparison.
- **Code & Design Fixes Landed (verified by `25/25` unit tests):**
  1. Implemented true teacher-forced multi-token likelihood (`sum_logp`, `token_logps`, `mean_logp`) with deep-copied preserved patched caches (`mechanistic.py`).
  2. Implemented true multi-hop endpoints (`", ".join(references)` with separate `root_sum_logp` vs. `downstream_hops_sum_logp` and per-hop breakdowns) plus safe `expect_missing` handling (`mechanistic.py`, `run_mechanistic_probe.py`).
  3. Added Phase 3 resumable, provenance-bound behavioral evaluation runner (`scripts/run_custom_probe_eval.py`) covering `factorial`, `short_evidence_control`, and `missing_evidence_control` with separate `short_control_success_subset` and Gate C contrast reporting.
  4. Fixed custom probe factorial isolation (`custom_probes.py`): shared per-group `background_start_idx`, nested distractor/hop slots with token-length-matched neutral fillers, exact fast-tokenizer `offset_mapping` spans, explicit `design_controls` confound disclosure, and early-diverging `vt_multihop` counterfactuals (swapping root values at fixed query instead of changing only the final query).
  5. Hardened provenance & immutability: `load_custom_probe_dataset` and `load_ruler_dataset` validate file-level & row-level SHA256 hashes; `run_mechanistic_probe.py` refuses to overwrite existing artifacts and writes a complete `run_manifest.json`.
  6. Strengthened mechanistic controls: full-vocab hook logit parity (`verify_hook_full_logit_parity`), non-overlapping post-divergence irrelevant-position selector (`select_irrelevant_position` + clean/corrupt L2 divergence guard), and leakage-free frozen head selection across semantic groups (`frozen_from_search_groups` default).
  7. Fixed custom exact-retrieval & multi-hop grader (`scoring.py`, `custom_strict_completion_v2`): explicit `Answer:`/`\boxed{}`/last-line extraction, strict alphanumeric boundary matching, multiple-conflicting-guess rejection, missing-evidence fabrication rejection, and multi-hop set precision/recall/F1 + root vs. downstream-hop breakdown.

## 6. Budget & Compute Used So Far
- **Paid compute / APIs spent:** **`$0.00`**
- **Local M1 Max compute used:** **`3.55` device-hours** (`0.08h` Gate A + `3.11h` 16K `think=on` + `0.33h` 16K `think=off` + `0.03h` pilot smokes `mech_smoke_v1` & `bounded_think_smoke_v1`; **`4.45` hrs remaining** in initial 8-hour local tranche).

## 7. Next Steps & Gate B Options (Awaiting Owner Direction)
Before Phase 4 attribution or Phase 5 intervention:
1. **Complete Phase 2/3 Behavioral Grounding (Gate C):**
   - Run a **matched-cap** (`max_new=2048`) `think=off` control on `16K` (resolving the `512`-cap confound) and generate/evaluate Phase 3 custom probes via `scripts/prepare_custom_probes.py` + `scripts/run_custom_probe_eval.py` (all variants: `factorial`, `short_evidence_control`, `missing_evidence_control`) to establish a clean, reproducible behavioral contrast (Gate C).
2. **Gate B Compute Route:**
   - **Option 1 — `$0` Local on M1 Max (`16K–64K`):** Escalate selected informative families to `32K`/`64K`, run Phase 3 behavioral controls + Phase 4 frozen-head mechanistic diagnosis on the 6 global layers, then select **one** Phase 5 intervention family (plus `no_change`) supported by the diagnosis (either causal-position global attention-logit scaling OR a bounded-thinking policy, not mixed together in the initial search). Scope of claims remains bounded to local MPS BF16 and the measured lengths (`<=64K`).
   - **Option 2 — Capped RunPod GPU Tranche (requires owner quote approval before any spend):** Adds `64K–128K` coverage and faster PyTorch CUDA mechanistic runs; requires obtaining a live quote and verifying LFM3/kernel/memory support first.

## 8. Decisions Log
- **2026-12-12 (Gate A):** Verified native PyTorch BF16 (`sdpa`) on M1 Max MPS through `64K`; raised screen output cap to `2048`.
- **2026-12-12 (Phase 2 speed):** Added exact on-device top-k/top-p sampling in `runner.py`, improving `temp=0.6` decode speed by `+29%` (`30 -> 38.5 tok/s`).
- **2026-12-12 (Phase 2 exploratory screen):** Completed `16K` 13-task dev subset (`260` items) + cap-confounded `think=off` check (`60` items, `max_new=512`).
- **2026-12-12 (Review audit & hardening):** Validated all 6 reviewer comments plus custom-grader v1 bug, memory-summary key bug, and overstated `STATUS.md` claims; implemented all code/grader/probe/runner/provenance fixes, regenerated derived `summary_v2.json` for affected Phase 2 runs without overwriting existing evidence, and verified `25/25` tests.

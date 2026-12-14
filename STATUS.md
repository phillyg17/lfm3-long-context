# Study Status, Budget, and Decisions (`STATUS.md`)

**Last Updated:** 2026-12-14  
**Project Root:** `/Users/phillyg/Desktop/Gemma 4/lfm3_long_context` (independent Git repository, cleanly separated from `wsp_scaling`)  
**Current Gate:** **STUDY COMPLETE (Gate F Passed/Closed) — `reports/final_report.md`, Figures 1–3, & Tables 1–3 Generated from Canonical Immutable Artifacts. H2 (`128K` Primary RULER) CONFIRMED (`+12.40 pp`, `[+3.10, +21.80]`, Holm `p = 0.021` boot / `0.045` McNemar, all 5/5 tasks improved, `0–0.5 MB` VRAM, `+0.57%` prefill); H1 (`64K` Primary) INCONCLUSIVE/NULL (`+1.70 pp`, `[-4.80, +8.30]`); Transfer A (`+6.67 pp`, `+20 pp` on both `dens100` cells); Transfer B (`0/0` regressions at `16.9K`); Both Short-Context Guards PASSED & Bit-Identical (IFEval `n=541` LB `-0.50 pp`, Short Tool `n=140` LB `-1.90 pp`). RunPod Permanently Terminated.**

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
- **`31/31` unit tests OK** (`tests/test_harness.py`, `tests/test_intervention_math.py`, `tests/test_ruler_adapter.py`, `tests/test_probes_and_mechanistic.py`), including hermetic tiny-`Lfm3ForCausalLM` end-to-end verification of full-vocab hook parity, exact multi-token teacher-forced likelihood (`sum_logp`) with preserved patched caches, multi-hop chain decomposition, frozen custom grader v2 edge cases, factorial background isolation, early-diverging VT counterfactuals, and hash-verified dataset loading.
- Thinking ON/OFF delimiters, cross-request state reset, recorded chunked/unchunked differences (numerical parity not yet validated), logit-scale hook verification (`noop=0.0`, `c0=0.0`, `c0.2=6.53125`, loud fail), and `4K → 64K` BF16 MPS memory/latency profiling completed (`results/pilot/smoke_v1`, `results/pilot/policy_64k_v1`).

## 4. Phase 2 Exploratory Results — Official 13-Task RULER `16K` Dev Subset
> **Scope note:** Small exploratory diagnostic subset (`16K` only, `n=20` per task, single seed `42`, local MPS BF16). This does **not** reproduce Liquid AI's published `128K` vLLM aggregate (`65.56`) or explain `128K` behavior.

### 4A. `16K` `think=on` Screen (`260` items, `max_new=2048`, `temp=0.6`, `top_p=0.95`, `seed=42`)
- **Artifacts:** `results/dev/ruler_16k_think_on_v1/{run_manifest.json,summary.json,summary_v2.json}` (`3.11 hrs` local MPS BF16, `38.5 tok/s`, maximum sampled MPS allocation `3520.7 MB`, driver `8288.6 MB`, RSS `793.0 MB`; note `summary_v2.json` regenerates the memory fields from immutable `raw/responses.jsonl` without altering `summary.json`).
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

### 4B. `16K` `think=off` Controls — Confounded (`max_new=512`) vs. Matched-Cap (`max_new=2048`) (`6 tasks × 10 = 60` paired items)
- **Confounded run (`max_new=512`):** `results/dev/ruler_16k_think_off_ctrl_v1/{run_manifest.json,summary.json,summary_v2.json,summary_v3.json}` (`0.33 hrs`).
- **Matched-cap run (`max_new=2048`):** `results/dev/ruler_16k_think_off_matched_cap_v1/{run_manifest.json,summary.json}` (`0.45 hrs` local MPS BF16, `38.3 tok/s`, max sampled MPS alloc `3520.7 MB`, driver `8288.6 MB`, process peak RSS `791.3 MB`).
- **Remaining Phase 2 item:** A bounded larger-cap (`>2048`) `think=on` sensitivity has not yet been run (`todo.md` §6 line 116 remains unchecked).

| Task (Paired `n=10`, seed=42) | `think=on` (`2048`) | `think=off` (`512`) | `think=off` (`2048`, matched) | Matched Delta (Off − On) | `think=off` (`2048`) Mean Out | `think=off` (`2048`) Cap / Spur `<think>` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `niah_single_3` | `70.0%` | `100.0%` | **`100.0%`** (`100.0%` str) | `+30.0 pp` | `25 tok` | `0%` / `0%` |
| `niah_multivalue` | `20.0%` | `100.0%` | **`100.0%`** (`100.0%` str) | `+80.0 pp` | `42 tok` | `0%` / `0%` |
| `vt` (4-hop chain) | `70.0%` | `50.0%` | **`50.0%`** (`50.0%` str) | `-20.0 pp` | `115 tok` | `0%` / `0%` |
| `cwe` | `0.0%` | `49.0%` (`4.0%` str) | **`50.0%`** (`16.0%` str) | `+50.0 pp` | `1,576 tok` | **`60%`** / `0%` |
| `fwe` | `0.0%` | `60.0%` (`50.0%` str) | **`60.0%`** (`50.0%` str) | `+60.0 pp` | `248 tok` | **`10%`** / `10%` |
| `qa_2` (HotpotQA) | `60.0%` | `70.0%` (`60.0%` str) | **`70.0%`** (`70.0%` str) | `+10.0 pp` | `439 tok` | **`0%`** / **`40%`** |

### 4C. Bounded Exploratory Observations at `16K` (Hypotheses for Phase 3–4, NOT Confirmed Root Causes)
1. **Unclosed `<think>` / repetition loops strongly depress `16K` `think=on` scores on several tasks:** Under matched `max_new=2048`, disabling thinking raised `niah_single_3` (`70% -> 100%`) and `niah_multivalue` (`20% -> 100%`) with `0%` cap hits, resolved ALL `qa_2` cap hits (`30% -> 0%`, strict `60% -> 70%`), and lifted `cwe`/`fwe` official scores to `50%`/`60%` (though `60%` of `cwe` items still rambled into the `2048` cap even with thinking off).
2. **Multi-hop pointer tracking (`vt`) degraded under matched-cap `think=off` (`70% -> 50%`, `0%` cap hits):** `6/10` items scored `0.20` (retrieving only the anchor variable without completing the 4 pointer hops).

### 4D. Phase 3 Custom Probe Behavioral Evals — `vt_multihop` (`4K` vs. `16K`, `10` groups × `8` variants = `80` items)
- **Dataset:** `data/probes/dev_vt_multihop_4k_16k` (`custom_probes_v2`, `items_manifest_sha256 = f8fdcbbf...`).
- **Runs Completed:**
  1. `results/dev/vt_multihop_behav_think_off_v1` (`80` items, `think=off`, `max_new=512`, `0.25 hrs`, grader `v2`): `short_evidence_control` hit `100%` cap (`0/10` pass) due to `512`-token truncation while tracing step-by-step.
  2. `results/dev/vt_multihop_behav_think_off_cap2048_v1` (`80` items, `think=off`, `max_new=2048`, `0.39 hrs`, grader `v3`):
     - **`short_evidence_control` (`177 tok`, `h4`):** **`80.0%` exact 4-hop match** (`8/10` passing groups; `100.0%` exact set match on all `8` closed items), **but `100%` disobeyed `think=off`** (emitting `1,593` mean tokens ending in a stray `</think>`).
     - **`L4096` & `L16384` factorial (`n=10` each):** Once embedded in an essay haystack, spontaneous scratchpad usage collapses (`spurious_think`: `100% -> 10% -> 0%`; `L16384` mean output drops to `18–49` tok at `h1`/`h4`), `root_accuracy` stays **`100.0%` (`60/60`)**, while `exact_set_match` collapses to **`0.0%`** at `L16384_h2`, `L16384_h4`, and `L4096_h4` (`primary_strict = 37.2%` at `L4096_h4`, `50.0%` at `L16384_h4`; `38.2%` / `54.1%` on the 8 short-passing groups).
     - **`missing_evidence_control` (`L4096`):** `70.0%` abstention (`7/10`; `3/10` hallucinated decoy variables).
  3. `results/dev/vt_multihop_behav_think_on_cap2048_g5_v1` (`g00..g04`, `40` items, `think=on`, `max_new=2048`, `0.62 hrs`, grader `v3`):
     - **`34/40` (`85.0%`) hit the `2048` cap inside unclosed `<think>`** (`primary_strict = 12.1%` overall; `0.0%` at `L16384_h2` & `L16384_h4`, `20.0%` on `short_evidence_control`, `0.0%` on `missing_evidence_control`).
     - **Critical trace audit:** Inside raw `<think>`, **`35/35` (`100.0%`!) of all non-missing items (`short`, `4K`, and `16K`, across `h1`, `h2`, AND `h4`!) ALREADY retrieved ALL gold hop variables (`root_in_think = 35/35`, `all_in_think = 35/35`, `hops_in_think = 100.0%`)**, and `21/35` haystack items (`60%`) subsequently fell into **verbatim Paul Graham essay copying** until hitting token `2048`!

| `vt_multihop` Cell (`max_new=2048`, grader `v3`) | `think=off` (`n=10`) Pri / Exact / Root / Hops | `think=off` (`n=10`) Cap / Spur `<think>` | `think=on` (`n=5`, `g00..g04`) Pri / Closed | `think=on` (`n=5`) All Hops in `<think>` / Verbatim Copy |
| :--- | :---: | :---: | :---: | :---: |
| `short_evidence_control` (`h4`) | **`80.0%`** / `80%` / `100%` / `100%` | `20%` / **`100%`** | `20.0%` / `1/5` | **`5/5 (100%)`** / `1/5` |
| `L4096_h1` | `66.7%` / `20%` / `100%` / `40%` | `10%` / `10%` | `0.0%` / `0/5` | **`5/5 (100%)`** / `3/5` |
| `L4096_h2` | `48.0%` / `10%` / `100%` / `35%` | `20%` / `10%` | `10.0%` / `1/5` | **`5/5 (100%)`** / `4/5` |
| `L4096_h4` | `37.2%` / `0%` / `100%` / `20%` | `10%` / `10%` | `6.7%` / `1/5` | **`5/5 (100%)`** / `3/5` |
| `L16384_h1` | `75.7%` / `40%` / `100%` / `60%` | `0%` / `0%` | `60.0%` / `3/5` | **`5/5 (100%)`** / `3/5` |
| `L16384_h2` | `57.4%` / `0%` / `100%` / `45%` | `10%` / `0%` | `0.0%` / `0/5` | **`5/5 (100%)`** / `3/5` |
| `L16384_h4` | `50.0%` / `0%` / `100%` / `42.5%` | `0%` / `0%` | `0.0%` / `0/5` | **`5/5 (100%)`** / `1/5` |
| `L4096_missing_ctrl` | `70.0%` / `70%` / — / — | `0%` / `10%` | `0.0%` / `0/5` | — / `4/5` |

- **Gate C Conclusion (at `4K–16K`):** We have established a **sharp, reproducible two-sided thinking-control dissociation** (NOT retrieval forgetting at `<=16K`): under `think=on`, `LFM3-1.7B` retrieves `100%` of the multi-hop chain inside `<think>` and then fails via `<think>` non-termination / verbatim haystack copying (`85%` cap hit); under `think=off`, haystack copying vanishes but haystack length suppresses scratchpad computation (`spurious_think` `100% -> 0%`), collapsing 4-hop exact match from `80% -> 0%` while root retrieval stays `100%`.

### 4E. Gate B Cloud Escalation — `64K` & `128K` 13-Task Official RULER (`think=off`, RTX PRO 4500 Blackwell CUDA BF16)
- **Hardware & Runtime:** RunPod `NVIDIA RTX PRO 4500 Blackwell` (`32 GB` GDDR7, `sm_120`, `torch 2.15.0+cu132`, `CUDA 13.2`, `sdpa`, Triton `lfm3_conv_active=True`, full-vocab hook parity = `0.0` across all `128,000` logits; `results/pilot/cuda_bench_v1/bench.json`).
- **Measured CUDA BF16 throughput (`ch=4096`, `logits_to_keep=1`):** Prefill `23,135 tok/s` (`16K`, `0.70s`), `13,831 tok/s` (`64K`, `4.67s`), `8,994 tok/s` (`128K`, `14.43s`); eager `batch=1` decode `~32–36 tok/s` (Python launch-bound). Peak CUDA allocated VRAM: `5.97 GB` (`64K`) and `8.51 GB` (`128K`).
- **Artifacts (SHA256-verified locally):**
  - `results/dev/ruler_64k_think_off_cuda_v1` (`13 tasks × 10 = 130` items, `max_new=2048`, `29.2 min`): **Macro Official = `73.62%`** | **Macro Strict = `72.85%`**
  - `results/dev/ruler_128k_think_off_cuda_v1` (`13 tasks × 10 = 130` items, `max_new=512`, `39.3 min`): **Macro Official = `67.95%`** | **Macro Strict = `66.15%`**

| Task (`n=10/task` at `64K`/`128K`, `think=off`) | `16K` Ref (`n=20` on / `n=10` off) | `64K` (`max=2048`) Off / Str | `128K` (`max=512`) Off / Str | Observed Failure Mechanism at `64K–128K` |
| :--- | :---: | :---: | :---: | :--- |
| `niah_single_1` | `100.0%` (on) | `100.0%` / `100.0%` | **`100.0%`** / `100.0%` | Ceiling through `128K` (`3` tok) |
| `niah_single_2` | `95.0%` (on) | `100.0%` / `100.0%` | **`100.0%`** / `100.0%` | Ceiling through `128K` (`3` tok) |
| `niah_single_3` | `100.0%` (off) | `100.0%` / `100.0%` | **`100.0%`** / `100.0%` | Ceiling through `128K` |
| `niah_multikey_1` | `95.0%` (on) | `100.0%` / `100.0%` | **`100.0%`** / `100.0%` | Ceiling through `128K` (prose haystack) |
| **`niah_multikey_2`** | `100.0%` (on) | **`80.0%`** / `80.0%` | **`40.0%`** / `40.0%` | **Dense competing key-value interference** (`0%` cap; emits wrong distractor number) |
| **`niah_multikey_3`** | `90.0%` (on) | **`0.0%`** / `0.0%` | **`0.0%`** / `0.0%` | **Total dense UUID-key interference collapse** (`~1K–2K` competing UUIDs; emits distractor UUID or washes out) |
| `niah_multivalue` | `100.0%` (off) | `100.0%` / `100.0%` | **`100.0%`** / `100.0%` | Ceiling through `128K` |
| `niah_multiquery` | `93.75%` (on) | `100.0%` / `100.0%` | **`100.0%`** / `100.0%` | Ceiling through `128K` |
| `vt` | `50.0%` (off) / `60%` (on) | `94.0%` / `94.0%` | **`90.0%`** / `90.0%` | Strong at `64K–128K` (`0%` cap) |
| **`cwe`** | `50.0%` (off) | **`3.0%`** / `3.0%` | **`0.0%`** / `0.0%` | **Total global frequency-aggregation collapse** |
| `fwe` | `60.0%` (off) | `40.0%` / `40.0%` | `63.3%` / `50.0%` | Partial aggregation + spurious `<think>` |
| **`qa_1`** | `70.0%` (on) | **`60.0%`** / `50.0%` | **`50.0%`** / `40.0%` | Gradual multi-doc retrieval degradation |
| **`qa_2`** | `70.0%` (off) | **`80.0%`** / `80.0%` | **`40.0%`** / `40.0%` | Sharp `64K -> 128K` multi-hop QA drop (`30%` cap at `512`) |

- **Diagnostic Synthesis (`16K → 32K → 64K → 128K`):** Every prose-haystack NIAH task (`niah_single_1/2/3`, `niah_multikey_1`, `niah_multivalue`, `niah_multiquery`) stays at **`100.0%` all the way to `128K`** once `<think>` loops are removed! The entire `128K` degradation (`67.95%`, closely tracking Liquid AI's published `65.56%` aggregate on a small `n=10/task` diagnostic subset) is driven specifically by **dense competing-key interference (`niah_multikey_2`: `100% [16K] -> 100% [32K] -> 80% [64K] -> 40% [128K]`; `niah_multikey_3`: `90% [16K] -> 50% off / 10% str [32K] -> 0% [64K] -> 0% [128K]`)**, **global frequency aggregation (`cwe`: `50% -> 3% -> 0%`)**, and **multi-doc QA (`qa_1/qa_2`: `70% -> 50%/40%`)**. This cleanly motivates **Phase 4** 6-global-layer attention/partial-RoPE/gate attribution on dense key-value interference and **Phase 5** training-free causal-position global attention-logit scaling (`c in {0, 0.05, 0.10, 0.20}`, `L0 = 8192`).

### 4F. Local Prep Completion (Gate A FP32 Parity, `32K` Multikey Cliff, & Phase 4–6 Tooling)
1. **Gate A Numerical Chunk Parity Passed (`results/pilot/smoke_fp32_parity_v1/pilot_smoke_summary.json`):** Running `run_pilot_smoke.py --device mps --dtype float32 --chunk-parity-atol 1e-4` achieved `max_abs_diff = 0.00009` (`< 1e-4`), `top1_match = True`, `exact_text_match = True` for baseline AND `c02_chunk128_parity_diff = 0.00009` (`< 1e-4`) with `c=0.2` causal logit scaling (`noop=0.0`, `c0=0.0`, `c0.2_delta=6.6043`). Confirms earlier BF16 diffs (`0.3125`/`0.47656`) were BF16 rounding order rather than cache/offset bugs.
2. **Local `32K` Multikey Cliff (`results/dev/ruler_32k_mk_think_off_v1/summary.json`, `n=20`, `12.5 min` MPS BF16):**
   - `niah_multikey_2`: **`100.0%` official / `100.0%` strict** (`0%` cap, `16 tok`).
   - `niah_multikey_3`: **`50.0%` official / `10.0%` strict** (`90%` hit `256` cap; raw inspection shows a split between finding the target UUID then rambling in prose vs. losing the target UUID and listing competing distractor UUIDs).
3. **Phase 4–6 Local Tooling, Datasets, & Artifacts Built (`41/41` unit tests pass):**
   - Added `dense_kv_interference` probe family (`custom_probes.py`) with `O(M log L)` bisect spans, partition-disjoint UUIDs/keys/values, dedicated neutral control anchor block at depth `0.65`, and memory-efficient GQA `decompose_qk_logits` + `O(M log M)` `select_irrelevant_position` (`mechanistic.py`).
   - Built `data/probes/dev_dense_kv_uuid_16k_64k` (`80` items, up to `1,141` competing UUIDs at `64K`, verified `min_irrel_dist >= 17` across all `60` factorial items) and untouched `data/probes/confirm_transfer_record_16k_64k` (`60` items, unseen `ARCHIVE_ENTRY` template, strictly disjoint from all `dev` datasets).
   - Built validated paired statistical inference (`src/lfm3_lc/stats.py` with Tango 1998 paired score CI handling sparse/zero discordance, exact McNemar, Holm-Bonferroni, task-stratified & group-clustered paired bootstrap) + `scripts/analyze_paired_comparison.py`.
   - Built native LFM3 `<tool_call>` executable tool-call preservation (`short_tool_preservation`, `926` tok) + long-context multi-turn agent-history transfer (`long_agent_tool_history`, `16,914` tok `> L0=8192`) in `src/lfm3_lc/tool_eval.py` & `scripts/run_tool_preservation.py`, plus official 25/25 Google IFEval strict prompt-level verifier (`src/lfm3_lc/ifeval_eval.py`, `scripts/run_ifeval_preservation.py`, pinned `data/ifeval/input_data.jsonl`, `541` prompts).
   - Generated Figure 1 (`reports/figures/fig1_ruler_screen.png`) & Table 1 (`reports/tables/table1_ruler_screen.md`) via `scripts/build_report_artifacts.py`, drafted `protocols/confirmation_v1_template.md`, and assembled turnkey RunPod script `scripts/runpod_phase4_5_6.sh`.

### 4G. Phase 4 Mechanistic Attribution — Dense Competing-Key Interference (`16K` & `64K`, RTX PRO 4500 CUDA BF16)
- **Behavioral Gate C (`results/dev/dense_kv_uuid_behav_think_off_cuda_v1`, `80` items, `5.3 min`, SHA256-verified):**
  - `short_evidence_control` (`585` tok, `8` distractors): **`100.0%` (`10/10` passing groups)**
  - `L16384_dens0` (`17.9K` tok, `0` dist) → `L16384_dens25` (`17.4K`, `70` dist) → `L16384_dens100` (`16.1K`, `279` dist): **`100.0% → 90.0% → 20.0%`** strict (`30.0%` raw)
  - `L65536_dens0` (`72.7K` tok, `0` dist) → `L65536_dens25` (`70.6K`, `285` dist) → `L65536_dens100` (`64.5K`, `1,141` dist): **`100.0% → 80.0% → 0.0%`** (`0/10`)
  - `L16384_missing_ctrl`: **`0.0%` abstention** (`10/10` hallucinated a distractor UUID instead of `NOT_FOUND`).
  - **Key dissociation:** Pure length/RoPE distance (`72.7K` tokens, `54.6K` distance) remains `100%`; even more striking, `L16384_dens100` (`279` packed UUIDs → `20%`) collapses far worse than `L65536_dens25` (`285` spaced UUIDs at 4× distance → `80%`).
- **6-Global-Layer Telemetry & Leakage-Free Frozen-Head Patching (`results/dev/dense_kv_uuid_mech_64k_cuda_v1`, `60` factorial items, `16.7 min`, `full_vocab_max_abs_logit_diff = 0.0` across `128,000` logits, `max_abs_identity_ctrl_delta = 0.0`, Figure 2 & Table 2 generated):**
  - **Retrieval head localization:** Frozen search on `g00..g04` (`30` items) places **6 of top-8 retrieval heads in Layer 14** (`H15, H12, H9, H2, H5, H14`) and **2 in Layer 22** (`H15, H11`). At `dens0`, Layer 14 max head evidence mass holds steady from `0.894` (`16K`) to `0.848` (`64K`).
  - **NoPE vs. RoPE decomposition:** At Layer 14 (`dens25`, where retrieval still succeeds), retrieval is driven overwhelmingly by the **64 unrotated NoPE content channels `[32..63, 96..127]`** (`L16384_dens25`: `margin_nope = +2.195` vs `margin_rot = +0.005`; `L65536_dens25`: `margin_nope = +0.580` vs `margin_rot = +0.107`).
  - **Dense-crowding collapse mechanism:** Under `dens100`, Layer 14 evidence mass collapses **700×** (`0.848 → 0.0012` at `64K`; `0.894 → 0.0137` at `16K`), distractor mass surges to `0.60` (`0.91` at L18), normalized entropy rises (`0.329 → 0.615`), and **Layer 14's NoPE content margin flips strongly negative** (`+2.195 → -0.973` at `16K`; `+0.580 → -2.017` at `64K`).
  - **Gate hypothesis falsified:** Layer 14 top-head sigmoid gate values stay flat (`0.317` at `L65536_dens0` vs `0.338` at `L65536_dens100`), and `gate_only` / `gate_force_one` patching deltas are negligible (`+0.074` / `+0.048` vs `205.4`-nat clean/corrupt gap).
  - **Honest patching limit:** Single-position (`q_pos`) patching of top-8 frozen heads produced negligible full-UUID-list `sum_logp` transfer (`rescue = +0.017`, `disrupt = -0.136`, comparable to `unrel_head = +0.121`), expected because a ~20-token UUID shares its prefix byte (`d1`) and copies tokens `2..20` directly from the KV cache during continuation rather than via a single pre-answer query vector.
- **Gate D Falsifiable Prediction for Phase 5 (`global_logit_scale`, `L0=8192`, `c in {0, 0.05, 0.10, 0.20}`):** Uniform global logit sharpening can help regimes where evidence retains a **positive Q·K margin diluted by diffuse softmax mass** (`L65536_dens25`, `niah_multikey_2`), but is predicted **not** to rescue regimes where Layer 14's NoPE margin has already inverted negative (`L65536_dens100`, `niah_multikey_3`).

### 4H. Phase 5 Dev Sweep — Global-Layer Causal Attention-Logit Scaling (`64K` & `128K`, RTX PRO 4500 CUDA BF16)
- **Evaluated family:** `global_logit_scale` (`s_t = min(1.5, 1 + c * ln(max(1, N_t / 8192)))`, applied ONLY on global layers `[2, 6, 10, 14, 18, 22]` after QK-norm & RoPE, before softmax; `c in {0, 0.05, 0.10, 0.20}`; `5` failing RULER tasks × `10` dev items = `50` items/length, `think=off`, `max_new=512`, `temp=0.6`, `top_p=0.95`, `seed=42`, `ch=4096`).
- **Artifacts (all SHA256-verified locally):**
  - `64K`: `results/dev/p5_64k_{c0_baseline,c0p05,c0p10,c0p20}_v1` + `results/dev/p5_64k_paired_sweep_v1.json`
  - `128K`: `results/dev/p5_128k_{c0_baseline,c0p05,c0p10,c0p20}_v1` + `results/dev/p5_128k_paired_sweep_v1.json`

| Setting (`L0=8192`) | `64K` Off (Δ, 95% Paired CI) | `64K` Str (Δ) | `128K` Off (Δ, 95% Paired CI) | `128K` Str (Δ) | Combined Off Δ | Prefill Overhead | `128K` Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`no_change` (`c=0`)** | `40.60%` | `36.60%` | `26.00%` | `24.00%` | — | `0.00%` | `8462.9 MB` |
| **`c = 0.05`** | `45.60%` (`+5.0 pp`, `[-2.0, +12.6]`) | `+4.2 pp` | **`36.00%` (`+10.0 pp`, `[+2.0, +18.0]`)** | **`+4.0 pp`** | `+7.50 pp` | `-0.18%` | `8462.5 MB` |
| **`c = 0.10`** *(Gate E winner)* | **`49.60%` (`+9.0 pp`, `[+0.6, +17.8]`)** | **`+5.4 pp`** | **`34.40%` (`+8.4 pp`, `[+2.2, +16.2]`)** | `+2.4 pp` | **`+8.70 pp`** | **`-0.10%`** | **`8462.5 MB`** |
| **`c = 0.20`** *(overshoots)* | `43.20%` (`+2.6 pp`, `[-8.2, +13.6]`) | `-2.6 pp` | `28.60%` (`+2.6 pp`, `[-7.4, +12.8]`) | `-4.0 pp` | `+2.60 pp` | `-0.22%` | `8462.5 MB` |

- **Gate E Selection & Mechanistic Alignment:** **`c = 0.10`** is selected as the single Phase 6 confirmation candidate: highest combined official gain (`+8.70 pp`), strictly positive 95% paired CI at **both** `64K` (`[+0.6, +17.8]`) and `128K` (`[+2.2, +16.2]`), **zero official task regressions** at either length (`cwe +15/+2 pp`, `qa_1 +10/+20 pp`, `qa_2 +10/+20 pp`, `mk_3 +10/0 pp`, `mk_2 0/0 pp`), and **zero prefill latency or VRAM overhead** (`0.0 MB` extra VRAM). As predicted by Phase 4, logit sharpening strongly lifts diffuse-attention tasks (`qa_1`, `qa_2`, `cwe`), while leaving extreme negative-margin dense-UUID crowding (`niah_multikey_3`) near floor (`0–10%`) and overshooting at `c = 0.20`.

### 4I. Phase 6 Locked Holdout Confirmation & Gate F Decisions (`protocols/confirmation_v1.md`, `sha256 = 741fd8a2...`)
- **Pre-Lock Discipline:** `protocols/confirmation_v1.md` was committed at `f803157` BEFORE generating any `confirm` RULER data (`PARTITION_SEED_BASE = 50,000`, `qa_pre_samples = 400`). All RunPod artifacts were pulled locally and SHA256-verified before pod termination; both short-context preservation guards ran locally on M1 Max MPS BF16.

| Locked Endpoint (`c = 0.10, L0 = 8192`) | `n` | Base | Cand | Δ (pp) | 95% CI / 1-Sided LB | `b / c` | Gate F Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **H2: `128K` Primary RULER** (`official`) | 100 | `35.20%` | **`47.60%`** | **`+12.40`** | `[+3.10, +21.80]` | **`18 / 6`** | **CONFIRMED** (`p_Holm = 0.0208` boot / `0.0453` McNemar; all 5/5 tasks improved: `mk_2 +25`, `qa_1 +15`, `qa_2 +10`, `mk_3 +10`, `cwe +2`) |
| H2 Secondary (`strict`) | 100 | `29.10%` | `35.00%` | `+5.90` | `[-3.20, +15.70]` | `15 / 9` | Positive secondary (`mk_3`/`cwe`/`qa_1` cap hits at `512`) |
| **H1: `64K` Primary RULER** (`official`) | 100 | `49.00%` | `50.70%` | `+1.70` | `[-4.80, +8.30]` | `6 / 6` | **INCONCLUSIVE / NULL** (`mk_2 +10`, `mk_3 +10`, `cwe +8.5`; `qa_1 -15`, `qa_2 -5`) |
| H1 Secondary (`strict`) | 100 | `36.00%` | `39.00%` | `+3.00` | `[-5.00, +11.00]` | `11 / 8` | Inconclusive secondary |
| **Transfer A:** Unseen `ARCHIVE_ENTRY` | 60 | `51.67%` | **`58.33%`** | **`+6.67`** | `[+0.00, +13.33]` (cluster) | **`5 / 1`** | **Directional transfer** (`+20 pp` on both `16K` & `64K` `dens100`; `0` regressions) |
| **Transfer B:** `16.9K` Agent History (`>L0`) | 30 | `90.00%` | `90.00%` | `+0.00` | Tango LB `-8.27 pp` | `0 / 0` | **Zero regressions** (descriptive at `n=30`) |
| **Guard #1:** Official IFEval (`25/25`) | 541 | `66.17%` | `66.17%` | `+0.00` | Tango LB **`-0.50 pp`** | **`0 / 0`** | **PASSED** (`> -2.0 pp`; bit-identical `graded_jsonl_sha256 = 82b62635...`) |
| **Guard #2:** Short Native Tool-Call | 140 | `99.29%` | `99.29%` | `+0.00` | Tango LB **`-1.90 pp`** | **`0 / 0`** | **PASSED** (`> -2.0 pp`; bit-identical `graded_jsonl_sha256 = da9b6f74...`) |
| **Timing/VRAM (`64K`, 3× alternating)** | 5×3 | `4.6758s` | `4.7024s` | `+0.57%` | `5751.9` vs `5751.9 MB` | — | **`0.0 MB` extra VRAM**, `+27 ms` prefill (`+0.5 MB` / `+0.57%` at `128K`) |

## 5. Affected Runs, Superseded Smokes, & Audit Fixes (2026-12-12)
Per `todo.md` §3, immutable run directories were **never overwritten**:
- **`results/dev/ruler_16k_think_on_v1` & `results/dev/ruler_16k_think_off_ctrl_v1`:** Original `summary.json` recorded `0.0` for `peak_mps_allocated_mb`, `peak_mps_driver_mb`, `peak_rss_mb` due to a summary key-name bug fixed in `cb41b0c`. Derived `summary_v2.json` files were generated from immutable `raw/responses.jsonl` and `raw/graded.jsonl`, retaining `summary.json` untouched.
- **`results/pilot/mech_smoke_v1` (superseded plumbing smoke, 2 variants from 1 group at ~1.9K tokens):** Used the pre-fix mechanistic runner (`sum_logp` duplicated `first_token_logp`, parity checked 1 token's logp instead of full vocab logits, in-sample per-item head selection, no `run_manifest.json`). Treated as obsolete plumbing only; **never** cited as mechanistic evidence.
- **`results/pilot/bounded_think_smoke_v1` (plumbing smoke, `n=2` `niah_multivalue` items):** Confirms the bounded-thinking loop-closer hook runs end-to-end; `n=2` is plumbing only, not a candidate comparison.
- **Code & Design Fixes Landed (verified by `25/25` unit tests):**
  1. Implemented true teacher-forced multi-token likelihood (`sum_logp`, `token_logps`, `mean_logp`) with deep-copied preserved patched caches (`mechanistic.py`).
  2. Implemented true multi-hop endpoints (`", ".join(references)` with separate `root_sum_logp` vs. `downstream_hops_sum_logp` and per-hop breakdowns) plus safe `expect_missing` handling (`mechanistic.py`, `run_mechanistic_probe.py`).
  3. Added Phase 3 resumable, provenance-bound behavioral evaluation runner (`scripts/run_custom_probe_eval.py`) covering `factorial`, `short_evidence_control`, and `missing_evidence_control` with separate `short_control_success_subset` and Gate C contrast reporting.
  4. Fixed custom probe factorial isolation (`custom_probes.py`): shared per-group `background_start_idx`, nested distractor/hop slots with fixed neutral fillers (not token-length matched), exact fast-tokenizer `offset_mapping` spans, explicit `design_controls` confound disclosure, and early-diverging `vt_multihop` counterfactuals (swapping root values at fixed query instead of changing only the final query).
  5. Hardened provenance & immutability: `load_custom_probe_dataset` and `load_ruler_dataset` validate file-level & row-level SHA256 hashes; `run_mechanistic_probe.py` refuses to overwrite existing artifacts and writes a complete `run_manifest.json`.
  6. Strengthened mechanistic controls: full-vocab hook logit parity (`verify_hook_full_logit_parity`), non-overlapping post-divergence irrelevant-position selector (`select_irrelevant_position` + clean/corrupt L2 divergence guard), and leakage-free frozen head selection across semantic groups (`frozen_from_search_groups` default).
  7. Fixed custom exact-retrieval & multi-hop grader (`scoring.py`, `custom_strict_completion_v2`): explicit `Answer:`/`\boxed{}`/last-line extraction, strict alphanumeric boundary matching, multiple-conflicting-guess rejection, missing-evidence fabrication rejection, and multi-hop set precision/recall/F1 + root vs. downstream-hop breakdown.

## 6. Final Compute Ledger
- **Local M1 Max compute used (`$0`):** **`~9.05` device-hours** total (`5.48h` Phases 0–3 + `0.14h` short tool preservation `2×140` + `1.88h` IFEval baseline `541` + `1.54h` IFEval `c=0.10` `541`).
- **RunPod RTX PRO 4500 Blackwell compute used (ALL PODS PERMANENTLY TERMINATED):**
  - Tranche 1 (`64K` & `128K` 13-task screens): `~1.5` pod-hours.
  - Tranche 2 (Phase 4 + Phase 5 dev sweeps): `~2.3` pod-hours.
  - Tranche 3 (Phase 6 locked confirmation: `64K` `2×100` + `128K` `2×100` + Transfer A `2×60` + Transfer B `2×30` + 3× counterbalanced timing): `~2.0` pod-hours.
  - **Total cloud GPU time:** `~5.8` RTX PRO 4500 pod-hours.

## 7. Final Deliverables & Next Optional Follow-Ups
- **Completed Deliverables:** [`reports/final_report.md`](reports/final_report.md), [`reports/figures/fig1_ruler_screen.png`](reports/figures/fig1_ruler_screen.png), [`reports/figures/fig2_mechanistic_diagnosis.png`](reports/figures/fig2_mechanistic_diagnosis.png), [`reports/figures/fig3_paired_confirmation.png`](reports/figures/fig3_paired_confirmation.png), [`reports/tables/table1_ruler_screen.md`](reports/tables/table1_ruler_screen.md), [`reports/tables/table2_mechanistic.md`](reports/tables/table2_mechanistic.md), [`reports/tables/table3_confirmation.md`](reports/tables/table3_confirmation.md), [`protocols/confirmation_v1.md`](protocols/confirmation_v1.md), and `41/41` passing unit tests.
- **Deferred Follow-Ups (Outside Inference-Only Study Scope):**
  1. Multi-seed (`3+` seeds) and vLLM/FlashAttention/FP8 replication of `c = 0.10` at `128K` and `256K`.
  2. Lightweight on-policy distillation / LoRA fine-tuning specifically targeting negative-NoPE-margin dense-UUID crowding (`niah_multikey_3`) and `cwe` on freshly isolated training data.

## 8. Decisions Log
- **2026-12-12 (Gate A):** Verified native PyTorch BF16 (`sdpa`) on M1 Max MPS through `64K`; raised screen output cap to `2048`.
- **2026-12-12 (Phase 2 speed):** Added exact on-device top-k/top-p sampling in `runner.py`, improving `temp=0.6` decode speed by `+29%` (`30 -> 38.5 tok/s`).
- **2026-12-12 (Phase 2 exploratory screen):** Completed `16K` 13-task dev subset (`260` items) + cap-confounded `think=off` check (`60` items, `max_new=512`).
- **2026-12-12 (Review audit & hardening):** Validated all 6 reviewer comments plus custom-grader v1 bug, memory-summary key bug, and overstated `STATUS.md` claims; implemented all code/grader/probe/runner/provenance fixes, regenerated derived `summary_v2.json` for affected Phase 2 runs without overwriting existing evidence, and verified `25/25` tests.

## 9. Follow-up safeguards (December 12, 2026)

- Both behavioral runners now reject completed runs even with `--resume`; summary creation is exclusive. New run bindings hash the entrypoint and all project source modules, plus device/host/runtime identities. Old incomplete runs without these identities are intentionally not resumable under this implementation; retain their artifacts and use a new run version. The already-running matched-cap process was not interrupted or modified.
- Imported frozen-head files must declare nonempty, unique search groups disjoint from evaluation groups. Unknown provenance or overlap now fails before model loading. The default within-run search/evaluation split remains available.
- Neutral fillers preserve sentence slots, not exact token counts. Residual length/distance differences remain recorded and disclosed; no isolated distance-only claim is supported.
- New summaries use `max_sampled_mps_allocated_mb`, `max_sampled_mps_driver_mb`, and `process_lifetime_peak_rss_mb`; unavailable metrics are null. MPS within-request peaks remain unmeasured. The two original 16K development runs now have separately derived `summary_v3.json` files with source hashes; original summaries and raw files are retained. Reproduce with `scripts/rederive_ruler_summary.py` and a new output filename.
- The smoke runner now enforces finite chunk-parity tolerance (strict default `1e-4`), top-1 agreement for baseline/scaling, and baseline generated-text agreement. It records the threshold in passing results. The historical BF16 differences (`0.3125`, `0.47656`) do not pass this default; Gate A numerical parity remains pending. Any different tolerance needs a documented numerical justification before a fresh versioned smoke, not adjustment merely to pass.
- Validation: 31 tests passed, including source/device binding changes, frozen-group overlap, immutable summaries, honest memory labels, and parity rejection. No full-checkpoint inference was launched for this follow-up.

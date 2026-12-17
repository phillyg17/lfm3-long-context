# LFM3 research log

**17 December 2026 · Keep the original checkpoint.** The adapter improved 128K final-answer accuracy by 6.15 percentage points. Dense UUID retrieval, multiquery accuracy and peak memory missed the adoption requirements.

[Project overview](README.md) · [Experiment history](reports/study_history.md) · [Corrected final report](reports/phase3_lora/final_closeout_report.md) · [Audit](reports/phase3_lora_audit/AUDIT.md)

## Reading the log

This is a chronological record of the work. Earlier decisions, next steps and resource estimates reflect what was known at the time. Phase numbers restart in the retrieval study. Use the study names below to distinguish them.

| Dates in December 2026 | Sections | Question and outcome |
|---|---|---|
| 12–14 | 1–9 | [Initial diagnosis and scaling](reports/final_report.md). A five-task gain at 128K led to a scoring review. |
| 14–15 | 10 | [Broader validation](reports/validation_v2/report.md). Scaling missed the 13-task target. |
| 15 | 11–12 | [Position and query tests](reports/retrieval_v3/phase1b/report.md). Recognition and unaided generation diverged. |
| 16 | 13–16 | [Decoding](reports/retrieval_v3/phase2a/report.md) and [record density](reports/retrieval_v3/phase2b1/report.md). Shortening answers left accuracy unchanged. More competing records reduced accuracy. |
| 16 | 17–20 | [Attention masking](reports/retrieval_v3/phase2c1/report.md) and [input selection](reports/retrieval_v3/phase2c2_followup/report.md). Selection helped exact-key tables, with inconclusive controls. |
| 16–17 | 21 | [Attention LoRA](reports/phase3_lora/final_closeout_report.md). The matched local rerun reproduced the tool scores. The adoption decision held. |

**Measurement note.** The original layer 14 attention measures and the later UUID-only measures use different token sets. See the [probe correction](reports/retrieval_v3/phase1.md) before comparing them.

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

## 10. Validation v2 Follow-Up Log (`todo_compute_plan.md` & `todo_benchmark_validation.md`)

### 10A. Mac-1 Completed (`2026-12-14`, `$0` Local)
- **Preflight Verified:** Git base `5d542d0`, `protocols/confirmation_v1.md` SHA256 `741fd8a29534099a3615969b58da7095d843e43502e9186a82a239974032594c` unchanged, offline Modal preflight passed (`13 prompts, 2 arms`), **`51/51` unit tests pass** (`+10` new reference-blind `final_answer_correct_v1` regression tests in `tests/test_final_answer_scorer.py`).
- **Delivered:** `src/lfm3_lc/final_answer_scorer.py` (`sha256 = c799176e...`), CLI `scripts/score_final_answer.py`, derived item scores in `results/validation_v2/scoring_audit/`, and full blinded audit in [`reports/validation_v2/scoring_audit.md`](reports/validation_v2/scoring_audit.md).
- **Critical Findings:**
  1. Reproduced exact **`+6.50 pp`** cap-hit contribution to Phase 6 `128K`'s `+12.40 pp` official gain (`qa_1 +15 pp`, `qa_2 +10 pp`, `cwe +2.5 pp`, `mk_3 +5.0 pp`, `mk_2 0.0 pp`; caps `23 → 45`).
  2. Under `final_answer_correct_v1`, Phase 6 `128K` `niah_multikey_3` (`0.0% → 0.0%`) and `cwe` (`0.0% → 0.0%`) drop to zero completed correct answers (`mk_3_0003` concluded with wrong UUID `56b015c2-...`); `niah_multikey_2` retains `+25.0 pp` (`40% → 65%`, `0` caps). Mechanical `FAC` macro is `16.0% → 28.0%` (`+12.0 pp`, `17/5`), **but** blinded inspection shows `4` of `9` QA FAC wins (`qa_1_0002/0010/0018`, `qa_2_0010`) were concise sentence-wrapped baseline answers vs. bare scaled aliases; excluding those 4 leaves `13/5` (`+8.0 pp`).
  3. Separate Modal L4 pilot (`n=13`, cap `512`): baseline `84.6% Off / 76.9% Str / 61.5% FAC` (caught `vt` incomplete `VAR` chain and capped `qa_2` No/Yes contradiction; `niah_multiquery` prompt-verified exact) vs. scaled `84.6% Off / 69.2% Str / 69.2% FAC` (`4` caps vs `2`).
- **Budget Ledgers Initialized:** Local M1 Max `$0`; Modal credits used since pilot `$0.00` (pilot subprocess est. `$0.294`); RunPod `$0.00` spent (`$8.00` prepaid balance untouched).
- **Next:** `Mac-2a`, `Mac-2b`, `Mac-2c` (isolated v2 splits with QA article/HotpotQA-group stratification, `modal_validation.py`, `runpod_validation.sh`, `validation_manifest.py`, recovery tests).

### 10B. Mac-2 Completed (`2026-12-14`, `$0` Local)
- **QA Source Stratification & Data Isolation (`data/validation_v2/qa_source_allocation.json`, `sha256 = a17372ab...`; `data/validation_v2/data_isolation_audit.json`):**
  - Excluded all 3 v1 SQuAD articles (`Computational_complexity_theory`, `Normans`, `Southern_California`) and all v1 HotpotQA supporting-title components (`pilot [0..19]`, `dev [100..119]`, `confirm [400..419]`).
  - Reserved `v2_confirm` FIRST (`20` SQuAD articles / `500` Qs, max share `5.0%`; `500` HotpotQA disjoint title components) and `v2_transfer` (`100` HotpotQA disjoint components), leaving `5,382` untouched HotpotQA components unused.
  - Generated 3 isolated `131072`-token v2 datasets with provenance-checked `.prep_meta.json` reuse and verified `post_template_input_tokens + 4096 <= 262144`:
    - `data/validation_v2/v2_timing_128k` (`12` items, `6` tasks, `items_manifest_sha256 = 3b6e3fe4...`, `qa_1` 2 articles / `qa_2` 2 components)
    - `data/validation_v2/v2_cap_dev_128k` (`70` items, `5` hard + `2` controls, `items_manifest_sha256 = 89da339b...`, `qa_1` 5 articles / 10 paragraphs max share `20%`, `qa_2` 10 components)
    - `data/validation_v2/v2_screen_128k` (`260` items, all `13` tasks × `20`, `items_manifest_sha256 = 84e463cb...`, `qa_1` 5 articles / 20 paragraphs max share `20%`, `qa_2` 20 components)
  - Cross-split + v1 audit (`753` v1 prompt hashes, `489` v1 synthetic bindings): **`audit_passed = True`, `0` collisions, `0` reserved confirm/transfer overlaps**.
- **Execution Tools, Recovery Tests, & Locked Protocol:**
  - Built `scripts/validation_manifest.py`, `scripts/modal_validation.py`, `scripts/runpod_validation.sh`, `src/lfm3_lc/cap_views.py`, `scripts/audit_v2_data_isolation.py`, and optional `--save-token-ids` / `--suppress-live-scores` in `run_ruler_screen.py`.
  - **`54/54` unit tests pass** (including dropped shard, duplicate, corrupt prompt, mismatched seed, tampered hash, attempt recovery, cap-view boundary semantics, and QA stratification disjointness in `tests/test_validation_v2_infra.py`).
  - Locked `protocols/output_budget_v2.md` (`sha256 = fe08cea90a2a47d0592a7c19f2077a95e88a52916acb7d7fdc1185ed2273a1fb`).
  - Initialized separate ledgers (`results/validation_v2/runpod_ledger.json`, Modal monthly billing baseline verified via CLI = `$0.3082` total: `$0.0056` gpu-check + `$0.3026` pilot).
- **Launched Concurrently:** `Modal-1` (`shard_000` of `v2_timing_128k`, 6 pairs at `cap=4096` with `--save-token-ids`, L4) running now!
- **Pre-Large-Batch Guardrails Added & Verified (`57/57` unit tests pass):**
  1. **Persistent Cumulative Modal Spending Gate (`src/lfm3_lc/modal_budget.py` + `scripts/modal_validation.py`):** Loads `results/validation_v2/modal_ledger.json` across restarts, enforces `min($20 additional, verified_remaining_promo - $4)` + stage cap, and checks projected next-shard cost (with 25% contingency) BEFORE every shard launch.
  2. **Independent RunPod Watchdog & Hard Deadline (`scripts/runpod_watchdog.py` + `scripts/runpod_validation.sh` `arm-watchdog`/`deadline-check`):** Computes hard runtime deadline from `runpod_ledger.json` (`funded = min(18, 8 + top_up)`, `$2` reserve, unposted charges subtracted) and renders a detached pod-side `nohup` watchdog invoking `runpodctl remove pod` / GraphQL `podTerminate` independent of SSH or worker crashes.
  3. **Strict Cap-View Equivalence Coverage (`src/lfm3_lc/cap_views.py`):** `verify_cap_view_equivalence` now strictly requires `n_early_eos >= 1` AND `n_truncated >= 1` (plus 0 prefix/text/stop/3-score mismatches) at BOTH `512` and `2048` on both arms before enabling derived cap views.

### 10C. Modal-1 Completed (`2026-12-14`, `$0.5693` initial snapshot) & Concurrent Modal-2 + Mac-4 Running
- **Modal-1 Direct Timing & Cap-View Equivalence (`results/validation_v2/modal_timing/modal_l4/seed42/{cap4096,cap512,cap2048}/shard_000/`):**
  - Ran `shard_000` (`6` pairs = `12` requests per cap: `cwe`, `niah_multikey_2`, `niah_multikey_3`, `niah_single_1`, `qa_1`, `qa_2`) directly at `cap=4096` (`918.5s`, `$0.2369` actual billed), `cap=512` (`559.2s`, `$0.1495` actual billed), and `cap=2048` (`740.4s`, `$0.1829` initially billed, `$0.1910` final) on Modal L4 (`~32.5s` prefill, `~21–22 tok/s` decode, all SHA256-verified).
  - **Strict Cap-View Equivalence Verified (`results/validation_v2/modal_timing/cap_view_equivalence_report.json`):** **`all_verified = True`** across all 4 checks (`cap512_baseline`, `cap512_scaled`, `cap2048_baseline`, `cap2048_scaled`) with **0 mismatches** (exact token IDs, raw text, `stop_reason`, `hit_cap`, and all 3 scores) AND **both early-EOS (`n_early_eos = 5`) and actual truncation (`n_truncated = 1`, `qa_2`)** verified at both `512` and `2048` in both arms!
  - **Reconciled Modal Billing (`modal billing report`):** Initial Modal-1 snapshot = **`$0.5693`** (`$0.5938` conservative ledger est., well below `$2.00` Modal-1 budget); total monthly Modal billing (incl. v1 pilot `$0.3026` & gpu-check `$0.0056`) = `$0.8775` → **`$29.1225` verified remaining promotional credits**. RunPod remains **`$0.00` spent** (`$8.00` prepaid untouched).
- **Launched Concurrently:**
  - **Modal-2 (`v2_cap_dev_128k`, L4):** Running all `10` shards (`70` pairs = `140` direct `cap=4096` generations with `--save-token-ids`, `--max-usd-budget 8.60`, est. actual `~$2.8–$3.8` free promo credits; `shard_000` already completed & SHA256-verified at `$0.253` wall est.).
  - **Mac-4 (`long_agent_tool_history`, local M1 Max MPS, `$0`):** Pilot (`3` items, `90` turns, `16.9K` tokens: `3/3` both arms, `16.5s/item`), `batch_00` baseline (`items 0–99`, `27.3 min`, `86.0%` strict/exact args pass, `100.0%` schema/tool match, `0.0%` caps), and `batch_00` scaled (`items 0–99`, `27.3 min`, `85.0%` strict/exact args pass, `100.0%` schema/tool match, `0.0%` caps) COMPLETE; `batch_01` baseline (`items 100–199`) running now!
- **Pre-Next-Stage Hardening Verified (`2026-12-14`, `59/59` unit tests pass; ongoing runs uninterrupted; locked protocols untouched):**
  1. **Modal Timeout Reconciled:** `scripts/modal_validation.py` now pins `MODAL_JOB_TIMEOUT_SECONDS = 1800` matching its docstring, `todo_compute_plan.md`, and locked `protocols/output_budget_v2.md` (`sha256 = fe08cea9...`), and enforces pre-launch shard timeout fit before launching future stages. Operational note: the already-running `Modal-2` app (`ap-T5iW6dPxfyTj9Y7amTfIOU`) was launched with `timeout=3600s` (identical inference parameters; zero scientific effect on outputs).
  2. **Latest Verified Promotional Balance (No Hardcoded Default):** Removed the hardcoded `29.69` default from `scripts/modal_validation.py` and `src/lfm3_lc/modal_budget.py`. Budget checks now fail closed if no verified balance is present, resolve the latest verified balance from `modal_ledger.json`'s `billing_reconciliations[-1]` (`$29.1225` after Modal-1), and automatically subtract unreconciled spend accrued since that sync.
  3. **Failed, Interrupted, & Orphaned Modal GPU Job Accounting:** `modal_validation.py` now durably records `status="in_progress"` (`projected_est_usd` reserved across hard crashes/`SIGKILL`) before remote GPU launch and finalizes actual elapsed GPU wall cost on `completed`, `failed`, and `interrupted` outcomes.
  4. **Mandatory Armed & Verified RunPod Watchdog Gate:** `scripts/runpod_validation.sh` now refuses (`exit 2`) to execute `setup`, `smoke`, or `shard` (and re-verifies before the second arm of every shard) unless `scripts/runpod_watchdog.py --verify-watchdog` confirms a live receipt, matching `RUNPOD_POD_ID`, active termination channel (`runpodctl` or `RUNPOD_API_KEY`), live OS-kernel exclusive `flock` + PID check, `$2` reserve / `$18` ceiling compliance, and unexpired deadline. RunPod remains **`$0.00`** spent (no pod provisioned without explicit owner approval).

### 10D. Mac-4 Completed (`2026-12-14`, `$0` Local M1 Max MPS)
- **Long-History Tool Preservation (`results/validation_v2/mac4_tool_history_mps/mac4_merged_analysis.json`, MPS-Specific Evidence):**
  - Evaluated `n = 200` fresh independent `90`-turn histories (`generator_seed = 20261215`, `id_prefix = "agent_hist_v2"`, split into two `< 1h` batches `0–99` and `100–199`, Apple M1 Max MPS BF16 `sdpa`, greedy `temp=0.0`, `think=False`, `cap=256`).
  - Input lengths **`16,878–17,013` tokens** (mean **`16,931.8`**, **100% strictly above `L0 = 8192`**; verified all 6 global hooks `[2, 6, 10, 14, 18, 22]` active on every scaled prompt and 0 on baseline; all 4 batch JSONL SHA256 hashes verified).
  - **Baseline:** **`89.5%` (`179/200`)** strict executable pass (`100.0%` schema valid, `100.0%` tool name match, `0` cap hits, `3265.2s`, `3512.2 MB` max sampled MPS).
  - **Scaled (`c=0.10, L0=8192`):** **`90.0%` (`180/200`)** strict executable pass (`100.0%` schema valid, `100.0%` tool name match, `0` cap hits, `3269.4s`, `3512.2 MB` max sampled MPS).
  - **Paired Tango (1998) Non-Inferiority:** `both_pass = 177`, `both_fail = 18`, `scaled_wins = 3`, `baseline_wins = 2`, **`diff = +0.50 pp`** (`exact_mcnemar_p = 1.0`), **one-sided 95% Tango lower bound = `-1.669 pp` > `-2.000 pp` (PASSES non-inferiority on MPS)**; two-sided 95% CI = `[-2.257 pp, +3.448 pp]`. All 5 discordant pairs were single-turn `arg_mismatch` swaps with zero schema or tool-name failures. Short-context v1 checks remain historical controls.

### 10E. Modal-2 & Mac-3 Completed (`2026-12-14`, `$2.3594` initial snapshot; RunPod Skipped `$0.00`)
- **Modal-2 Completed & Merged (`results/validation_v2/modal_cap_dev/merged_cap4096/`, `reports/validation_v2/cap_selection.md`):**
  - All `10/10` shards (`70` pairs = `140` direct `cap=4096` generations with `--save-token-ids`) completed and SHA256-verified on Modal L4. Initial Modal-2 snapshot = **`$2.3594`** (cumulative v2 billed across Modal-1 + Modal-2 = **`$2.9368`**, conservative ledger = `$2.9803`, verified remaining promo credits = **`$26.7550`**, `$17.02` remaining inside `$20` cap).
  - **Predeclared Cap-Selection Rule (`protocols/output_budget_v2.md` §4, 50 prompts across five hard tasks):** Neither `512` (`9` base / `18` scaled caps; `6.2 pp` scaled strict gap vs 4096) nor `2048` (`5` base / `10` scaled caps, both `> 2`) passed → **`selected_common_cap = 4096`**, **`residual_truncation_flagged = True`**.
  - **Critical Scientific Finding (Fate of `512`-Capped Items):** Raising the output budget `8×` (`512 → 4096`) rescued only **`1/9`** baseline capped items (`qa_2_0001`) and **`0/18`** scaled capped items (`FAC` flat `26.0% → 26.0% → 26.0%`); cap hits increased (`9 → 18` at 512, `5 → 9` at 4096, including `5/10` on `niah_multikey_3`). On the 50 hard dev prompts at `cap=4096`: `strict_completion_score` `38.0% → 38.2%` (`+0.20 pp`, 95% CI `[-13.8, +12.8]`), `final_answer_correct` `22.0% → 26.0%` (`+4.00 pp`, 95% CI `[-6.0, +16.0]`, 5/3 raw, 3/2 substantive after QA formatting audit); on the 20 controls: `niah_single_1` `100% → 100%`, `niah_multivalue` `100% → 97.5%` strict / `90.0%` FAC.
- **Mac-3 Protocol Locked & `13 × 20` Screen Launched on Modal L4 (`--suppress-live-scores`):**
  - Sharded `data/validation_v2/v2_screen_128k` (`260` pairs = `520` generations) into `40` balanced alternating-arm sub-shards (`data/validation_v2/shards_screen_128k/shards_manifest.json`, `sha256 = c3ffcd01...`, `6–7` pairs each, separating `cwe` and `niah_multikey_3` across halves so every shard fits comfortably under `timeout=1800s`).
  - Forecast at `cap=4096` on Modal L4: `$7.54–$8.52` raw (**`$9.43–$10.64` with 25% contingency**), fitting cleanly inside our `$17.02` remaining free promo headroom → **RunPod skipped completely (`$0.00` paid spend)**.
  - Locked and hashed `protocols/benchmark_validation_v2.md` (`sha256 = 9fa4dcb650608422ed299627cbb6807f9cd3e4da1ad83f93827e84795ffcd922`) BEFORE screen inference.
  - **Screen Wave 1 (`shard_000..shard_009`, 10 shards = 65 pairs = 130 gens)** launched on Modal L4. See §10F for completion.

### 10F. 13-Task Screen & Mac-5 Final Report Completed (`2026-12-15`, `$8.0186` Modal Promo; `$0.00` RunPod)
- **Full `13 × 20` Balanced Screen Completed (`40/40` shards merged & SHA256-verified on Modal L4, `cap=4096`, `260` pairs = `520` generations):**
  - Canonical artifacts: `results/validation_v2/modal_screen_13x20/screen_paired_analysis.json`, `reports/validation_v2/screen_per_task.csv`, `reports/validation_v2/figures/{fig1_cap_sensitivity,fig2_screen_task_deltas,fig3_accuracy_vs_resources}.png`, and final report [`reports/validation_v2/report.md`](reports/validation_v2/report.md).
  - **Predeclared Screen Gate (`protocols/benchmark_validation_v2.md` §4): FAILED.**
    - **Primary (`strict_completion_score`, 13-task macro):** `68.85% → 71.38%` (**`+2.54 pp`**, 95% CI `[-0.87, +5.95]`, `W/L = 21/16`) — below `+3.0 pp` and CI crosses `0`.
    - **Sequential Secondary (`final_answer_correct`, 13-task macro):** `59.23% → 62.31%` (**`+3.08 pp`** raw / **`+2.31 pp`** in a four-pair QA sensitivity check. Raw 95% CI `[-0.77, +7.31]`, `W/L = 19/11`, exact McNemar `p = 0.2005`).
    - **Official RULER Macro (benchmark ref. only):** `70.31% → 72.27%` (`+1.96 pp`, 95% CI `[-1.78, +5.58]`).
  - **Exploratory task differences.** Exact accuracy improved by 20 pp on numeric distractor retrieval and variable tracking and fell by 15 pp on frequent-word extraction. Both arms scored 0/20 on dense UUIDs and common-word extraction. These results do not establish a hard architectural limit.
  - **Resources.** Peak allocated CUDA memory was similar (8,505.3 → 8,505.1 MiB). Mean prefill was 32.45 → 32.50 s. Output length rose 28.87%, mean latency rose 10.65% and estimated cost per exact answer rose 5.19%.
- **Final Reconciled Expenses (`results/validation_v2/modal_ledger.json`, `results/validation_v2/runpod_ledger.json`):**
  - **Modal L4 (Free Promo Credits ONLY):** Validation v2 total = **`$10.9704` billed** (`$11.0170` ledger est.; Modal-1 `$0.5774` + Modal-2 `$2.3744` + Screen `$8.0186`); monthly total = `$11.2786` → **`$18.7214` promo credits remaining**.
  - **RunPod:** **`$0.00` spent** (`$8.00` prepaid balance untouched).
  - **Local M1 Max:** **`$0.00`**.
- **Review corrections (2026-12-15).** The v2 report now uses the audited v1 scores, final billing and correct short-context controls. Earlier billing entries are snapshots. The original logging option printed shard-level results. The updated runner hides them during blinded runs. The [UUID audit](reports/validation_v2/uuid_positions.csv) matched the first value in 7/20 scaled screen prompts, including 7 of 10 wrong UUID extractions. This is a post-hoc observation.
- **Decision.** Keep the baseline. Test first-row preference and query recognition before evaluating focused attention changes. Training is conditional. See the [follow-up plan](todo_retrieval_followup.md).

## 11. Retrieval v3 — Phase 1 Completed & Stopped for Owner Review (2026-12-15)

- **Scope & Decision:** Phase 1 ONLY completed; **STOPPED before Phase 2 pending owner review**. Baseline `LiquidAI/LFM3-1.7B` remains the default model. All predecessor v1/v2 protocols, runs, scorers, weights, and reserved `v2_confirm`/`v2_transfer` splits verified byte-for-byte untouched.
- **Canonical Deliverables:**
  - Report: [`reports/retrieval_v3/phase1.md`](reports/retrieval_v3/phase1.md)
  - Source-row CSV (`204` scored rows): [`reports/retrieval_v3/phase1_source_rows.csv`](reports/retrieval_v3/phase1_source_rows.csv) (`sha256: f5f19119...c48e`)
  - Position & margin figure: [`reports/retrieval_v3/figures/phase1_positions.png`](reports/retrieval_v3/figures/phase1_positions.png) (`sha256: ad26e824...5669`)
  - Mechanistic diagnostics JSON: `results/retrieval_v3/phase1_mechanistic_diagnostics.json` (`sha256: cbe4ed76...3a3f`)
  - Analysis summary JSON: `results/retrieval_v3/phase1_analysis_summary.json` (`sha256: 824a44d7...3095`)
  - Locked protocol & Probe v2 addendum: [`protocols/retrieval_v3_phase1_20261215.md`](protocols/retrieval_v3_phase1_20261215.md) (`sha256: 6934d156...68a0`), [`protocols/retrieval_v3_phase1_probe_v2.md`](protocols/retrieval_v3_phase1_probe_v2.md) (`sha256: a99c767c...5893`), [`reports/retrieval_v3/probe_v2_span_audit.json`](reports/retrieval_v3/probe_v2_span_audit.json).
- **Single Phase 1 Decision (`STOP BEFORE PHASE 2`; audited & corrected 2026-12-15 under Phase 1B — original report archived at `reports/retrieval_v3/phase1b/phase1_original_20261215.md`, `sha256: 7da56d83...374f`):**
  - **Position-specific trigger (`>= 4/16` local AND `>= 2/8` transfer): NOT MET.** Observed A/B first-value switches = **`0/16`** local 16K baseline, **`0/16`** local 16K scaled, **`0/2`** partial 128K baseline, **`0/2`** partial 128K scaled (matched 75%-row control = `0`; 16K tight censoring upper bound = `0/16`). Baseline 16K dropped from `14/16` (A) to `7/16` (B), including `3` capped B outputs and `[-5, +5]` token shifts — sensitivity to an irrelevant swap (or sampling variance) rather than copying row 1.
  - **Prompt-remedy trigger (Variant F): UNRESOLVED AT 128K (partial `2/8` groups) AND HARMFUL AT 16K.** Only `2/8` planned 128K groups (`12/48` CUDA requests) ran, leaving the 8-group 128K Variant F criterion unresolved (`0/2` vs `0/2` on completed groups; `144 → 1,823` mean tokens). At 16K baseline, Variant F dropped accuracy from `14/16` to `7/16` (`-7` net, `-43.75 pp`, 95% CI `[-68.75, -18.75]`, McNemar `p = 0.0156`), matching the Variant B drop and not proving by itself why F hurt.
  - **Query-recognition & key-mention audit (corrected 2026-12-15):** On the **partial** 128K run (`2/8` groups), `4/4` baseline A/B prompts across the `2` completed groups (`g000, g001`) returned `clarification_request`. Correcting the prior `"0/12"` claim: **`1/12`** completed 128K generations (`0/6` baseline, `1/6` scaled: `phase1_l4_128k_g001_A`) quotes the exact requested key `d13be69e-47cd-4f32-9008-e258c7e24b12` (row `1,141`) yet proposes a malformed extension of row `1,929`'s value (`e5e77d2e-d18d-4e78-a20c-17459b401f51b`/`b7`), failing the lookup (`0/12` quote the target value). At 16K, **`39/108`** correct generations omit the full requested key (`11/51` baseline, `28/57` scaled), showing key repetition is neither necessary nor sufficient for correctness.
  - **Ranking-signal trigger (Frozen Layer-14 heads `(15, 12, 9, 2, 5, 14)`): LEGACY/UUID DISAGREEMENT & SEPARATED ERROR CATEGORIES.** Across all `16` probed local groups (`64` passes, exact `0.0` full-vocab logit parity, `results/retrieval_v3/phase1_probe_v2_g16/local/`), legacy and supplemental `uuid_any` margins disagreed in sign on **`41/64` (`64.1%`)** passes at `last_question_pos` (`17/21` correct baseline passes were nonpositive under legacy). Separating explicit wrong **values from other rows** from key echoes, other keys, fabricated strings, and cap hits: baseline A/B has `5` wrong-value passes (`3` groups: `g002, g003, g004`), of which `2/5` passes (`1/3` groups) are nonpositive on `uuid_any` (`median +0.48`) but **`4/5` passes (`2/3` groups: `g003, g004`) are nonpositive on `uuid_val` (`median -0.53`)** because combined `uuid_any` masks negative value margins on `g004`; scaled A/B has `4` wrong-value passes (`3` groups: `g002, g003, g009`) with `3/4` passes (`2/3` groups) nonpositive on `uuid_any`, `uuid_key`, and `uuid_val` (`median val -0.71`). At `first_answer_pred_pos`, physical row-1 mass increases on `21/21` correct baseline passes (`0.0001 → 0.0053`) identically to incorrect passes (`0.0001 → 0.0050`).
- **Reconciled Costs, Compute, & Omissions (`results/retrieval_v3/ledger.json`, corrected 2026-12-15):**
  - **Cash spend:** **`$0.00`** (zero RunPod, zero paid overages).
  - **Modal L4 promotional credits (estimated wall cost vs. historical billing snapshot):** Phase 1 **estimated wall cost** = **`$0.5244`** / `$1.75` ceiling (`$0.5156` completed across pilot + `shard_000–001` + `$0.0088` failed pilot attempt; `1,959s` GPU wall time). The **last recorded billing snapshot** in `ledger.json` (`2026-12-15T20:41:11Z`, historical only — no live balance claim) recorded `$11.7986` monthly total (`$0.5162` sum of the three `lfm3-retrieval-v3` app entries), `$0.00` pending, and `$18.2014` remaining promo credits at that timestamp (`$4.00` safety reserve preserved). Exact host-side Modal CLI invocations were not saved in artifacts and are marked unavailable.
  - **Omitted cloud work:** `shard_002–007` (`6/8` 128K L4 transfer groups) paused and omitted cleanly under the mandatory 25% contingency ceiling rule (`6 × $0.190 × 1.25 = $1.425 > $1.2256` remaining under `$1.75`).
  - **Local M1 Max MPS (`$0.00`):** `~110 min` (`1.84 h`) active inference/probe time across 16K pilot, `192` behavioral requests (`batch_00_g00_07` + `batch_01_g08_15_attempt02`), Probe v1 pilot, Probe v2 scheduled 6g (`phase1_probe_v2`), and Probe v2 full 16g (`phase1_probe_v2_g16`).
- **Validation:** `72/72` unit tests pass (`.venv/bin/python -m unittest discover -s tests -q`).

## 12. Retrieval v3 — Phase 1B Completed & Stopped for Owner Review (2026-12-15)

- **Scope & Status:** Phase 1B diagnostic ONLY (`todo_retrieval_phase1b.md`); **COMPLETE and STOPPED for owner review** before any intervention, training, Phase 2 launch, or Modal spend. Baseline `LiquidAI/LFM3-1.7B` (`877972c76376710f377f06b5`) retained untouched. All `14/14` Phase 1 §8 artifact hashes, `11/11` §4 protocol pins, `204/204` offline grades (`0` diffs), and reserved `v2_confirm` / `v2_transfer` splits verified intact.
- **Canonical Deliverables:**
  - Report: [`reports/retrieval_v3/phase1b/report.md`](reports/retrieval_v3/phase1b/report.md)
  - Protocol (frozen before Section C inference): [`protocols/retrieval_v3_phase1b.md`](protocols/retrieval_v3_phase1b.md) (`sha256: 62216896...6697`)
  - Archived original Phase 1 report: [`reports/retrieval_v3/phase1b/phase1_original_20261215.md`](reports/retrieval_v3/phase1b/phase1_original_20261215.md) (`sha256: 7da56d83...374f`); corrected [`reports/retrieval_v3/phase1.md`](reports/retrieval_v3/phase1.md) (`sha256: b8eb3795...2d6b`)
  - Length comparison figure: [`reports/retrieval_v3/phase1b/figures/phase1b_length_comparison.png`](reports/retrieval_v3/phase1b/figures/phase1b_length_comparison.png) (`sha256: 2381f6d6...0595`)
  - Item/table/step CSVs: `reports/retrieval_v3/phase1b/{multiseed_ab_items,query_switch_items,query_switch_tables,probe_layer14_steps}.csv`
  - Summary JSONs: `results/retrieval_v3/phase1b/audit/phase1_audit_and_traces.json`, `results/retrieval_v3/phase1b/analysis/phase1b_summary.json`
- **Review update (2026-12-15).** The [revised report](reports/retrieval_v3/phase1b/report.md) corrects 15 normalized differences in §4.2 and updates the audit JSON checksum in §7. The raw scores and switch classifications are unchanged. All four CSVs and the figure reproduced byte for byte. The [original Phase 1B report](reports/retrieval_v3/phase1b/phase1b_original_20261215.md) is archived.
- **16K MPS repeatability.** Variant B scored 7, 1 and 0 fewer correct answers than A across seeds 42, 43 and 44 respectively. The pooled B−A difference was −16.7 percentage points (95% group bootstrap interval −31.25 to −2.08, 16 independent groups). The data cannot partition this difference between layout and sampling. No pair tracked the changed first value in both layouts (0/48). First-value attention rose on both correct and incorrect passes.
- **Matched RunPod queries.** On four nested tables at 16K, 32K, 64K and 128K, correct two-candidate preferences were 8/8, 7/8, 4/8 and 5/8. Correct two-way switches were 4/4, 3/4, 0/4 and 1/4. Free answers scored 6/8, 1/8, 0/8 and 0/8. One 32K response reproduced the correct binding before giving the first value. A two-candidate preference does not establish successful retrieval from the full table.
- **Interpretation.** The six preselected Layer 14 heads had a positive median requested-minus-alternative value margin at the last question token on 8/8, 8/8, 7/8 and 6/8 prompts. At 64K all four tables already failed to switch at five scored tokens (post hoc). Header attention, preambles and errors co-occurred. Their causal relationship remains unresolved, and distance increased alongside distractor count.
- **Proposed next step.** [Phase 2A handoff](archive/todos/todo_retrieval_phase2.md) compares response prefixes and decoding at 32K. No Phase 2 experiment, new rental or training has started as part of this review.

- **Compute & Spend:** Modal **`$0.00`** (6 omitted Phase 1 shards untouched); local M1 Max MPS `~39 min` active (`$0.00`); owner-authorized RunPod `NVIDIA RTX PRO 4500 Blackwell` `25.9 min` active GPU (`55.5s` pilot + `1,267.5s` eval + `230.9s` probe; `~39 min` wall from SSH connect to final sync; final billing and pod termination unverified).
- **Validation:** **`78/78` unit tests pass** (`.venv/bin/python -m unittest discover -s tests -q`, including `6` new Phase 1B tests in `tests/test_retrieval_v3_phase1b.py`).

## 13. Retrieval v3 — Phase 2A Completed & Stopped for Owner Review (2026-12-16)

- **Scope & Decision:** Phase 2A paired 2 × 2 development screen at **32K** (`todo_retrieval_phase2.md`, `4` fresh 560-row tables × `2` queries × `4` arms = `32` scored generations, `max_new_tokens = 4096`, zero hooks) on RunPod `NVIDIA RTX PRO 4500 Blackwell` (`cuda`, `BF16`, `sdpa`). **Decision: `RETAIN_BASELINE_A`** (`0/3` alternative arms qualified under the frozen screening rule). **COMPLETE and STOPPED for owner review** before Phase 2B or any model modifications.
- **Canonical Deliverables:**
  - Report: [`reports/retrieval_v3/phase2a/report.md`](reports/retrieval_v3/phase2a/report.md)
  - Protocol (frozen before scored inference): [`protocols/retrieval_v3_phase2a.md`](protocols/retrieval_v3_phase2a.md) (`sha256: f4b1b8c2...4a1f`)
  - Figure: [`reports/retrieval_v3/phase2a/figures/phase2a_accuracy_latency.png`](reports/retrieval_v3/phase2a/figures/phase2a_accuracy_latency.png) (`sha256: 1654cfc2...6bc8`)
  - CSVs & machine-readable summary: `reports/retrieval_v3/phase2a/{phase2a_items,phase2a_tables}.csv`, `results/retrieval_v3/phase2a/analysis/phase2a_summary.json`, `results/retrieval_v3/phase2a/eval_cuda/raw/responses.jsonl` (`sha256: 0b5964c9...a6cf`)
  - Isolation audit (`0` collisions vs. `1,487` prior prompts & `219,516` prior UUIDs; reserved `v2_confirm`, `v2_transfer`, and seeds `320200–320299` untouched): `data/retrieval_v3/phase2a/phase2a_isolation_audit.json`
- **Quantitative Results (`final_answer_correct_v1`, continuation-only primary & displayed sensitivity):**
  - **All four arms scored identically `2/8` (`25.0%`)** and **`0/4` tables with both queries correct**, with **`0/32` disagreements** between continuation-only and displayed (`Answer:` + continuation) grading.
  - **Primary contrast `D − A`:** **`0/8` (`0.00 pp`, 95% whole-table bootstrap CI `[-37.50, +37.50] pp`; `1` win `t000_q1`, `1` loss `t003_q1`, `1` both-1 `t001_q2`, `5` both-0; table W/L/T `1/1/2`)**.
  - **Exploratory contrasts:** `B − A = 0/8` (`0.00 pp`, CI `[-37.50, +37.50]`), `C − A = 0/8` (`0.00 pp`, CI `[-37.50, +37.50]`), `D − C = 0/8` (`0.00 pp`, CI `[0.00, 0.00]`), `D − B = 0/8` (`0.00 pp`, CI `[0.00, 0.00]`), interaction `(D − C) − (B − A) = 0/8` (`0.00 pp`, CI `[-37.50, +37.50]`).
  - **Operational & error-mode separation:** Appending 7-byte ASCII `Answer:` (`[39630, 34]`, Arms C and D) slashed mean output tokens `72×` (`A: 1,819.1` → `C: 25.2`, `D: 24.9`), cut mean latency `21×` (`A: 52.19s` → `C: 2.47s`, `D: 2.49s`; median `20.52s → 2.44s / 2.48s`), eliminated all cap hits (`A: 2, B: 3 → C: 0, D: 0`), eliminated all unprompted CoT rambling (`14/16 → 0/16`), and eliminated all `first_value` (row 1) fallbacks (`A: 3, B: 2 → C: 0, D: 0`), yet produced zero accuracy gain because `6/8` errors shifted to copying verbatim wrong-row values (`4/8`, rows `199–528`, `0` invented UUIDs, `0` alternate-binding swaps) and echoing the queried key (`2/8`). Arm B (greedy, empty prefix) increased cap hits (`2 → 3`) and median latency (`20.52s → 70.72s`). Across A/B, `3` errors (`t000_q2 [A]`, `t002_q1 [A]`, `t003_q1 [B]`) explicitly quoted the exact gold binding inside leaked CoT before failing.
- **Compute, Budget, & Confirmed Termination:** RunPod pod `emk9bbi8dnjyzz` (`NVIDIA RTX PRO 4500 Blackwell`, `$0.72/hr` GPU + `50 GB` container disk, `$0.73/hr` conservative rate) ran for **`2,508s` (`41.80 min`)** total uptime (`16.61 min` active GPU: `29.66s` pilot + `966.64s` 32-cell eval) — estimated **`$0.5016`** GPU / **`$0.5086`** conservative all-in (strictly within the `$0.75` authorized ceiling; final settled invoice pending owner console verification because container API key is pod-scoped). Exported local hashes were verified before termination; GraphQL `podTerminate` succeeded and post-termination SSH returned `Connection refused`. Modal spend: **`$0.00`**.
- **Validation:** **`86/86` unit tests pass** (`.venv/bin/python -m unittest discover -s tests -q`, including `8` new Phase 2A tests in `tests/test_retrieval_v3_phase2a.py`) and independent `32/32` re-grading matched `0` diffs.

## 14. Retrieval v3 — Phase 2B reviewed (2026-12-16 UTC)

- **Exploratory result.** All 24 dense responses were incorrect. All 16 prose responses were correct. These reuse four underlying tables. Replacing the background changed both competition and formatting. No individual layer or positional mechanism was isolated.
- **Protocol deviation.** All four far prose bodies repeated passages, including two with over 4,000 repeated words. Passages also overlapped across tables. The original isolation audit checked UUIDs and prompt hashes only. The physically earlier binding was always queried first. See [the review](reports/retrieval_v3/phase2b/report.md#L18) and [archived report](reports/retrieval_v3/phase2b/phase2b_original_20261216.md).
- **Next.** Use fresh Phase 2B.1 inputs and independently balance query and physical order. Keep the original run and frozen assets unchanged.

- **Canonical Deliverables:**
  - Report: [`reports/retrieval_v3/phase2b/report.md`](reports/retrieval_v3/phase2b/report.md)
  - Protocol (frozen before scored inference): [`protocols/retrieval_v3_phase2b.md`](protocols/retrieval_v3_phase2b.md) (`sha256: 9732c66b...afd8`)
  - Figure: [`reports/retrieval_v3/phase2b/figures/phase2b_distance_vs_distractors.png`](reports/retrieval_v3/phase2b/figures/phase2b_distance_vs_distractors.png) (`sha256: 5bf760e8...20e2`)
  - CSVs & Summary JSON: `reports/retrieval_v3/phase2b/{phase2b_items,phase2b_tables}.csv`, `results/retrieval_v3/phase2b/analysis/phase2b_summary.json`, `results/retrieval_v3/phase2b/eval_cuda/raw/{responses,candidate_scores}.jsonl`
  - Isolation audit (`0` collisions vs. `1,497` prior prompts & `225,116` prior UUIDs; reserved `v2_confirm`, `v2_transfer`, and seeds `320200–320299` untouched): `data/retrieval_v3/phase2b/phase2b_isolation_audit.json`
- **Quantitative Results (Matched `63,869–64,052` Total Tokens; `±0–1` Tok Dense-vs-Filler Match):**
  - **`dense_far` (`57.5K` dist, `1,118` distractors):** `0/8` (`0.0%`) free, `0/4` switches at `k=1/2/5/all` (`D_diff: +1.01 → +8.32` nats), `543.0` mean tok (`0` caps).
  - **`dense_mid` (`32.0K` dist, `1,118` distractors):** `0/8` (`0.0%`) free, `0/4` switches at `k=1/2/5/all` (`D_diff: +0.18 → +6.34` nats), `1,948.9` mean tok (`3` caps).
  - **`dense_near` (`6.4K` dist, `1,118` distractors):** `0/8` (`0.0%`) free, `0/4` switches at `k=1/2/5/all` (`D_diff: +0.34 → +5.34` nats), `485.5` mean tok (`0` caps).
  - **`filler_mid` (`32.0K` dist, `0` extra UUIDs, counterbalanced neutral prose):** **`8/8` (`100.0%`)** free, **`4/4`** switches at **`k=1/2/5/all`** (`D_diff: +36.79 → +36.94` nats), **`24.5`** mean tok (`0` caps).
  - **`filler_far` (`57.5K` dist, `0` extra UUIDs, counterbalanced neutral prose):** **`8/8` (`100.0%`)** free, **`4/4`** switches at **`k=1/2/5/all`** (`D_diff: +30.75 → +30.79` nats), **`24.5`** mean tok (`0` caps).
  - **Observed paired differences:** `filler_mid − dense_mid = +8/8` (`+100.0 pp`), `filler_far − dense_far = +8/8` (`+100.0 pp`), all dense distance contrasts (`dense_near − dense_mid`, `dense_near − dense_far`, `dense_mid − dense_far`) = `0/8` (`0.0 pp`), `filler_mid − filler_far = 0/8` (`0.0 pp`, a `~6.15`-nat separation drop from `36.94 → 30.79` nats).
- **Compute, Budget, & Confirmed Termination:** RunPod pod `u0qiadwca4lxs5` (`NVIDIA RTX 6000 Ada Generation`, `$1.09/hr` GPU + `50 GB` container disk, `$1.10/hr` conservative rate) ran for **`2,005s` (`33.42 min`)** total uptime (`15.49 min` active GPU: `36.82s` pilot + `740.47s` generation + `151.94s` candidate scoring) — estimated **`$0.6071`** GPU / **`$0.6126`** conservative all-in (inside `$1.25` safety cap; final settled invoice pending owner console verification). Exported local hashes were verified before GraphQL `podTerminate`; post-termination SSH returned `Connection refused`. Modal spend: **`$0.00`**.
- **Validation:** **`91/91` unit tests pass** (`.venv/bin/python -m unittest discover -s tests -q`, including `5` new Phase 2B tests in `tests/test_retrieval_v3_phase2b.py`) and independent `40/40` re-grading & prefix-gap verification matched `0` diffs.

## 15. Retrieval v3 — Phase 2B.1 inputs prepared locally, no inference

- [Neon handoff](archive/todos/todo_retrieval_phase2b1.md) · [New generator](scripts/prepare_retrieval_v3_phase2b1.py) · [Regression tests](tests/test_retrieval_v3_phase2b1.py) · [Allocation audit](data/retrieval_v3/phase2b1/allocation_audit.json).
- Two independent builds reproduced all four prompt and manifest files byte for byte. The local reader loaded 16 unscored timing prompts and 64 development prompts (63,874–64,023 tokens). The four development tables cross physical order and query order. Both target distances and the total token count must match the same-depth dense condition within one token.
- Each table and depth has an independent source range within the new build. No repeated 128-word prose windows were found across the ten zero-distractor bodies, counting each body once. Lower densities reuse portions of the same background within a depth by design. The original essay collection is reused.
- The local test suite passed 96/96 including five construction tests. No cloud job, scored inference, intervention or training was launched. Phase 2B.1 is pending protocol freeze and execution.

## 16. Retrieval v3 — Phase 2B.1 Completed & Stopped for Owner Review (2026-12-16 UTC)

- **Scope & Decision:** Phase 2B.1 ONLY (`todo_retrieval_phase2b1.md`, `4` fresh 64K tables × `8` conditions × `2` queries = `64` scored generations + predeclared separate read-only Layer-14 streaming replay across all `48` middle prompts on RunPod `NVIDIA RTX PRO 4500 Blackwell`, `cuda`, `BF16`, `sdpa`). **Decision: `REPLICATED_WITH_SUPPORTIVE_DENSITY_TREND`** — **COMPLETE and STOPPED for owner review** before Phase 2C, attention/RoPE edits, or fine-tuning. All historical protocols, raw logs, scorers, weights, and reserved `v2_confirm` / `v2_transfer` / `320200–320299` splits verified untouched.
- **Canonical Deliverables:**
  - Report: [`reports/retrieval_v3/phase2b1/report.md`](reports/retrieval_v3/phase2b1/report.md)
  - Protocol (frozen before scored inference, unmodified): [`protocols/retrieval_v3_phase2b1.md`](protocols/retrieval_v3_phase2b1.md) (`sha256: f7639e40...144c`)
  - Figure: [`reports/retrieval_v3/phase2b1/figures/phase2b1_density_and_controls.png`](reports/retrieval_v3/phase2b1/figures/phase2b1_density_and_controls.png) (`sha256: af12e2c5...e1ac`)
  - CSVs & Summaries: `reports/retrieval_v3/phase2b1/{phase2b1_items,phase2b1_tables,phase2b1_layer14}.csv`, `results/retrieval_v3/phase2b1/analysis_summary.json`, `results/retrieval_v3/phase2b1/eval_cuda/raw/{responses,candidate_scores}.jsonl`, `results/retrieval_v3/phase2b1/probe_cuda/raw/layer14_probe.jsonl`
- **Quantitative Results (`final_answer_correct_v1`, `63,874–64,023` Input Tokens, `0` Prose 128-Word Window Duplicates):**
  - **Replication at both depths:** `mid_0` **`8/8`** (`100.0%`, `4/4` both, `4/4` `k=1` sw, `med D_1 = +35.64`) vs. `mid_1118` **`0/8`** (`0.0%`, `0/4` `k=1` sw, `+0.06` nats) -> primary **`+8/8` (`+100.0 pp`, 95% CI `[+100.0, +100.0]`, `4/4` tables improved)**; `far_0` **`8/8`** (`4/4` `k=1` sw, `+39.11` nats) vs. `far_1118` **`0/8`** (`0/4` `k=1` sw, `+1.26` nats) -> **`+8/8` (`+100.0 pp`, `4/4` tables improved)**.
  - **Middle density curve.** Across 0, 140, 280, 560 and 1,118 competing UUID rows, aggregate free accuracy fell from 8/8 to 7/8, 5/8, 3/8 and 0/8. Two individual tables improved at intermediate steps. First-token switching fell from 4/4 to 3/4, 2/4, 1/4 and 0/4. At 560 distractors the correct complete candidate scored higher on 7/8 prompts. None of the 33 failures contained the full gold value.
  - **Structured control.** With 1,118 non-hex distractors, free accuracy was 0/8 and first-token switching was 0/4. Five uncapped responses contained exact non-hex value matches in the scanned text. Two presented the value as the answer and three used examples while requesting clarification. The control preserved repeated wording and UUID-like strings, so their contributions cannot be separated.
  - **Layer 14 observations.** Across 48 middle prompts, the final prompt token’s median attention mass on the requested value fell from 43.48% in `mid_0` to 0.0334% in `mid_1118` and 0.0197% in `mid_structured`. The requested-minus-alternate **total** logit margin fell from +2.99 in `mid_140` to +0.38 and +0.18 respectively. The latter two conditions each had 4/8 positive prompt medians. Ranks count competing value tokens. Attention probabilities include all causally visible tokens in the denominator. The replay cannot establish causality.
- **Report correction (2026-12-16 UTC).** The [original report](reports/retrieval_v3/phase2b1/phase2b1_original_20261216.md) is archived. Sections 3–4 of the corrected report reconcile 22/24 short responses at intermediate density, all 24 dense responses, non-hex mentions versus answers, and token ranks. The component means use all 48 head–prompt pairs per condition. No grades, protocol, raw outputs or derived data files changed.
- **Compute, Spend, & Confirmed Termination:** RunPod pod `su9xxgsi6fshzr` (`NVIDIA RTX PRO 4500 Blackwell`, `$0.72/hr` GPU + `50 GB` container disk, `$0.73/hr` conservative rate, OS-`flock` watchdog `PID 402`) ran **`2,979s` (`49.65 min`)** total uptime (`31.97 min` active GPU across pilot + 64 eval + 48 Layer-14 replay) — estimated **`$0.5958` GPU / `$0.6041` conservative all-in** (within `$1.25` authorized ceiling; final settled invoice pending owner console confirmation). Local hashes and all `64/64` + `48/48` IDs verified BEFORE GraphQL `podTerminate`; post-termination SSH returned `Connection refused`. Modal spend: **`$0.00`**.
- **Validation:** **`102/102` unit tests pass** (`.venv/bin/python -m unittest discover -s tests -q`, `0` skips) and independent raw re-grading + prefix-gap + Layer-14 verification matched `0` diffs across all `64/64` eval and `48/48` probe rows.

## 17. Retrieval v3 — Phase 2C-1 reviewed 2026-12-16 UTC

**Protocol status — `INVALID_OR_INCOMPLETE`.** The historical cross-GPU check failed and was reconciled under the [retrospective addendum](protocols/retrieval_v3_phase2c1_addendum_20261216_cross_gpu_l14.md). A separate budget stop after t000 triggered [frozen §7](protocols/retrieval_v3_phase2c1.md#L147). The launcher changed the output forecast basis and reduced the timeout from 1,500 to 1,200 seconds before resuming. Its hash differs from the addendum. All scheduled rows exist. The same Stage 2 binding across four shards does not remove this deviation.

**Descriptive result — `NO_DEMONSTRATED_RESCUE`.** The four development tables yielded 0/8 correct under each full mask and each fresh unhooked baseline. Neither full mask met any rescue threshold. The partial mask produced one correct answer on t001 q1. It tied the full UUID mask at 1/4 first-token switches, scored lower in median first-token separation and produced shorter answers on average.

- **Candidate scoring.** When given the preceding tokens of either candidate, the model assigned high probability to later tokens under the full mask. This does not establish intact key–value binding or free completion after a supplied prefix. All 16 full-mask responses mentioned the query key. Seven triggered the key-echo label, including clarification requests.
- **Attention.** At Layer 14 the median dense UUID margin against the alternate dropped from +4.13 at the question end to +0.25 at the final prompt position. The margin against the strongest competing value token was already negative (−1.36 and −2.62). The probes are observational.
- **Costs.** The [ledger](results/retrieval_v3/ledger.json) records $1.090798 in post-diagnostic app charges, $1.126163 including the diagnostic and $17.0678 remaining promotional credit at the last snapshot. Monthly billing increased by $1.0945 against the $1.50 cap. These figures exclude the previous idle RunPod credit loss. All scored inference used Modal A10.
- **Checks.** 108 tests passed. Independent checks reproduced all 40 grades, 160 prefix gaps, 20 table comparisons, 192 prompt-layer rows at stored precision, three CSVs and the figure. The A10 equivalence receipt covers two unscored prompts and 64 head observations. The historical comparison had 619 token-rank changes and 67 changes in the leading competing record.
- **Records.** [Corrected report](reports/retrieval_v3/phase2c1/report.md) · [Reviewed JSON](results/retrieval_v3/phase2c1/analysis_summary.json) · [Independent review](reports/retrieval_v3/phase2c1/review.md) · [Archived report](reports/retrieval_v3/phase2c1/report_original_20261216.md) · [Archived JSON](results/retrieval_v3/phase2c1/analysis_summary_original_20261216.json) · [Figure](reports/retrieval_v3/phase2c1/figures/phase2c1_oracle_and_six_layers.png)
- **Next step.** [Neon handoff](todo_retrieval_phase2c1_control.md) covers local preparation for a matched prose control. No GPU job or training is authorized by this handoff.

## 18. Retrieval v3 — Phase 2C-1 matched prose control, 2026-12-16 UTC

**Valid and complete · PROSE_RETRIEVAL_PRESERVED.** The fresh A10 baseline scored 8/8 and the matched prose mask 7/8. The masked arm had no wins, one loss and seven ties. Table differences were 0, −1, 0, 0. The descriptive whole-table bootstrap interval was −3 to 0 answers. On t001 q1 the masked response named the correct value and also quoted a conflicting record. The frozen scorer kept the unresolved conflict as a loss. The earlier dense study remains descriptive only. Four development tables cannot distinguish cache, convolution or sliding-attention effects.

The unscored pilot passed. All 23 draft pins, 10 prompt alignments, five masks, three receipts, 16 grades and 64 prefix gaps verified. Both Modal apps stopped with no containers remaining. Posted spend was $0.19015129 in promotional credits and $0 cash against the $0.75 cap. The journal counted $0.2254 including the preexisting workspace holdback. **Stopped for owner review.**

[Report](reports/retrieval_v3/phase2c1_control/report.md) · [Summary](results/retrieval_v3/phase2c1_control/analysis_summary.json) · [Billing](results/retrieval_v3/phase2c1_control/billing_reconciliation.json) · [Frozen protocol](protocols/retrieval_v3_phase2c1_control.md)

## 19. Retrieval v3 — Phase 2C-2 prefill screen, 2026-12-16 UTC

**INVALID_OR_INCOMPLETE.** The pilot passed and shard 0 exported 16/32 scheduled generations. Tracking hit 4,096 tokens and frequency reached 1,713 tokens in both arms. The updated forecast of 1,029.59 seconds exceeded the 820-second limit. Shard 1 never launched. All 20 exported records including the pilot verified. No answers were graded. There is no winner or training decision.

All 125 local tests passed. Modal stopped with zero containers. App spend was $0.15844483 in credits, $0 cash. Including the full workspace billing difference gives $0.2116 conservative exposure against $0.75. Stopped for owner review.

[Report](reports/retrieval_v3/phase2c2/report.md) · [Operations](reports/retrieval_v3/phase2c2/operations.csv) · [Summary](results/retrieval_v3/phase2c2/analysis_summary.json) · [Reconciliation](results/retrieval_v3/phase2c2/billing_reconciliation.json) · [Protocol](protocols/retrieval_v3_phase2c2.md)

## 20. Phase 2C-2 follow-up — 2026-12-16 UTC

[Combined screen](reports/retrieval_v3/phase2c2_followup/report.md) · **CONTROLS_INCONCLUSIVE**. All 32 generations verified. Dense 0/8 → 7/8. Controls 0/8 in both arms under the frozen whole-response rule, 6/8 each in a post hoc suffix check. Original stop preserved. Both attempts posted $0.38573105 in credits, $0 cash. Shutdown verified. Stopped for review.


## 21. Phase 3 attention LoRA and matched guard correction — 17 December 2026 UTC

**RETAIN_BASELINE.** Rank-16 attention LoRA improved final-answer correctness from 109/195 to 121/195 (+6.15 pp, 95% CI +1.03 to +11.28). Strict completion rose by 4.98 pp. Dense UUID retrieval stayed at zero, multiquery lost three correct responses and peak allocation rose 2.58%. Mean latency fell 34.3% with shorter outputs and nearly unchanged prefill.

The corrected 16K means are 965.73 → 20.17 output tokens over 48 prompts. The long-tool rerun used matched 4,096-token prefill and passed all six adapter-off parity checks. Long tools scored 179/200 → 186/200 (+3.50 pp, 9 wins and 2 losses). Short tools scored 139/140 → 140/140. The project IFEval verifier scored 358/541 → 403/541. All three preservation checks passed. The 16K dense gate still missed its target. All 137 tests passed.

[Closeout](reports/phase3_lora/final_closeout_report.md) · [Corrected figure](reports/phase3_lora/figures/phase3_lora_128k_results.png) · [Analysis](reports/phase3_lora/analysis_summary.json) · [Local scores](reports/phase3_lora/local_guard_pairs.csv) · [Audit](reports/phase3_lora_audit/AUDIT.md)

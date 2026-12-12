# Study Status, Budget, and Decisions (`STATUS.md`)

**Last Updated:** 2026-12-12  
**Project Root:** `/Users/phillyg/Desktop/Gemma 4/lfm3_long_context` (independent Git repository, cleanly separated from `wsp_scaling`)  
**Current Gate:** **Phase 2 COMPLETE — Ready for Gate B Resource & Scope Decision**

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

## 3. Gate A Summary (PASSED)
- `13/13` unit tests OK (`tests/test_harness.py`, `tests/test_intervention_math.py`, `tests/test_ruler_adapter.py`).
- Thinking ON/OFF delimiters, cross-request state reset, chunked vs. unchunked prefill parity, hook verification (`noop=0.0`, `c0=0.0`, `c0.2=6.53125`, loud fail), and `4K → 64K` BF16 MPS memory/latency profiling all passed (`results/pilot/smoke_v1`, `results/pilot/policy_64k_v1`).

## 4. Phase 2 Results — Official 13-Task RULER `16K` Dev Screen
### 4A. Full `16K` `think=on` Screen (`260` items, `max_new=2048`, `temp=0.6`, `top_p=0.95`, `seed=42`)
- **Artifacts:** `results/dev/ruler_16k_think_on_v1/{run_manifest.json,summary.json}` (`3.11 hrs` local MPS BF16, `38.4 tok/s`, peak MPS alloc `3.52 GB`, driver `8.29 GB`, RSS `0.79 GB`, zero leaks).
- **Overall:** **Macro Official RULER = `65.67%`** | **Macro Strict Completion = `65.29%`**

| Task | Official RULER | Strict | Closed & OK | Closed & Wrong | Unclosed (Hit in `<think>`) | Unclosed (Miss) | Repetition | Mean Out |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `niah_single_1` | **`100.0%`** | `100.0%` | 20 | 0 | 0 | 0 | 0% | 234 |
| `niah_single_2` | **`95.0%`** | `95.0%` | 19 | 0 | 1 | 0 | 5% | 436 |
| `niah_single_3` | **`60.0%`** | `60.0%` | 12 | 0 | **7** | 1 | 30% | 1,227 |
| `niah_multikey_1` | **`95.0%`** | `95.0%` | 19 | 0 | 1 | 0 | 10% | 532 |
| `niah_multikey_2` | **`100.0%`** | `100.0%` | 20 | 0 | 0 | 0 | 0% | 211 |
| `niah_multikey_3` | **`90.0%`** | `90.0%` | 18 | 1 | 0 | 1 | 0% | 381 |
| `niah_multivalue` | **`25.0%`** | `25.0%` | 5 | 0 | **15** | 0 | **65%** | 1,883 |
| `niah_multiquery` | **`93.75%`** | `93.75%` | 18 (+1 part) | 0 | 0 | 1 | 25% | 859 |
| `vt` | **`60.0%`** | `60.0%` | 12 | 2 | **6** | 0 | 15% | 1,678 |
| `cwe` | **`0.0%`** | `0.0%` | 0 | 0 | **18** | 2 | 15% | 2,048 |
| `fwe` | **`0.0%`** | `0.0%` | 0 | 0 | **20** | 0 | **95%** | 2,048 |
| `qa_1` | **`70.0%`** | `65.0%` | 14 | **4** | 2 | 0 | 50% | 1,161 |
| `qa_2` | **`65.0%`** | `65.0%` | 13 | **4** | 2 | 1 | 40% | 919 |

### 4B. Matched `16K` `think=off` Control (`6 tasks × 10 = 60` paired items, `max_new=512`, `temp=0.6`, `top_p=0.95`)
- **Artifacts:** `results/dev/ruler_16k_think_off_ctrl_v1/{run_manifest.json,summary.json}` (`0.33 hrs` local MPS BF16, peak MPS alloc `3.50 GB`).

| Task (Paired `n=10`) | `think=on` Off | `think=off` Off | Paired Delta | `think=on` Out | `think=off` Out | `think=off` Cap / Spur `<think>` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `niah_single_3` | `70.0%` | **`100.0%`** | **`+30.0 pp`** | `996 tok` | **`25 tok`** (`40×` less) | `0%` / `0%` |
| `niah_multivalue` | `20.0%` | **`100.0%`** | **`+80.0 pp`** | `1,937 tok` | **`42 tok`** (`46×` less) | `0%` / `0%` |
| `vt` (4-hop chain) | **`70.0%`** | `50.0%` | **`-20.0 pp`** | `1,642 tok` | `115 tok` | `0%` / `0%` |
| `cwe` | `0.0%` | **`49.0%`** (`4.0%` strict) | **`+49.0 pp`** | `2,048 tok` | `450 tok` | `80%` / `0%` |
| `fwe` | `0.0%` | **`60.0%`** (`50.0%` strict) | **`+60.0 pp`** | `2,048 tok` | `95 tok` | `10%` / `0%` |
| `qa_2` (HotpotQA) | `60.0%` | **`70.0%`** (`60.0%` strict) | `+10.0 pp` | `1,112 tok` | `213 tok` | `30%` / **`40%`** |

### 4C. Clean Four-Way Diagnostic Separation Already Achieved at `16K`
1. **Thinking non-termination / verbatim haystack-copying loops (policy/generation pathology, NOT retrieval failure at 16K):** Explains **`100%` of the `niah_single_3` and `niah_multivalue` collapse** (`+30 pp` and `+80 pp` -> `100.0%` in `25–42` tokens with `think=off`), and completely masked `cwe`/`fwe` (`0% -> 49–60%`).
2. **Multi-hop pointer tracking (`vt`) genuinely requires scratchpad computation (`-20 pp` when thinking is disabled):** Under `think=off`, 6/10 items retrieve *only* the anchor variable (`1/5 = 0.20`) and stop before hopping (`VAR A = 47128` -> stops without tracing `B=A -> C=B -> ...`). Disabling thinking globally is therefore NOT a free win.
3. **Genuine global aggregation & character-level copy deficits (`cwe = 49%`, `fwe = 60%` even with `think=off`):** Even without `<think>` loops, `LFM3-1.7B` misses 40–50% of top-frequency targets (e.g., `obiqkk -> objqkk` character corruption in `fwe`, missing 6/10 top words + rambling in `cwe`).
4. **Genuine multi-hop document bridging errors (`qa_2 = 65–70%`, `qa_1 = 70%`) + `40%` spurious `<think>` tags under `think=off` on `qa_2`.**

## 5. Budget & Compute Used So Far
- **Paid compute / APIs spent:** **`$0.00`**
- **Local M1 Max compute used:** **`3.52` device-hours** (`0.08h` Gate A + `3.11h` 16K `think=on` + `0.33h` 16K `think=off`; **`4.48` hrs remaining** in initial 8-hour local tranche).

## 6. Gate B Options (Awaiting Owner Direction)
1. **Option 1 — Stay `$0` Local on M1 Max (`32K–64K` Escalation + Full 6-Global-Layer Mechanistic Hooks + Intervention):**
   - Escalate the **4 genuinely informative families** (`niah_multivalue`, `vt`, `cwe/fwe`, `qa_2` + `niah_multikey_3` length-stress anchor) to **`32K` & `64K`** (`think=off` runs `~38s` at `32K` and `~105s` at `64K`, so `5 tasks × 10 items` at `32K` takes only **`~35 min`** and at `64K` **`~90 min`** locally for **`$0`**!) to measure true length-driven retrieval decay cleanly *without* `<think>` confounds!
   - Then run Phase 3–4 mechanistic hooks on the **6 global layers (`[2, 6, 10, 14, 18, 22]`)**: rotated `[0..31, 64..95]` vs. NoPE `[32..63, 96..127]` Q·K decomposition, entropy/competing-key margins, sigmoid `gate_proj` suppression, and controlled clean/corrupt patching.
   - Then test our justified Phase 5 intervention family (both **causal-position global attention-logit scaling** for true long-context decay AND/OR **bounded-thinking / loop-termination policy** for the `<think>` non-termination pathology!) + locked `confirm` with Official IFEval + executable tool-call preservation!
2. **Option 2 — Small Capped RunPod A100-80GB Tranche (`~$5–$10`, `~3–5 hrs` @ `~$1.64–$1.89/hr`) for Full `64K–128K` Coverage:**
   - Adds native `128K` RULER (`vLLM` / PyTorch BF16 CUDA + Triton `lfm3_conv`) directly comparable to Liquid AI's published `65.56` 128K headline, while running mechanistic hooks in PyTorch CUDA 10–15× faster than M1 Max.

## 7. Decisions Log
- **2026-12-12 (Gate A):** Verified native PyTorch BF16 (`sdpa`) on M1 Max MPS through `64K`; raised screen output cap to `2048`.
- **2026-12-12 (Phase 2 speed):** Added exact on-device top-k/top-p sampling in `runner.py`, improving `temp=0.6` decode speed by `+29%` (`30 -> 38.5 tok/s`).
- **2026-12-12 (Phase 2 key finding):** Completed full `16K` 13-task screen (`260` items) + matched `think=off` control (`60` items), cleanly dissociating `<think>` non-termination loops (`niah_multivalue +80 pp` when off) from genuine multi-hop (`vt -20 pp` when off), aggregation (`cwe/fwe`), and document-bridging (`qa_2`) bottlenecks.

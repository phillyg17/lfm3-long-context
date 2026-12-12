# Study Status, Budget, and Decisions (`STATUS.md`)

**Last Updated:** 2026-12-12  
**Project Root:** `/Users/phillyg/Desktop/Gemma 4/lfm3_long_context` (independent Git repository, cleanly separated from `wsp_scaling`)  
**Current Gate:** **Gate A PASSED** — Ready for Phase 2 (`13-task × 20` Official RULER diagnostic screen at `16K`) and Gate B review.

---

## 1. Hardware & Environment Inventory
- **Machine:** Apple Silicon MacBook Pro (`10` CPU cores: `8P + 2E`, `64 GB` unified memory, `213 GiB` free SSD)
- **OS:** macOS `27.0.1` (`26A434`)
- **Isolated Runtime (`.venv`):** `CPython 3.14.3`, `torch 2.15.0` (MPS `bfloat16`, `sdpa`), `transformers 5.27.1` (`>= 5.12.1` required by `modeling_lfm3.py`; system `transformers 5.5.0` failed import), `safetensors 0.8.0`, `scipy 1.18.1`, `numpy 2.5.5`, `matplotlib 3.11.2`, `wonderwords 3.0.1`, `nltk 3.10.4`
- **Other local backends checked:** `mlx` available (`Device(gpu, 0)`), `mlx_lm` / `llama.cpp` / `vllm` not installed locally.

## 2. Pinned Sources & Exact Checksummed Architecture
- **Target Model:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751`
  - **Local checkpoint fingerprint:** `877972c76376710f377f06b5` (`model.safetensors` SHA256 `135922caef64e81e...`, `3.46 GB` BF16)
  - **24-Layer Tri-Hybrid Layout (`config.json`):**
    - `full_attention` (`6` layers): **`[2, 6, 10, 14, 18, 22]`** — `16` Q / `4` KV heads, `head_dim=128`, QK RMSNorm, sigmoid per-head output gate (`gate_proj`), `partial_rotary_factor=0.5`, `rope_theta=1,000,000.0`.
    - Verified partial-RoPE tensor layout (`modeling_lfm3.py:144-164`): **rotated dims `[0..31, 64..95]`**, **unrotated NoPE dims `[32..63, 96..127]`**.
    - `sliding_attention` (`5` layers): **`[4, 8, 12, 16, 20]`** — `sliding_window=256`, `rope_theta=10,000`.
    - `conv` (`13` layers): **`[0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23]`** — `conv_L_cache=7`, native PyTorch `F.conv1d` fallback on MPS.
  - **Published RULER 128K details recovered (`README.md:536`):** `vLLM` BF16, `262,144` max context, `temperature=0.6`, `top_p=0.95`, no output limit other than context length, default thinking enabled (`LFM3-1.7B = 65.56`). Unresolved details: exact NVIDIA RULER commit/seed and whether reasoning traces were stripped before RULER's `string_match_*` grader.
- **Official RULER Source:** `https://github.com/NVIDIA/RULER` @ `db43f92ff634bbce1c33d1fb15858aec4bba509a` (`third_party/RULER`, gitignored).

## 3. Gate A Verification Results (ALL PASSED)
Commands run:
- `.venv/bin/python -m unittest discover -s tests -v` -> **`Ran 10 tests in 0.003s — OK`**
- `.venv/bin/python -u scripts/run_pilot_smoke.py --device mps --dtype bfloat16 --lengths 4096 8192 16384 32768 --max-new-tokens 256 --prefill-chunk 4096 --out-dir results/pilot/smoke_v1` -> `results/pilot/smoke_v1/pilot_smoke_summary.json`
- `.venv/bin/python -u scripts/run_pilot_policy_check.py` -> `results/pilot/policy_64k_v1/policy_64k_summary.json`

| Check | Result | Measured Details |
| :--- | :---: | :--- |
| **Unit fixtures (scoring, provenance, logit-scale math)** | **PASS** | `10/10` tests OK (partial credit, cap-hit official vs. custom strict, unclosed `<think>`, spurious tags, duplicate/mismatch refusal, `L0` identity & cap) |
| **Thinking ON/OFF delimiters** | **PASS** | `think=True`: `opened=True, closed=True, spurious=False, final='391'` (`102` tok). `think=False` on math: reproduced model-card quirk (`spurious=True` tag emitted, cleanly handled by parser); on 8K NIAH: clean `out=2` tok (`'326319'`). |
| **Cross-request state reset** | **PASS** | Secret code from request A (`ZEBRA-994172`) did not leak into request B (`reply='NOT_FOUND'`). |
| **Chunked vs. unchunked prefill parity (`chunk=128`)** | **PASS** | `max_abs_logit_diff=0.3125` (BF16), `top1_match=True`, `exact_text_match=True` (`'482917'`). |
| **Intervention hooks (no-op, `c=0`, `c=0.2`, loud fail)** | **PASS** | `noop_diff=0.0`, `c0_diff=0.0`, `c0.2_realized_diff=6.53125`, `c0.2_chunk128_parity=0.47656`, loud failure on uninvoked hook verified. |
| **Output-budget calibration (`8K` pilot NIAH)** | **PASS** | `max_new_tokens=256` clipped `think=on` before `</think>` (`0/4` closed); raising budget to `1024` closed cleanly in `268` tok (`temp=0.6, top_p=0.95`) / `330` tok (greedy), `score=1.0`, `rep=False`. |

## 4. Measured MPS BF16 Timing, Memory & 13-Task Screen Estimates
All measurements on M1 Max (`64 GB`), native `torch.bfloat16` (`sdpa`), `prefill_chunk=4096`, `batch_size=1`:

| Context (`L`) | Prefill Time (`tok/s`) | Decode `tok/s` (`temp=0.6` / greedy) | MPS Allocated (`Driver` / `RSS`) | Theoretical Global KV | Est. `260`-Req Screen (`300` out tok) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **4K** (`4,109`) | `3.73s` (`1,102 tok/s`) | `43.0` (greedy) | `3.38 GB` (`5.18 GB` / `0.75 GB`) | `51 MB` | `~0.8 hrs` |
| **8K** (`8,095`) | `7.53s` (`1,075 tok/s`) | `31.1` (`temp=0.6`) / `41.6` (greedy) | `3.43 GB` (`7.19 GB` / `0.75 GB`) | `98 MB` | `~1.24 hrs` |
| **16K** (`16,013`) | `16.07s` (`997 tok/s`) | `~30` (`temp=0.6`) / `40.3` (greedy) | `3.52 GB` (`8.22 GB` / `0.75 GB`) | `191 MB` | **`~1.85 hrs`** *(fits `<=2h` local cap)* |
| **32K** (`32,517`) | `37.90s` (`858 tok/s`) | `~28` (`temp=0.6`) / `37.1` (greedy) | `3.73 GB` (`8.22 GB` / `0.76 GB`) | `384 MB` | `~3.46 hrs` *(2 resumable batches)* |
| **64K** (`64,915`) | `97.36s` (`667 tok/s`) | `25.3` (`temp=0.6`) | `4.07 GB` (`10.21 GB` / `0.78 GB`) | `763 MB` | `~7.9 hrs` *(targeted or cloud)* |

*Note: `temp=0.6` decode speed is ~25% slower than greedy in `runner.py` because top-p sorting runs on CPU; moving top-p sampling to MPS or using `vLLM` removes that small overhead. Measured MPS allocation growth matches the theoretical `12,288 bytes/token` global KV term closely.*

## 5. Budget & Compute Used So Far
- **Paid compute / APIs spent:** **`$0.00`**
- **Local M1 Max compute used:** `~0.08` device-hours (`~5 min` total across Gate A smoke + policy/64K probes; `7.92` hrs remaining in the initial 8-hour tranche).

## 6. Recommended Next Bounded Matrix (Phase 2 — Official 13-Task RULER Diagnostic Screen)
- **Step 2A (Local, `$0`, `~1.85 hrs`):** Generate official NVIDIA RULER dev split (`13 tasks × 20 items = 260 items`) at **`16K`** (`max_new_tokens=2048`, published sampling `temperature=0.6, top_p=0.95, enable_thinking=True, seed=42`, with a small matched `think=off` control subset on `3 tasks × 10 items` to test the thinking-budget hypothesis immediately!).
- **Gate B Decision After `16K` Screen:**
  - If clear failures already appear at `16K` (e.g., `vt`, `cwe`, `fwe`, `niah_multikey_3`, `qa_2`), escalate **only the failing families** to `32K` / `64K` locally (`$0`) for mechanistic diagnosis (Phase 4) + logit-scaling/gate tests (Phase 5).
  - If `16K` is largely near ceiling and `64K–128K` is needed for full RULER coverage, present an itemized **RunPod A100-80GB quote (`vLLM` BF16)** for owner authorization before spending any money.

## 7. Decisions Log
- **2026-12-12 (Local backend):** Confirmed PyTorch BF16 (`sdpa`) on M1 Max MPS in `.venv` (`transformers 5.27.1`) runs natively up through `64K` (`4.07 GB` allocated, `score=1.0`, zero swap).
- **2026-12-12 (Output budget):** Raised diagnostic output cap from `256` to **`2048`** tokens after pilot showed `LFM3-1.7B` needs `~220–330` tokens to close `</think>` even on simple 8K–64K NIAH.
- **2026-12-12 (Download note):** `hf_xet` stalled at `1.56 GB`; switching to `HF_HUB_DISABLE_XET=1` completed cleanly with verified SHA256.

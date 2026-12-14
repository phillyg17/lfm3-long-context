# LFM3-1.7B Long-Context Diagnosis & Training-Free Global Logit-Scaling Study

Mechanistic diagnosis and locked holdout evaluation of long-context retrieval in **`LiquidAI/LFM3-1.7B`** (24-layer tri-hybrid: 13 gated short convolutions `k = 7`, 5 sliding-window GQA layers `W = 256`, and 6 global GQA layers `[2, 6, 10, 14, 18, 22]` with `partial_rotary_factor = 0.5`, $\theta = 10^6$, QK RMSNorm, and per-head sigmoid output gates).

## Key Results (See [`reports/final_report.md`](reports/final_report.md))

1. **Failure Localization (`16K → 128K` Official RULER Screen):** With `<think>` non-termination loops disabled (`enable_thinking=False`), all 6 prose-haystack NIAH tasks remain at **`100.0%` through `128K`**. The `128K` cliff (`67.95%` 13-task dev macro) is isolated specifically to dense competing-key interference (`niah_multikey_2`: `100% → 40%`; `niah_multikey_3`: `90% → 0%`), `cwe` (`50% → 0%`), and multi-doc QA (`qa_1/qa_2`).
2. **Mechanistic Diagnosis (Global Layer 14 NoPE Crowding):** Long-range retrieval concentrates in **Global Layer 14** (6/8 frozen retrieval heads) and is driven overwhelmingly by its **64 unrotated NoPE content channels `[32..63, 96..127]`** (`L16K dens25`: NoPE margin `+2.195` vs. RoPE `+0.005`). Pure RoPE distance decay and head-output sigmoid gate suppression are both falsified (`L64K dens0` stays `100%` with Layer 14 evidence mass `0.848`; gates remain flat `0.317–0.338`). Under dense crowding (`dens100`), Layer 14 evidence mass collapses **700×** (`0.848 → 0.0012`) and its NoPE margin flips strongly negative (`-2.017`).
3. **Locked Holdout Confirmation (`protocols/confirmation_v1.md`, `c = 0.10`, `L0 = 8192` on the 6 global layers only):**
   - **H2 (`128K` Primary RULER, `n = 100` untouched `confirm` items, seed `42`):** **CONFIRMED** — **`35.20% → 47.60%` (`+12.40 pp`)**, 95% paired stratified bootstrap CI **`[+3.10, +21.80] pp`**, `b/c = 18/6`, Holm-adjusted bootstrap `p = 0.0208` / exact McNemar `p = 0.0453`. All **5/5 failing tasks improved** (`niah_multikey_2 +25 pp`, `qa_1 +15 pp`, `qa_2 +10 pp`, `niah_multikey_3 +10 pp`, `cwe +2 pp`).
   - **H1 (`64K` Primary RULER, `n = 100`):** **INCONCLUSIVE / NULL** — `49.00% → 50.70%` (`+1.70 pp`, 95% CI `[-4.80, +8.30] pp`, `b/c = 6/6`; structured retrieval improved while QA regressed).
   - **Untouched Transfer:** `+6.67 pp` (`51.67% → 58.33%`, `b/c = 5/1`, `+20 pp` on both `dens100` cells) on unseen `ARCHIVE_ENTRY` probes (`n = 60`); zero regressions (`90.0% → 90.0%`, `b/c = 0/0`) on `16.9K`-token (`> L0`) multi-turn native LFM3 agent tool histories (`n = 30`, descriptive).
   - **Short-Context Preservation Conjunction PASSED (`-2.0 pp` margin):** Bit-identical (`b = c = 0`, matching `graded_jsonl_sha256`) on both official 25/25 Google **IFEval** (`n = 541`, `66.17% → 66.17%`, Tango one-sided 95% LB `-0.50 pp > -2.0 pp`) and native LFM3 **short executable tool calling** (`n = 140`, `99.29% → 99.29%`, Tango LB `-1.90 pp > -2.0 pp`).
   - **Resource Footprint (3× alternating counterbalanced `64K` on RTX PRO 4500):** **`0.0 MB`** extra CUDA allocated VRAM (`5751.9` vs. `5751.9 MB`; `+0.5 MB` at `128K`) and **`+0.57%`** (`+27 ms`) prefill latency.

## Pinned Sources & Core Artifacts
- **Target Model:** [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) @ `f382538cba9c99c6706a608e91c567c7b530b751`
- **Benchmark Suite:** [`NVIDIA/RULER`](https://github.com/NVIDIA/RULER) @ `db43f92ff634bbce1c33d1fb15858aec4bba509a`
- **Final Report & Visuals:** [`reports/final_report.md`](reports/final_report.md), [`reports/figures/`](reports/figures/), [`reports/tables/`](reports/tables/)
- **Locked Protocol & Living Log:** [`protocols/confirmation_v1.md`](protocols/confirmation_v1.md), [`STATUS.md`](STATUS.md)

## Minimal Reproduction (Weight-Free Verification & Artifact Rebuild)
```bash
# 1. Run all 41 hermetic unit tests (no model weights required)
python3 -m unittest discover -s tests -v

# 2. Regenerate all 3 figures and tables strictly from immutable JSON artifacts
.venv/bin/python scripts/build_report_artifacts.py \
  --mech-summary results/dev/dense_kv_uuid_mech_64k_cuda_v1/summary.json \
  --paired-jsons \
    results/dev/p5_64k_paired_sweep_v1.json \
    results/dev/p5_128k_paired_sweep_v1.json \
    results/confirm/paired_confirm_64k_v1.json \
    results/confirm/paired_confirm_128k_v1.json \
    results/confirm/paired_transfer_record_v1.json \
    results/confirm/paired_agent_history_v1.json \
    results/confirm/paired_short_tool_v1.json \
    results/confirm/paired_ifeval_v1.json
```

# Mechanistically Diagnosing and Improving Long-Context Retrieval in LFM3-1.7B

> **Historical study 1 of 4 · Initial diagnosis and scaling.** The 128K confirmation here covered five tasks with a 512-token output limit. The [scoring review and broader test](validation_v2/report.md) explain why we kept the original model. [Full experiment history](study_history.md)

**Date:** December 14, 2026  
**Target Checkpoint:** `LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751` (`checkpoint_fingerprint = 877972c76376710f377f06b5`, BF16)  
**Benchmark Suite:** `NVIDIA/RULER` @ `db43f92ff634bbce1c33d1fb15858aec4bba509a`  
**Locked Confirmation Protocol:** [`protocols/confirmation_v1.md`](../protocols/confirmation_v1.md) (`sha256 = 741fd8a29534...`)

---

## Executive Summary

`LiquidAI/LFM3-1.7B` is a 24-layer tri-hybrid model comprising **13 gated short convolutions** (`k = 7`), **5 sliding-window GQA layers** (`W = 256`), and only **6 global full-attention GQA layers** (`[2, 6, 10, 14, 18, 22]`, 16 Q / 4 KV heads, `head_dim = 128`, QK RMSNorm, per-head sigmoid output gates, and half-rotated partial RoPE with `partial_rotary_factor = 0.5`, $\theta = 10^6$). While it advertises a 256K context window and excels at short-context instruction following and tool calling, its published 128K RULER score drops to `65.56`.

Across a controlled four-stage investigation—(1) an all-13-task `16K → 128K` diagnostic screen, (2) factorial dense-key-crowding probes and 6-global-layer telemetry/patching, (3) an inference-only global attention-logit scaling sweep, and (4) a pre-locked holdout confirmation—we establish four main findings:

1. **Failure Localization (Behavioral Screen):** Once `<think>` non-termination loops are removed (`enable_thinking=False`), all six prose-haystack NIAH tasks remain at **`100.0%` through `128K`**. The long-context cliff (`67.95%` 13-task dev macro at `128K`) is isolated specifically to **dense competing-key interference** (`niah_multikey_2`: `100% → 40%`; `niah_multikey_3`: `90% → 0%`), **global frequency aggregation** (`cwe`: `50% → 0%`), and **multi-document QA** (`qa_1`: `70% → 50%`; `qa_2`: `70% → 40%`).
2. **Mechanistic Root Cause (Global Layer 14 NoPE Crowding):** Long-range retrieval is heavily concentrated in **Global Layer 14** (6 of the top-8 leakage-free retrieval heads) and driven overwhelmingly by its **64 unrotated NoPE content channels `[32..63, 96..127]`** (`L16K dens25`: NoPE margin `+2.195` vs. RoPE `+0.005`). Pure RoPE distance decay is **not** the primary bottleneck (`72.7K`-token prose retrieval stays `100%` with Layer 14 evidence mass `0.848`), and **head-output sigmoid gate suppression is falsified** (gates remain flat `0.317–0.338`, gate-only patching delta `+0.074` vs. `205.4`-nat clean–corrupt gap). Under dense competing keys (`dens100`), Layer 14 evidence mass collapses **700×** (`0.848 → 0.0012`), entropy rises (`0.329 → 0.615`), and the NoPE Q·K margin flips strongly negative (`-2.017`).
3. **Training-Free Intervention Confirmed at `128K`, Inconclusive at `64K`:** Applying causal log-length attention-logit scaling $s_t = \min(1.5,\; 1 + c \ln(\max(1, N_t / L_0)))$ (`c = 0.10`, `L0 = 8192`) strictly to the **6 global layers** after QK-norm/RoPE and before softmax yields on untouched `confirm` splits (`n = 100` paired items per length across the 5 failing tasks, seed `42`):
   - **H2 (`128K` Primary — CONFIRMED):** **`+12.40 pp`** macro Official RULER (`35.20% → 47.60%`, 95% paired stratified bootstrap CI **`[+3.10, +21.80] pp`**, lower bound strictly exceeding the predeclared `+3.0 pp` target; `b/c = 18/6`, Holm-adjusted bootstrap `p = 0.0208`, Holm-adjusted exact McNemar `p = 0.0453`). All **5/5 tasks improved** with zero regressions (`niah_multikey_2 +25 pp`, `qa_1 +15 pp`, `qa_2 +10 pp`, `niah_multikey_3 +10 pp`, `cwe +2 pp`).
   - **H1 (`64K` Primary — INCONCLUSIVE / NULL):** **`+1.70 pp`** macro Official RULER (`49.00% → 50.70%`, 95% CI `[-4.80, +8.30] pp`, `b/c = 6/6`, `p_McNemar = 1.0`). Structured retrieval improved (`mk_2 +10`, `mk_3 +10`, `cwe +8.5 pp`), offset by regressions on `qa_1` (`-15 pp` official, `+5 pp` strict) and `qa_2` (`-5 pp`).
   - **Untouched Transfer:** `+6.67 pp` (`51.67% → 58.33%`, cluster-bootstrap 95% CI `[+0.00, +13.33]`, `b/c = 5/1`) on an unseen `ARCHIVE_ENTRY` dense-KV template (`n = 60`), with `+20 pp` gains localized exclusively to both `dens100` cells; zero regressions (`90.0% → 90.0%`, `b/c = 0/0`) on `16.9K`-token (`> L0`) multi-turn native LFM3 agent tool histories (`n = 30`, descriptive).
4. **Short-Context Preservation Passed & Zero Memory Overhead:** Both predeclared short-context non-inferiority guards (`margin = -2.0 pp`) **passed** with empirically **bit-identical** outputs (`b = c = 0`, matching `graded_jsonl_sha256`): official 25/25 Google **IFEval** (`n = 541`, `66.17% → 66.17%`, Tango one-sided 95% LB **`-0.50 pp > -2.0 pp`**) and native LFM3 **short executable tool calling** (`n = 140`, `99.29% → 99.29%`, Tango one-sided 95% LB **`-1.90 pp > -2.0 pp`**). Across 3 alternating counterbalanced `64K` repetitions on RTX PRO 4500, peak CUDA allocated VRAM changed by **`0.0 MB`** (`5751.9` vs. `5751.9 MB`; `+0.5 MB` at `128K`) and prefill latency changed by **`+0.57%`** (`+27 ms`).

---

## 1. Study Conditions, Runtime Verification, & Scoring Discipline

All experiments use pinned weights (`LiquidAI/LFM3-1.7B` @ `f382538cba9c99c6706a608e91c567c7b530b751`) and official `NVIDIA/RULER` generators (`db43f92ff634bbce1c33d1fb15858aec4bba509a`). Long-context `64K`/`128K` runs and Phase 4 mechanistic telemetry executed on a matched RunPod `NVIDIA RTX PRO 4500 Blackwell` (`32 GB` GDDR7, `torch 2.15.0+cu132`, `transformers 5.27.1`, BF16 `sdpa`, Triton short-conv kernel `lfm3_conv_active=True`, chunked prefill `ch = 4096`). Short-context preservation guards (`IFEval`, `short_tool_preservation`) and initial `16K`/`32K` local screens executed on Apple M1 Max (`64 GB` unified memory, MPS BF16, `sdpa`).

Before any scientific attribution, Gate A established numerical integrity:
- **Chunked-vs-Unchunked Prefill Parity (`results/pilot/smoke_fp32_parity_v1`):** In `float32` (`ch = 128`), max absolute logit difference across all 128,000 logits was **`0.00009 < 1e-4`** for both baseline and `c = 0.2` causal logit scaling (`top1_match = True`, `exact_text_match = True`), confirming that earlier BF16 diffs (`0.3125`) were BF16 accumulation rounding rather than KV/conv cache or position-offset bugs.
- **Hook No-Op & Full-Vocab Parity:** On CUDA BF16, unhooked vs. hooked full-vocab parity max absolute logit diff was **`0.0`** across all `128,000` vocabulary logits (`results/dev/dense_kv_uuid_mech_64k_cuda_v1/summary.json`); intervention `c = 0` produced `0.0` delta, `c = 0.2` produced `6.6043` logit delta, and invalid layer indices fail loudly.
- **Dual Scoring:** Every RULER run reports both **Official RULER** (`official_score`, case-insensitive substring/recall) and **Strict Completion** (`strict_completion_score`, requiring closed thinking and clean EOS before `max_new_tokens`), alongside output cap-hit and spurious-`<think>` rates.

---

## 2. Phase 2 Broad RULER Screen (`16K → 32K → 64K → 128K`)

Figure 1 and [`reports/tables/table1_ruler_screen.md`](tables/table1_ruler_screen.md) summarize the diagnostic screen across all 13 RULER tasks.

![Figure 1: Official 13-Task RULER Diagnostic Screen](figures/fig1_ruler_screen.png)

### Key Separation: Runtime Thinking Failure vs. Genuine Long-Context Degradation
1. **At `16K` with `enable_thinking=True` (`n = 260`, `max_new = 2048`), thinking non-termination dominates apparent failure:** Macro Official RULER was `65.67%` (`65.29%` strict), yet trace inspection showed that on `niah_multivalue` (`25%`), `cwe` (`0%`), `fwe` (`0%`), and `niah_single_3` (`60%`), the model routinely found the correct answers *inside* `<think>` before looping until token `2048`. In a matched-cap (`max_new = 2048`) paired control (`n = 60`), setting `enable_thinking=False` immediately lifted `niah_single_3` (`70% → 100%`), `niah_multivalue` (`20% → 100%`), `cwe` (`0% → 50%` off / `16%` str), `fwe` (`0% → 60%`), and `qa_2` (`60% → 70%`). Similarly, on a controlled `4K–16K` multi-hop variable-tracking probe (`dev_vt_multihop_4k_16k`), `think=on` retrieved `35/35` (`100%`) full hop chains inside `<think>` before falling into verbatim essay copying (`85%` cap hit), whereas `think=off` eliminated copying but suppressed scratchpad tracing on long haystacks.
2. **At `64K` and `128K` with `enable_thinking=False` (`13 tasks × 10 = 130` items/length, CUDA BF16):** Removing thinking loops cleanly isolates true long-context bottlenecks:
   - **Prose-haystack NIAH never decays:** `niah_single_1`, `niah_single_2`, `niah_single_3`, `niah_multikey_1`, `niah_multivalue`, and `niah_multiquery` all score **`100.0% / 100.0%`** at both `64K` and `128K` (`0%` cap hits). Even `vt` stays at `94%` (`64K`) and `90%` (`128K`).
   - **Five tasks account for the `128K` cliff (`73.62%` at `64K` → `67.95%` at `128K`):**
     - `niah_multikey_2` (dense competing numeric keys): `100% [16K] → 100% [32K] → 80% [64K] → 40% [128K]` (`0%` cap; emits a wrong distractor number).
     - `niah_multikey_3` (dense competing UUID keys): `90% [16K] → 50% off / 10% str [32K] → 0% [64K] → 0% [128K]`.
     - `cwe` (common words extraction): `50% [16K] → 3% [64K] → 0% [128K]`.
     - `qa_1` / `qa_2` (multi-doc / multi-hop QA): `70%/70% [16K] → 60%/80% [64K] → 50%/40% [128K]`.

---

## 3. Phase 3–4 Mechanistic Diagnosis: Global Layer 14 NoPE Crowding

To isolate why dense competing keys fail while `128K` prose retrieval stays at `100%`, we constructed a controlled `2 × 3` factorial probe (`data/probes/dev_dense_kv_uuid_16k_64k`, `10` semantic groups × `{16K, 64K}` × `{0%, 25%, 100%}` competing-UUID density + short and missing-evidence controls, `80` items total, up to `1,141` competing UUIDs at `64K`). Within each length, total slot count, needle depth (`~0.25`), target key/value, counterfactual value, and nested distractor slots are held fixed; neutral prose fillers match approximate line length (residual token-length differences are logged per item).

### Behavioral Gate C (`results/dev/dense_kv_uuid_behav_think_off_cuda_v1`, `n = 80`)
- **`short_evidence_control` (`587` tok, `8` distractors):** **`100.0%`** (`10/10` passing groups).
- **Length `16K` (`dens0 → dens25 → dens100`, `0 / 70 / 279` distractors):** **`100.0% → 90.0% → 20.0%`** strict (`30.0%` raw).
- **Length `64K` (`dens0 → dens25 → dens100`, `0 / 285 / 1,141` distractors):** **`100.0% → 80.0% → 0.0%`** (`0/10`).
- **`missing_evidence_control` (`16K`):** **`0.0%`** abstention (`10/10` hallucinated a distractor UUID rather than `NOT_FOUND`).
- **Crucial Dissociation:** `L65536_dens0` (`72.7K` tokens, `~54.6K` RoPE distance) achieves **`100%`**, and `L65536_dens25` (`285` spaced UUIDs at `70.6K` tokens) achieves **`80%`**—dramatically outperforming `L16384_dens100` (`279` tightly packed UUIDs at `16.1K` tokens, **`20%`**). Failure tracks **competing-key interference**, not pure RoPE distance.

### 6-Global-Layer Telemetry & Leakage-Free Controls (`results/dev/dense_kv_uuid_mech_64k_cuda_v1`, `n = 60`)

Figure 2 and [`reports/tables/table2_mechanistic.md`](tables/table2_mechanistic.md) report per-layer telemetry across all 6 global layers (`L2, L6, L10, L14, L18, L22`) and leakage-free frozen-head patching (top-8 heads frozen strictly on groups `g00..g04`, evaluated on fresh groups `g05..g09`; `max_abs_identity_ctrl_delta = 0.0`).

![Figure 2: Six-Global-Layer Mechanistic Telemetry and Patching Controls](figures/fig2_mechanistic_diagnosis.png)

1. **Retrieval Concentrates in Global Layer 14:** Six of the top-8 frozen retrieval heads reside in **Layer 14** (`H15, H12, H9, H2, H5, H14`) and two in Layer 22 (`H15, H11`). On prose haystacks (`dens0`), Layer 14 max-head evidence attention mass barely budges across a 4× jump in distance (`0.8944` at `16K` → `0.8479` at `64K`).
2. **Retrieval Is Driven by Unrotated NoPE Content Channels, Not RoPE:** Decomposing Layer 14's exact pre-softmax Q·K logit margin (evidence token minus max distractor token) into LFM3's rotated channels `[0..31, 64..95]` vs. unrotated NoPE channels `[32..63, 96..127]` shows:
   - `L16384_dens25` (`90%` acc): `margin_nope = +2.195` vs. `margin_rot = +0.005`.
   - `L65536_dens25` (`80%` acc): `margin_nope = +0.580` vs. `margin_rot = +0.107`.
3. **Dense Crowding Collapses Layer 14 Mass 700× and Inverts the NoPE Margin:** Under `dens100`, Layer 14 max-head evidence mass plunges from `0.8479 → 0.0012` at `64K` (`0.8944 → 0.0137` at `16K`), distractor mass surges to `0.597` (`0.911` at L18), normalized attention entropy jumps (`0.329 → 0.615`), and **Layer 14's NoPE margin flips strongly negative** (`-0.973` at `16K`, `-2.017` at `64K`).
4. **Falsified Hypothesis — Head-Output Sigmoid Gate Suppression:** Layer 14 top-head sigmoid gate values do **not** close under crowding (`0.317` at `L65536_dens0` vs. `0.338` at `L65536_dens100`), and patching/forcing gates produces negligible full-answer `sum_logp` deltas (`gate_only = +0.074`, `gate_force_one = +0.048` vs. `205.4`-nat clean–corrupt gap).
5. **Honest Patching Scope Limit:** Single-position (`q_pos`) activation patching of the top-8 frozen heads produced negligible multi-token UUID `sum_logp` transfer (`rescue = +0.017`, `disrupt = -0.136`, comparable to `unrel_head_ctrl = +0.121`). Mechanistically, a 20-token UUID shares its prefix token (`d1`) and copies tokens `2..20` directly from the KV cache during autoregressive continuation; patching a single pre-answer query vector cannot reroute multi-token KV copying. Thus our Phase 4 causal evidence is **telemetry-driven + gate-falsifying**, not a complete single-position causal-rescue proof.

**Falsifiable Prediction for Phase 5:** Scaling pre-softmax Q·K logits on the 6 global layers as a causal function of sequence position $s_t = \min(1.5, 1 + c \ln(\max(1, N_t / L_0)))$ can sharpen diffuse softmax distributions whenever evidence retains a **positive Q·K margin** (`L65536_dens25`, `niah_multikey_2`, `qa_1/2`), but is predicted **not** to rescue regimes where Layer 14's NoPE margin has already inverted strongly negative (`niah_multikey_3` at `64K–128K`).

---

## 4. Phase 5 Dev Sweep & Phase 6 Locked Holdout Confirmation

### Phase 5 Dev Sweep (`c ∈ {0, 0.05, 0.10, 0.20}`, `L0 = 8192`, `n = 50` Dev Items/Length)
On the 5 failing long-context RULER tasks (`niah_multikey_2`, `niah_multikey_3`, `cwe`, `qa_1`, `qa_2`; `10` dev items/task), global logit scaling displayed a clean inverted-U curve (`results/dev/p5_{64k,128k}_paired_sweep_v1.json`):
- **`c = 0.05`:** `64K`: `+5.00 pp` (`[-2.00, +12.60]`); `128K`: `+10.00 pp` (`[+2.00, +18.00]`, `b/c = 5/0`).
- **`c = 0.10` (Gate E Winner):** `64K`: **`+9.00 pp`** (`40.60% → 49.60%`, 95% CI `[+0.60, +17.80]`); `128K`: **`+8.40 pp`** (`26.00% → 34.40%`, 95% CI `[+2.20, +16.20]`, `b/c = 4/0`); zero official task regressions at either length; `0.0 MB` extra VRAM.
- **`c = 0.20` (Failed — Overshoots):** Gains collapsed to `+2.60 pp` official and turned **negative** on strict completion (`-2.60 pp` at `64K`, `-4.00 pp` at `128K`) due to over-sharpening and cap hits.

### Phase 6 Locked Holdout Confirmation (`protocols/confirmation_v1.md`)
Before generating or viewing any `confirm` RULER data (`PARTITION_SEED_BASE = 50,000`, `qa_pre_samples = 400`), we committed [`protocols/confirmation_v1.md`](../protocols/confirmation_v1.md) locking `c = 0.10, L0 = 8192`, `n = 100` untouched items at `64K` (**H1**) and `128K` (**H2**) with Holm-Bonferroni adjustment across `{H1, H2}`, two untouched transfer suites, two short-context non-inferiority guards (`margin = -2.0 pp`), and 3× alternating counterbalanced timing/VRAM measurements. Figure 3 and [`reports/tables/table3_confirmation.md`](tables/table3_confirmation.md) display all paired results.

![Figure 3: Phase 5 Dev Sweep and Phase 6 Locked Paired Confirmation](figures/fig3_paired_confirmation.png)

| Locked Phase 6 Endpoint (`c = 0.10, L0 = 8192`) | `n` | Base | Cand | Paired Δ | 95% CI (Boot / Tango) | `b / c` | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **H2: `128K` Primary RULER** (`official_score`) | 100 | `35.20%` | **`47.60%`** | **`+12.40 pp`** | **`[+3.10, +21.80]`** | **`18 / 6`** | **CONFIRMED** (`p_Holm = 0.021` boot / `0.045` McNemar) |
| H2 Secondary (`strict_completion_score`) | 100 | `29.10%` | `35.00%` | `+5.90 pp` | `[-3.20, +15.70]` | `15 / 9` | Positive secondary (spans 0; QA cap hits) |
| **H1: `64K` Primary RULER** (`official_score`) | 100 | `49.00%` | `50.70%` | `+1.70 pp` | `[-4.80, +8.30]` | `6 / 6` | **INCONCLUSIVE / NULL** (`p_Holm = 0.610` / `1.000`) |
| H1 Secondary (`strict_completion_score`) | 100 | `36.00%` | `39.00%` | `+3.00 pp` | `[-5.00, +11.00]` | `11 / 8` | Inconclusive secondary |
| **Transfer A:** Unseen `ARCHIVE_ENTRY` (`primary`) | 60 | `51.67%` | **`58.33%`** | **`+6.67 pp`** | `[+0.00, +13.33]` (cluster) | **`5 / 1`** | **Directional transfer** (`+20 pp` on both `dens100` cells) |
| **Transfer B:** `16.9K` Agent Tool History (`> L0`) | 30 | `90.00%` | `90.00%` | `+0.00 pp` | `[-11.35, +11.35]` (Tango) | `0 / 0` | **Zero regressions** (descriptive at `n=30`, LB `-8.27 pp`) |
| **Guard #1:** Official Google IFEval (`strict`) | 541 | `66.17%` | `66.17%` | `+0.00 pp` | 1-sided LB **`-0.50 pp`** | **`0 / 0`** | **PASSED** (`> -2.0 pp`; bit-identical hashes) |
| **Guard #2:** Short Native LFM3 Tool-Call (`strict`) | 140 | `99.29%` | `99.29%` | `+0.00 pp` | 1-sided LB **`-1.90 pp`** | **`0 / 0`** | **PASSED** (`> -2.0 pp`; bit-identical hashes) |

### Per-Task Breakdown (Descriptive) & Mechanistic Interpretation
- **At `128K` (H2 Confirmed, all 5/5 tasks improved):** `niah_multikey_2` jumped **`+25.0 pp`** (`40% → 65%`, official & strict, `b/c = 8/3`), `qa_1` **`+15.0 pp`** (`75% → 90%`), `qa_2` **`+10.0 pp`** (`60% → 70%`), `niah_multikey_3` **`+10.0 pp`** (`0% → 10%`, `+5.0 pp` strict), and `cwe` **`+2.0 pp`** (`1% → 3%`). Exactly as predicted by Phase 4, logit sharpening delivers its largest gain on diffuse positive-margin competition (`niah_multikey_2` and `qa_1/qa_2`) while barely lifting extreme negative-NoPE-margin crowding (`niah_multikey_3` remains `10%`, `cwe` `3%`). Note also that at `128K`, `strict_completion_score` rose less than `official_score` (`+5.90` vs. `+12.40 pp`) because `c = 0.10` increased `512`-token cap hits on `niah_multikey_3` (`20% → 90%`) and `cwe` (`45% → 75%`) and raised `qa_1` cap hits (`5% → 20%`).
- **Why H1 (`64K`) Was Null (`+1.70 pp`) While H2 (`128K`) Confirmed (`+12.40 pp`):** At `64K`, structured key-retrieval and frequency tasks still improved (`niah_multikey_2`: `75% → 85%`, `+10.0 pp`; `niah_multikey_3`: `0% → 10%`, `+10.0 pp`; `cwe`: `0% → 8.5%`, `+8.5 pp`), consistent with Transfer A's `+20 pp` lift on `64K dens100` (`20% → 40%`). However, `64K` `qa_1` (`95% → 80%`, `-15.0 pp` off, though `+5.0 pp` strict as cap hits fell `35% → 20%`) and `qa_2` (`75% → 70%`, `-5.0 pp`) regressed. Two factors explain the divergence from the `64K` dev sweep (`+9.0 pp`): (1) small-sample (`n = 10`) winner's curse on `64K` dev QA, and (2) the stronger scaling factor at `128K` ($s \approx 1.28$ at `130K` tokens vs. $1.21$ at `65K`) where baseline entropy dilution is substantially more severe (`35.2%` vs. `49.0%` baseline).
- **Resource Footprint (`results/confirm/timing_overhead_64k_v1.json`, RTX PRO 4500):** Across 3 alternating repetitions (`base, cand, base, cand, base, cand`) on 5 fixed `64K` prompts (`ch = 4096`, hooks absent from baseline), peak CUDA allocated VRAM was **`5751.9 MB` vs. `5751.9 MB` (`0.0 MB` extra)** and reserved VRAM was **`8320.0 MB` vs. `8320.0 MB`** on every repetition. Mean prefill time was `4.6758 s` (`[4.6490, 4.6873, 4.6912]`) vs. `4.7024 s` (`[4.6883, 4.7198, 4.6991]`), a **`+0.57%` (`+27 ms`)** overhead; decode throughput was `33.66` (`[31.67, 32.76, 36.54]`) vs. `33.95` (`[30.89, 35.17, 35.79]`) tok/s (within run-to-run variance). At `128K` across 100 items, peak allocated VRAM was `8456.9` vs. `8457.4 MB` (`+0.5 MB`) and prefill overhead was `+0.57%` (`14.07` vs. `14.15 s`).

---

## 5. Clear Distinction of Evidence Tiers

| Category | What This Study Established |
| :--- | :--- |
| **Runtime / Policy Correction** | Disabling thinking (`enable_thinking=False`) eliminates `<think>` non-termination loops at `16K–128K`, restoring all 6 prose-haystack NIAH tasks to `100%` through `128K`. This is an inference-policy effect, not an architectural fix. |
| **Behavioral Diagnosis** | Controlled `16K → 128K` RULER screens and factorial `dense_kv_interference` probes isolate the real long-context bottleneck to dense competing-key interference, `cwe`, and multi-doc QA—not prose length or pure RoPE distance. |
| **Mechanistic Evidence** | Six-global-layer telemetry + RoPE/NoPE decomposition + gate-patching controls localize retrieval to **Layer 14's 64 unrotated NoPE channels**, show a 700× evidence-mass collapse and NoPE margin inversion under crowding, and falsify head-output sigmoid gate suppression. Single-`q_pos` patching did not rescue 20-token UUID copying. |
| **Deployable Improvement (Bounded)** | Training-free causal global logit scaling (`c = 0.10, L0 = 8192`) delivers a **confirmed `+12.40 pp` gain at `128K`** on the 5 failing RULER tasks (`Holm p < 0.05`, `0–0.5 MB` VRAM, `+0.57%` prefill) with **verified bit-identical short-context preservation** on IFEval (`n = 541`) and short tool calling (`n = 140`). It is **not** confirmed at `64K` (`+1.70 pp`, null) and does **not** solve negative-NoPE-margin crowding (`niah_multikey_3`, `cwe`), which likely requires lightweight post-training / on-policy distillation on dense-key retrieval traces. |

---

## 6. Limitations, Failed Candidates, & Uncovered Scope

1. **Failed / Rejected Settings:** `c = 0.20` overshot on dev (`strict` dropped `-2.6 pp` at `64K` and `-4.0 pp` at `128K`) and was rejected before confirmation. Extreme crowding (`niah_multikey_3` at `128K`: `10%`, `cwe`: `3%`) remains largely unsolved by inference-only logit scaling because its Layer 14 NoPE margin is already negative (`-2.017`).
2. **Single Decoding Seed & Subset Scope:** All RULER runs use a single fixed seed (`42`) on the 5-task failing subset (`n = 20`/task = `100`/length). Multi-seed variance, full 13-task `128K` confirmation (though the other 8 tasks are near ceiling), and `256K` lengths were not tested.
3. **Backend, Precision, & Cap Coverage:** Long-context confirmation ran in PyTorch CUDA BF16 (`sdpa`, `max_new = 512`). Results are **not** yet validated in vLLM, FlashAttention-2/3, or FP8/INT4 quantization, and `c = 0.10` elevated `512`-token cap hits on `niah_multikey_3` and `cwe` (gap between `+12.40 pp` official and `+5.90 pp` strict at `128K`).
4. **Published-Protocol Unavailable Details:** Liquid AI's published `65.56` 128K RULER number does not publicly specify exact per-task prompt templates, `<think>` policy, or `max_new_tokens`; our baseline is therefore a pinned, reproducible PyTorch `think=off` reference (`67.95%` 13-task dev macro) rather than an exact reproduction of Liquid AI's internal vLLM harness.
5. **Preservation & Memory Caveats:** Short-context tool preservation (`n = 140`) used a custom executable native LFM3 `<tool_call>` benchmark rather than full BFCL; long-context agent history (`n = 30`, `16.9K` tok) showed `0/0` regressions (`90% → 90%`) but is underpowered for a `-2.0 pp` non-inferiority claim (Tango LB `-8.27 pp`, reported descriptively). On local M1 Max MPS, post-request sampled allocations do not capture within-request peaks, and ambient thermal state was not instrumented (no local latency claim is made).

---

## 7. Reproducibility & Provenance Summary

- **Hermetic Unit Suite (no weights required):** `python3 -m unittest discover -s tests -v` (`41/41` tests covering RULER adapters, grader edge cases, chunked logit-scale math, teacher-forced multi-token likelihood, Tango 1998 CI, Holm-Bonferroni, native LFM3 XML tool execution, and 25/25 IFEval verifiers).
- **Regenerate All 3 Figures & Tables from Immutable Artifacts:**
  ```bash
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
- **Canonical Artifact Directories (all immutable with SHA256 `run_manifest.json` & `binding_sha256`):**
  - Gate A FP32 parity: `results/pilot/smoke_fp32_parity_v1/`
  - Phase 2 screens: `results/dev/ruler_{16k_think_on,16k_think_off_matched_cap,32k_mk_think_off,64k_think_off_cuda,128k_think_off_cuda}_v1/`
  - Phase 3–4 probes & mechanistic attribution: `results/dev/dense_kv_uuid_{behav_think_off_cuda,mech_64k_cuda}_v1/`
  - Phase 5 dev sweeps: `results/dev/p5_{64k,128k}_{c0_baseline,c0p05,c0p10,c0p20}_v1/`
  - Phase 6 locked confirmation & preservation: `results/confirm/{ruler_64k,ruler_128k,transfer_record,agent_history}_{baseline,c0p10}_v1/`, `results/confirm/{short_tool,ifeval}_{baseline,c0p10}_mps_v1/`, `results/confirm/timing_overhead_64k_v1.json`

### AI Assistance & Human Review Disclosure
Code implementation, experimental harness hardening, statistical utilities, figure generation, and initial report drafting were carried out with an AI coding/research assistant under direct human supervision and direction. The human project owner defined the research scope, approved every compute escalation and protocol gate, conducted an independent external review audit after initial Phase 3–4 tooling (which caught and led to fixing first-token likelihood truncation, anchor-only multi-hop scoring, factorial seed confounding, and provenance gaps before any large GPU runs), and verified all final artifacts.

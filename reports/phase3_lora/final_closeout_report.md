# LFM3-1.7B attention LoRA on a 128K RULER holdout

[Project overview](../../README.md) · [How the earlier experiments led to LoRA](../study_history.md#why-we-trained-an-attention-adapter) · [Methods and data](../phase3_lora_audit/AUDIT.md)

**LoRA raised final-answer accuracy from 55.90% to 62.05% and reduced mean request time by 34.3%.** Both final-answer accuracy and strict completion exceeded the study’s improvement targets. On the five tasks identified as challenging in the initial screen, LoRA produced 22 correct answers out of 75, up from 12.

![Paired intervals for three scores and final-answer count changes by task](figures/phase3_lora_128k_results.png)

## What changed

The experiment compared the same BF16 base checkpoint with the adapter disabled and with LoRA merged. Each of 13 RULER tasks contributed 15 prompts from `v2_confirm`. The 128K setting refers to a maximum input budget of 131,072 tokens. Rendered inputs ranged from 105,158 to 131,021 tokens. Each pair used one shared prompt-specific sampling seed, temperature 0.6, top-p 0.95 and a 4,096-token output cap. The 30 L4 shards alternated which arm ran first.

| Macro score | Base | LoRA | Change in percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| Final-answer correctness, primary | 55.90% | 62.05% | +6.15 | +1.03 to +11.28 |
| Strict completion | 67.25% | 72.23% | +4.98 | +0.70 to +9.27 |
| RULER matching, `official_score` | 68.96% | 72.74% | +3.79 | −0.44 to +8.04 |

The primary score rose from 109 to 121 correct answers. LoRA won 21 pairs and lost nine (two-sided exact McNemar p = 0.0428). The gains cleared the prespecified thresholds of five points for final-answer accuracy and three for strict completion. Both paired 95% intervals excluded zero.

## Where the improvement came from

**Ten of the 12 net gains came from five tasks** identified in the earlier screen. Together, dense numeric lookup, dense UUID lookup, common-word extraction and the two question-answering tasks gained 13.33 percentage points (95% interval +5.33 to +21.33).

- **Dense numeric retrieval** rose from 5/15 to 9/15 under all three scoring methods. LoRA retrieved four additional values and preserved all five baseline successes.
- **Question answering** improved from 3/15 to 8/15 on `qa_1` and from 4/15 to 5/15 on `qa_2`. The prompts requested only the answer. On four of the five `qa_1` wins, the baseline already included an accepted answer in a longer response.
- **Three other tasks** each gained two correct final answers. These were frequent-word extraction, variable tracking and the first multikey lookup task.

Six tasks improved, five tied and two declined. With 15 prompts per task, individual results are descriptive. The earlier scaling study used different prompts.

### How scoring affects the estimate

Strict completion on `qa_1` stayed at 12/15. In a post hoc sensitivity check, treating the four format-sensitive wins as ties gives a 4.10-point overall gain (17 wins, 9 losses, p = 0.169). The primary metric rewards both finding the answer and returning it in the requested form.

We used 10,000 paired bootstrap draws within tasks, seed 42. The intervals quantify variation across items for these tasks and this run. Each QA item had a distinct source group within its task.

## All 13 tasks

FAC is final-answer correctness. Changes are in percentage points.

| Task (`n = 15`) | FAC (Base → LoRA, Δ) | FAC W / L | Strict (Base → LoRA, Δ) | RULER matching (Base → LoRA, Δ) | Cap Hits (B → L) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`qa_1`** *(15 distinct SQuAD articles)* | `20.0% → 53.3%` (**`+33.3 pp`**) | **`5 / 0`** | `80.0% → 80.0%` (`0.0`) | `80.0% → 80.0%` (`0.0`) | `0 → 0` |
| **`niah_multikey_2`** *(dense numeric)* | `33.3% → 60.0%` (**`+26.7 pp`**) | **`4 / 0`** | `33.3% → 60.0%` (**`+26.7`**) | `33.3% → 60.0%` (`+26.7`) | `0 → 0` |
| **`fwe`** *(frequent words)* | `20.0% → 33.3%` (**`+13.3 pp`**) | `3 / 1` | `48.9% → 66.7%` (**`+17.8`**) | `64.4% → 73.3%` (`+8.9`) | `5 → 1` |
| **`niah_multikey_1`** | `86.7% → 100.0%` (**`+13.3 pp`**) | `2 / 0` | `86.7% → 100.0%` (`+13.3`) | `86.7% → 100.0%` (`+13.3`) | `0 → 0` |
| **`vt`** *(multi-hop tracking)* | `40.0% → 53.3%` (**`+13.3 pp`**) | `4 / 2` | `78.7% → 77.3%` (`-1.3`) | `85.3% → 77.3%` (`-8.0`) | `1 → 0` |
| **`qa_2`** *(15 HotpotQA components)* | `26.7% → 33.3%` (`+6.7 pp`) | `3 / 2` | `46.7% → 60.0%` (**`+13.3`**) | `46.7% → 60.0%` (`+13.3`) | `4 → 0` |
| `niah_single_1` | `100.0% → 100.0%` (`0.0`) | `0 / 0` | `100.0% → 100.0%` (`0.0`) | `100.0% → 100.0%` (`0.0`) | `0 → 0` |
| `niah_single_2` | `100.0% → 100.0%` (`0.0`) | `0 / 0` | `100.0% → 100.0%` (`0.0`) | `100.0% → 100.0%` (`0.0`) | `0 → 0` |
| `niah_single_3` | `100.0% → 100.0%` (`0.0`) | `0 / 0` | `100.0% → 100.0%` (`0.0`) | `100.0% → 100.0%` (`0.0`) | `0 → 0` |
| `cwe` | `0.0% → 0.0%` (`0.0`) | `0 / 0` | `0.0% → 0.0%` (`0.0`) | `0.0% → 0.0%` (`0.0`) | `3 → 0` |
| `niah_multikey_3` *(2,265–2,290 key-value rows)* | `0.0% → 0.0%` (`0.0`) | `0 / 0` | `0.0% → 0.0%` (`0.0`) | `0.0% → 0.0%` (`0.0`) | `1 → 0` |
| `niah_multivalue` | `100.0% → 93.3%` (`-6.7 pp`) | `0 / 1` | `100.0% → 100.0%` (`0.0`) | `100.0% → 100.0%` (`0.0`) | `0 → 0` |
| `niah_multiquery` | `100.0% → 80.0%` (`-20.0 pp`) | `0 / 3` | `100.0% → 95.0%` (`-5.0`) | `100.0% → 95.0%` (`-5.0`) | `0 → 0` |
| **13-Task Macro (`n = 195` pairs)** | **`55.90% → 62.05%` (`+6.15 pp`)** | **`21 / 9`** | **`67.25% → 72.23%` (`+4.98 pp`)** | **`68.96% → 72.74%` (`+3.79 pp`)** | **`14 → 1`** |

## Response time and length

**Mean end-to-end time fell 34.3%** from 52.50 to 34.52 seconds. Median time moved from 35.07 to 33.75 seconds. Mean prefill stayed near 32 seconds (31.96 to 31.98). Mean decoding fell from 19.80 to 1.78 seconds as output length fell from 432.6 to 38.9 tokens and cap hits fell from 14 to 1. The average saving depends on this workload and output policy.

## Training and local checks

The run used `LiquidAI/LFM3-1.7B` revision `f382538cba9c99c6706a608e91c567c7b530b751`. Rank-16 LoRA covered all four attention projections in 11 layers, with 2,342,912 trainable parameters. Training used two passes over 320 synthetic examples including short instruction and tool replay, totaling 80 optimizer steps.

At 16K, dense UUID accuracy rose from 11/32 to 15/32, four additional correct answers against a target of eight. Overall accuracy rose from 23/48 to 31/48. Mean output length fell from 965.73 to 20.17 tokens, and cap hits fell from six to zero.

All three local preservation checks passed the two-point non-inferiority margin. The local runner used an unmerged adapter. The 128K comparison used merged weights.

| Local check | Baseline | LoRA | Difference | Wins / losses | One-sided 95% lower bound |
|---|---:|---:|---:|---:|---:|
| Short tools | 139/140 | 140/140 | +0.71 pp | 1 / 0 | −1.20 pp |
| Long tool histories | 179/200 | 186/200 | +3.50 pp | 9 / 2 | +0.88 pp |
| IFEval prompts, project verifier | 358/541 | 403/541 | +8.32 pp | 78 / 33 | +5.19 pp |

The adapter preserved tool use across 90-turn histories. Both models processed the input in 4,096-token chunks. The observed gain was 3.50 percentage points, with a two-sided exact McNemar p-value of 0.0654.

On IFEval, the adapter passed all requested constraints on 45 more prompts than the baseline, a gain of 8.32 percentage points under the project’s strict verifier.

## Deployment criteria

The adapter met both accuracy targets and all three local preservation requirements. The [deployment rule](../../protocols/phase3_lora_eval.md) required all ten checks to pass. Seven passed. We kept the original checkpoint as the default for the following three reasons.

| Check | Required | Observed |
|---|---|---|
| Dense UUID retrieval, `niah_multikey_3` | At least 4 extra correct | 0/15 in both arms. Common-word extraction also stayed at 0/15. |
| Worst task change | Above −15 points | Multiquery fell from 15/15 to 12/15. Each miss matched three of four numbers. |
| Peak allocated GPU memory | Ratio at most 1.02 | 8,522.03 to 8,742.28 MiB, ratio 1.0258. The reversible merge keeps 220 MiB of weight copies. Standalone peak memory was unmeasured. |

## Reproduce the statistics

From the repository root, run `python3 reports/phase3_lora_audit/verify.py` with NumPy installed. It checks the [scored 128K pairs](../phase3_lora/holdout_128k_items.csv), [task table](../phase3_lora/holdout_128k_per_task.csv), [929 local pairs](../phase3_lora/local_guard_pairs.csv) and [analysis JSON](../phase3_lora/analysis_summary.json). Run `python3 reports/phase3_lora_audit/plot.py` with Matplotlib to regenerate the figure.

[Training protocol](../../protocols/phase3_lora_train.md) · [Evaluation criteria](../../protocols/phase3_lora_eval.md) · [Scoring methods](../phase3_lora_audit/AUDIT.md)

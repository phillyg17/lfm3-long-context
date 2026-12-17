# LFM3-1.7B attention LoRA on a 128K RULER holdout

[Project overview](../../README.md) · [How the earlier experiments led to LoRA](../study_history.md#why-we-trained-an-attention-adapter) · [Verification](../phase3_lora_audit/AUDIT.md)

**The adapter produced 12 more correct final answers across 195 paired prompts. The adoption decision remains `RETAIN_BASELINE`.** It improved dense numeric retrieval and usually answered more concisely. Dense UUID retrieval stayed at zero, multiquery accuracy fell, and peak memory exceeded the limit.

![Paired intervals for three scores and final-answer count changes by task](figures/phase3_lora_128k_results.png)

## What changed

The experiment compared the same BF16 base checkpoint with the adapter disabled and with LoRA merged. Each of 13 RULER tasks contributed 15 prompts from `v2_confirm`. The 128K setting refers to a maximum input budget of 131,072 tokens. Rendered inputs ranged from 105,158 to 131,021 tokens. Each pair used one shared prompt-specific sampling seed, temperature 0.6, top-p 0.95 and a 4,096-token output cap. The 30 L4 shards alternated which arm ran first.

| Macro score | Base | LoRA | Change in percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| Final-answer correctness, primary | 55.90% | 62.05% | +6.15 | +1.03 to +11.28 |
| Strict completion | 67.25% | 72.23% | +4.98 | +0.70 to +9.27 |
| RULER matching, `official_score` | 68.96% | 72.74% | +3.79 | −0.44 to +8.04 |

The project's binary final-answer scorer counted 109 versus 121 correct, with 21 wins and 9 losses for LoRA (two-sided exact McNemar p = 0.0428). The other scores allow partial credit. The five harder tasks together rose from 12/75 to 22/75 correct (+13.33 points, interval +5.33 to +21.33). Intervals use 10,000 paired bootstrap draws within tasks, seed 42. They quantify variation across items for these tasks and this run. Each QA item had a distinct source group within its task.

**Answer format matters.** On `qa_1`, final-answer accuracy rose from 3/15 to 8/15 while strict completion stayed at 12/15. Four of the five wins already had a reference answer in the baseline text. The prompts explicitly requested answer-only responses. As a post hoc sensitivity check, treating those four wins as ties gives +4.10 points overall (17 wins, 9 losses, p = 0.169). The primary score stands. Its gain includes better compliance with the requested format.

Dense numeric retrieval (`niah_multikey_2`) rose from 5/15 to 9/15 under all three scores. Six tasks gained correct final answers, five tied and two declined. With just 15 pairs per task, individual task results are descriptive. Earlier logit scaling used a different 260-pair screen, so these runs cannot establish which method would win on the same prompts.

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

## Why the baseline stays

The [evaluation rule](../../protocols/phase3_lora_eval.md) required all checks. Seven of ten passed. Three failed.

| Check | Required | Observed |
|---|---|---|
| Dense UUID retrieval, `niah_multikey_3` | At least 4 extra correct | 0/15 in both arms. Common-word extraction also stayed at 0/15. |
| Worst task change | Above −15 points | Multiquery fell from 15/15 to 12/15. Each miss matched three of four numbers. |
| Peak allocated GPU memory | Ratio at most 1.02 | 8,522.03 to 8,742.28 MiB, ratio 1.0258. The reversible merge keeps 220 MiB of weight copies. Standalone peak memory was unmeasured. |

**Mean end-to-end time fell 34.3%** from 52.50 to 34.52 seconds. Median time moved from 35.07 to 33.75 seconds. Mean prefill stayed near 32 seconds (31.96 to 31.98). Mean decoding fell from 19.80 to 1.78 seconds as output length fell from 432.6 to 38.9 tokens and cap hits fell from 14 to 1. The average saving depends on this workload and output policy.

## Training and local checks

The run used `LiquidAI/LFM3-1.7B` revision `f382538cba9c99c6706a608e91c567c7b530b751`. Rank-16 LoRA covered all four attention projections in 11 layers, with 2,342,912 trainable parameters. Training used two passes over 320 synthetic examples including short instruction and tool replay, totaling 80 optimizer steps.

At the local 16K gate, dense UUID retrieval gained four correct answers out of 32 against a target of eight. The [evaluation protocol](../../protocols/phase3_lora_eval.md) disclosed the shortfall. Overall accuracy rose from 23/48 to 31/48 and cap hits fell from six to zero. Dividing the raw token totals by all 48 prompts gives **965.73 → 20.17** mean output tokens, a 47.9× reduction.

All three local preservation checks passed the two-point non-inferiority margin. The local runner used an unmerged adapter. The 128K comparison used merged weights.

| Local check | Baseline | LoRA | Difference | Wins / losses | One-sided 95% lower bound |
|---|---:|---:|---:|---:|---:|
| Short tools | 139/140 | 140/140 | +0.71 pp | 1 / 0 | −1.20 pp |
| Long tools, matched rerun | 179/200 | 186/200 | +3.50 pp | 9 / 2 | +0.88 pp |
| IFEval prompts, project verifier | 358/541 | 403/541 | +8.32 pp | 78 / 33 | +5.19 pp |

For long tools, both arms used the same 4,096-token prefill chunks. The runner reproduced the cached baseline token for token on six prompts across both batches. All 200 regenerated LoRA responses matched the original text and grades. The one-sided 95% Tango lower bound was +0.88 points against the −2 point preservation margin. The two-sided exact McNemar p-value was 0.0654. This supports preservation. The rerun used the same prompts, so it measures reproducibility on this sample.

IFEval used a cached baseline and the project's strict verifier. All five adapter-off spot checks matched. All 541 baseline prompts were shorter than the prefill chunk size.

## Reproduce the statistics

From the repository root, run `python3 reports/phase3_lora_audit/verify.py` with NumPy installed. It checks the [scored 128K pairs](../phase3_lora/holdout_128k_items.csv), [task table](../phase3_lora/holdout_128k_per_task.csv), [929 local pairs](../phase3_lora/local_guard_pairs.csv) and [analysis JSON](../phase3_lora/analysis_summary.json). Run `python3 reports/phase3_lora_audit/plot.py` with Matplotlib to regenerate the figure.

The [audit record](../phase3_lora_audit/AUDIT.md) covers the test correction, [training protocol](../../protocols/phase3_lora_train.md), weight verification and limits of the saved evidence. Regrading raw responses requires additional local files.

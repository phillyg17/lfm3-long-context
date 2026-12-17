# LFM3-1.7B attention LoRA on a 128K RULER holdout

**The adapter produced 12 more correct final answers across 195 paired prompts. The adoption decision remains `RETAIN_BASELINE`.** It improved dense numeric retrieval and usually answered more concisely. Dense UUID retrieval stayed at zero, multiquery accuracy fell, and peak memory exceeded the limit.

![Paired intervals for three scores and final-answer count changes by task](holdout.png)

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

Two deviations preceded the holdout. The pilot projected $2.5192 with contingency, above the [training protocol](../../protocols/phase3_lora_train.md) threshold of $2.25. The launcher applied the $2.75 training ceiling. The saved pilot flag was false. The local 16K dense gate also failed (+4/32 against +8 required), as disclosed before evaluation. Overall 16K accuracy rose from 23/48 to 31/48. The archived Modal export totals $6.613745 for Phase 3 including setup, pilots, training and evaluation.

All three local checks met the implemented non-inferiority rule with a two-point margin. Short tools scored 139/140 versus 140/140. On the Google IFEval prompts, the project's strict verifier scored 358/541 versus 403/541 using a cached baseline. The long-tool comparison (179/200 versus 186/200) is confounded. Its cached baseline used 4,096-token prefill chunks, whereas the LoRA script omitted chunking. Only two of three adapter-off responses matched the cache. These local checks used an unmerged adapter.

## Reproduce the statistics

From the repository root, run `python3 reports/phase3_lora_audit/verify.py` with NumPy installed. It checks the [scored pairs](../phase3_lora/holdout_128k_items.csv), [task table](../phase3_lora/holdout_128k_per_task.csv) and [analysis JSON](../phase3_lora/analysis_summary.json). Run `python3 reports/phase3_lora_audit/plot.py` with Matplotlib to regenerate the figure.

The [audit record](AUDIT.md) describes the separate local verification of the saved generations and weights. Regrading from raw responses requires additional files outside the scored-data release.

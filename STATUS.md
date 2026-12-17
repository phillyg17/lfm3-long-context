# LFM3-1.7B study outcomes

**Attention LoRA increased 128K final-answer accuracy by 6.15 percentage points and strict completion by 4.98 points.** Mean request time fell by 34.3%. The five tasks identified as most challenging in the initial screen accounted for 10 of the 12 net additional correct answers.

[Project overview](README.md) · [Experiment history](reports/study_history.md) · [128K results](reports/phase3_lora/final_closeout_report.md)

## What each experiment established

| December 2026 | Experiment | Finding |
|---|---|---|
| 12–14 | [Initial diagnosis](reports/tables/table1_ruler_screen.md) | At 128K, six prose lookup tasks scored 100% while dense UUID lookup scored 0%. |
| 14 | [Attention scaling](reports/tables/table3_confirmation.md) | Across five challenging tasks at 128K, RULER matching rose 12.4 points. Strict completion rose 5.9 points. |
| 14–15 | [Broader validation](reports/validation_v2/report.md) | Across 13 tasks, scaling raised strict completion by 2.54 points, below the three-point target. Mean latency rose 10.65%. |
| 15 | [Query tests](reports/retrieval_v3/phase1b/report.md) | At 32K, the model preferred the right identifier over one alternative on 7/8 prompts and generated it unaided on 1/8. |
| 16 | [Decoding](reports/retrieval_v3/phase2a/report.md) | An answer prefix shortened sampled responses from 1,819 to 25 tokens on average. Accuracy stayed at 2/8. |
| 16 | [Record density](reports/retrieval_v3/phase2b1/report.md) | At 64K, replacing prose with 1,118 competing records reduced accuracy from 8/8 to 0/8. |
| 16 | [Input selection](reports/retrieval_v3/phase2c2_followup/report.md) | Filtering the input improved exact-key lookup from 0/8 to 7/8. Controls were inconclusive. |
| 16–17 | [Attention LoRA](reports/phase3_lora/final_closeout_report.md) | Across 195 paired prompts at 128K, the adapter produced 12 more correct final answers. Mean request time fell 34.3%. |

## What changed with LoRA

Dense numeric lookup improved from 5/15 to 9/15. Across the two question-answering tasks, LoRA produced 13 correct final answers out of 30, up from seven. The adapter passed all three local preservation tests.

The original checkpoint remains the default under the [deployment criteria](reports/phase3_lora/final_closeout_report.md#deployment-criteria), which also cover dense UUID lookup, the largest task regression and peak memory.

The attention scaling and LoRA studies used different prompts. Each comparison measures the change from its own baseline.

[Per-task results](reports/phase3_lora/holdout_128k_per_task.csv) · [Local scores](reports/phase3_lora/local_guard_pairs.csv) · [Methods and data](reports/phase3_lora_audit/AUDIT.md)

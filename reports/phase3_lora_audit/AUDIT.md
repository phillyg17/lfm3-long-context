# Evaluation methods and data

[Results](../phase3_lora/final_closeout_report.md) · [Training protocol](../../protocols/phase3_lora_train.md) · [Evaluation criteria](../../protocols/phase3_lora_eval.md)

## Paired 128K evaluation

We compared the released LFM3-1.7B checkpoint with the same model carrying a merged rank-16 attention adapter. Each of the 13 RULER tasks contributed 15 prompts. Baseline and LoRA received the same prompt and sampling seed. The generation limit was 4,096 tokens. We alternated which model ran first across 30 NVIDIA L4 batches.

| Measure | What earns credit |
|---|---|
| Final-answer correctness | The extracted answer satisfies the task’s full answer rule. Each prompt scores zero or one. |
| Strict completion | A completed response earns RULER matching credit, including partial credit. Responses that hit the output cap earn zero. |
| RULER matching | The benchmark’s task-specific matching rule assigns credit, including for matches in truncated responses. |

Each task contributed equally to the mean. We estimated 95% intervals from 10,000 paired bootstrap draws within tasks, using seed 42. Exact two-sided McNemar tests compare the numbers of prompts won and lost. Each of the 30 question-answering examples came from a distinct source group. The intervals describe variation among the sampled prompts.

The [item scores](../phase3_lora/holdout_128k_items.csv) include final-answer grades, partial credit, cap hits, output lengths and request times. The [task table](../phase3_lora/holdout_128k_per_task.csv) summarizes all 13 tasks.

## Local evaluation

The local tests used the unmerged adapter on Apple Silicon. The 48 prompts at 16K tested dense retrieval and four control tasks. Three additional suites measured whether the adapter preserved existing capabilities.

- **Short tools** measured correct executable calls across 140 prompts.
- **Long tools** used 200 histories of 90 turns each. Both conditions processed the input in chunks of 4,096 tokens.
- **IFEval** measured whether each response satisfied all constraints on each of 541 prompts using the project’s strict verifier.

The long-tool and IFEval comparisons used saved baseline responses. Each preservation test required a one-sided 95% Tango lower bound above −2 percentage points. The short-tool test also required no new schema or tool-name failures.

[Local pair scores](../phase3_lora/local_guard_pairs.csv) · [Confidence intervals and decision criteria](../phase3_lora/analysis_summary.json)

## Reproduce the analysis

From the repository root, run the first command with Python 3 and NumPy. The second command also requires Matplotlib.

```bash
python3 reports/phase3_lora_audit/verify.py
python3 reports/phase3_lora_audit/plot.py
```

These commands use the published scores. Regrading requires the original prompts, responses, cached baselines and local model files.

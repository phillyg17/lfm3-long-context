# Improving 128K performance in LFM3-1.7B with attention LoRA

**Low-rank adaptation (LoRA) raised final-answer accuracy from 55.90% to 62.05% on our 128K RULER holdout.** The adapter learned from examples up to 48K tokens long. At 128K it produced 12 more correct answers across 195 paired prompts, and mean request time fell by 34.3%.

We trained 2.34 million new parameters across all 11 attention layers, about 0.135% of the model. The original weights stayed frozen. The largest gains came on the five tasks that gave the model the most trouble in our initial screen.

| 128K holdout | Original model | With LoRA | Change |
|---|---:|---:|---:|
| Final-answer accuracy across 13 tasks | 55.90% | 62.05% | **+6.15 points** |
| Final-answer accuracy on the five challenging tasks | 16.00% | 29.33% | **+13.33 points** |
| Strict completion score | 67.25% | 72.23% | **+4.98 points** |
| Mean time per request | 52.50 s | 34.52 s | **−34.3%** |
| Responses reaching the output limit | 14 | 1 | 13 fewer |

[Read the experiment history](reports/study_history.md) · [See the final results](reports/phase3_lora/final_closeout_report.md) · [Explore the task scores](reports/phase3_lora/holdout_128k_per_task.csv)

## How we got here

The question that guided the study was simple. Can a small model find the right record when thousands of others look almost identical? In our hardest lookup task, each row paired two 36-character identifiers called UUIDs. Given one, the model had to return the other.

1. **Start with a small change.** In a [separate Qwen3.5 study](https://github.com/phillyg17/qwen35-wsp-scaling), direct weight edits helped some model sizes more than others. For LFM3, we first asked which tasks failed as the input grew. Six lookup tasks in prose stayed at 100% on the initial 128K screen. Dense tables were much harder.
2. **Inspect the architecture.** Only six of LFM3’s 24 layers can attend directly to the entire preceding text. We found that several heads in one of those layers, layer 14, gave much less attention to the requested value as similar records accumulated. [Liquid AI’s architecture diagram](https://arxiv.org/pdf/2612.00514#page=7) shows how the layers fit together.
3. **Try sharpening attention.** We scaled attention scores during inference with the checkpoint frozen. An encouraging [five-task result](reports/final_report.md) weakened under stricter scoring. The [broader 13-task test](reports/validation_v2/report.md) missed its target and took longer.
4. **Separate answer length from retrieval.** At 32K, adding `Answer:` cut the average sampled response from 1,819 tokens to 25. Accuracy stayed at 2/8. In the [controlled 64K test](reports/retrieval_v3/phase2b1/report.md), increasing the number of competing records produced the pattern below.

| Additional records in the same 64K context | 0 | 140 | 280 | 560 | 1,118 |
|---|---:|---:|---:|---:|---:|
| Correct answers out of eight | 8 | 7 | 5 | 3 | 0 |

Filtering the document before the model read it [helped on exact-key lookups](reports/retrieval_v3/phase2c2_followup/report.md). It also shortened the input from about 64K to 4.5K tokens. Could we improve retrieval while keeping the entire document?

**Why LoRA?** Sharpening attention reinforces whichever record already ranks first, even when it’s the wrong one. Training the query and key projections lets the model change how it ranks records. We also trained the value and output projections to help it carry the selected information into its answer. [See the design choices](reports/study_history.md#why-we-trained-an-attention-adapter).

## Where the gains came from

LoRA answered 21 prompts the original model missed, while the original model answered nine that LoRA missed. **Ten of the 12 net additional correct answers came from the five challenging tasks.** The overall gain had a paired 95% confidence interval of +1.03 to +11.28 percentage points.

![Paired 128K score changes and net correct answers per task](reports/phase3_lora/figures/phase3_lora_128k_results.png)

On dense numeric lookup, LoRA kept all five baseline successes and retrieved four more values correctly. On the first question-answering task, it returned eight correct final answers instead of three. Four of those gains came from giving the requested answer more directly when the baseline had included it in a longer response.

Shorter responses saved about 18 seconds per request on average. In separate local tests, LoRA followed all instructions on 45 more IFEval prompts and made seven more correct tool calls after 90-turn histories.

## Deployment decision

LoRA met both accuracy targets and passed the three local preservation checks. We kept the original checkpoint as the default under the broader [deployment criteria](reports/phase3_lora/final_closeout_report.md#deployment-criteria), which also cover dense UUID retrieval, individual task regressions and peak memory.

## Check the results

From the repository root, run the following with Python 3 and NumPy installed.

```bash
python3 reports/phase3_lora_audit/verify.py
```

This checks the scored data for 195 holdout pairs and 929 local pairs without downloading the model. See [methods and data](reports/phase3_lora_audit/AUDIT.md) for scoring definitions and evaluation settings.

[Liquid AI technical report](https://arxiv.org/abs/2612.00514) · [Model revision](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f382538cba9c99c6706a608e91c567c7b530b751) · [RULER revision](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a) · [Study outcomes](STATUS.md)

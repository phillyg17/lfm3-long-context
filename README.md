# Long-context retrieval in LFM3-1.7B

Can a small model find the right record in a long document? At 64K tokens, LFM3 answered **8 of 8** lookup questions when prose surrounded the two target records. When we replaced the prose with 1,118 similar records, it answered **0 of 8**. Each record paired two long identifiers called UUIDs. Given the first, the model had to return the second.

We tested whether changing how the model uses attention could improve retrieval. **We kept the original model as the default.** Our low-rank adaptation (LoRA) improved overall final-answer accuracy from 55.90% to 62.05% at 128K, but it still missed every dense UUID lookup on that holdout.

[Read the experiment history](reports/study_history.md) · [See the final results](reports/phase3_lora/final_closeout_report.md) · [Explore the task scores](reports/phase3_lora/holdout_128k_per_task.csv)

## How we got here

1. **Start with a small change.** In a [separate Qwen3.5 study](https://github.com/phillyg17/qwen35-wsp-scaling), direct weight edits helped some model sizes more than others. For LFM3, we first asked which tasks failed as the input grew. Six lookup tasks in prose stayed at 100% on the initial 128K screen. Dense tables were much harder.
2. **Inspect the architecture.** Only six of LFM3’s 24 layers can attend directly to the entire preceding text. We found that several heads in one of those layers, layer 14, gave much less attention to the requested value as similar records accumulated. [Liquid AI’s architecture diagram](https://arxiv.org/pdf/2612.00514#page=7) shows how the layers fit together.
3. **Try sharpening attention.** We scaled attention scores during inference with the checkpoint frozen. An encouraging [five-task result](reports/final_report.md) weakened under stricter scoring. The [broader 13-task test](reports/validation_v2/report.md) missed its target and took longer.
4. **Separate answer length from retrieval.** At 32K, adding `Answer:` cut the average sampled response from 1,819 tokens to 25. Accuracy stayed at 2/8. In the [controlled 64K test](reports/retrieval_v3/phase2b1/report.md), increasing the number of competing records produced the pattern below.

| Additional records in the same 64K context | 0 | 140 | 280 | 560 | 1,118 |
|---|---:|---:|---:|---:|---:|
| Correct answers out of eight | 8 | 7 | 5 | 3 | 0 |

Filtering the document before the model read it [helped on exact-key lookups](reports/retrieval_v3/phase2c2_followup/report.md). It also shortened the input from about 64K to 4.5K tokens. Could we improve retrieval while keeping the entire document?

**We trained a reversible adapter.** Sharpening can reinforce a wrong choice. LoRA lets the model learn which records match a question and how to use their values. We updated 2.34 million parameters across all 11 attention layers, about 0.135% of the model. [Why we chose this design](reports/study_history.md#why-we-trained-an-attention-adapter)

## What the adapter changed

We compared the original checkpoint and the model with LoRA merged on the same 195 prompts from the RULER benchmark, 15 per task. The project’s final-answer scorer counted **109 correct answers with the original model and 121 with LoRA**. That is a gain of **6.15 percentage points** with a paired 95% interval of +1.03 to +11.28.

![Paired 128K score changes and net correct answers per task](reports/phase3_lora/figures/phase3_lora_128k_results.png)

Dense numeric lookup improved from 5/15 to 9/15. Some gains came from following the requested answer format more closely. Mean request time fell 34.3% as responses got shorter. Processing the input still took about 32 seconds.

Three [adoption requirements](protocols/phase3_lora_eval.md) failed. Dense UUID lookup stayed at 0/15, multiquery accuracy fell from 15/15 to 12/15, and peak GPU memory rose 2.58% against a 2% limit.

## Check the results

From the repository root, run the following with Python 3 and NumPy installed.

```bash
python3 reports/phase3_lora_audit/verify.py
```

This checks the scored data for 195 holdout pairs and 929 local pairs without downloading the model. See [methods and data](reports/phase3_lora_audit/AUDIT.md) for scoring definitions and evaluation settings.

[Liquid AI technical report](https://arxiv.org/abs/2612.00514) · [Model revision](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f382538cba9c99c6706a608e91c567c7b530b751) · [RULER revision](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a) · [Study outcomes](STATUS.md)

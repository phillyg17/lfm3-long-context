# From weight edits to a long-context adapter

[Project overview](../README.md) · [Final holdout results](phase3_lora/final_closeout_report.md) · [Verification](phase3_lora_audit/AUDIT.md)

A simple lookup illustrates the problem. Imagine a list of account numbers, each paired with a confirmation code. Given an account number, the model must return its code. Copying a perfectly formed code from the wrong row counts as a failure. In the hardest version of our test, both fields were 36-character identifiers called UUIDs.

## Earlier work on weight-space adjustments

In a [separate Qwen3.5 study](https://github.com/phillyg17/qwen35-wsp-scaling), we compared the pretrained and instruction-tuned checkpoints at four model sizes. Subtracting the pretrained weights from the instruction-tuned weights gave us a direction we could scale independently in each part of the model.

The selected edit moved the feed-forward weights 25% of the way back toward the pretrained model and the DeltaNet weights 20% back. It extended the change in full attention by 10%. On 2,498 fresh questions, accuracy rose by 1.68, 2.00 and 0.96 percentage points at 0.8B, 2B and 4B. The 9B result was inconclusive at −0.24 points.

That work suggested a useful starting question for LFM3. Could a targeted change help a small model without retraining it? We first needed to know where LFM3 was struggling. The Qwen edit stayed in the Qwen study.

## What Liquid AI reported

[Table 12 of the *LFM3 Technical Report*](https://arxiv.org/pdf/2612.00514#page=25) lists a 128K RULER score of 67.47 after distillation and 65.56 for the released model after agentic reinforcement learning. Those two scores motivated the investigation. They cannot tell us which tasks changed or why.

We tested the released [LFM3-1.7B checkpoint](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f382538cba9c99c6706a608e91c567c7b530b751). RULER tests how well a model uses long inputs through tasks such as finding values, tracking variables and answering questions across documents. We used our own samples, runtime and scoring. Compare each intervention with its paired baseline within the same test.

## December 12–14 · First separate unfinished answers from failed retrieval

In the [initial RULER screen](final_report.md), the model sometimes found the requested values in its reasoning and then repeated itself until generation stopped. Holding the output limit at 2,048 tokens and switching off thinking raised one multiple-value lookup task from 20% to 100% on ten prompts. We kept thinking disabled for the long-context comparisons and tracked whether each response hit its limit.

In the [128K results](tables/table1_ruler_screen.md), six lookup tasks with prose around the records scored 100% on ten prompts each. Dense numeric lookup scored 40%, dense UUID lookup 0%, and common-word extraction 0%. Both question-answering tasks also lost ground. A model could use information from far away, yet fail when the surrounding records looked alike.

## Why the architecture mattered

[Section 3 and Figure 2 of Liquid AI’s report](https://arxiv.org/pdf/2612.00514#page=6) describe three ways the model mixes information across tokens. The indices here use the checkpoint’s zero-based numbering.

| Layer type | Count | What one layer can directly use |
|---|---:|---|
| Gated short convolution | 13 | A local pattern spanning seven tokens |
| Sliding-window attention | 5 | The most recent 256 tokens, including the current one |
| Global attention | 6 | The full preceding context and current token, at layers 2, 6, 10, 14, 18 and 22 |

We started with the six global layers because they can compare a question directly with a distant record. Each has 16 query heads sharing four key/value heads. Rotary position embeddings encode position in half of each global head’s 128 dimensions. The other half compares content without that rotation. Each head also has a gate that controls how much of its output passes on. [Liquid AI describes both mechanisms on page 8](https://arxiv.org/pdf/2612.00514#page=8).

In our [first attention measurements](tables/table2_mechanistic.md), six of the eight heads selected for retrieval were in layer 14. At moderate density, much of the requested record’s advantage over the strongest competitor came from the unrotated dimensions. With dense competition that advantage reversed. The output gates stayed similar, and forcing them open did little to recover the answer.

## December 14–15 · Sharpening attention helped on a narrow test

In the [first LFM3 intervention](../src/lfm3_lc/runner.py), we left every stored weight unchanged. Once a query could see more than 8,192 tokens, we increased the attention scores in the six global layers before converting them into probabilities. This gives the highest-ranked token more weight. **Multiplying all scores for a query by the same positive number preserves their order.** If a distractor already leads, sharpening can favor it further.

We tried strengths of 0.05, 0.10 and 0.20 against the original model. The middle setting improved the development score at both 64K and 128K. The strongest setting reduced strict completion at both lengths. We [locked 0.10](../protocols/confirmation_v1.md) before evaluating fresh prompts.

| Test | What we measured | Outcome |
|---|---|---|
| [Five difficult tasks at 64K](tables/table3_confirmation.md), 100 pairs | RULER matching, 512 output tokens | 49.0% → 50.7%. The interval included zero. |
| [Five difficult tasks at 128K](final_report.md), 100 pairs | Same scoring and limit | 35.2% → 47.6%. The number of responses hitting the cap rose from 23 to 45. |
| [Same 128K outputs rescored](validation_v2/report.md) | Strict completion gives capped answers zero credit | 29.1% → 35.0%. The gain fell from 12.4 to 5.9 points. |
| [All 13 tasks at 128K](validation_v2/report.md), 260 fresh pairs | Strict completion, 4,096 output tokens | 68.85% → 71.38%. The +2.54-point gain missed the three-point target and the 95% interval included zero. |

The broader test also took 10.65% longer on average. We kept the baseline and went back to the lookup failures.

## December 15–16 · Which part of the lookup was failing?

**The measurement had limits.** In the [16K probe audit](retrieval_v3/phase1.md), the original measure and one restricted to UUID tokens disagreed about which side led in 41 of 64 comparisons. We treated layer 14 as a place to measure retrieval. The evidence could not establish that this layer caused the failure.

### Could the model recognize a good answer?

We gave the model the same table with two different questions. At 32K it [preferred the correct identifier over one supplied alternative](retrieval_v3/phase1b/report.md) on seven of eight prompts. It produced the right identifier unaided only once. Scoring a supplied answer reveals its prefix token by token. Generating from scratch leaves every other identifier in play.

On [four fresh tables](retrieval_v3/phase2a/report.md), we crossed greedy and sampled decoding with an empty or fixed `Answer:` prefix. The prefix reduced mean sampled output from 1,819 tokens to 25. All four settings still scored 2/8. A short, well-formed answer could still come from the wrong row.

### Did distance or the surrounding text matter more?

In the [first 64K comparison](retrieval_v3/phase2b/report.md), the model missed all eight dense lookups even when the targets were only about 6,400 tokens from the question. We repeated the test with four fresh tables, held the context near 64K and replaced prose with increasing numbers of records.

| Extra records at the middle distance | 0 | 140 | 280 | 560 | 1,118 |
|---|---:|---:|---:|---:|---:|
| Correct answers, two questions per table | 8/8 | 7/8 | 5/8 | 3/8 | 0/8 |

At the last prompt token, median attention to the requested value across the six selected layer 14 heads and eight prompts fell from 43.48% to 0.0334%. This [density experiment](retrieval_v3/phase2b1/report.md) gave the clearest behavioral pattern in the study. The records also changed the repetition and syntax of the input, so the exact mechanism remains open.

### Would removing distractors help?

We tried changing what the model could see at two different times.

- **While answering.** [Masking distractors](retrieval_v3/phase2c1/report.md) in global attention from the question onward yielded 0/8 on dense tables. A protocol stop makes that result descriptive only. A [separate prose control](retrieval_v3/phase2c1_control/report.md) retained 7/8 correct answers.
- **Before reading the input.** A selector looked for six-token sequences shared between the question and blocks of text. The [initial screen stopped early](retrieval_v3/phase2c2/report.md). A [separately specified follow-up](retrieval_v3/phase2c2_followup/report.md) found that selection reduced mean dense input from 63,964 to 4,521 tokens and raised accuracy from 0/8 to 7/8. Both arms scored zero on the strict controls, leaving their comparison inconclusive.

Filtering looked useful when a question repeated an exact key. It changed length, distance and competition together. We still wanted to know whether the model could handle an intact prompt, including questions without a verbatim key.

## Why we trained an attention adapter

On December 16 we moved from fixed rules to a learned change. Low-rank adaptation (LoRA) adds small trainable matrices to selected projections while keeping the original weights frozen. We could switch the adapter off for comparison and keep the checkpoint intact.

The [early proposal](../todo_retrieval_followup.md) focused on query and key projections around layer 14. The [actual training protocol](../protocols/phase3_lora_train.md) used a broader design. The design let us test several ideas together.

| Choice | Reason |
|---|---|
| Query and key projections | Learn how a question and a record should match. Their relative ranking can change. |
| Value and output projections | Give the model a way to change which information it carries forward after selecting a record. The gap between recognition and generation made this worth testing. |
| All six global and five sliding-window attention layers | Allow both local record processing and long-range lookup to adapt. A single-layer intervention would assume more certainty about layer 14 than the probes supported. |
| Rank 16, scaling parameter 32, dropout 0.05 | Limit the update to 2,342,912 parameters across 44 projections, about 0.135% of the model. The convolutions, feed-forward layers, embeddings, gates and normalization stayed frozen. |
| Longer examples, with loss on the answer and end token | The pilot found low loss at 16K and room for longer prompts. The main examples targeted 8K–48K, exposing the model to more competition while training it to finish the requested answer. |

The [320 generated training examples](../src/lfm3_lc/phase3_lora.py) included 160 dense lookups, 20 multiple-query or multiple-value lookups, 48 question-answering examples, 48 frequency or variable-tracking examples, and 44 instruction or tool examples. That mix let us target retrieval while practicing other behaviors we wanted to preserve. Two passes gave 80 optimizer updates. We ran one configuration, so the results cannot identify an optimal rank or which projections were essential.

## December 17 · What transferred to 128K?

The training prompts reached about 48K tokens. The 128K evaluation therefore tested whether the learned behavior carried over to longer inputs.

At 16K the adapter gained four dense UUID answers out of 32, below the planned gain of eight. Overall it improved from 23/48 to 31/48, answered all 16 controls correctly and eliminated cap hits. The [evaluation protocol](../protocols/phase3_lora_eval.md) recorded the shortfall before proceeding to the reserved holdout.

On 195 paired prompts, the adapter gained **12 correct final answers**. Numeric retrieval improved. Four of the five gains on one question-answering task involved baseline responses that already contained an accepted answer. The adapter also followed the answer-only instruction more closely. The earlier scaling test used different prompts, so the two gains cannot establish a head-to-head winner.

**We kept the original checkpoint as the default.** Dense UUID lookup stayed at 0/15, multiquery accuracy lost three answers, and the reversible merge exceeded the peak-memory limit. The [corrected report](phase3_lora/final_closeout_report.md) gives the score intervals and per-task results. The [audit](phase3_lora_audit/AUDIT.md) covers the matched tool rerun and the data needed to verify the findings.

<details>
<summary>Rebuild the early scaling figures and tables from saved results</summary>

Run from the repository root in the project environment. This command uses the original summaries and paired results.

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

</details>

# LFM3-1.7B follow-up study | Subagent instructions

**Execution limits in [todo_compute_plan.md](todo_compute_plan.md) take priority.** Use free Modal credits first. RunPod has $8 prepaid, with $2 reserved. Only the owner may fund an optional additional $10. No automatic purchases. The absolute RunPod ceiling is $18 cumulative. Finish with the available results.

**Decide whether global attention scaling helps LFM3 return correct, completed answers at 128K, and whether the remaining failures justify fine-tuning.** Run the evaluation in order. Leave the checkpoint unchanged. Finish with a recommendation supported by paired examples, uncertainty, latency and memory measurements.

Work from `/Users/phillyg/Desktop/Gemma 4/lfm3_long_context`. Read [the Phase 6 report](../../reports/final_report.md), [Table 3](../../reports/tables/table3_confirmation.md), [the locked protocol](../../protocols/confirmation_v1.md), [the original plan](todo.md) and [STATUS.md](../../STATUS.md). Preserve the v1 protocol, data, runs, grades and report. Put new work under `data/validation_v2/`, `results/validation_v2/` and `reports/validation_v2/`. Append progress and costs to `STATUS.md`.

## Why this comparison matters

Phase 6 tested 20 items on each of five selected difficult tasks at 128K, with one decoding seed and a 512-token output limit.

| Measure | Original | Scaled | Change |
| --- | ---: | ---: | ---: |
| RULER score on parsed final answers | 35.2% | 47.6% | +12.4 percentage points, 95% CI [3.1, 21.8] |
| Strict completion score | 29.1% | 35.0% | +5.9 points, 95% CI [−3.2, 15.7] |
| Generations reaching the limit | 23/100 | 45/100 | +22 items |
| Mean total seconds per request | 20.28 | 22.79 | +12.4% |

Of the 12.4-point gain, 6.5 points came from extra credit on responses that reached the output limit. Even completed responses sometimes mention the reference and end with a different answer. Measure whether more output space helps the model finish **and** select the right answer. The 64K result was inconclusive. The earlier 13-task screen used only 10 items per task and had no paired scaled arm.

## 1. Audit and prepare locally

- [ ] Record Git revision, working tree state, environment and asset hashes. Run `.venv/bin/python -m unittest discover -s tests -v`. The prior study reported 41 passing tests. Check `protocols/confirmation_v1.md` against SHA256 `741fd8a29534099a3615969b58da7095d843e43502e9186a82a239974032594c`.
- [ ] Recompute the table above from `results/confirm/ruler_128k_{baseline,c0p10}_v1/`. Verify raw and graded file hashes, item pairing, references and prompts. Quantify how much of the +12.4 points comes from responses that earned RULER credit despite failing strict completion. Break this down by task. Resolve discrepancies before relying on the old numbers.
- [ ] Prepare a reproducible launcher with a dry run showing dataset identities, commands, request counts, disk space, expected runtime and cost per stage. Apply the spending limits, existing pilot measurements and termination rules in the compute plan. Reuse prior timing data where applicable. Finish local tasks if no additional cloud work fits. Keep the 30-minute smoke and two-hour local batch limits.

### 1A. Add a final-answer check before the GPU runs

- [ ] Implement a separate, versioned offline scorer and CLI for `final_answer_correct`. Keep `official_score` and `strict_completion_score` exactly reproducible. Read full `raw_generation` from `raw/responses.jsonl` and join `raw/graded.jsonl` by unique item ID. The preview may omit the conclusion. Use `parse_lfm3_output` with the recorded template settings. Reject missing or mismatched rows. Save derived files in new run-specific directories under `results/validation_v2/`.
- [ ] Score 1 for a completed response with an unambiguous correct answer, otherwise 0. Count cap hits, unclosed thinking, empty answers, unresolved alternatives and unparseable answers as zero. Record separate reasons so parser failures remain visible. Keep every item in the denominator. Treat infrastructure errors as incomplete runs.
- [ ] Extract the answer **before** consulting references. Prefer the last explicit conclusion or correction, including a boxed answer, a direct assignment or a labeled multiline list. A later correction supersedes an earlier box. For a bare response, accept a single unambiguous answer or list. Ignore rejected alternatives, quoted evidence and reasoning. Flag unresolved conflicts. Blindly taking the last number or UUID can select a distractor in a trailing explanation.

| Task | Requirement for full credit |
| --- | --- |
| `niah_single_1/2/3`, `niah_multikey_1/2/3` | One exact standalone number or UUID. Preserve leading zeros. Ignore case for UUIDs. Distinguish a key repeated in the question from its value. |
| `niah_multivalue`, `niah_multiquery`, `vt`, `cwe`, `fwe` | Compare the complete answer set with the reference set, ignoring order. Reject omissions and extra guesses. For explicitly labeled multiquery answers, verify key–value assignments against the prompt when available. Flag unverified bindings separately. Save partial precision and recall for diagnosis only. |
| `qa_1`, `qa_2` | Match the extracted answer to any accepted alias after case, whitespace and outer formatting normalization. Preserve meaningful units, signs, dates and internal punctuation. A copied paragraph containing the answer earns no credit. |

- [ ] Add regression tests for all task families, corrections in both directions, a correct answer followed by an explicitly rejected distractor, conflicting guesses, substring collisions, multiline lists, extra values, aliases, cap hits and unclosed thinking. Confirm that changing references cannot change the extracted answer.
- [ ] Use the real Phase 6 counterexample `ruler_confirm_131072_niah_multikey_3_0003` in `results/confirm/ruler_128k_c0p10_v1/raw/`. It mentions `3ffc6c57-8b45-47cd-b1f5-267231da97da` then concludes with `56b015c2-39f1-4429-8850-2953239160e5`. The two original scores must stay 1. The new score must be 0, with the latter UUID extracted. Include a synthetic equivalent so tests also run without local results.
- [ ] Rescore both Phase 6 arms at 64K and 128K offline (400 outputs). Inspect every disagreement between full strict credit and the new binary decision, plus a deterministic sample of agreements covering each task and arm. Hide the arm during review. Record false positives, false negatives and unresolved cases. Use development examples from the other eight tasks to validate parsing. Label the retrospective audit exploratory.
- [ ] Save item ID, arm, seed, cap, task, source group when available, extracted span, normalized answer, reason, three scores and input/scorer hashes. Write `reports/validation_v2/scoring_audit.md` with counts and examples. Freeze extraction, normalization and tests in the output-budget protocol before selecting a cap. Apply the identical scorer to all arms and seeds. Report any later revisions as a separate sensitivity analysis.

## 2. Freeze the two conditions and isolate the data

Use `LiquidAI/LFM3-1.7B` revision `f382538cba9c99c6706a608e91c567c7b530b751`, fingerprint `877972c76376710f377f06b5`, and NVIDIA RULER revision `db43f92ff634bbce1c33d1fb15858aec4bba509a`. Use the existing hook in `src/lfm3_lc/runner.py`.

| Setting | Original | Scaled |
| --- | --- | --- |
| Runner flags | `--intervention-mode none` | `--intervention-mode global_logit_scale --logit-scale-c 0.10 --logit-scale-l0 8192` |
| Global attention logits | Unmodified | Multiply by `min(1.5, 1 + 0.10 * ln(max(1, N_t / 8192)))` |

Apply the scale at each causal position only in layers 2, 6, 10, 14, 18 and 22 after QK normalization and RoPE, before softmax. Verify identity through position 8192 and activation beyond it. Keep RoPE, KV contents, gates, convolution, sliding attention and weights fixed. No coefficient sweep, forced thinking closure, prompt tuning or training.

- [ ] Extend `scripts/prepare_ruler_split.py` and `src/lfm3_lc/ruler_adapter.py` minimally for explicit v2 study IDs, task seeds and QA source selection. Preserve legacy defaults. A new directory alone regenerates old items. The current QA offsets 0, 100 and 400 can overlap for larger splits. The current adapter can also reuse raw files by row count alone. Require matching provenance before reuse.
- [ ] Reserve separate pilot, cap-development, balanced screen and transfer groups. Record the deterministic allocation before sampling. Compare normalized question IDs, supporting source groups, synthetic target bindings and prompt hashes with all earlier splits and across v2 splits. Keep related variants together. Disclose shared background corpora separately. Reject target leakage and duplicates before inference. Save counts and examples of collisions resolved. If source isolation is infeasible, document the exact overlap and narrow the claim.
- [ ] **Stratify QA by source.** All 20 Phase 6 `qa_1` questions came from five paragraphs of the same SQuAD article, `Southern_California`. Use seeded round-robin sampling over eligible articles and vary paragraphs before reusing them. Target at least five distinct articles each for cap development and the separate balanced screen. Leave unused sources untouched. For HotpotQA, group by shared supporting titles from `supporting_facts` and keep those groups together across splits. Distinguish supporting evidence from incidental distractor documents. Record question IDs, source IDs, paragraph hashes, group sizes, largest source share and cross-split overlap. Verify actual generated questions against the selection manifest. Disclose departures from the default RULER sampling scheme.
- [ ] Test reproducibility, collision detection, mismatched resume rejection and paired scoring. Generate each dataset once at RULER length 131072. Keep identical item IDs, tokenized inputs, references and per-item sampling seeds across conditions and caps. The runner derives sampling seeds from the item ID. Record actual post-template input lengths and verify input plus maximum output fits the model window without truncation. A change in output cap must never shorten the haystack.

## 3. Measure output-budget sensitivity on development data

Before running, save the matrix and cap rule below in `protocols/output_budget_v2.md` and record its hash. Use 10 fresh items for each of `niah_multikey_2`, `niah_multikey_3`, `cwe`, `qa_1`, `qa_2`, plus `niah_single_1` and `niah_multivalue` as controls. Target 70 prompts × 2 conditions × 3 caps = **420 evaluations** at seed 42, subject to the credit limit and verified token-prefix option in the compute plan. Use 512, 2048 and 4096 new tokens. Keep the five difficult tasks and two controls separate in summaries.

Use this Bash template for each RULER run. Set `DATASET`, `RUN_DIR`, `SEED` and `CAP` in the launcher and set the `ARM` array to the appropriate flags from Section 2. Use unique directories per split, seed, cap and arm. On a GPU host, use its project environment.

```bash
.venv/bin/python scripts/run_ruler_screen.py \
  --dataset-dir "$DATASET" --out-dir "$RUN_DIR" \
  --device cuda --dtype bfloat16 --attn-impl sdpa --prefill-chunk 4096 \
  --no-enable-thinking --temperature 0.6 --top-p 0.95 \
  --seed "$SEED" --max-new-tokens "$CAP" "${ARM[@]}"
```

- [ ] Match GPU, software, tokenizer, chat template and batch size. Verify the active Triton convolution path. Counterbalance the run order. Check shorter generations against longer ones for prefix agreement within each arm. Investigate divergence before attributing changes to the cap. Use `--resume` only for an incomplete run with identical bindings.
- [ ] For each cap and arm, report all three scores, cap hits, empty finals, unclosed thinking, repetition, output length, end-to-end time and peak memory. For responses capped at 512, count those that later finish correctly, finish partially or incorrectly, or remain capped. Track cases where the reference appears early but the model concludes with a different answer. Show how often extra tokens only repeat text. Include paired item IDs.
- [ ] **Select one common cap** using the five difficult tasks. Choose the smallest tested cap where each arm has at most 5% cap hits across its 50 items and both its macro strict score and its macro final-answer accuracy are within 2 percentage points of their respective 4096 values. Otherwise use 4096 and flag remaining truncation. This is a practical development rule. Never select the cap by maximizing the candidate advantage.

## 4. Lock one exploratory 128K screen

Use the sizing and device rules in [the compute plan](todo_compute_plan.md). Freeze the sample count, cap, inputs, seed, analysis, budget and stopping rules in `protocols/benchmark_validation_v2.md` before viewing screen outputs. Target 20 pairs per task and reduce the sample if necessary before starting. Keep all 13 tasks equally represented. Exclude the earlier pilot and all development examples used in cap selection. Do not run the full benchmark, extra seeds or paid transfer experiments.

For local tool transfer, use 200 fresh independent 90-turn histories with `scripts/run_tool_preservation.py` and `long_agent_tool_history`, extending the fixed generator seed in `src/lfm3_lc/tool_eval.py` to avoid the original 30 cases. Verify each history exceeds 8192 tokens. Use greedy decoding, thinking off, cap 256 and executable call correctness for tools. Report a one-sided 95% paired Tango lower bound against −2 points. Call preservation inconclusive if the lower bound does not exceed −2. Short prompts alone cannot test behavior while scaling is active.

## 5. Analyze the paired results

- [ ] **Primary v2 endpoint** remains the equal-weight mean of the 13 per-task `strict_completion_score` means at seed 42. This retains fractional string-match credit when a final answer exists, any thinking block closed and the cap was not hit. Use three percentage points as a practical reference. Report the estimate and paired 95% interval as exploratory. Leave the v1 decision intact.
- [ ] **Final-answer correctness** is the key secondary endpoint. Compute the paired change in macro `final_answer_correct` with a 95% interval. Label this estimate exploratory regardless of its sign. Separate completed wrong answers from truncation and extraction failures.
- [ ] **Benchmark comparison** uses `official_score` on parsed final text, with the same macro weighting. Show all three metrics side by side, all task deltas, the original five-task subset, the other eight tasks, paired wins and regressions. Explain the sampling, decoding and parsing differences before comparing with published scores. Use the new binary correctness count as the denominator for cost per correct answer and mark zero-success cases undefined.
- [ ] Start with `scripts/analyze_paired_comparison.py`, 10,000 paired bootstrap draws, analysis seed 42. Compute from unrounded item scores. Resample within task, keeping paired arms together. Resample shared source groups as units across related cells. Extend the analysis if needed. Use McNemar only for binary outcomes. Label per-task analyses descriptive. Report seed-specific results and average repeated seeds within item for a secondary pooled analysis. A single seed leaves decoding variability unmeasured.
- [ ] Report mean and p95 total latency, prefill time, decode tokens/s, output tokens, peak allocated and reserved GPU memory, and cost per completed correct answer. State units and denominators. Separate prompt-processing overhead from longer generations.
- [ ] Categorize remaining errors by observable behavior. Separate truncation or repetition, wrong competing keys, missing or partial answers, counting errors, unsupported QA answers and ambiguous cases. Check for distractors alongside gold strings. A gold mention in reasoning or a long list does not establish correct retrieval. Show examples of both rescues and regressions. Avoid causal claims about particular heads or layers from these scores alone.

## 6. Deliver a decision

Write `reports/validation_v2/report.md` with a one-paragraph verdict and links to the protocols, scoring audit, QA source distribution, data audit, exact commands, tests, manifests, raw and graded hashes, paired results JSON, per-task CSV and cost ledger. Generate three plots from saved outputs covering all three scores versus cap, task deltas with uncertainty, and final-answer accuracy versus latency and memory. Verify row counts, unique pairs, hashes and scores from the saved runs. Record every deviation and any pending comparison.

Recommend the next intervention using the evidence. If extra tokens resolve most failures, quantify the cheapest effective cap. If scaling improves final-answer accuracy, weigh the gain against latency and transfer regressions. If the first two metrics rise while final-answer accuracy stalls, quantify wrong conclusions after correct mentions and test the answer-selection hypothesis in the proposed follow-up. If dense wrong-key substitutions persist, propose a small hard-negative retrieval training pilot. If loops dominate, propose concise answer and stopping supervision. Treat aggregation failures separately. For any training proposal, specify disjoint training data, a fresh holdout, unchanged baseline, scaling-only control and preservation checks. **End this assignment with the evidence and recommendation. Leave fine-tuning for a separate experiment.**

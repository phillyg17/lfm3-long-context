# Phase 3 artifact audit

**[Corrected report](../phase3_lora/final_closeout_report.md) · RETAIN_BASELINE.** The 128K tables reproduce. This update supersedes the original local long-tool comparison and the reported 16K token means. The only new inference was a local MPS correction using the existing adapter. No training or new cloud run was involved.

## Matched long-tool correction

The original guard compared chunked baseline prefill with unchunked LoRA prefill. Only two of three baseline spot checks matched. The replacement runner verified both cached batches against the checkpoint, generator inputs, runner and grader sources, package versions, prompt hashes, seeds and generation parameters. It now rejects mismatched settings, stale files and token parity failures before accepting a candidate comparison.

The corrected long-tool check scored **179/200 → 186/200 (+3.50 pp, 9 wins and 2 losses)**. Both arms used the same 4,096-token prefill chunks. Before generating all 200 LoRA responses again, the runner reproduced the cached baseline token for token on six prompts split across both batches. The one-sided 95% Tango lower bound was +0.88 points against the −2 point preservation margin. The two-sided exact McNemar p-value was 0.0654. This supports preservation. The rerun used the same prompts, so it measures reproducibility on this sample.

Across the 200 LoRA prompts, 200 response texts and 200 binary grades matched the earlier run. The matched Tango two-sided 95% interval is [+0.30, +7.48] percentage points. The six checks compare generated tokens, raw text, input lengths, stop reasons and cap flags. The other 194 baseline generations were reused from the checked cache. This is a post-study correction. The archived protocol describes the original run.

macOS interrupted the local GPU job after 163 completed prompts. No further responses were saved during two unsuccessful restart attempts. The original matched runner then repeated all six parity checks and completed the remaining 37 prompts from the saved checkpoint.

Corrected runner SHA-256 `f02587eab33e01757602a525f239c9a605265d363a6989cfb6271dc371b5c0d8`. Matched responses SHA-256 `d645ca427309fd431d00b108ceb19b747228a9cf9a803f77d0b74d7b125ec70c`. The original script, report, analysis and figure are preserved under `archive/phase3_lora/`. Original long-tool data are preserved under `results/phase3_lora/original_guards/`.

## Evidence checked

| Evidence | Audit result |
|---|---|
| Holdout and allocation | All 195 input hashes and reference lists matched the raw RULER validation rows. Prompt lengths retokenized to the recorded counts. Both QA tasks matched the first 15 reserved entries of their respective source allocations, each with 15 distinct groups. No shared question IDs, source groups or prompt hashes appeared in other available item manifests. Background documents can recur. |
| Training data | An isolated rebuild reproduced the train, pilot and 16K archives, both manifests and the isolation audit byte for byte. Only the dataset summary timestamp changed. The historical scan reported zero collisions against 1,716 prompt hashes and 317,911 UUIDs. The holdout also had no exact training prompt or UUID overlap. These checks allow related task formats. The training mix included 24 short instruction examples and 20 tool examples. Prompt lengths ranged from 25 to 49,160 tokens. |
| Weights | Checkpoint fingerprint `877972c76376710f377f06b5`. The 9,381,176-byte adapter matched SHA-256 `ea5bfe2f7add73a060ae957124a0c6ba835db4a9cf74d6538e237a75ec7bc90f`. All 88 FP32 tensors had the expected shapes, finite values and nonzero entries. CPU merge changed each of 44 real projection matrices and unmerge restored all 44 exactly. The training log hash matched, with 80 successive steps, 640 example presentations and final eight-example mean loss 0.021827. |
| Evaluation | All 30 shard hashes matched the evaluation log. Shard membership, alternating arm order, GPU, model fingerprint, adapter hash, prompt IDs, hashed seeds and cap flags checked out. Decoding all 390 token sequences reproduced the stored text. The recorded zero adapter-off logit difference covers the first 128 tokens of one prompt per shard before merging. It does not establish full-generation parity. |
| Scoring | Running the frozen analyzer to a separate directory regenerated both scored CSVs byte for byte. Only the summary creation timestamp changed. An independent NumPy calculation reproduced the score means, paired intervals and exact McNemar result. The hard-five subset consists of `niah_multikey_2`, `niah_multikey_3`, `cwe`, `qa_1` and `qa_2`. |
| Local checks | Regrading 96 gate responses and both arms of all 881 preservation pairs with the project graders reproduced the saved grades. Language detection used seed 0 for this audit. Recomputing paired summaries reproduced the reported Tango intervals and exact tests. All 137 repository tests passed locally, including the three new matched-run regression tests. A fresh checkout requires local model configuration, tokenizer, code and fixtures for the suite. |
| Costs | Decimal sums of seven Phase 3 entries give $1.73215764 for setup, pilots and training, including $1.66439630 for training itself, plus $4.88158697 for evaluation. Total $6.61374461. The full export totals $20.14137420. The $9.858626 figure assumes a $30 allowance. The export cannot establish cash versus credits, RunPod charges, remaining entitlement or final shutdown. The last evaluation log sample still recorded one active container. |

## Corrections to the original closeout and status log

1. **Protocol history.** Preserve the false flags in `results/phase3_lora/pilot_report.json` and `local_guards/gate16k_summary.json`. Training proceeded above the pilot threshold. The launcher's training path recomputes eligibility using $2.75. The 16K shortfall was disclosed in the evaluation protocol. Raw mean 16K output lengths were **965.73 and 20.17** tokens (47.9×), correcting the protocol's approximate 936 and 20.1.
2. **Code provenance.** All six evaluation file pins matched. Nine of twelve training file pins matched. The analyzer and Modal evaluation launcher match their later evaluation pins. The pre-correction `scripts/run_phase3_local_guards.py` SHA-256 is `f0efb7526cd2472924613d5ae897ded1da7d05ee063dc867633ede8feaea8ac6`, differing from the training pin `0b5dac8d45183e3c81e559a955d1b14934e0db3a9660ced017d7090c9937519e`. No replacement guard pin is listed. Preserve this discrepancy. File hashes establish consistency with available records only. The uncommitted files cannot independently establish freeze chronology or the exact guard revision executed.
3. **Preservation.** The original long-tool comparisons are superseded by the matched rerun above. IFEval used the project verifier. Its longest baseline input had 363 tokens, so chunk size 4,096 and unchunked prefill take the same code path. All 5 cached spot checks matched.
4. **Interpretation.** The five `qa_1` gains include items 0000, 0009, 0011 and 0013 where both strict scores were already 1. The fifth, 0010, changed from an incorrect name to the reference. The sensitivity analysis in the summary is exploratory. Numeric retrieval improved, while dense UUID retrieval failed on all 15 prompts with 2,265–2,290 key-value rows. Mean output length and latency are workload-specific. The measured VRAM difference of 220.25 MiB is consistent with 220 MiB of backups. No standalone deployment was measured.
5. **Historical comparison.** The original figure's task deltas agree with the CSV. Its second panel mixes different splits, endpoints and units. Use the paired figure in this folder. The earlier Phase 2C-1 review recorded `INVALID_OR_INCOMPLETE`. The masking evidence cannot prove when the damage arose. The Phase 2C-2 follow-up's 56% time saving covered all 16 inputs per arm, and controls remained inconclusive.

## Reproduction boundary

A scored-data release needs this folder, the corrected report, figure, three CSVs and analysis JSON under `reports/phase3_lora/`, plus both linked protocols. Run `python3 reports/phase3_lora_audit/verify.py` from the project root. This checks the aggregate mathematics independently of the original analyzer. It does not authenticate the inference service or regrade raw text.

Full local regrading also needs the ignored holdout archive and manifest, the 30 result shards, local guard summaries and repository scorer code. Rechecking the guards needs the ignored raw outputs, cached baselines and IFEval inputs. Rebuilding the training set needs the local tokenizer and historical comparison corpora. The analyzer reads guard summaries directly. It cannot reconstruct them from the holdout CSVs.

The adapter, JSONL logs and data are excluded by Git ignore rules. A weights release would need the actual safetensors file, config, loader and checksum. Review raw generations, absolute paths and billing identifiers separately before sharing. Preserve the original frozen protocols and record amendments alongside them.

The source checkout includes the corrected runner and raw-response checks. For a fresh rerun on an equipped Mac, use `HF_HUB_OFFLINE=1 .venv/bin/python -B scripts/run_phase3_local_guards.py --suite long_tool --out-dir <fresh-directory>` with a new directory path. The scored-data ZIP supports the NumPy verification without these local dependencies.

For offline regrading from saved responses, use a fresh output directory to avoid overwriting the original analysis.

```sh
workdir=$(mktemp -d)
HF_HUB_OFFLINE=1 .venv/bin/python -B scripts/check_phase3_guards.py --out "$workdir/guards.csv"
cmp reports/phase3_lora/local_guard_pairs.csv "$workdir/guards.csv"
HF_HUB_OFFLINE=1 .venv/bin/python -B -m unittest discover -s tests -q
HF_HUB_OFFLINE=1 .venv/bin/python -B scripts/prepare_phase3_lora_data.py --skip-double-build --out-root "$workdir/data"
.venv/bin/python -B scripts/analyze_phase3_lora.py --out-dir "$workdir/analysis"
cmp reports/phase3_lora/holdout_128k_items.csv "$workdir/analysis/holdout_128k_items.csv"
cmp reports/phase3_lora/holdout_128k_per_task.csv "$workdir/analysis/holdout_128k_per_task.csv"
```

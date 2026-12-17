# Retrieval v3 Phase 2C-2 | Input-only prefill screen

Frozen 2026-12-16T18:34:09.425471+00:00

## Question and plan

Does selecting small blocks before prefill improve unaided dense UUID answers at an original length of approximately 64K? Test one deployable candidate against the normal unmodified prompt. Both use plain unhooked BF16 SDPA. The intervention changes effective length, position and competition together. It tests a retrieval pipeline and cannot isolate the cause of failure in the network. No manual override, later tuning, comparison to a historical arm, training or confirmation.

For each prompt, tokenize complete lines without special tokens. For inputs of at least 8,192 line tokens with at least three lines and a final line of at most 128 tokens, partition preceding lines in order into blocks of at most 1,024 tokens (a longer line stands alone). Count distinct final-line token six-grams that occur within a line of just one body block. With more than five blocks, keep a unique winning block scoring at least three, its immediate neighbors, the first and last body blocks and the final line. Preserve order, original text and line breaks. Otherwise leave the prompt unchanged. No UUID parser, gold position, reference or task information reaches the selector. It can miss paraphrases, multi-hop evidence and instructions outside retained blocks. Test exact text, retained lines and rendered hashes with annotations removed. Baseline bypasses selection entirely.

Use LiquidAI/LFM3-1.7B f382538cba9c99c6706a608e91c567c7b530b751 fingerprint 877972c76376710f377f06b5 on one private Modal A10 with 2 CPU cores and 16 GiB RAM. Torch 2.15.0 and Transformers 5.27.1. Original one-user chat, thinking off, empty assistant prefix, 4,096 prefill chunks, sample at temperature 0.6 and top-p 0.95, cap 4,096. Fresh cache and CPU generator each time, derive_group_seed(group,42) shared across both arms. The hashed requests file contains exact prompts.

## Locked schedule

- Four fresh 1,120-record tables from seeds 323100–323103. Query both targets, at rows 557 and 565. Cross physical order and first query. Reverse the first arm on each successive query within table and alternate across tables. Eight paired prompts.
- Two independent examples per control task. Numeric account lookup, first-row lookup, chained register tracking and most frequent word use seeds 323200–323207 in order. Reverse arm order on each second example. Four active and four bypass controls. Shorter controls assess regressions on these exact tasks. The unscored initial 16-digit account format never activated selection. Before inference we changed those control keys to 33 digits to exercise selection. No answers were seen.
- Pilot only on separate seeds 323000 and 323001 with both arms and 128-token cap. Require a dense trigger, tracking bypass, exact tracking token parity, correct input and selection hashes and no unexpected hooks. Shard 0 uses the first two tables and first replicate per control, shard 1 the remaining two tables and second replicate. Score only after both export. A total of 32 scored generations.
- Isolation uses the previous nonreserved collision index plus Phase 2B.1. No 320200–320299 confirmation seeds, v2 confirmation/transfer data or training data.

## Decision before observing answers

Primary outcome is window minus baseline correct count over eight dense prompts, using frozen final_answer_correct_v1 on the original prompt. Every cap scores zero. Count every assigned cell. For non-UUID controls, lowercase, trim, remove asterisks, backticks and underscores, then require one exact word or digit string, optionally preceded by an answer label and followed by one period or exclamation mark. See grade_control for the exact regex. No partial credit.

1. Any integrity, schedule, pilot, runtime, budget or receipt failure means INVALID_OR_INCOMPLETE. Preserve partial exports and stop. No retries or changed forecasts.
2. Fewer than six correct baseline controls means CONTROLS_INCONCLUSIVE.
3. ADVANCE_TO_CONFIRMATION_REVIEW requires at least four net dense gains, improvement on at least three tables, no increase in dense caps, at most one lost previously correct control and zero first-row losses. Require an end-to-end latency ratio at most 1.15 and peak CUDA allocated ratio at most 1.10. Otherwise NO_QUALIFYING_REMEDY. Ties stay with baseline. Only one candidate, so no ranking tie-break is needed.
4. Stop for owner review in every case. Four tables constitute a screen only. A pass requires a separately frozen confirmation decision.

Report raw pairs, wins/losses/ties and 95% paired percentile intervals over 10,000 seed-42 draws of whole dense tables or control pairs within task. No independent-item significance test on correlated dense queries. Report exact McNemar descriptively on independent controls. Measure wall time from the raw prompt through selection, chat rendering, tokenization, inference and return, excluding model startup and export. Compare mean across all 16 inputs per arm, also break out dense and controls. Report mean prefill, summed decode time per generated token, mean selection, output lengths and maxima of allocated and reserved CUDA memory.

## Costs and stops

The owner approved up to $0.75 of new promotional credits only. Keep $4 in reserve and respect the $2.75 Phase 2 and $8.25 v3 ceilings. No cash, top-ups or RunPod. Serial streamed calls, no retries, scale to zero. Timeouts 210/820/820 seconds. At $1.21260/hour, round the rate up to $0.0003368334/s. Full timeout exposure plus $0.02 per job and the existing $0.0329 liability is $0.71605 rounded up. Use the larger of total remaining timeout exposure and forecast plus the greater of posted increase and wall estimate, plus pending liability. Recheck price, active containers, costs and limits at each boundary. Write exclusive records and update the cumulative v3 ledger, including failures.

Allow 170 seconds forecast for the pilot. For each remaining shard use 1.25 times the sum of 60 seconds lifecycle and four times each arm-by-task-class cost. Floor setup plus prefill at 11 seconds for dense baseline and 3 otherwise. Floor decode at 0.031 seconds/token. Raise each floor to the corresponding observed mean when larger, using decode measurements with at least eight tokens. Forecast 1,250 tokens per dense cell and 192 per control, or the higher within-class scored mean. Reject a forecast beyond the timeout. A single attempt only.

## SHA256 pins

~~~json
{
  "src/lfm3_lc/__init__.py": "be5ca602bfb467af198026f3a069499703ffe5d800b862fe34998e2b790c7a1d",
  "src/lfm3_lc/runner.py": "0b0635bd2105c40a5acd6d3e45044ea48a999c7d8b646d84cf08e37599b28fc1",
  "src/lfm3_lc/phase2c2.py": "6a6115e7f7a38c61303aab433543be5a7bf48007181751ae5b9e7a8261c35168",
  "src/lfm3_lc/provenance.py": "472635b3b8f7fba21eb532c091a7d60cc0ff8f867ada0dc381dec248e13f3eaf",
  "src/lfm3_lc/phase2b1.py": "17664d6f3158d2ce0d642e2cca3b3bae41f788e758977c0ea2466d7108dcb79c",
  "src/lfm3_lc/phase2b.py": "2405ac864ff1d25bafea229f4d3eee5f96bf439e2f48b571bd8fa59b412223b2",
  "src/lfm3_lc/retrieval_v3.py": "35c0e4c5fe992e0fd8b957ae5e1207a7225dc3ff9e9df2cdda6aa2280efc615d",
  "src/lfm3_lc/final_answer_scorer.py": "c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23",
  "src/lfm3_lc/v3_budget.py": "476297196ef3a464a5a75ae5b3637e92ba61f0a247f460c80ce83e5757bb65dc",
  "src/lfm3_lc/modal_budget.py": "b085eca2d91260f870c3ab8b4ebd41a205efa1823456379c63b71f95ea7958d7",
  "src/lfm3_lc/phase1b.py": "2fa98fb47d04867e697f172db34e6aee2f8e6430bbaccf5e5e362f7551fb4bbd",
  "src/lfm3_lc/phase2a.py": "b15844f30d973a1077b72a27d1e5bbb4b5ba40bea9b5a3daf9ef077d5ef920e4",
  "src/lfm3_lc/scoring.py": "84e7766cb89a84bdb2e7c975d661ea2bc5fd411b23ce3af8b48b473e3107d7b1",
  "scripts/prepare_retrieval_v3_phase2c2.py": "84fdbc42b356a04a266751f8184a66fda41cdc8ad280ae2efb09c673d2f4adc1",
  "scripts/prepare_retrieval_v3_phase2b1.py": "7c455cbb34bf212e42ea2fdc3ca21e7be1c55068d60aaff708ef8b1db8b90020",
  "scripts/modal_phase2c2.py": "c664cff36534c1ad40500d9498aabc5bd37071a528ad91715ddcff8e0047cb4e",
  "scripts/analyze_retrieval_v3_phase2c2.py": "7856818178755be3310d2f35db8a3b399f52846374b6937d02c6b4e8e053ceed",
  "tests/test_phase2c2_pipeline.py": "f99262d1e2f89da32d6e3bd908273322e8a0605d9897f9a340bee58d481245ef",
  "tests/test_retrieval_v3_phase2c2.py": "c87a772f35d2177bb8936bda191c398557cc82480bcc1bcfc31ae032e952efe6",
  "data/retrieval_v3/phase2c2/manifest.json": "edb9103badd278525f6969c5d1a0f2bbdd25b02750143a8840aaabe2a87ae40e",
  "data/retrieval_v3/phase2c2/requests.json": "d94a33c813fa8afaf3062d1d65bda194cb9238fbf47f35aef8ab99068047d2c6"
}
~~~

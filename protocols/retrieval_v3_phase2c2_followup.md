# Phase 2C-2 follow-up | Paired development screen

Frozen 2026-12-16T19:00:17.474702+00:00

## Scope and prior stop

The owner authorized a separate follow-up after the first study halted. That study stays INVALID_OR_INCOMPLETE. Its first 16 ungraded evaluation records, unscored pilot, logs and billing evidence remain immutable. Only operational measurements were examined. This new protocol incorporates every original ungraded pair and generates the remaining 16 cells exactly once. This is a combined development analysis with a prospectively fixed second half, not an independent replication. Never use this to overturn the earlier stop.

Adopt the [parent design](retrieval_v3_phase2c2.md) in full for inputs, selector, sampling, A10 worker, schedule, offline graders, exclusions, thresholds and reporting. The new study changes job boundaries, timing and cost accounting only. Match the original worker source and runtime. Use the prior verified pilot on the unchanged paths. No additional timing generations are needed because the four long-control cells are each budgeted at the full output cap. No new seeds or hidden splits. Never replace a response. Verify the two original receipts, halt, pins, schedule, seeds, original bindings, masks of retained lines, generated IDs and all new exports. Do not grade until all 32 evaluation cells are covered exactly and verified. Any failure stops the follow-up as INVALID_OR_INCOMPLETE. No retries.

## Independent job forecasts and hard bounds

Keep the 16 missing cells in their original order. Run one serial job for the eight dense and four numeric or first-row cells, followed by another for the four tracking or frequency cells. Use the same 4,096 output cap on every request. Apply the original conservative 31 ms/token allowance with 11 s of prefill and setup for full dense, 3 s otherwise. These exceed the earlier observed arm means. Forecast 1,250 tokens for both dense arms, 192 for the two short control types and 4,096 for both long types. Prior tracking took 4,096 and frequency 1,713. Include 60 s lifecycle and 25% contingency separately for each job. The fixed forecasts are 577.26 s and 724.88 s with hard ceilings of 650 and 760 s. The jobs have disjoint task classes. No length update from lookup applies to the long controls.

Combined promotional ceiling $0.75, no cash or top-ups. Count the original $0.15844483 and full prior account discrepancy together as $0.2116. At $0.0003368334/s, both timeouts plus $0.02/job cost $0.514936 rounded upward. Combined ceiling exposure $0.726536. Before each submission require the holdback, greater of new wall estimate or posted increase, and greater of remaining timeout or forecast exposure to fit. Check the $4 reserve, Phase 2 $2.75 and v3 $8.25 ceilings, unchanged live rate, no active containers, elapsed and pending costs. Save each receipt and reconcile after shutdown.

## Interpretation

Use the unchanged dense answer scorer and strict single-answer control grader. Every cap counts as zero. Fewer than six of eight correct baseline controls forces CONTROLS_INCONCLUSIVE even if dense retrieval improves. Otherwise advancement for confirmation review requires four net gains across at least three improved tables, no additional dense caps, at most one control loss and zero first-row losses, all-input mean latency ratio at most 1.15 and peak allocation ratio at most 1.10. Otherwise NO_QUALIFYING_REMEDY. Use the original whole-table and task-stratified bootstrap, 10,000 draws at seed 42. Report two-sided exact McNemar on independent controls. Stop for owner review. No deployment, confirmation or training.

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
  "data/retrieval_v3/phase2c2/requests.json": "d94a33c813fa8afaf3062d1d65bda194cb9238fbf47f35aef8ab99068047d2c6",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/protocols/retrieval_v3_phase2c2.md": "20f5cc325cb1b7cad7b93cf6b5cd1c26f33388c1bbd5c12ac374f7f44371e6c7",
  "scripts/modal_phase2c2_followup.py": "4c3bab03143aac8976eed0e4d9de584aab112ebf53d3a24136fce357170671cb",
  "scripts/analyze_retrieval_v3_phase2c2_followup.py": "7223b22a087ae487d21c4485b335c35ec3421734e359f8b9d394b11c6ca51bcc",
  "src/lfm3_lc/phase2c2_followup.py": "69436c5d247f1b0faedd2e1e3dc939c0333e434143fd7d958ac03aadecbcbb5d",
  "tests/test_phase2c2_followup.py": "4b86b3155c192ffcf8e83f377cb22705969c0798c70e9573597c716db1582a29",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2_followup/preflight.json": "a5b8b73f3a7e76c4d00a4f2fa5a6b95494269710014296e7adc2bbfc133a5781",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/account_after_20261216T184334Z.json": "5c428fb4232c43d2b25f35c9f2e2d11df4191056adbdd8373dc487da8012e3e1",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/account_before_20261216T183213Z.json": "937b9afd81f2219be895cc5cf73299d2e943bfe3d381be94fd81bc4e94a70db5",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/account_final_20261216T184722Z.json": "04f5c0f4e45e3c7ff260573196bb1b3266847f61aa2c2bb921e57151d7d4e3af",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/account_final_sync_20261216T184940Z.json": "f597f2303d623bb7471c109b675cebc2f63b0959dd1eb80104f0d630f635a8fd",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/account_settled_20261216T184502Z.json": "5690f9a9ad052340b44ebb55fef97c013d21bfd86e33f320e585e1cc011b7b35",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/analysis_summary.json": "4990359e1ffd7af221bc6af9fc2eecb23ccdecae4f598dd054d48d817acec853",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/billing_reconciliation.json": "04c843bdc1ef3be36dbc8a7530e8c4ad0bbfc0121bd679fd6be4a2167b767480",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/halt.json": "804fa55421940370798ae8e3e27874329ff9d7ca4442883f16e7203b345150e9",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/pilot.jsonl": "e12725c0669e712333c2373ec2edeb7529c47eb3aa1967ff56e55139f50978dc",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/pilot_gate.json": "84dc9db0b5e0dd5dc3fe5847e196f1b2bfcb49d6a16de913d4dfc23780a57b45",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/pilot_receipt.json": "40eacc6feaae5cddbe879cc135c3f2b8c4c6e5c159d1ee7797bd0da74205d1f0",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/pilot_worker.json": "d558eab52ba5ecc6c56cf0c1f83309a348a511d871de8a015180b553faa39e76",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/preflight.json": "603971d31f26167b0d09e4f4ce58b4ae5be80675ce205e4899855f04f1e37bf1",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/run.json": "3a5a9ffca5f8228752e8ce22e96bed1020005e0d3cb63d299ee4b5cc090ff79f",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/shard_0.jsonl": "d72529be61ab4e6b8191e748c99feeecea528d768102c86964786aedf596f510",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/shard_0_gate.json": "bdb29cbfb6dde743954beec09afb2cb1c9bff5f87c5c2dc3d722ab81bfe41741",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/shard_0_receipt.json": "357a3c148721e020e0af8c2efb8c08a8fc157810d9f8de409699e4ec37efb21f",
  "/Users/phillyg/Desktop/Gemma 4/lfm3_long_context/results/retrieval_v3/phase2c2/shard_0_worker.json": "d558eab52ba5ecc6c56cf0c1f83309a348a511d871de8a015180b553faa39e76"
}
~~~

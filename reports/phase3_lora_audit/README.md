# Phase 3 verification

[Corrected study report](../phase3_lora/final_closeout_report.md) · [Evidence and corrections](AUDIT.md) · [Scored pairs](../phase3_lora/local_guard_pairs.csv)

The 128K regrade reproduced the original +6.15 percentage point gain in final-answer correctness and the `RETAIN_BASELINE` decision. The corrected long-tool check scored **179/200 → 186/200 (+3.50 pp, 9 wins and 2 losses)**. Both arms used the same 4,096-token prefill chunks. Before generating all 200 LoRA responses again, the runner reproduced the cached baseline token for token on six prompts split across both batches. The one-sided 95% Tango lower bound was +0.88 points against the −2 point preservation margin. The two-sided exact McNemar p-value was 0.0654. This supports preservation. The rerun used the same prompts, so it measures reproducibility on this sample.

![Paired 128K holdout results](holdout.png)

Run `python3 reports/phase3_lora_audit/verify.py` from the project root with NumPy installed to check the scored data. Run `python3 reports/phase3_lora_audit/plot.py` with Matplotlib to rebuild the figure.

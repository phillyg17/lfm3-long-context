# LFM3-1.7B evaluation data

[Study results](../phase3_lora/final_closeout_report.md) · [Methods and data](AUDIT.md) · [Scores by task](../phase3_lora/holdout_128k_per_task.csv)

LoRA produced **12 more correct answers on 195 prompts**. Six tasks improved, five tied and two declined. On dense numeric lookup, the adapter returned four more correct values. On dense UUID lookup, neither model returned a correct value.

![Paired 128K score changes and net correct answers by task](holdout.png)

Run `python3 reports/phase3_lora_audit/verify.py` from the repository root with NumPy installed to check the published scores.

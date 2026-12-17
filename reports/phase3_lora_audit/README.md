# LFM3-1.7B evaluation data

[Study results](../phase3_lora/final_closeout_report.md) · [Methods and data](AUDIT.md) · [Scores by task](../phase3_lora/holdout_128k_per_task.csv)

**LoRA increased final-answer accuracy from 55.90% to 62.05% on 195 paired prompts.** The adapter gained 12 correct final answers overall. Ten of those net gains came from the five tasks that motivated the study.

![Paired 128K score changes and net correct answers by task](holdout.png)

Run `python3 reports/phase3_lora_audit/verify.py` from the repository root with NumPy installed to check the published scores.

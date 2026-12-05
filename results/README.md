# Results

Local experiment outputs (not submitted to Brightspace).

## Files
- `domain_fpr_sweep_latest.md` / `.csv` — newest domain max_fpr sweep
- `domain_fpr_sweep_YYYYMMDD_HHMMSS.csv` — timestamped copies

## Assignment success (what actually matters)
Graders do **not** score domain accuracy, FPR, or FNR.

They train with your `learn()` and score:

`score = in_acc - 0.4 * |out_acc - 0.1|`

Targets in plain language:
- **in_acc** as high as possible (object recognition on in-domain)
- **out_acc** close to **0.1** (random guessing with 10 classes)
- No published numeric cutoff for “A” vs “B”; relative performance on their holdout sets

Domain metrics here are only for tuning the gate before you combine with the object model.

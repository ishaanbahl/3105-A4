# Domain feature / adaptive selection

Locked path: `train_domain_from_folders(adaptive=True)` → `train_domain_adaptive()`.

## Eval comparison (identical data, pad@64)

| candidate | eval FPR | eval FNR | eval AUC | TPR@5%FPR | tau | budget | train_s |
|---|---:|---:|---:|---:|---:|---:|---:|
| **hgb[cnn+color+hog+lbp]** (adaptive winner) | **0.038** | **0.636** | 0.802 | **0.402** | 0.9801 | 0.05 | ~102s |
| cnn_ensemble_proba (baseline) | 0.041 | 0.686 | **0.806** | 0.371 | 0.8363 | 0.05 | ~93s |

## Holdout selection ranking (train-only)

Selection score = auto-budget utility (TPR − 2.5·FPR) + weighted TPR@1/2/5% + AUC, minus train→holdout AUC gap penalty.

| candidate | primary | auto util | AUC | TPR@5% |
|---|---:|---:|---:|---:|
| hgb[cnn+color+hog+lbp] | 0.322 | 0.301 | 0.803 | 0.429 |
| cnn_ensemble_proba | 0.264 | 0.244 | 0.770 | 0.371 |
| hgb[color+hog+lbp] | 0.221 | 0.234 | 0.750 | 0.362 |
| logreg[cnn] | 0.144 | 0.164 | 0.753 | 0.276 |
| logreg[cnn+color+hog+lbp] | 0.097 | 0.130 | 0.746 | 0.276 |
| logreg[color+hog+lbp] | 0.010 | 0.087 | 0.704 | 0.152 |
| logreg[color] | −0.045 | 0.000 | 0.678 | 0.086 |
| logreg[hog] | −0.107 | 0.025 | 0.619 | 0.152 |

## Takeaways

- Handcrafted-only features (color / HOG / LBP) do **not** beat the CNN at low FPR.
- Hybrid **CNN embeds + color + HOG + LBP** with HistGradientBoosting improves FNR (~69% → ~64%) while keeping FPR ≤ baseline (~4%).
- Adaptive selection keeps the CNN ensemble as a candidate; on new TA data a different winner can be chosen from the same holdout protocol.
- τ stays training-only (`max_fpr="auto"`); gating disables if holdout separation is weak.

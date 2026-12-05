# Auto FPR budget selection

- UTC: `20261205_212722`
- train time: `59.9s` (+ one extra domain train for max_fpr='auto')
- `train_domain_classifier(..., max_fpr='auto')` picked: max_fpr=`0.30`, τ=`0.6439`
- domain-only selector on holdout: max_fpr=`0.30`, τ=`0.6439` (eval score `0.495`)
- object-aware selector on holdout: max_fpr=`0.05`, τ=`0.8680` (eval score `0.553`)

## Object-aware holdout proxy

| max_fpr | τ | in_acc_proxy | out_acc_proxy | score_proxy |
|---:|---:|---:|---:|---:|
| 0.00 | 1.0000 | 0.993 | 0.742 | 0.736 |
| 0.05 | 0.8680 | 0.942 | 0.588 | 0.747 |
| 0.10 | 0.8333 | 0.905 | 0.516 | 0.739 |
| 0.15 | 0.8020 | 0.869 | 0.488 | 0.713 |
| 0.20 | 0.7420 | 0.810 | 0.461 | 0.666 |
| 0.30 | 0.6439 | 0.730 | 0.382 | 0.617 |

## Eval assignment scores

| max_fpr | τ | FPR | FNR | in_acc | out_acc | score | note |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.00 | 1.0000 | 0.000 | 1.000 | 0.670 | 0.458 | 0.527 |  |
| 0.05 | 0.8680 | 0.025 | 0.792 | 0.660 | 0.367 | 0.553 | object-auto |
| 0.10 | 0.8333 | 0.044 | 0.729 | 0.655 | 0.339 | 0.560 |  |
| 0.15 | 0.8020 | 0.063 | 0.665 | 0.632 | 0.320 | 0.544 |  |
| 0.20 | 0.7420 | 0.104 | 0.564 | 0.609 | 0.307 | 0.526 |  |
| 0.30 | 0.6439 | 0.213 | 0.441 | 0.549 | 0.235 | 0.495 | domain-auto,train-auto |

CSV: `results/auto_budget_20261205_212722.csv`

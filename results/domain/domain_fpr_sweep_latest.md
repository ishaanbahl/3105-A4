# Domain classifier — max_fpr sweep

- UTC: `20261205_204211`
- epochs: `30`
- seed: `42`
- train time: `35.7s` (single train, then recalibrate τ)
- resize: `squish`, size: `64`

Assignment note: graders do **not** score domain acc/FPR/FNR.
They score `in_acc - 0.4 * |out_acc - 0.1|` after full gated object prediction.
These metrics only help us tune the domain gate.

| max_fpr | τ | eval acc | eval FPR | eval FNR | mean p_in | mean p_out |
|---|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.9305 | 0.628 | 0.025 | 0.822 | 0.350 | 0.631 |
| 0.10 | 0.8701 | 0.658 | 0.054 | 0.716 | 0.350 | 0.631 |
| 0.15 | 0.8157 | 0.673 | 0.086 | 0.640 | 0.350 | 0.631 |
| 0.20 | 0.7521 | 0.683 | 0.120 | 0.574 | 0.350 | 0.631 |
| 0.30 | 0.5815 | 0.688 | 0.215 | 0.438 | 0.350 | 0.631 |

CSV: `results/domain_fpr_sweep_20261205_204211.csv`

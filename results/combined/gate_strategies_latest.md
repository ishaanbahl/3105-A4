# Gate strategy comparison (assignment score)

- UTC: `20261205_204907`
- object train: `34.8s` (40 epochs)
- domain train: `34.5s` (30 epochs)
- seed: `42`
- score formula: `in_acc - 0.4 * |out_acc - 0.1|`

**Object-only baseline:** in=0.670 out=0.458 score=0.527

## Top results

| rank | strategy | detail | in_acc | out_acc | score | τ |
|---:|---|---|---:|---:|---:|---:|
| 1 | hard_fnr | target_fnr=0.70 | 0.654 | 0.366 | 0.548 | 0.909 |
| 2 | hard_fpr | max_fpr=0.10 | 0.642 | 0.337 | 0.547 | 0.870 |
| 3 | hard_fnr | target_fnr=0.80 | 0.660 | 0.386 | 0.545 | 0.930 |
| 4 | hard_fixed_tau | tau=0.9 | 0.650 | 0.362 | 0.545 | 0.900 |
| 5 | hard_fnr | target_fnr=0.60 | 0.634 | 0.322 | 0.545 | 0.841 |
| 6 | hard_fpr | max_fpr=0.05 | 0.660 | 0.388 | 0.545 | 0.931 |
| 7 | hard_fpr | max_fpr=0.15 | 0.626 | 0.307 | 0.544 | 0.816 |
| 8 | hard_proxy_best | train_proxy_guess0.3 | 0.661 | 0.398 | 0.542 | 0.950 |
| 9 | hard_fixed_tau | tau=0.8 | 0.615 | 0.295 | 0.536 | 0.800 |
| 10 | hard_fnr | target_fnr=0.50 | 0.606 | 0.278 | 0.534 | 0.745 |
| 11 | hard_fpr | max_fpr=0.20 | 0.604 | 0.278 | 0.533 | 0.752 |
| 12 | object_only | no domain gate | 0.670 | 0.458 | 0.527 | 1.000 |

## Best per family

- **object_only**: no domain gate → in=0.670, out=0.458, score=0.527
- **hard_fpr**: max_fpr=0.10 → in=0.642, out=0.337, score=0.547
- **hard_fnr**: target_fnr=0.70 → in=0.654, out=0.366, score=0.548
- **hard_fixed_tau**: tau=0.9 → in=0.650, out=0.362, score=0.545
- **soft_mix**: power=0.5 → in=0.670, out=0.458, score=0.527
- **hard_proxy_best**: train_proxy_guess0.3 → in=0.661, out=0.398, score=0.542

## Takeaways

- Compare each family to object-only; only keep a gate if score improves.
- Soft mix needs no τ; hard methods need a calibration policy (FPR/FNR/fixed/proxy).
- Handout numbers may not match the grader's hidden data; prefer robust policies.

Full table: `results/gate_strategies_20261205_204907.csv`

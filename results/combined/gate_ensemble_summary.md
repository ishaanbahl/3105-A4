# Cross-fitted ensemble gate

Scripts: `experiments/combined/gate_ensemble/` (run `cache.py 64 squish`, `cache.py 64 pad`,
`cache.py 192 squish` first; caches go to `.cache/gate_ensemble/`, gitignored).

## Conclusion

The adopted `learn()` scored **0.6121** (in 0.6555 / out 0.2083, 900 s) versus **0.6111**
(in 0.6818 / out 0.2765, 970 s) for the previous split-calibrated pipeline. The score is tied
within run-to-run noise; training is ~7% faster and no longer uses the sklearn/HOG/LBP candidates.
The previous pipeline remains available as `learn_split_calibrated()`.

The new gate separates domains better (eval AUC **0.849** vs ~0.81; catches **52%** of out-domain
images vs 33%) but at 8% in-domain FPR, so the extra out-domain catches are offset by in-domain losses.

## 1. Domain signal: resolution and metadata (`dom.py`, `meta.py`)

One 3-block domain CNN per row, eval in-domain vs out-domain.

| input | AUC | TPR@2%FPR | TPR@5%FPR | TPR@10%FPR |
|---|---:|---:|---:|---:|
| 64 px, pad | **0.810** | **0.259** | **0.375** | **0.527** |
| 64 px, squish + flip | 0.767 | 0.172 | 0.273 | 0.432 |
| 64-px patches of 192-px image | 0.711 | 0.061 | 0.155 | 0.288 |
| 64-px patches of 128-px image | 0.737 | 0.112 | 0.189 | 0.282 |

Fine texture does not separate the domains; whole-image layout does. Image metadata carries little
signal: single-feature AUCs 0.50-0.57 (width, height, aspect, bytes/pixel, JPEG quantization,
white fraction, colour count); HGB on all of them reaches 0.755.

## 2. Joint 11-class nets vs separate gate (`joint.py`)

Three nets per row. "best gated" sweeps the threshold on eval (upper bound, for comparison only).

| recipe | in (no gate) | out (no gate) | gate AUC | best gated score |
|---|---:|---:|---:|---:|
| object nets, anti 0.3, separate domain CNN | **0.720** | 0.439 | 0.810 | 0.614 |
| object nets, anti 0 | 0.715 | 0.509 | 0.810 | 0.598 |
| object nets, anti 1.0 | 0.699 | 0.417 | 0.810 | 0.604 |
| joint 11-class, squish | 0.704 | 0.453 | 0.820 | 0.597 |
| joint 11-class, pad | 0.661 | 0.426 | 0.836 | 0.577 |
| joint 11-class, pad, anti 0.3 | 0.658 | 0.400 | **0.844** | 0.570 |

Joint nets are weaker object classifiers but stronger domain detectors.

## 3. Averaging gate scores (offline, from section 2 predictions)

Object predictions from "object nets, anti 0.3"; gate scores z-scored and averaged.

| gate | AUC | best gated score |
|---|---:|---:|
| domain CNN | 0.810 | 0.614 |
| joint pad anti 0.3 | 0.844 | 0.625 |
| domain CNN + joint pad anti 0.3 | 0.856 | **0.640** |
| domain CNN + joint squish + joint pad anti 0.3 | **0.863** | 0.632 |

## 4. Cross-fitting (`oob2.py 7`, `analyze_oob.py`)

Seven folds; net k skips fold k; held-out fold scores calibrate the threshold.

- Cross-fitted object nets: eval in-domain **0.705** vs 0.720 on full data, so object nets stay on full data.
- Single-net held-out scores are wider than ensemble scores: a 10% held-out FPR became ~6% on eval.
- Threshold by TPR - λ·FPR on held-out scores, full-data object nets, domain + joint gate:
  eval score **0.623 / 0.626 / 0.626 / 0.608** for λ = 2.0 / 2.5 / 3.0 / 4.0.

## 5. Adopted pipeline, threshold sensitivity (`full_sweep.py`)

Object-only eval: in 0.709, out 0.434. Gate AUC: held-out 0.801, eval 0.849.

| eval FPR | in | out | score |
|---:|---:|---:|---:|
| 0.00 | 0.709 | 0.434 | 0.576 |
| 0.01 | 0.707 | 0.348 | 0.607 |
| 0.03 | 0.688 | 0.292 | 0.611 |
| 0.05 | 0.677 | 0.242 | **0.620** |
| 0.08 (chosen, λ = 2.5) | 0.655 | 0.206 | 0.613 |
| 0.10 | 0.645 | 0.195 | 0.607 |

The score varies by under 0.015 between 1% and 10% FPR, so further threshold tuning was not pursued.
λ = 3 to 4 selects 1.2% eval FPR (score 0.606).

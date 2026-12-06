# Controlled calibration results

Protocol and limitations: `calibration_notes.md`.
Detailed measurements and proxy candidates: `calibration_abc.json` and
`calibration_abc.csv`.

All configurations use the same domain weights and shared stratified split:
546 in-domain fitting images, 137 in-domain calibration images, 421 out-domain
fitting images and 105 out-domain calibration images. The final deployed
object ensemble is identical in A/B/C: five CNNs, 64px squish, flip augmentation,
40 epochs, label smoothing 0.1 and flip-only test-time averaging.

## A: original calibration behavior

- Object-only eval accuracy: in 0.705109; out 0.498106.
- Full assignment accuracy: in 0.665693; out 0.333333.
- Assignment score: 0.572360.
- Domain FPR: 0.056934; FNR: 0.621212.
- Tau: 0.784091; selected FPR budget: 0.05.
- Calibration-subset object accuracy (seen during fitting): 0.985401.
- Required training-stage runtime: 265.7 seconds.

## B: endpoint and disabled-gating fixes only

- Object-only eval accuracy: in 0.705109; out 0.498106.
- Full assignment accuracy: in 0.665693; out 0.333333.
- Assignment score: 0.572360.
- Domain FPR: 0.056934; FNR: 0.621212.
- Tau: 0.784091; selected FPR budget: 0.05.
- Calibration-subset object accuracy (seen during fitting): 0.985401.
- Required training-stage runtime: 265.7 seconds.

B does not change this dataset's selected gate: the selected budget is nonzero
and weak-separation fallback is not active. The fixes are still needed for
unbounded scores and other training distributions. Regression tests exercise
these cases directly.

## C: B plus independent temporary-object calibration

- Object-only eval accuracy: in 0.705109; out 0.498106.
- Full assignment accuracy: in 0.600000; out 0.225379.
- Assignment score: 0.549849.
- Domain FPR: 0.181022; FNR: 0.367424.
- Tau: 0.553350; selected FPR budget: 0.20.
- Calibration-subset temporary-object accuracy (unseen during fitting): 0.627737.
- Required training-stage runtime: 424.0 seconds.

C lowers the score by 0.022512 versus B. Independent object predictions expose
the overly optimistic fitted-data accuracy, but the existing out-domain
confidence proxy then favors more aggressive gating. The final full-data object
ensemble is stronger than the temporary object, so the real in-domain cost of
that gate is larger than suggested by calibration.

## Interpretation

These are controlled comparisons, not evidence that the earlier score of
0.596 was impossible to reproduce. The common stratified domain split differs
from the earlier unstratified split. Thus do not attribute the entire historical
score difference to fixing object leakage. Candidate selection and low-FPR
behavior are split-sensitive.

No hyperparameters or threshold budgets were adjusted after seeing these
evaluation results. C remains the honest calibration implementation; a claim
that it improves assignment score is not supported by this run.

A fresh `run_eval.py` run is recorded separately in `full_eval_latest.json`.

## Verified final headline

`python experiments/combined/run_eval.py` independently reproduced C:

- In-domain accuracy: **0.600000**.
- Out-domain accuracy: **0.225379**.
- Assignment score: **0.549849**.
- FPR: 0.181022; FNR: 0.367424.
- Tau: 0.553350; selected FPR budget: 0.20.
- Domain candidate selected on the shared stratified split:
  `cnn_ensemble_proba` (not the previous split's hybrid HGB).
- Training: 534.1 seconds; complete training and evaluation: 541.9 seconds,
  approximately 9.0 minutes locally.

The fresh run has the same accuracies as the ablation but a longer wall-clock
training time than its summed reused stages. Use the fresh timing for the
submission's headline runtime. Colab runtime remains unmeasured.

# Object ensemble calibration: keep equal averaging

The training-only screen does **not provide convincing evidence of an object
accuracy improvement**. Production remains unchanged at **0.6277571404
(62.7757%)**. No CNNs were trained, no new image inference was performed, and
neither alternative was opened on evaluation predictions.

## Frozen protocol and overfitting controls

The protocol was saved before reading the cached holdout predictions.
It compares just three methods on the existing seven temporary CNNs:

- Baseline: unchanged equal-weight probability averaging.
- Shared temperature: one scalar for all seven members and all classes,
  constrained to `[0.5, 3]`, fitted by ensemble negative log likelihood (NLL),
  with a fixed `0.05 * log(T)^2` penalty toward the identity `T=1`.
  This transforms each member's already flip-TTA-averaged probabilities
  before combining members; it is not raw-logit temperature scaling.
- Shrunk member weights: 75% uniform weights plus 25% normalized inverse
  per-member NLL weights. No class-specific weights or freely optimized
  seven-dimensional weighting.

The same stratified five folds (seed 42) partition the **137 in-domain
training holdout images**. Each calibrator fits only the other four folds
(109 or 110 images) and predicts the excluded fold (28 or 27 images).
All these images were excluded from the temporary object CNN fitting.
No evaluation labels or out-domain class labels enter fitting or selection.
The architecture, CNN counts, loss, augmentation, domain model and gate
policy remain unchanged.

The predeclared accuracy-oriented screening rule requires at least two net
additional out-of-fold (OOF) correct predictions, strict improvement on at
least three folds, no worse OOF NLL, and nominal one-sided exact paired
`p <= 0.025` (two alternatives, Bonferroni). This is a deliberately
conservative screening heuristic, **not a proof of statistical significance
or generalization**, especially with overlapping CV fitting sets.
Otherwise retain baseline. No rule was relaxed after seeing results.

Only the selected method and baseline may advance to evaluation. If an
alternative advances, tau is selected using its OOF in-domain probabilities,
not predictions from a calibrator fitted on those same labels. Its out-domain
confidence proxy averages predictions from the five fold calibrators without
out-domain labels. Deployment parameters are then fitted on all 137 holdout
images. Conservative budgets and the existing disabled-gate guards are
preserved through `apply_auto_fpr_budget()`.

## Training-only results

- **Equal averaging:** 93/137 correct, **67.8832%**; NLL **1.017189**.
- **Shared temperature:** 94/137 correct, **68.6131%**; NLL **0.926862**.
  Exactly **one correction, zero regressions**, confined to one fold;
  paired nominal `p=0.5`. Fold temperatures range **0.6094–0.6782**.
  NLL improves on all five excluded folds, but almost all class decisions
  remain unchanged. `T<1` sharpens, rather than suppresses, confidence;
  this does not establish better out-domain behavior.
- **Shrunk weights:** 93/137 correct, **67.8832%**; NLL **1.017285**.
  No changed class decisions, and slightly worse probability loss.
  Fitted weights remain approximately **14.08–14.44%** per member versus
  **14.29%** uniform.

The one-image temperature gain is **0.73 percentage points of training
validation accuracy**, not an assignment score improvement. Improved NLL
means better probability loss on this holdout; it does not by itself
establish better reliability calibration, correctness on out-domain images,
or a higher final assignment score.

## Frozen baseline replay

Neither alternative satisfies the training-only promotion rule. Only baseline
was replayed on evaluation caches:

- Object-only in/out accuracy: **72.8467% / 46.5909%**.
- Gated in/out accuracy: **68.3212% / 23.8636%**.
- Assignment score: **62.7757%**.
- Tau: **0.8023389578**; selected FPR budget: **5%**.
- Actual evaluation FPR/FNR: **7.0073% / 55.4924%**.
- Mean maximum out-domain object probability: **0.339887**.

All adopted baseline metrics replay exactly. There is **no measured
alternative assignment score**: evaluation was intentionally not used to
choose among weak validation results.

Screening and fitting small calibration models took **0.454s**, and the first
evaluation-cache replay **0.361s**, excluding process imports. No new CNN
training or forward passes were required. The archived full-pipeline fitting
estimate remains approximately **881s (14.69 minutes)** on mixed historical/
local timings, not a new from-scratch or Colab benchmark.

## Limitations and conclusion

The 137-image holdout has low power for small accuracy differences and has
already been examined in earlier experiments. This is not a fresh blind
test. CV fits overlap, so pooled paired tests are screening diagnostics,
not a rigorous independent final confirmation. The existing domain selector
also used this shared holdout; object calibration CV does not independently
validate domain selection or gate calibration.

The historical temporary object ensemble's out-holdout anti-loss exposure
remains unchanged, as requested previously. Maximum softmax confidence is
still not out-domain correctness. A new confidence transform could alter that
proxy without genuinely improving predictions. Calibration learned from the
temporary ensemble also need not transfer perfectly to full-data CNNs.

**Keep equal averaging.** The low-capacity temperature adjustment has a
probability-loss signal worth remembering, but there is not enough accuracy
evidence to add it. Increasing calibration flexibility or repeatedly searching
more settings on these same 137 images would raise overfitting risk. Stronger
claims would need additional independent training-only validation evidence,
not evaluation-specific corrections.

## Reproducibility

Runner: `experiments/combined/object_ensemble_calibration.py`.
Separate `--stage screen` and `--stage evaluate` commands enforce the
selection-before-evaluation workflow. Protocol, folds, fold parameters, full
OOF probabilities/labels, threshold candidates, source/cache fingerprints and
immutable experiment history are saved alongside the CSV and JSON reports.
Source checkpoints and `A4codes.py` hashes are verified unchanged.
All **133 tests** pass in both the original Python 3.12 environment and the
Colab-compatible Python 3.13 environment; strict deprecation/future-warning
checks pass in the latter. The tests cover excluded-fold fitting, OOF inputs
to tau calibration, deterministic folds, shrinkage, identity averaging and
conservative promotion.

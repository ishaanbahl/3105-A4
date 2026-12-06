# Anti-top-class weight: adopted-baseline audit and controlled protocol

## Exact adopted baseline, inspected after pulling main

This study uses the teammate's implementation at `862869d` plus the preserved
local infrastructure, not the earlier 59.01% recipe.

- Seven SmallCNNs, seeds 42–48; four convolution blocks, width 32, dropout 0.3.
- Object input 64px/squish; 40 epochs; batch size 32; Adam; learning rate 0.001;
  weight decay 0.0001; per-step cosine scheduling; no mixup.
- Horizontal flip plus brightness/contrast/saturation jitter 0.15,
  label smoothing 0.1, flip-only TTA.
- Adopted `anti_weight=0.3`: add mean `−log(1−p_top)` on a random same-size batch
  of out-domain images at every fitting step; the top-class index is detached.
  Out images get the same augmentation and in-domain normalization.
- Three unchanged domain CNNs, 64px/pad, original adaptive candidates.
- Flagged images receive the object's **least likely class**, not a random
  class. The corresponding calibration proxy and conservative budgets
  0%, 1%, 2%, 3%, 5% are retained.

The latest imported `full_eval_latest.json` reports **0.6111457848548889**
(61.1146%), in accuracy **68.1752%**, out accuracy **27.6515%**, fitting
**970.04s (16.17min)**, total **981.45s**, tau **0.817628026008606**, budget
**3%**. This is a saved historical measurement, not a fresh local reproduction.
The runner separately measures the adopted behavior again.

## Calibration correction is a separate comparison

Inspection found that `learn()` excludes the in-domain holdout from its temporary
object fit, but passes **all out-domain images** into the anti-loss. That exposes
out-domain validation images to fitting, even though no object labels are used.

For the corrected sweep:

- Temporary object fitting uses 546 in-domain fitting images and 421 out-domain
  fitting images. Neither the 137 in-domain nor 105 out-domain validation images
  participates in gradients, normalization, batchnorm updates or augmentation.
- The final object models fit all 683 labelled in-domain and all 526 unlabelled
  out-domain training images, as in the adopted implementation.
- Normalization remains fitted only on the supplied in-domain object fit.
- The shared stratified split is identical for every weight.

An explicit **legacy/leaky 0.3 control** is measured at three and seven CNNs,
using the same full-data final models as its corrected counterpart. Only
temporary anti-loss fitting scope changes. Its out-domain holdout confidence
is intentionally marked non-independent. It is not used to select promotions.
All six main weight configurations use corrected holdouts.

`learn()` and final production settings remain unchanged during this isolated
study, pending review. The holdout correction is implemented in the experimental
fitting path; it is not silently adopted into production.

## Screen and promotion policy, fixed before new evaluation access

Weights: **0, 0.1, 0.3, 0.5, 0.75, 1.0**.

First train three temporary CNNs with matched seeds 42–44 for each weight,
plus the legacy 0.3 control, and compute fitting/heldout accuracy and the existing
training-only score proxy. No epochs, optimizer settings or augmentation strengths
are shortened for the screen.

Seven-CNN full-size controls are always 0 and corrected 0.3, with a legacy 0.3
calibration control. Promote at most two other weights if:

- heldout in-domain accuracy strictly exceeds corrected 0.3, or
- heldout accuracy ties and the existing score proxy is better.

Rank eligible weights by heldout in-domain accuracy first, then proxy, then
smaller weight. Confidence reduction alone cannot qualify a weight with worse
heldout accuracy. The proxy is only a tie-breaker, not an estimate of actual
out-domain correctness.

All six weights also receive three-model **full-data** final ensembles, so the
screen's evaluation numbers do not accidentally compare 80%-data models with
full-data controls. Promoted ensembles reuse those first three full and temporary
members. Three-CNN screen scores must not be compared directly to seven-CNN
headline scores as if count were controlled.

Promotions are written to `anti_weight_sweep_selection.json` before full-size
fitting/evaluation. Every configuration's tau is selected using its temporary
heldout predictions. All training and thresholds are frozen in
`anti_weight_sweep_frozen.json` before any new evaluation-image access.
No evaluation labels choose members, weights, promotions or thresholds.

## Valid reuse

All seven existing zero-weight color-jitter full and temporary models/predictions
are reusable: adding an inactive anti-loss branch did not change zero-weight
training. The runner proves AST equivalence of the current zero-loss trainer
with its pre-anti-loss source, after removing only the inactive branch and
its two optional arguments. It additionally checks the frozen object behavior
signature and all other settings. No old **gated accuracies** are reused,
because gating now takes the least likely class.

The baseline domain classifier and its cached train/evaluation scores are reused.
Scores are checked against the exact cached CNN weights and original-file
64px/pad loading. Domain evaluation verification happens only after decisions
are frozen. No domain CNNs or sklearn heads are retrained in this object study.

Nonzero-weight checkpoints are keyed by dataset content, source, settings,
weight, seed, full/temporary fitting scope and corrected/legacy scope.
Full-data fits are shared between the two calibration controls. Each fit is
cached independently, allowing interruption/replay and committee expansion
without duplicate fitting. Prediction caches include inference source and
evaluation content signatures.

## Metrics and limitations

Reports distinguish:

- Temporary fitting in accuracy versus genuinely heldout in accuracy.
- Full-data final fitting accuracy (not an independent validation estimate).
- Object-only in/out evaluation accuracy.
- Mean per-image maximum probability of the **averaged ensemble**, especially
  out-domain; this is confidence, not classification accuracy.
- Least-likely gated in/out accuracy, assignment score, tau, budget, FPR/FNR.
- Sum of final + temporary + historical unchanged domain fitting costs.

Anti-loss can reduce confidence while leaving predicted classes and correctness
unchanged. Lower confidence can also influence the existing calibration proxy
directly. Promotion prioritizes heldout in accuracy, but unlabelled out-domain
training data still cannot supply a reliable estimate of object correctness.
Evaluation results are descriptive after freezing, not calibration inputs.

Research wall time covers many independent fits; the approximately 30-minute
assignment target applies to each final full pipeline, not the sum of all
experimental configurations. Recorded fitting times are local Apple MPS,
not measured Colab times.

```bash
.venv/bin/python -m unittest discover -s experiments/combined -p 'test_*.py'
.venv/bin/python experiments/combined/anti_weight_sweep.py
.venv/bin/python experiments/combined/anti_weight_sweep.py --result-name anti_weight_sweep_warm
```

Final raw results, selection/freeze manifests, summary and immutable run history
are saved under `results/combined/`. The prior historical results are not overwritten.

## Completed findings and verification

- Corrected seven-CNN scores: weight 0 **0.597990**, 0.1 **0.600003**,
  0.3 **0.611146**, 0.75 **0.606821**. Keep the adopted 0.3 weight.
- The fresh adopted 0.3/7 gated accuracies and score reproduce the imported
  historical measurement exactly. Corrected and legacy calibration choose
  the same 3% budget/tau, so the correction changes neither final predictions
  nor assignment score at three or seven CNNs in this experiment.
- Correction still matters: seven-CNN out-holdout mean max probability changes
  from **0.366508** (exposed) to **0.431478** (independent). The final full-data
  models are shared, so this is not a different final-model comparison.
- Increasing weight from 0.3 to 0.75 lowers final out mean max probability
  **0.386631 → 0.300251**, but object-only out accuracy barely changes
  **43.3712% → 42.9924%**. Gated in accuracy falls
  **68.1752% → 67.5912%** and the score decreases by **0.4324 points**.
- The three-CNN evaluation leader was 0.5 (**0.613419**). It was not promoted:
  frozen training-only validation ranked 0.75/0.1 above it. This small screen
  result is not evidence that a seven-CNN 0.5 ensemble would improve the baseline.
- All 12 comparisons retain tau **0.817628026008606** and budget **3%**.
  Actual evaluation FPR/FNR are **4.2336%/67.2348%**, not fitted on evaluation data.
- The research sweep took **4100.98s (68.35min)** across 61 new member fits.
  Per-pipeline projected fitting is **1033.61s (17.23min)** for corrected 0.3/7,
  **1054.76s (17.58min)** for legacy 0.3/7, versus imported historical **970.04s**.
  All measured seven-model projections are below 18 minutes locally; this does
  not establish Colab runtime or the cost on differently sized TA datasets.
- All **66 regression tests** pass; no IDE linter errors. Every new checkpoint's
  fitting counts were verified: 27 corrected temporary, seven legacy temporary,
  and 27 full-data members. Corrected temporary fits exclude both holdouts.
- Warm replay reproduced **all 12 rows and promotions exactly** in **3.64s**,
  with **109 cache hits** and no new fitting. Both runs are in the immutable
  history and ledger; replay is not independent experimental evidence.
- The calibration fix is experimental only. Production `learn()` still needs
  that correction if/when the reviewed implementation is adopted.

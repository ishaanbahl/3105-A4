# Object augmentation experiment: fixed methodology

The final submitted `OBJECT_SETTINGS` remain unchanged: five standard CNNs with
flip augmentation. Seven is the best experimental baseline. This experiment
extends the shared training augmentation API but does not adopt a new recipe.

## Independent configurations

- A: horizontal flip only (existing checkpoints/predictions).
- B: flip plus existing brightness/contrast/saturation jitter, strength 0.15
  (independent factors in 0.85–1.15).
- C: flip plus independent per-image rotation uniformly in -10 to +10 degrees.
- D: flip plus independent horizontal/vertical translations up to 10% of each
  image dimension.
- E: flip plus the existing crop implementation with `crop_scale=(0.85, 1.0)`.
  This scales width and height independently, as in the original implementation;
  it is not an area-fraction parameter.

All other settings are fixed: standard SmallCNN, Adam, learning rate, 40 epochs,
label smoothing 0.1, 64px squish, full-image + flip TTA, normalization, shared
stratified partitions, frozen domain model and conservative calibration budgets.
Every network is trained from scratch with permitted data only.

Rotation/translation are opt-in operations in `A4codes.augment_batch()`.
They use bilinear affine sampling, reflection padding and `align_corners=False`.
Rotation corrects for non-square normalized-coordinate aspect ratios.
Translation fractions are converted to grid coordinates with a factor of two:
10% of the image dimension corresponds to 0.2 on the [-1, 1] grid.
If both spatial operations are requested in a future experiment, they share
one resampling; the present experiment does not combine them.

`train_object_classifier(..., augmentation_settings={...})` forwards strengths
to the existing batch-training pipeline. That API is already called internally
by both temporary/final fits in `learn()`. No files are pre-augmented and no
training transforms are added to inference or `compute_accuracy()`. Defaults
and class/domain handling are unchanged.

## Screening and promotion, fixed before evaluation

Each A–E screen uses the same three seeds, 42–44. Each has temporary models
trained on only the shared in-domain training partition. Calibration validation
images remain unseen by both those objects and the frozen domain classifier.
The same affine/jitter transforms are never applied to validation/evaluation.

The predeclared promotion rule is: promote at most the two configurations with
the largest strict improvement in three-model held-out object accuracy over A.
Ties are broken by configuration name. This controls experiment cost.
No evaluation score/correctness chooses promotions.

The training-only selection is saved before full-data fitting or loading
evaluation predictions. Promoted recipes add seeds 45–48, reusing their first
three fits; A's seven existing members are reused. Every three- and seven-model
ensemble recalibrates tau independently using its corresponding temporary
predictions and unchanged budgets `(0, .01, .02, .03, .05)`. Disabled gates stay
disabled. Full-data deployed-object counterparts are fitted after tau selection.

Three-model screens are compared only with A-3. Promoted seven-model results
are compared only with A-7. The three-model score is not a replacement for the
58.75% seven-model headline.

## Accuracy and gap definitions

- `training_accuracy`: ensemble accuracy on all labelled training images using
  the final full-data object models, without stochastic training augmentation.
- `temporary_training_accuracy`: accuracy on the fitting partition using only
  the temporary models and their fitting-partition normalization.
- `validation_accuracy`: those *same temporary models* on unseen holdout images.
- `generalization_gap`: temporary training accuracy minus validation accuracy.
  Both sides use identical deterministic flip TTA, making this a matched gap.
- Object-only and gated evaluation accuracies and the assignment score use
  full-data models. They do not feed selection or tau.

A smaller gap caused only by reduced fitting accuracy is not necessarily a
generalization improvement; held-out accuracy and actual score must be checked.
The out-domain maximum-softmax proxy used by gate calibration remains heuristic.
The temporary-to-full retraining mismatch and one small validation split remain
limitations. Promotion/threshold selection can be optimistic on that split.

## Baseline reuse, provenance and runtime

Before editing the augmentation API, the experiment captured the original
content/source-keyed cache locations, original augmentation source/hash,
dataset fingerprints and original A4 source hash. The snapshot is local under
the ignored prediction/checkpoint cache.

Default augmentation behavior is regression-tested against that original source
for exact output pixels and RNG state. All geometry, loaders, normalization,
prediction and domain/calibration invariants are checked before cache reuse.
Thus adding opt-in capabilities does not unnecessarily invalidate mathematically
unchanged baseline/domain outputs. The seven-member result is checked against
the earlier saved seven-CNN result.

New cache keys include augmentation operations/strengths, training settings,
source hashes, data content, split indices, device/version and seed. Per-seed
temporary/full checkpoints and predictions allow interruption/replay and reuse
between screening and seven-member promotion.

`training_seconds` sums original temporary-object, full-object and shared domain
fit times for an independent pipeline. It is not the cached sweep's wall time.
Report `wall_seconds` separately. Local MPS timing does not establish Colab time;
the 30-minute guideline applies to a selected final training pipeline, not the
sum of every independent research configuration.

Run after preserving the original baseline:

```bash
python experiments/combined/screen_augmentation.py
```

`--result-name augmentation_screen_warm` archives a separate replay. JSON/CSV
results and the training-only selection JSON are saved under `results/combined/`;
completed runs are also recorded in immutable history and the experiment ledger.

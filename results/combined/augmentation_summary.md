# Object augmentation: controlled results

## Conclusion

**Seven CNNs with gentle color jitter scored 59.0138%, versus 58.7495% for
seven flip-only CNNs: +0.2643 percentage points on this evaluation.**
Rotation improved the training-only validation gap, but its seven-model
assignment score fell to 57.8089%.

The color gain is modest and comes from one split/seed set; it does not establish
an improvement on unseen TA datasets. During this experiment the submitted
configuration stayed at **five flip-only CNNs**. Subsequent adoption after review
is recorded below.

## Three-CNN screen: compare only with A-3

All configurations use seeds 42–44 and the unchanged training recipe except
the specified augmentation. Below: object-only in/out; gated in/out; score;
projected independent pipeline fitting time.

- **A, flip:** **70.2190% / 49.2424%**; **68.0292% / 34.8485%**;
  score **58.0898%**; **297.21s (4.95 min)**.
- **B, flip + 15% color:** **70.6569% / 52.6515%**;
  **68.4672% / 36.3636%**; score **57.9217%**;
  **338.33s (5.64 min)**.
- **C, flip + rotation ±10°:** **68.4672% / 47.5379%**;
  **66.5693% / 34.0909%**; score **56.9330%**;
  **327.59s (5.46 min)**.
- **D, flip + translation ≤10%:** **68.1752% / 46.4015%**;
  **66.1314% / 32.9545%**; score **56.9496%**;
  **386.45s (6.44 min)**.
- **E, flip + crop 0.85–1.0:** **67.4453% / 46.7803%**;
  **65.5474% / 32.9545%**; score **56.3656%**;
  **376.67s (6.28 min)**.

None improved the actual three-member assignment score over A-3. However, the
promotion decision had already been made from training-only validation before
evaluation was loaded: C and B had the two highest held-out accuracies.
Evaluation results did not change that decision.

## Seven-CNN confirmation: compare only with A-7

Seeds 42–48; the first three members are reused, not independently retrained.

- **A-7, flip:** object-only in/out **70.8029% / 49.6212%**;
  gated **68.6131% / 34.6591%**; score **58.7495%**;
  fitting **547.21s (9.12 min)**.
- **B-7, gentle color:** object-only **71.6788% / 51.1364%**;
  gated **69.6350% / 36.5530%**; score **59.0138%**;
  fitting **673.90s (11.23 min)**.
- **C-7, rotation:** object-only **69.4890% / 48.1061%**;
  gated **67.4453% / 34.0909%**; score **57.8089%**;
  fitting **669.13s (11.15 min)**.

Color improves gated in-domain accuracy by **1.0219 points**, while increasing
out-domain accuracy by **1.8939 points**. The latter costs **0.7576 score points**
after the 0.4 multiplier, leaving the **0.2643-point** net gain. It takes about
2.1 additional minutes of recorded fitting versus the cached baseline.

Rotation loses **0.9406 score points** despite its better training-only gap.
Translation/crop were screened but not promoted under the predeclared top-two
rule. This does not establish their seven-CNN performance.

## Training accuracy and generalization gap

Full-data training accuracies:

- Three models: A/B **99.7072%**, C **99.2679%**, D/E **98.3895%**.
- Seven models: A **99.5608%**, B **99.7072%**, C **99.2679%**.

Those full-data models are not used to estimate validation accuracy.
For seven-member *temporary* ensembles, matched fitting-partition accuracy /
unseen validation accuracy / generalization gap were:

- A-7: **98.1685% / 62.7737% / 35.3948 percentage points**.
- B-7: **98.5348% / 68.6131% / 29.9217 points**.
- C-7: **95.6044% / 68.6131% / 26.9913 points**.

Color reduces the matched gap by **5.4731 points** and improves both held-out
and evaluation in-domain accuracy. Rotation reduces the gap by **8.4035 points**
but hurts evaluation accuracy. Thus gap reduction alone is insufficient:
lower fitting accuracy and an unrepresentative/selection-optimistic holdout can
produce a smaller gap without better external generalization.

All four augmentations reduced the three-model matched gap and improved
held-out accuracy. Full three-model gap details and the selection rationale
are in `augmentation_validation_summary.md`.

## Calibration and implementation controls

All eight comparisons independently selected **3%** from the unchanged
training-only conservative budget grid, with **tau 0.817628026008606**.
Actual evaluation FPR was **4.2336%** and FNR **67.2348%** throughout.
Consequently score changes are not due to different gate decisions.

Rotation and translation were added as configurable, opt-in operations to
`A4codes.augment_batch()`, with bilinear interpolation and reflection padding.
Gentle color/crop reuse the existing implementation with configurable strengths.
Training-only transformations occur inside the existing batch-training routine;
they are not applied before splitting or during `compute_accuracy()`.
Required public interfaces, architecture, optimizer, epochs, label smoothing,
resolution, flip TTA, domain classifier and final settings are unchanged.

Original baseline/domain caches were reused with captured source/content
provenance and regression checks. New cache keys include augmentation settings.
Every new member was trained from scratch on permitted training data only.
The seven-member baseline reproduced the earlier experiment exactly.

## Runtime, replay and artifacts

The full research run took **1743.40s (29.06 min)**, training 40 new individual
CNNs across all temporary/full fits and promoted configurations. The independent
seven-model pipeline estimates above are **9.12–11.23 minutes locally**, not
29 minutes each. These sum original recorded fitting times and omit data
loading/calibration/inference overhead; cached baseline timings were measured
earlier. Colab runtime was not measured.

All **33 unit tests** passed, covering default pixel/RNG compatibility,
reflection/translation/rotation geometry, learn-time forwarding after splitting,
unchanged inference, promotion independence from evaluation and existing gate
fixes. Both new spatial operations were also smoke-tested on Apple MPS.
No linter errors were found.

- `augmentation_screen.json` / `.csv`: all requested metrics, candidate budgets,
  augmentation parameters, split indices, runtimes and cache provenance.
- `augmentation_screen_selection.json`: training-only promotion decision.
- `augmentation_screen_warm.*`: replay without retraining.
- `augmentation_notes.md`: detailed design, definitions and reproduction command.
- `history/` and `experiment_ledger.csv`: immutable result snapshots/provenance.

Warm replay took **1.318s** internally, hit every cache, and reproduced every
metric, promotion, split and parameter exactly, with no fitting or neural
inference.

## Adopted default after review

Following user review, `learn()` now uses **seven standard CNNs with horizontal
flip and color jitter strength 0.15**. Both the temporary calibration ensemble
and final full-data ensemble receive this recipe through `OBJECT_SETTINGS`.
Forty epochs, label smoothing, optimizer, resolution and flip-only TTA remain
unchanged. Rotation and translation are not enabled.

The domain model, shared holdouts, conservative budget grid and dynamic
training-only tau selection are unchanged. Neither the observed 3% budget nor
tau 0.817628 is hardcoded. Tests cover both normal and tiny-dataset learn paths.

The **59.0138%** figure remains the controlled B-7 experiment result, not a new
uncached full-`learn()` run after adoption. Historical comparison replay uses the
captured original baseline settings even after the production defaults change.

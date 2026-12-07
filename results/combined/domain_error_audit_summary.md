# Current domain-gate mistake audit

The adopted 2×2-domain-pooling configuration remains unchanged at
**62.7757%**. This audit used cached predictions and a fixed-model,
training-holdout-only padding sensitivity check. No models were fitted and
no threshold was recalibrated.

## What goes wrong

On the existing evaluation sets:

- In-domain: **48 / 685** images falsely flagged (**7.01%**).
  Of these, **31** had correct object predictions that gating destroyed;
  17 were already incorrectly classified. There were no in-domain rescues.
- Out-domain: **293 / 528** images missed (**55.49%**).
  **124** of these missed images still received correct object classifications.
  The 235 flagged images lost 122 correct object predictions but gained two
  least-likely-class matches, leaving 126 correct out-domain predictions total.

False alarms therefore cost 31/685 = **4.53 assignment-score percentage
points** relative to keeping those particular in-domain object predictions.
Recovering all of this would require an oracle that identifies false alarms;
it is not a promised achievable gain. Missed detections are numerous, but
not all affect object accuracy, and the out-domain target is 10%, not zero.

The training holdout has **7 / 137** in-domain false alarms (5.11%) and
**47 / 105** missed out-domain images (44.76%). Its smaller sample sizes make
comparisons noisy; the JSON includes Wilson 95% error-rate intervals.
Out-domain training images have no object labels, so their object accuracy
and class-adjusted statistics are explicitly unknown, not inferred.

## Background and framing patterns

Measured over actual image content, with artificial letterbox padding excluded:

- False-alarm in images have **61.9% white border pixels**, versus **34.0%**
  for correctly kept in images. Their content brightness averages
  **0.710 versus 0.573**.
- Missed out images have **36.0% white border pixels**, versus **72.2%**
  for correctly caught out images. Their brightness averages
  **0.596 versus 0.710**.
- False-alarm in images have less padding: **14.9% versus 25.8%** of pixels.
  Missed out images have more padding: **21.8% versus 12.1%**.

These are associations, not explanations of every image. Class-adjusted
comparisons retain the same directions in evaluation: border-whiteness
differences +28.7 points for in errors and -32.4 points for out errors;
padding differences -9.0 and +9.6 points respectively.
The padding association has the same direction in both training holdout
domains; its border-whiteness association is weaker in the small in holdout.

The paired image sheets show plausible style overlap: several in-domain
false alarms are isolated, clean-background object images; some missed
out-domain images have coloured backgrounds, collages or more photographic
scenes. There are counterexamples, such as a missed clock on a white
background. Background alone is not a complete explanation.

Evaluation class concentrations:

- Desk lamps: **9 / 52** in images falsely flagged (17.31%), destroying
  seven correct object predictions.
- Ovens: **6 / 52** falsely flagged (11.54%), destroying five.
- Bikes: **2 / 99** falsely flagged (2.02%).
- Radios: **32 / 45** out images missed (71.11%).
- Alarm clocks: **51 / 77** out images missed (66.23%).
- Mice: **17 / 57** out images missed (29.82%).

Class-specific sample sizes and uncertainty matter; these are diagnostic
breakdowns, not a basis for evaluation-tuned class thresholds.

## Controlled padding sensitivity

Only on training holdout images, change known artificial gray padding to
white. Keep all actual image-content pixels, weights, BN buffers and tau
identical. Square images remain pixel-identical.

- In-domain: flagged count **7 → 66 / 137**, with **59** kept-to-flagged
  flips and no reverse flips.
- Out-domain: flagged count **58 → 89 / 105**, with **31** kept-to-flagged
  flips and no reverse flips.
- Mean out-score increase among padded images: **+0.370 in**, **+0.327 out**.
- All trainable parameters and BN state tensors remain bit-for-bit unchanged.

This directly demonstrates sensitivity to padding colour while holding
content fixed. It is an artificial out-of-distribution stress test, **not**
a new preprocessing recommendation or a score improvement. White padding
would substantially increase false alarms. It does not establish that
padding explains all baseline errors.

## Next useful experiment

Test padding-only augmentation during domain fitting, keeping real content,
object models, inference preprocessing and calibration fixed. That would
test whether reducing dependence on the artificial frame improves
held-out low-FPR detection and the assignment score. It may also remove a
genuinely useful cue, so improvement must be measured, not assumed.

Earlier-checkpoint selection remains a separate controlled overfitting
experiment. This audit did not train or compare earlier epochs.

## Saved artifacts and verification

- `domain_error_audit.json`: full metrics, feature definitions, uncertainty,
  production hash, data/checkpoint provenance and the padding probe.
- `domain_error_audit_images.csv`: all 1,455 heldout/evaluation image records.
- `domain_error_audit_classes.csv` and `_features.csv`: full class and
  descriptive-property breakdowns.
- `domain_error_audit_images/in_mistakes_vs_controls.png` and
  `out_mistakes_vs_controls.png`: six confident mistakes per domain,
  distinct classes first, paired with median-score same-class correct domain
  controls. They are illustrative, not random representative samples.
- Immutable experiment history and the CSV ledger retain audit executions.

Production `A4codes.py` and all 17 source CNN checkpoint hashes were verified
unchanged. Evaluation labels were used only for diagnosis, never fitting or
calibration. The previously deferred temporary-object anti-loss out-holdout
exposure is unchanged. All **113 tests** pass in both the original and the
Python 3.13 Colab-compatible environment.

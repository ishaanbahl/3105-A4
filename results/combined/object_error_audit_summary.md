# Current object-classifier error audit

## Result

The current seven-CNN object ensemble correctly classifies **499 / 685**
in-domain evaluation images before gating (**72.8467%**), with **186 errors**.
The errors suggest a mixture of similar-shape confusions, appearance/style
variation and ensemble disagreement, not a single small-object or clutter
problem.

No networks were trained, no inference was rerun, no threshold was calibrated
and no production settings were changed. The assignment score remains
**62.7757%**.

## Which classes lose the most points?

Pre-gate evaluation accuracy and error counts:

- Oven: **50.00%**, 26 errors / 52 images.
- Radio: **55.36%**, 25 / 56.
- Desk lamp: **57.69%**, 22 / 52.
- Refrigerator: **65.52%**, 20 / 58.
- Alarm clock: **72.60%**, 20 / 73.
- Screwdriver: **73.02%**, 17 / 63.
- Monitor: **76.47%**, 20 / 85.
- Mouse: **76.47%**, 16 / 68.
- Pencil: **81.01%**, 15 / 79.
- Bike: **94.95%**, 5 / 99.

Ovens, radios and desk lamps account for **73 / 186 errors (39.25%)**.
Radio and desk lamp are also weak on the training holdout: **45.45%**
(5/11 correct) and **40.00%** (4/10). Oven is 8/10 correct there, illustrating
the uncertainty in small per-class holdouts; it is not uniformly weak in
both samples. The class CSV contains Wilson 95% error-rate intervals.

Largest directional confusions:

- Oven → radio: **13**; radio → oven: **10**.
- Pencil → screwdriver: **8**; screwdriver → pencil: **7**.
- Alarm clock → bike: **6**; radio → bike: **6**;
  refrigerator → pencil: **6**.

The oven/radio and pencil/screwdriver pairs together account for
**38 / 186 errors (20.43%)**. This is diagnostic concentration, not a
promise that a special-case rule could fix those images safely.

## Are seven CNNs making the same mistakes?

- **95 / 186 errors:** none of the seven individual CNN argmax predictions
  is correct.
- **91 / 186 errors:** at least one member is correct, but probability
  averaging still selects the wrong class.
- **37 / 186 errors:** all seven predict the same wrong class.
- Mean pairwise prediction agreement: **77.87%**.
- Mean pairwise error correlation: **0.654**.

The training holdout shows the same broad split: **22 / 44** ensemble errors
have no correct member, while **22 / 44** have at least one correct member.

Thus more identical CNNs do not directly address the shared-error portion.
The other portion establishes complementary predictions, but does not tell
us how to identify the correct member without knowing the answer.
Any-member-correct accuracy (**86.13%** on evaluation) is an oracle
diagnostic, not an achievable measured ensemble result.

## Is the correct answer nearby?

- Top-1 accuracy: **72.85%**.
- Top-2 inclusion: **84.96%**; the true class is second on **83 / 186 errors**.
- Top-3 inclusion: **88.76%**.
- Top-5 inclusion: **95.91%**.

The training holdout also improves from **67.88% top-1** to **82.48% top-2**.
These inclusion metrics are not valid replacements for single-label accuracy.
They suggest that many errors involve ranking plausible alternatives.

Most errors are uncertain, rather than highly confident: **162 / 186**
have ensemble maximum probability below 0.5. Only four errors exceed 0.7,
and none exceed 0.9. Mean maximum probability is **0.343 on wrong** versus
**0.593 on correct** predictions. Confidence is still not a guaranteed
correctness probability.

## What the actual images show

The sheets juxtapose the original thumbnail, the actual 64px/squish model
input, and a correctly classified same-class control. Predictions include
the existing horizontal-flip averaging; the displayed input is unflipped.

Examples support more than one failure mode:

- `Oven/00007_2.jpg` and `Radio/00041_2.jpg` show box-shaped appliances with
  panels/buttons: plausible coarse-shape confusion in both directions.
- `Pencil/00051_2.jpg`, `Pencil/00037_2.jpg` and
  `Screwdriver/00031_2.jpg` involve thin diagonal objects whose small tip
  details become less distinct after resizing.
- `Radio/00036_2.jpg` includes multiple pieces of equipment and a cluttered
  scene; some failures therefore involve context or multiple visible items.
- However, `Mouse/00028.jpg` is a large, clear green cartoon mouse predicted
  as pencil, and `Radio/00033.jpg` is a clear boombox icon predicted as mouse.
  All seven networks are wrong on both. Small objects or clutter cannot
  explain every shared failure.
- `Screwdriver/00055.jpg` depicts a powered drill/driver rather than the
  narrow manual-screwdriver control. This illustrates within-class appearance
  and taxonomy breadth, not proof that the supplied label is incorrect.
- `Monitor/00013.jpg` is a stylized coloured outline, unlike many photographic
  displays, and is unanimously misclassified.

These are illustrative confidence-selected examples, not prevalence
estimates or attention maps. We have no bounding-box, object-size or clutter
annotations and have not assigned such labels automatically.

## Image properties and generalization

On evaluation, wrong images tend to be darker, more saturated and have lower
64px edge/sharpness proxies than correct images. These directions persist
after same-class comparisons and broadly agree with the training holdout.

For example, saturation averages **0.206 versus 0.154**, and Laplacian
variance **0.0308 versus 0.0416**, for wrong versus correct evaluation images.
But sparse line drawings and flat icons can also have low edge/sharpness
values; this does not prove that the images are blurred.

Original short-side dimensions are nearly identical (**150.0 versus 149.7px**).
Aspect-distortion association is inconsistent between holdout and evaluation.
There is no clear descriptive evidence that low source resolution or
extreme squish distortion alone is the dominant problem. This does not rule
out a benefit from a future controlled model-input resolution experiment.

Inference-mode accuracy on fitting images is **99.85%** for the full ensemble,
versus **72.85%** on evaluation. The temporary ensemble achieves **99.63%**
on its fitting partition versus **67.88%** on genuinely unseen in holdout.
The substantial generalization gap remains important.

## Gate distinction and next implications

The current gate introduces a separate **31 additional in-domain errors**,
bringing total errors to **217 / 685**. This audit focuses on the **186 raw
object errors**, not those additional gate errors.

Prioritize better separation of similar object shapes and robustness across
photos, drawings/icons and scales. There is also evidence worth investigating
for more reliable ensemble aggregation. However:

- More identical CNNs alone cannot be assumed to fix shared errors.
- Do not select members or special-case classes using evaluation correctness.
- Any aggregation calibration should use independent or cross-fitted
  training-only predictions and be checked against equal averaging.
- Prior augmentation/resolution findings should not be discarded merely
  because examples suggest a hypothesis.
- Object improvements must still be evaluated with out-domain performance
  and recalibrated gating: higher in-domain accuracy alone does not guarantee
  a better assignment score.

This audit identifies hypotheses; it does not establish a causal training
defect. No training changes were tested or adopted.

## Artifacts

`object_error_audit.json` contains complete summaries, voting/correlation
diagnostics, fitting accuracy, confidence buckets and provenance.
`object_error_audit_images.csv` contains all **822** in holdout/evaluation
image records. Class/property CSVs and full 10×10 heldout/evaluation confusion
CSVs preserve the detailed breakdowns.

Image sheets are under `object_error_audit_images/`; their exact selected
paths and same-class controls are in the JSON. Immutable history and the
experiment ledger track the run. Production source and all 17 audited CNN
checkpoint hashes were verified unchanged. Existing temporary-object
out-holdout anti-loss exposure remains unchanged.

All **122 tests** pass in both the original Python 3.12 environment and the
Python 3.13 Colab-compatible environment, with strict deprecation/future
warning checks in the latter.

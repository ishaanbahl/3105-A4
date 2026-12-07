# Where the current model loses assignment points

Source: cached seven-CNN, anti-weight 0.3, 1×1 baseline; 685 in-domain and
528 out-domain evaluation images. Diagnostic only: no fitting, threshold
recalibration, member selection, or submitted configuration changes.
Reproduces **61.1146%**. Counts use float64 arithmetic; insignificant float32
rounding differences from preceding reports are below 0.00001 percentage points.

## Score decomposition

Starting from a hypothetical score of 100:

- Object recognition mistakes before gating cost **29.0511 points**:
  **486/685 correct (70.9489%)**, **199 mistakes**.
- In-domain gating costs another **2.7737 points**:
  flags 29 in images, destroys **19 correct answers**, rescues none;
  final **467/685 correct (68.1752%)**.
- Remaining out-domain penalty costs **7.0606 points**:
  final out accuracy **146/528 = 27.6515%**, rather than the target 10%.

**100 − 29.0511 − 2.7737 − 7.0606 = 61.1146.**
These are loss attributions, not independently attainable improvements:
changing object predictions can change out accuracy and the cost of gating.
The object generalization deficit is the largest component.

The temporary object ensemble also shows a large independent in-domain gap:
**98.7179% fitting vs 67.1533% held-out accuracy**, on **137** held-out images.
This motivates studying generalization, but does not by itself prove a
particular cause such as excessive epochs.

## Is the gate worth keeping?

Yes, for these cached predictions. Before gating, out accuracy is
**229/528 = 43.3712%**. The gate destroys 85 correct out answers but
rescues two, reducing correct answers by 83. The weighted benefit is
**6.2879 points**, exceeding its **2.7737-point** in cost.

Removing the gate gives **57.6004%**, versus **61.1146%** with it:
the gate's net benefit is **3.5142 points**.

Among the five thresholds already calibrated on training data, scores at
0% / 1% / 2% / 3% / 5% budgets are
**57.6004 / 59.7382 / 60.1391 / 61.1146 / 61.0018%**.
The currently selected 3% budget is also best on this diagnostic comparison.
This is not a search for a new evaluation-tuned threshold, nor proof that
no other threshold could help.

## What could the domain side theoretically recover?

- Removing only net in-domain gate damage, with out predictions unchanged:
  **63.8883%** score (**+2.7737 points**). Requires unavailable domain knowledge.
- Setting out accuracy to exactly 10%, leaving current gated in accuracy:
  **68.1752%** score (**+7.0606 points**). An idealized reference, not a method.
- Keeping raw in accuracy and hitting exactly 10% out:
  **70.9489%** score (**+9.8343 points**). Not a guaranteed attainable bound
  for every gating rule; in particular a gate can occasionally rescue mistakes.
- Giving the current least-likely rule perfect domain labels instead:
  **67.7822%** score. It gates every out image, giving **2.0833%** out
  accuracy, which is below 10% and incurs a penalty again.

Perfect binary domain recognition and maximum assignment score are different
objectives. The domain side has material headroom, but the current object
recognizer still limits performance even in idealized domain scenarios.

## Are seven CNNs making the same mistakes?

Of the **199 object-only in mistakes**:
- **113** are wrong in every member.
- **86** have at least one member with the correct top prediction, but
  probability averaging produces the wrong class.

Mean pairwise prediction agreement is **76.6771%**; binary-error correlation
is **0.6809**. A fictional label-aware selector choosing a correct member
whenever possible would achieve **83.5036%** raw in accuracy.
That is not a deployable selector, not promised improvement, and not a
universal upper bound for arbitrary probability fusion.

The same phenomenon exists on the training-only holdout: **45** ensemble
mistakes, **24** wrong in every member, **21** with some correct member.
Its label-aware member selector would achieve **82.4818%**, versus the
actual **67.1533%**. Thus complementary predictions are not solely an
evaluation-set observation.

The averaged model places the true class in its top two **82.9197%** of the
time and top three **88.7591%**. This diagnoses ranking ambiguity; the
assignment still requires one predicted class.

## Error examples, not class-specific rules

Largest directed raw confusions: Radio→Oven **14**, Pencil→Screwdriver **10**,
Monitor→Oven **9**, Screwdriver→Pencil **9**. The weakest class by raw
accuracy is Radio (**24/56 = 42.86%**). Class names were read from metadata,
not encoded in the algorithm. These are inspection leads, not grounds for
hardcoded class weights, mappings or TA-dataset assumptions.

## Recommended next steps

1. **Cheap first probe: better use of existing members.** Compare uniform
   averaging with strongly regularized learned fusion using training-only
   predictions. Fusion fitting and its assessment/tau calibration must have
   separate data or proper cross-fitting; fitting weights on the calibration
   labels would make those object predictions non-held-out. The 86/21 examples
   motivate the test but do not establish that learnable fusion will help.
2. **Target individual generalization.** Record temporary-model fitting and
   held-out learning curves/checkpoints across the existing 40-epoch recipe.
   Then isolate checkpoint/regularization choices rather than blindly adding
   members or transformations. Test whether validation degrades while fitting
   improves before attributing the gap to overtraining.
3. Keep the current gate and domain recipe as controls; another tau-only
   adjustment has weak evidence here. Score every candidate end-to-end,
   since better raw in recognition can also increase out correctness.

The 137-image holdout is noisy: one prediction is **0.7299 points**.
Previous evaluations have been reused across many experiments, so this is not
a new blind test or evidence of dataset-independent gains. Existing production
out-holdout anti-loss exposure remains unchanged and is documented in prior
reports; no correction is silently bundled into this audit.

## Reproduction and tracking

`python experiments/combined/audit_score_bottleneck.py` reads existing caches
only, verifies current settings and both dataset fingerprints, and fails
instead of retraining if a required cache is absent. Detailed counts,
per-member/per-class metrics, all 21 pairs, fixed threshold comparisons and
source paths are in `score_bottleneck_audit.json`; the run is archived in
immutable history and the experiment ledger.

All **84** combined regression tests pass, including five tests covering loss
arithmetic, gate damage/rescue, threshold equality, disabled gates and class
masking. `A4codes.py` is unchanged by this audit.

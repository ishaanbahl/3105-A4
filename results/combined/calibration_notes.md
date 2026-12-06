# Threshold calibration protocol

The pre-fix implementation is preserved at
`experiments/combined/calibration_baseline.py` (source commit
`77aa608c222572c1b29871bdf5420fc6cebcabd7`).

## Controlled ablation

Run `python experiments/combined/compare_calibration.py`.

- A: original threshold endpoints and no persistent disabled-gate protection;
  object calibration predictions come from the full-data ensemble.
- B: positive-infinity disabled threshold and persistent disabled-gate protection;
  same object predictions as A.
- C: B plus temporary-object predictions on an unseen, stratified 20% subset.

All three use identical domain weights, the same stratified in-domain and random
out-domain partitions, identical fusion normalization and the same final
five-network object ensemble. The seed is 42 (successive network seeds 42–46
for objects and 42–44 for domains). This isolates calibration behavior. It is not a
bit-for-bit reproduction of historical scores: historical domain splits were
unstratified and did not match the refinement holdout.

Normalization, CNN fitting and sklearn fitting for the domain model exclude
both calibration subsets. In C, temporary-object fitting and its channel
normalization also exclude in-domain calibration images. Each class contributes
approximately 20% to validation; singletons remain training-only.

Training times in the ablation sum the stages each configuration needs.
Identical deployed object/domain fits are reused, rather than trained three
times. C includes the extra temporary-object fit. Evaluation time is excluded.
These are local Apple-MPS timings, not a Colab benchmark. The fresh end-to-end
verification took approximately nine minutes, below the 30-minute target
locally; runtime on the TA hardware and dataset size has not been measured.

## Deployment and refitting

`learn()` uses C. It freezes tau, then trains the deployed object ensemble on
all labelled training images. The gate's score distribution is unchanged by
this refit because the domain model is not refit.

The temporary object's correctness and confidence distributions need not equal
those of the final object trained on more images. Consequently its estimated
gating cost is still a proxy, not an unbiased guarantee for the deployed model.
Refitting uses all labelled data without using evaluation labels to compensate
for this difference. Extra temporary training uses the same five networks and
training hyperparameters, not a smaller calibration architecture.

## Out-domain proxy limitations

The out-domain training images have domain labels but no object labels.
MSP is the predicted top-class probability, not observed correctness. A network
can be confidently wrong after domain shift. The heuristic combines MSP on
ungated out-domain images with chance accuracy on randomized images.

Without out-domain object labels, actual out-domain object accuracy is not
identifiable: the same images and predictions can be paired with different
unknown labels, producing different accuracies. Candidate training-only
alternatives have additional assumptions:

- Calibrating confidence against held-out in-domain correctness assumes the
  confidence/correctness relationship transfers across domains.
- Committee agreement measures consistency, not correctness; all models can
  agree on a wrong label.
- Pseudo-label accuracy measures agreement with the model's own predictions.
- A fixed assumed out-domain accuracy supports sensitivity analysis but is not
  a measurement.

None establishes a more reliable out-domain accuracy estimate from the
available labels alone. No replacement proxy is introduced. The A/B/C
experiment assesses the existing proxy with and without honest in-domain
predictions; out-domain evaluation labels are used only for final reporting.
Earlier MSP sweeps calibrated on fitted training predictions cannot establish
how MSP would perform under an honest holdout protocol.

Chance in the proxy is `1 / number_of_classes` (0.1 for the assignment's ten
classes); the prediction code derives the random class range from the supplied classes.

## Endpoint and fallback checks

`calibrate_threshold(scores, 0)` returns positive infinity even for unbounded
fused scores. A full budget returns negative infinity, covering negative
standardized scores too. Initial, not-yet-calibrated domain models also use
positive infinity. Weak-separation fallback returns before refinement loads
images or fits fusion statistics. Tests cover the legacy metadata flag as well
as the explicit disabled flag.

`python -m unittest discover -s experiments/combined -p test_calibration.py`

Final headline numbers come from a fresh
`python experiments/combined/run_eval.py`, saved in `full_eval_latest.json`.
No configuration is selected dynamically using evaluation results.

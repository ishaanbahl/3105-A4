# Heterogeneous object ensemble experiment

## Fixed design

This is an isolated experiment. `A4codes.py`, `learn()`, the production object
ensemble, and the domain architecture are unchanged.

Every ensemble has five members with seeds 42–46 in corresponding positions.
Probabilities are averaged equally, with the existing full-image + horizontal
flip inference. All networks are trained from scratch.

- A, homogeneous baseline: five default SmallCNNs.
- B, training diversity: default SmallCNN; SGD SmallCNN; gentle-crop SmallCNN;
  SmallCNN without label smoothing; SmallCNN with dropout 0.5.
- C, architecture diversity: default SmallCNN; width-16 SmallCNN; width-48
  SmallCNN; three-block SmallCNN; default SmallResNet.
- D, mixed diversity: default SmallCNN; SGD SmallCNN; gentle-crop SmallCNN;
  three-block SmallCNN; default SmallResNet.

Unspecified settings match the current recipe: 64px squish, Adam, 40 epochs,
width 32, four SmallCNN blocks, dropout 0.3, label smoothing 0.1, and flip
augmentation. The gentle crop samples scales 0.8–1.0. SGD uses momentum 0.9,
Nesterov, learning rate 0.05, weight decay 0.0005, and 80 epochs, allowing more
optimization time without the earlier 150-epoch cost. Thus B and D compare
training recipes, not an isolated optimizer change with equal compute.

Members and ensembles were fixed before this run's evaluation predictions.
There is no evaluation-driven member selection, weighting, or threshold search.

## Calibration and leakage controls

The original shared stratified 80/20 split is reused. Each member has:

1. A temporary fit on only the in-domain training partition.
2. Predictions on unseen in-domain and out-domain calibration partitions.
3. A final fit on all labelled in-domain training images.

For each fixed ensemble, equal-averaged temporary predictions feed the existing
object-aware selector with configuration D's budgets: 0%, 1%, 2%, 3%, 5%.
Thresholds are frozen before evaluation is read. Zero budget uses positive
infinity, and a domain model disabled for weak separation remains disabled.
The same previously fitted domain model and its cached scores are used throughout;
domain calibration images were excluded from its fitting.

The out-domain confidence proxy remains heuristic: without object labels,
maximum softmax confidence does not reveal out-domain correctness. Also,
temporary models use fewer training images than deployed full-data models.
Neither limitation is eliminated by ensemble diversity.

Baseline identity is checked against cached homogeneous held-out predictions
and a dynamically reconstructed baseline score, not a hardcoded dataset result.
The experiment does not recalibrate in `compute_accuracy()`.

## Reuse, measurements, and interpretation

The union is 13 distinct members: five existing baseline members and eight new
variants. Each variant is fitted once per full/temporary subset and reused
across ensembles. Checkpoints and individual predictions are content/source-keyed
under the ignored `results/combined/.cache/` directory.

Run:

```bash
python experiments/combined/experiment_heterogeneous_objects.py
```

Use `--result-name heterogeneous_objects_warm` for a separately archived repeat.
Raw output includes JSON plus ensemble, individual, pairwise, and contribution
CSVs. Every complete run is also appended to `history/` and the experiment ledger.

- `training_seconds` is the sum of original full-object, temporary-object, and
  shared domain fit timings for that pipeline, even on a cached repeat.
- `wall_seconds` is actual script elapsed time, including shared work/cache I/O.
- `object_eval_inference_seconds` sums measured individual object inference on
  both evaluation datasets; it excludes reused domain inference and data loading.
- The replay additionally benchmarks the same frozen domain model once, checks
  its scores against the cache, and records `domain_eval_inference_seconds`.
  `eval_inference_seconds` sums object and domain forward timings (not loading).
  This benchmark does not refit or recalibrate the domain model.
- Cached timings retain the original measurement and are not fresh benchmarks.
  Local Apple MPS times do not establish Colab runtime.
- Pairwise prediction agreement and binary-error correlation quantify similarity.
  Correlation is undefined (`null`) for constant error vectors.
- Unique rescues count images only that member gets right; oracle accuracy asks
  whether *any* member is right. Neither guarantees probability averaging can
  exploit that correctness.
- Leave-one-out comparisons remove one member and re-average four probabilities.
  They diagnose contributions; final A–D comparisons always use five members.
- Diversity is recorded on unseen training calibration data and both evaluation
  datasets. Evaluation diagnostics do not feed fitting or dynamic calibration.

One fixed split and one seed set support a controlled comparison, not a guarantee
of robustness on new datasets. These results do not support replacing the
production ensemble. The completed comparison is recorded in
`heterogeneous_objects_summary.md`.

# Conservative FPR budget experiment

Run from the repository root:

```bash
python experiments/combined/sweep_conservative_budgets.py
```

This is an isolated local experiment. It does not change `OBJECT_SETTINGS`,
domain architectures, the default budget grid, `learn()` or `compute_accuracy()`.

## Comparisons

- A: original endpoint/disable behavior; fitted-object calibration predictions.
- B: endpoint/disable fixes; fitted-object calibration predictions.
- C: proper held-out object predictions; budgets 0%, 5%, 10%, 15%, 20%, 30%.
- D: C with budgets 0%, 1%, 2%, 3%, 5%.
- E: C with budgets 0%, 1%, 2%, 3%, 5%, 7.5%, 10%.

Only the final object-aware threshold candidate grid changes in D/E. The
adaptive domain model is fitted and selected once, with its existing settings.
Every configuration shares those exact domain weights, the final object weights,
seed 42 and the same stratified split used by `calibration_split()`.

The temporary object has five CNNs trained on the 546 fitting images. Its
predictions on 137 unseen in-domain and 105 out-domain calibration images select
tau for C/D/E. Both domain calibration subsets are excluded from domain fitting.
The deployed object has five CNNs trained on all 683 labelled training images.

All thresholds are frozen before evaluation images, labels or predictions are
accessed. Eval labels measure assignment performance only.

## Reusable artifacts

Models and predictions are cached under `results/combined/.cache/`, which is
gitignored and never consulted by the assignment's `learn()`.

- Each object CNN has its own CPU checkpoint, keyed by training data, training
  implementation/settings and seed. Expanding a committee reuses completed
  members; changing test-time views does not retrain them.
- Full-data and temporary objects have separate checkpoints and datasets.
- The adaptive domain model has a separate checkpoint.
- Training calibration predictions and evaluation predictions are separate
  cached artifacts. Changing evaluation data does not invalidate fitting or
  calibration predictions.
- Image-content hashes, relevant source code, settings, torch/sklearn versions
  and device type guard reuse. Model writes use temporary files and atomic
  replacement, so an interrupted build can resume from completed members.
- The D/E grids are not in fitted-model or prediction keys. Changing a final
  threshold grid requires only a cached sweep.

The first run still needs fitting because earlier runs did not save checkpoints.
Subsequent runs of the command reuse predictions without fitting or neural
inference. Local model checkpoints contain Python objects; load only these
locally created artifacts, not arbitrary downloaded checkpoint files.

## Recorded runtime

`calibration_abcde.json` contains the results, cache hits/misses, settings,
fingerprints and actual command wall time. The CSV contains a flat comparison.

- `required_fit_seconds`: measured training cost of the components a
  configuration needs, including the temporary ensemble for C/D/E. Shared fits
  are measured once, not repeated per configuration.
- `calibration_seconds`: training-only threshold selection.
- `evaluation_seconds`: metrics from frozen predictions.
- `sweep_seconds`: calibration plus evaluation, with no fitting/inference.
- `wall_seconds`: this command's actual elapsed time, including cache creation
  or loading, fingerprinting and prediction generation.

The output is in A/B/C/D/E order, not ranked to select a winner using eval data.
The out-domain correctness proxy is unchanged; limiting budgets does not make
MSP an unbiased accuracy estimate or guarantee a population FPR bound.

Single-split results cannot establish robustness on other TA distributions.
Any observed improvements should be described as results on this fixed split.

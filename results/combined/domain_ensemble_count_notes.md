# Domain CNN count: controlled 3 / 5 / 7 comparison

## What varies

Only the size of the domain CNN committee varies:

- 3: seeds 42–44, original checkpoint.
- 5: seeds 42–46.
- 7: seeds 42–48.

Committees are nested: the seven-model committee contains the exact five-model
committee, which contains the exact original three. Only four new CNNs need
training. Each additional member uses the original SmallCNN, width 32, three
blocks, dropout 0.3, Adam, learning rate 0.001, weight decay 0.0001, batch size 32,
30 epochs and per-step cosine scheduling. No new augmentation is introduced.

The original domain code averages probabilities equally. Learned feature
embeddings are also averaged, retaining 128 dimensions rather than concatenating.
Parameter totals for 3/5/7 CNNs are 863142 / 1438570 / 2013998 respectively;
parameters per network remain 287714. Handcrafted features remain
color/HOG/LBP, 2015 dimensions, or 2143 when combined with the CNN embedding.
None of the experimental FFT/sharpness/Haar features is enabled.

## Fixed controls

- Seven unchanged object CNNs, flip + 15% color jitter, 64px/squish and flip TTA.
  Both held-out and evaluation object predictions are reused without inference
  or training.
- Domain inputs remain 64px/pad, directly loaded from original files.
- The same shared stratified split is used: 546/137 in-domain fitting/validation
  and 421/105 out-domain fitting/validation images.
- Normalization is fitted only on domain fitting rows. Gradients use only
  fitting indices; the existing validation rows are not used in CNN optimization.
- Every count competes using the original eight adaptive candidates: CNN
  probabilities, individual color/HOG logistic regressions, handcrafted
  logistic regression/HGB, CNN-embedding logistic regression, and hybrid
  logistic regression/HGB. No candidate family is added or removed.
- All seven sklearn pipelines are refitted for 5 and 7 CNNs. In particular,
  CNN-derived heads cannot reuse the three-model classifier because the
  averaged embedding changes. Handcrafted feature arrays are shared across
  counts; CNN-embedding caches are segregated by count.
- Adaptive low-FPR scoring, generalization-gap penalty, score orientation/fusion,
  weak/disabled-gate safeguards and conservative object-aware calibration
  budgets (0%, 1%, 2%, 3%, 5%) are unchanged.
- Each count's tau is dynamically recalculated using genuine held-out temporary
  object predictions. All models and thresholds are frozen before evaluation
  images or evaluation labels are loaded.

## Efficiency, results and limitations

New members are cached separately by training data content, split, training
function/source, settings, original backbone, seed, device and Torch version.
The first three are reused, not retrained. New member checkpoints are shared
between the five- and seven-model arms. Once members are prepared, a runtime
guard prevents adaptive selection from accidentally retraining them.

Fitted heads/calibration and evaluation scores are cached separately. Cache keys
include source/settings and evaluation content as appropriate. The original
three-model baseline is checked against the adopted 59.0138% result.

Reports include held-out and evaluation AUC, TPR at training FPR targets of
1%, 2%, 3%, 5%, actual evaluation FPR/FNR, gated accuracies, assignment score,
tau, selected budget, fitting gaps, member fitting costs and inference time.
Evaluation operating thresholds come exclusively from training validation;
evaluation never recalibrates them.

Training runtime is reported as a **conservative component-based projection**:
historical full+temporary object fitting and original domain fitting, plus
additional member fitting and replacement adaptive-head fitting. This includes
the superseded original selector cost rather than silently pretending to know
its exact end-to-end replacement cost. Calibration and evaluation are reported
separately. Actual shared research wall time and each new member's measured
cost are also saved. Local MPS measurements are not a Colab benchmark.

This is one nested-seed experiment on the existing fixed holdout, not multiple
independent replications. More CNNs do not guarantee better low-FPR ordering or
a better assignment score, even if they improve AUC. The submitted default
remains three domain CNNs until the results are reviewed.

## Reproduction

```bash
.venv/bin/python -m unittest discover -s experiments/combined -p 'test_*.py'
.venv/bin/python experiments/combined/domain_ensemble_count.py
.venv/bin/python experiments/combined/domain_ensemble_count.py --result-name domain_ensemble_count_warm
```

See `domain_ensemble_count_summary.md` for measured results. Raw outputs and
immutable history entries are saved under `results/combined/`.

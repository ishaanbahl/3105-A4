# Domain selector and spatial-pooling experiment

Production was unchanged at the completion of this experiment; its adopted
baseline was **62.1901%**. The user subsequently authorized adopting 2×2
domain pooling with the original selector; see `domain_pooling_adoption.md`.
The experimental domain-pooling alternative achieved **62.7757%**, a gain
of **0.5856 percentage points** on the existing evaluation sets.

## Frozen comparison

- A: original selector, original 1×1 domain pooling — score **62.1901%**.
- B: low-FPR selector, original 1×1 domain pooling — score **62.1901%**.
- C: original selector, 2×2 domain pooling — score **62.7757%**.
- D: low-FPR selector, 2×2 domain pooling — score **62.7757%**.

Both selectors chose `cnn_ensemble_proba` within each pooling configuration.
Thus selector replacement did not change predictions, thresholds or scores.
All eight candidates were considered; the lightweight classifier heads were
refitted once because the original caches retained only the winner.

The alternative ranking was fixed before new evaluation: mean held-out TPR
at 1%, 2%, 3% and 5% FPR, minus the existing
`0.5 * max(0, fitting_AUC - heldout_AUC - 0.03)` penalty. Ties use higher
held-out AUC, smaller gap, then original candidate order. Broad threshold
utility was removed from candidate ranking only. Gate calibration retained
its original training-only object-aware proxy and budgets 0/1/2/3/5%.

## Accuracy and operating-point trade-off

For A/B versus C/D:

- Object-only in accuracy: **72.8467% → 72.8467%**.
- Object-only out accuracy: **46.5909% → 46.5909%**.
- Gated in accuracy: **69.7810% → 68.3212%** (478 → 468 correct / 685).
- Gated out accuracy: **28.9773% → 23.8636%** (153 → 126 correct / 528).
- Actual evaluation FPR: **4.2336% → 7.0073%**.
- Actual evaluation FNR: **67.2348% → 55.4924%**.
- Selected validation FPR budget: **3% → 5%**.
- Selected tau: **0.8176280260 → 0.8023389578**.

Lower out-domain object accuracy helps this assignment while it remains
above the 10% target. The reduction in its penalty exceeded the loss of
in-domain accuracy, producing the net score gain. A selected validation
budget is not a guarantee of the same FPR on evaluation or unseen datasets.

## Domain separation and overfitting

- Fitting ROC-AUC: **0.931382 → 0.999635**.
- Held-out ROC-AUC: **0.821411 → 0.832951**.
- Fitting-minus-heldout AUC gap: **0.109971 → 0.166684**.
- Held-out TPR at 1% FPR: **21.9048% → 18.0952%**.
- Held-out TPR at 2% FPR: **27.6190% → 35.2381%**.
- Held-out TPR at 3% FPR: **32.3810% → 40.9524%**.
- Held-out TPR at 5% FPR: **38.0952% → 55.2381%**.

Spatial pooling improves detection at 2–5% FPR, but not at 1%.
Its much higher fitting AUC and wider generalization gap show increased
overfitting, despite the modest evaluation score improvement.
This is one matched experiment, not evidence of a guaranteed gain on TA data.

## Controls, dimensions and cost

Seven adopted 2×2-pooling object CNNs, anti-loss weight, mixed-domain BN,
flip/color augmentation, object predictions and least-likely-class gating
were unchanged. Object held-out accuracy consequently remains **67.8832%**.
Domain resolution stayed 64px/pad, with three CNNs, seeds 42/43/44, unchanged
30-epoch optimizer recipe and no augmentation. Shared fitting/validation
indices were preserved: in 546/137, out 421/105. Domain normalization,
CNN fitting, scalers and classifier heads used fitting partitions only.

Only the domain classification head changed: 128 → 512 inputs,
258 → 1,026 head parameters, and 287,714 → 288,482 total parameters per CNN.
CNN embeddings remain **128-dimensional**, because `embed()` still uses
global average pooling and the three embeddings are averaged.
Handcrafted feature dimensions are unchanged.

Only **three new domain CNNs** were trained; no object CNN was retrained.
Their combined fitting took **81.62s**; the complete incremental experiment
took **102.66s**, excluding Python/import startup. Cached replay took
**1.67s**, matched all reported accuracy/threshold/separation metrics exactly,
and performed zero new fits.

Projected complete object-plus-domain fitting is about **15.01 minutes**
for A/B and **14.69 minutes** for C/D. These mix historical object/baseline
fits with new local MPS domain timings, not matched fresh whole-pipeline
or Colab measurements; the small timing difference is not a speedup claim.
Domain evaluation inference took roughly 0.83–1.12s for all 1,213 images;
object inference was reused and is not included in that number.

The known temporary-object out-holdout anti-loss exposure remains unchanged,
as previously requested. This experiment neither corrects nor conceals it;
domain calibration images remain excluded from domain fitting.

## Reproducibility

Run `.venv/bin/python experiments/combined/domain_low_fpr_pooling.py`.
The original Python 3.12.16 / torch 2.5.1 / MPS stack was retained for
matched checkpoint comparisons. The production requirements were not changed.

Full metrics, candidate rankings, checkpoint hashes and cache provenance:
`domain_low_fpr_pooling.json`, `.csv`, and `_candidates.csv`.
Training-only decisions were written to `_protocol.json` and `_frozen.json`
before the first evaluation. Both executions are preserved in immutable
`history/` records and `experiment_ledger.csv`. The latest JSON preserves
the initial execution cost under `first_run`.
The initial history entry included one-off cache-reconstruction head cost
in B's projected training time; the latest report removes that double count.
Accuracy, separation, thresholds and predictions did not change.

All 101 tests pass in both the original environment and the Python 3.13.16
Colab-compatible environment, including strict deprecation/future-warning
checks in the latter. Original object/domain checkpoint hashes and baseline
domain tensor states remain unchanged; `A4codes.py` was not edited.

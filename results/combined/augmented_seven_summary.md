# Adding diversity to the strong seven-CNN ensemble

## Outcome

The original seven standard CNNs still win. Neither adding diverse members nor
reducing their aggregate weight to 20% improved the assignment score here.
The submitted model is unchanged (still five CNNs); seven is the best measured
experimental baseline, not an already-adopted production setting.

Final gated in-domain / out-domain accuracies, assignment score, and projected
independent pipeline fitting time:

- **A — seven standard:** **68.6131% / 34.6591%**;
  score **58.7495%**; **547.21s (9.12 min)**.
- **B — seven + three diverse:** **67.8832% / 34.8485%**;
  score **57.9438%**; **915.59s (15.26 min)**.
- **C — seven + all eight diverse:** **67.5912% / 34.6591%**;
  score **57.7276%**; **1278.70s (21.31 min)**.
- **D — C's members, 80/20 group weighting:** **67.5912% / 34.4697%**;
  score **57.8034%**; **1278.70s (21.31 min)**.

Relative to A, scores fell by **0.8057 / 1.0219 / 0.9461 percentage points**
for B/C/D. D's small out-domain improvement does not compensate for its loss
of in-domain accuracy. The additional projected computation is not justified
by any of these results.

Before gating, in/out object accuracies were A **70.8029% / 49.6212%**,
B **70.0730% / 50.0000%**, C **69.7810% / 49.2424%**, and
D **69.7810% / 48.8636%**.

All four independently selected **3%** from the unchanged conservative budgets,
with **tau 0.817628026008606**. Actual evaluation FPR was **4.2336%** and
FNR **67.2348%** for all four. Thus no difference is caused by changing the gate.

## Exact compositions and weights

Standard members are baseline seeds **42–48**, unchanged from the seven-CNN trial.

B's fixed trio is **SGD SmallCNN (43), gentle-crop SmallCNN (44), SmallResNet
(46)**. This was specified before this comparison ran to represent optimizer,
augmentation and architecture diversity, not selected by evaluating all triples.

All eight diverse members in C and D are: SGD, gentle crop, no label smoothing,
dropout 0.5, width 16, width 48, three-block SmallCNN, and SmallResNet. Their
recipes/checkpoints are exactly those of the previous diversity experiment.

A/B/C use equal per-model probability averages. Therefore B gives the standard
group **70%** and the diverse group **30%**; C gives them **46.67% / 53.33%**.
D instead computes **0.8 × mean(seven standard probabilities) +
0.2 × mean(eight diverse probabilities)**. It is an aggregate group weighting,
not an 80/20 weight applied separately to every member. C and D have identical
training/inference cost because every member is still needed.

## Leakage controls, reuse and runtime

The comparison took **0.271s internally**, using cached predictions only:
**zero new fitting and zero neural inference**. All 15 required members were
already available. No architecture, training recipe, data split, domain model
or calibration policy was changed.

Each blend was applied to the corresponding temporary-model predictions on
the original shared unseen training holdouts. All four taus were frozen before
evaluation predictions were loaded. No evaluation labels fit weights, choose
members or calibrate thresholds. The inherited out-domain softmax-confidence
proxy remains heuristic; it was not replaced or tuned in this experiment.

Projected fitting times sum original full-object, temporary-object and shared
domain fit timings, counting every required model once per full/temporary fit.
They are local Apple MPS estimates for an independent pipeline, not the actual
cost of this cached sweep or freshly measured full-`learn()` wall times.
Colab was not benchmarked.

Recorded projected object-plus-domain inference on both evaluation sets is
A **6.94s**, B **11.66s**, C/D **17.08s**, excluding loading and blend/gating
overhead.

These are four prescribed blends on one split/seed set. They do not prove that
every possible diverse trio or weight would fail; no additional evaluation-
driven weight search or member selection was performed.

## Reproducibility and artifacts

```bash
python experiments/combined/augment_strong_ensemble.py
```

The runner has no retraining/inference fallback. It requires the existing
content/source-keyed caches, preventing an unexpectedly expensive rerun.
The baseline guard reproduced the earlier seven-CNN metrics exactly and
checked dataset signatures, domain identity and split indices.

- `augmented_seven.json`: all candidates, memberships, weights, cache provenance,
  split indices, projected runtimes and metrics.
- `augmented_seven.csv`: flat A–D comparison.
- `augmented_seven_warm.*`: independent cache replay.
- `history/` and `experiment_ledger.csv`: timestamped results and code provenance.

All **23 unit tests** passed, including explicit checks of membership counts,
group weights and normalized probability blending. No linter errors were found.
Replay took **0.270s** internally: every cache hit, all A–D metrics matched
exactly, and no fitting or neural inference occurred.

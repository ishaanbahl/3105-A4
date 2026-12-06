# Domain training augmentation: retain the unaugmented baseline

## Result

Existing domain CNN training had **no augmentation**. All four additions were
tested separately, with three domain CNNs, seeds 42–44 and unchanged
training/validation/calibration settings.

- **A, none:** assignment score **59.0138%**.
- **B, horizontal flip:** **58.8347%**, **−0.1792 percentage points**.
- **C, rotation ±10°:** **57.7796%**, **−1.2342 points**.
- **D, translation ±5%:** **57.4323%**, **−1.5815 points**.
- **E, color jitter 10%:** **58.6627%**, **−0.3511 points**.

None improves the assignment score. **Submitted defaults remain unchanged**:
seven object CNNs with flip + 15% color jitter, object 64px/squish, three
unaugmented domain CNNs at 64px/pad, conservative dynamic calibration.

Object-only performance stays **71.6788% in / 51.1364% out** throughout.
This is one matched three-seed experiment and fixed holdout, not multiple
independent replications. The small flip-versus-baseline score difference should
not be interpreted as a precisely established population-level disadvantage.

## Full selected-model metrics

TPR values below are at heldout **1% / 2% / 3% / 5% FPR targets**.
Fitting/heldout AUC and gaps refer to the final score used by the gate, including
the unchanged optional fusion step. Raw adaptive-candidate metrics are retained
separately in the candidate audit.

### A — no domain augmentation
- Model: CNN probability ensemble.
- Fitting AUC **0.931382**, heldout AUC **0.821411**, gap **0.109971**.
- TPR: **21.90% / 27.62% / 32.38% / 38.10%**.
- Budget **3%**, tau **0.817628026008606**.
- Actual evaluation FPR **4.2336%**, FNR **67.2348%**, AUC **0.812287**.
- Gated in **69.6350%**, out **36.5530%**, score **59.0138%**.

### B — horizontal flip
- Model: CNN probability ensemble.
- Fitting AUC **0.911914**, heldout AUC **0.814460**, gap **0.097454**.
- TPR: **20.95% / 27.62% / 30.48% / 38.10%**.
- Budget **3%**, tau **0.8416181802749634**.
- Actual evaluation FPR **2.6277%**, FNR **73.8636%**, AUC **0.809926**.
- Gated in **70.3650%**, out **38.8258%**, score **58.8347%**.

### C — gentle rotation
- Model: logistic regression on learned CNN embeddings, fused with CNN scores.
- Fitting AUC **0.913706**, heldout AUC **0.794161**, gap **0.119546**.
- TPR: **8.57% / 13.33% / 27.62% / 36.19%**.
- Budget **3%**, tau **2.641387701034546**.
- Actual evaluation FPR **2.7737%**, FNR **75.9470%**, AUC **0.800467**.
- Gated in **70.2190%**, out **41.0985%**, score **57.7796%**.

### D — gentle translation
- Model: HGB on CNN+color+HOG+LBP features, fused with CNN scores.
- Fitting AUC **0.999996**, heldout AUC **0.817032**, gap **0.182964**.
- TPR: **20.00% / 28.57% / 29.52% / 37.14%**.
- Budget **2%**, tau **17.11002540588379**.
- Actual evaluation FPR **1.1679%**, FNR **79.5455%**, AUC **0.810211**.
- Gated in **71.3869%**, out **44.8864%**, score **57.4323%**.

### E — mild color jitter
- Model: CNN probability ensemble.
- Fitting AUC **0.949275**, heldout AUC **0.818352**, gap **0.130922**.
- TPR: **19.05% / 20.00% / 22.86% / 42.86%**.
- Budget **5%**, tau **0.8180122971534729**.
- Actual evaluation FPR **5.1095%**, FNR **61.5530%**, AUC **0.822404**.
- Gated in **68.9051%**, out **35.6061%**, score **58.6627%**.

C/D tau values exceed 1 because fusion produces standardized scores, not
probabilities. These are valid stored training-only thresholds.

## Interpretation

- **Flips reduce the gap without improving heldout separation.** Both fitting
  and heldout AUC fall. TPR is unchanged at 2%/5% and lower at 1%/3%.
  Its 0.7299-point in-accuracy gain is outweighed by 0.9091 points of additional
  out-domain penalty, for a 0.1792-point net score loss.
- **Rotation/translation do not improve the raw CNN separator.** Before
  adaptive replacement/fusion, CNN heldout AUC is **0.777338 / 0.786305**,
  versus **0.821411** for A; fitting AUC falls to **0.884407 / 0.881727**.
  Their smaller raw-CNN AUC gaps are not evidence of improved separation.
  The existing adaptive selector switches to embedding/hybrid heads, but the
  final assignment score still trails A.
- **Color jitter improves the 5%-FPR heldout operating point and evaluation
  AUC, not the tighter heldout operating points or score.** Evaluation AUC is
  **0.822404** versus A's **0.812287**, yet lost in-domain accuracy outweighs
  the out-domain penalty reduction.
- Merely shrinking an AUC gap, increasing overall AUC, or improving a single
  operating point is insufficient. None demonstrates a useful overall
  improvement under the unchanged low-FPR/calibration policy.

No configurations, thresholds or adaptive selection choices were changed after
evaluation was read. The full A–E training decisions were frozen first.

## Runtime and controls

- Actual shared research wall: **460.14 seconds (7.67 minutes)**.
- New domain CNNs trained: **12** (three each for B–E); original three reused.
- New object fitting and inference: **zero**.
- Measured domain fitting A/B/C/D/E:
  **105.42 / 90.74 / 99.59 / 118.42 / 115.56 seconds**.
  A is historical; B–E are measured CNN fitting plus adaptive fitting/scoring.
- Projected full+temporary-object-plus-domain fitting:
  **673.90 / 659.21 / 668.06 / 686.89 / 684.04 seconds**
  (**11.23 / 10.99 / 11.13 / 11.45 / 11.40 minutes**).
- Separate gate-calibration/report-scoring cost:
  **1.86 / 1.70 / 5.44 / 11.27 / 1.88 seconds**.
- Domain evaluation inference:
  **1.00 / 1.03 / 2.77 / 6.06 / 0.91 seconds**, plus **0.58s** shared loading.

These are local MPS times, not Colab measurements or new complete `learn()`
wall-clock runs. Historical A timing and hardware/run variation mean the
slightly shorter B/C fitting time does not establish an augmentation speedup.

Padding-safe wrappers delegate transformations to existing `augment_batch()`.
Only fitting rows get reflected content canvases; original gray fill is restored
after augmentation. Validation/inference preprocessing and object augmentation
are unchanged. All scalers/PCA/classifiers fit only fitting rows. See
`domain_training_augmentation_notes.md` for exact edge handling and limitations.

All **60 regression tests pass**, including an exact unaugmented-loop weight
comparison and fitting-index/padding checks. A small augmentation training
smoke test also passed on MPS. All **40 adaptive candidates succeeded**.

Warm replay took **1.521 seconds**, hit all 22 member/model/evaluation caches,
trained zero CNNs, and exactly reproduced every metric except freshly measured
loading time. Stored A weights match the original baseline bit-for-bit; B–E
selected-model backbones match their respective three cached member checkpoints.
The object behavior signature, object settings and submitted domain defaults
remain unchanged. The pre-existing non-fatal sklearn/SciPy `iprint` warning
did not cause candidate failures.

## Artifacts

- `domain_training_augmentation.json` / `.csv`: full A–E metrics and provenance.
- `domain_training_augmentation_candidates.csv`: all 40 adaptive candidate rows.
- `domain_training_augmentation_warm.*`: cached replay.
- `domain_training_augmentation_notes.md`: protocol, tests and reproduction.
- `history/` and `experiment_ledger.csv`: immutable recorded runs.

The new domain training augmentation API is opt-in. No augmentation was enabled
in the submitted configuration pending review.

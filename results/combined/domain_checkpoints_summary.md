# Domain checkpoint experiment

## Result

**Keep the current 30-epoch domain training.** Training-only validation
selected epoch **30**, so no earlier checkpoint advanced to evaluation.
The unchanged production configuration remains at **62.7757%**.

This does not establish that every earlier epoch has a worse evaluation
assignment score: those scores were deliberately not read. It establishes
that none of the five earlier alternatives won under the frozen validation
promotion criterion.

## Controlled protocol

Three CNNs, seeds 42/43/44, trained once for 30 epochs with snapshots after
5/10/15/20/25/30. Inputs remained 64px/pad, with 2×2 domain pooling,
unchanged architecture, optimizer, loss, batch size and augmentation.
The fitting indices remained in 546 and out 421; shared holdouts remained
in 137 and out 105. Normalization uses fitting images only.

The original **30-epoch cosine learning-rate schedule** was retained for
every snapshot. These are prefixes of one trajectory, not separately
trained shorter cosine schedules. Saving a checkpoint performs no forward
pass or random sampling and does not change train/eval modes.

At each epoch, the original eight-candidate adaptive selection methodology
was retained, including training-only scalers/classifier heads and existing
CNN/sklearn score fusion where selected. Gate calibration reused the same
held-out object probabilities and conservative 0/1/2/3/5% budget policy.

The separate checkpoint-ranking criterion was frozen before evaluation:
mean held-out TPR at 1/2/3/5% FPR, minus
`0.5 * max(0, fitting_AUC - heldout_AUC - 0.03)`.
Ties prefer higher held-out AUC, then the later epoch. It ranks the final
calibrated domain scoring function; it does not replace adaptive candidate
ranking within an epoch.

Only the selected epoch and matched 30-epoch control were eligible for
evaluation. They are the same checkpoint in this experiment.

## Training-only comparison

Each entry gives final scoring candidate, fitting/held-out ROC-AUC,
held-out TPR at 1/2/3/5% FPR, and checkpoint utility:

- **5 epochs:** fused logistic-on-CNN + CNN; AUC **0.8456 / 0.7858**;
  TPR **22.86 / 27.62 / 33.33 / 36.19%**; utility **0.28512**.
- **10 epochs:** raw CNN ensemble; AUC **0.8927 / 0.8002**;
  TPR **26.67 / 29.52 / 31.43 / 37.14%**; utility **0.28064**.
- **15 epochs:** fused hybrid HGB + CNN; AUC **1.0000 / 0.8523**;
  TPR **16.19 / 25.71 / 28.57 / 37.14%**; utility **0.21019**.
- **20 epochs:** raw CNN ensemble; AUC **0.9944 / 0.8124**;
  TPR **27.62 / 33.33 / 38.10 / 38.10%**; utility **0.26687**.
- **25 epochs:** raw CNN ensemble; AUC **0.9996 / 0.8273**;
  TPR **17.14 / 26.67 / 34.29 / 42.86%**; utility **0.23126**.
- **30 epochs, selected:** raw CNN ensemble; AUC **0.9996 / 0.8330**;
  TPR **18.10 / 35.24 / 40.95 / 55.24%**; utility **0.30547**.

Earlier snapshots sometimes help at 1% FPR or reduce the fitting/heldout
gap. However, the 30-epoch model has substantially better detection at 5%
FPR and wins the combined penalized criterion. The 15-epoch scoring function
has the highest overall held-out AUC, but markedly weaker low-FPR detection.

Thus a large fitting/heldout gap alone was not sufficient evidence that
stopping earlier would improve this pipeline.

## Retained evaluation control

- Object-only in/out accuracy: **72.8467% / 46.5909%**.
- Gated in/out accuracy: **68.3212% / 23.8636%**.
- Assignment score: **62.7757%**.
- Actual evaluation FPR/FNR: **7.0073% / 55.4924%**.
- Selected validation budget **5%**, tau **0.8023389578**.

Threshold magnitudes at other epochs are not directly comparable: fused
standardized scores need not lie between zero and one.

## Efficiency and verification

The newly trained 30-epoch weights match all three archived production
domain CNNs **bit-for-bit**. Baseline classifier heads and evaluation
predictions were therefore reused. Seven full-data and seven temporary
object models/predictions were reused; **zero object CNNs** were trained.
All existing source checkpoint hashes and production `A4codes.py` remained
unchanged.

Capturing all three trajectories took **84.72s**; the complete incremental
experiment took **137.76s** (about 2.3 minutes, excluding import startup).
Projected fitting cost of a full pipeline that performs all six checkpoint
selection stages is **931.15s / 15.52 minutes**, combining historical object
fits and new local MPS timings. This is not a fresh Colab measurement or the
cost of the unchanged production path, which does not perform this sweep.

All **117 tests** pass in the original Python 3.12 environment and the Python
3.13 Colab-compatible environment, with strict deprecation/future warning
checks in the latter. Observer-specific tests verify unchanged final weights,
BN counters and CPU RNG state relative to the native trainer.

## Artifacts and limitations

Run `.venv/bin/python experiments/combined/domain_checkpoints.py`.
Warm replay uses `--result-name domain_checkpoints_warm`.

Results and full training curves are in `domain_checkpoints.json`, `.csv`,
and `_training.csv`. `_protocol.json` was saved before training;
`_selection.json` was written before evaluation. Trajectory states for all
18 snapshots and fitted epoch models remain cached locally. Warm replay
records trajectory checksums and checks exact equality of training rows,
selection and evaluation rows. It completed in **1.44s** with zero new fits.
History snapshots and the experiment ledger
retain executions without treating cached reruns as independent evidence.

The same small training holdout is reused for adaptive candidate selection,
epoch selection and calibration, so selection is noisy. The previously
deferred object anti-loss out-holdout exposure is unchanged. Earlier
checkpoint selection was not adopted; padding, the gate policy and all
production settings remain unchanged.

# Domain CNN count: three remains best

## Assignment result

All three adaptive runs retained `cnn_ensemble_proba`; none selected a
handcrafted/hybrid replacement.

- **3 domain CNNs:** in accuracy **69.6350%**, out accuracy **36.5530%**,
  assignment score **59.0138%**.
- **5 domain CNNs:** in accuracy **67.7372%**, out accuracy **33.9015%**,
  assignment score **58.1766%** (**−0.8372 percentage points**).
- **7 domain CNNs:** in accuracy **67.5912%**, out accuracy **34.6591%**,
  assignment score **57.7276%** (**−1.2862 percentage points**).

Object-only performance is identical throughout: **71.6788% in / 51.1364% out**.
The seven object CNNs, color jitter, data, splits and calibration policy are
unchanged. The three-domain-CNN baseline exactly reproduces the adopted score.

## Why more networks did not help the assignment score

The larger domain committees chose a **5%** training FPR budget instead of **3%**.
They rejected more out-domain images at their selected operating points, but
also rejected more in-domain images.

For five versus three, in accuracy falls **1.8978 percentage points**. The
out-accuracy reduction toward 10% improves the weighted penalty by only
**1.0606 points**, producing a net **0.8372-point score loss**.

For seven, in accuracy falls **2.0438 points**, versus only **0.7576 points**
of penalty improvement, producing a **1.2862-point loss**.

More averaging can reduce prediction noise, but does not guarantee better
low-FPR ordering. The heldout 1%, 2% and 3% operating points all got worse.
We did not change the calibration policy to compensate after seeing evaluation.

## Domain separation and thresholds

For **3 / 5 / 7** domain CNNs respectively:

- Heldout ROC-AUC: **0.821411 / 0.822245 / 0.816615**.
- Fitting ROC-AUC: **0.931382 / 0.935232 / 0.941131**.
- Fitting-minus-heldout AUC gap: **0.109971 / 0.112986 / 0.124516**.
- Heldout TPR at **1%** FPR: **21.90% / 18.10% / 17.14%**.
- Heldout TPR at **2%** FPR: **27.62% / 24.76% / 23.81%**.
- Heldout TPR at **3%** FPR: **32.38% / 29.52% / 28.57%**.
- Heldout TPR at **5%** FPR: **38.10% / 41.90% / 40.00%**.
- Selected budget: **3% / 5% / 5%**.
- Selected tau:
  **0.817628026008606 / 0.7633814215660095 / 0.7775083184242249**.
- Actual evaluation FPR: **4.2336% / 5.8394% / 5.9854%**.
- Actual evaluation FNR: **67.2348% / 60.2273% / 61.3636%**.
- Evaluation ROC-AUC: **0.812287 / 0.813111 / 0.818232**.

Seven networks have slightly higher evaluation AUC than three, yet a lower
assignment score. Five slightly improves heldout AUC and 5%-FPR TPR, but not the
tighter operating points. Neither justifies replacing the current model.

Evaluation TPR at thresholds calibrated to **training** FPR targets:

- At 1%: **16.67% / 16.10% / 14.20%**;
  actual evaluation FPR **0.58% / 0.88% / 0.44%**.
- At 2%: **21.40% / 19.89% / 19.51%**;
  actual FPR **1.46% / 1.17% / 1.46%**.
- At 3%: **32.77% / 25.00% / 24.24%**;
  actual FPR **4.23% / 1.90% / 1.75%**.
- At 5%: **37.88% / 39.77% / 38.64%**;
  actual FPR **5.69% / 5.84% / 5.99%**.

All thresholds are training-only. Evaluation is never used to set operating
thresholds, fit heads or select the adaptive winner.

## Training cost

- **Actual shared research wall:** **135.46 seconds (2.26 minutes)**.
- **Only four new CNNs trained:** seeds 45–48, taking
  **27.13 / 26.70 / 26.69 / 26.77 seconds**.
- Additional CNN fitting for five/seven: **53.82 / 107.29 seconds**.
- Additional adaptive fitting/scoring: **6.62 / 6.54 seconds**.
- New object fitting and new object inference: **zero**.

Conservative projected fitting costs for **3 / 5 / 7**:

- Domain pipeline: **105.42 / 165.87 / 219.25 seconds**
  (**1.76 / 2.76 / 3.65 minutes**).
- Full pipeline including historical full+temporary object fitting:
  **673.90 / 734.34 / 787.72 seconds**
  (**11.23 / 12.24 / 13.13 minutes**).
- Separate gate-calibration/report-scoring cost:
  **1.89 / 2.79 / 4.11 seconds**.
- Domain evaluation inference: **1.04 / 1.50 / 2.24 seconds**,
  plus **0.39 seconds** shared loading.

The projection includes the superseded original adaptive selector's cost and is
conservative rather than an exact fresh `learn()` benchmark. Times are local
Apple MPS, not measured Colab times.

The first three checkpoints are reused unchanged; five is a strict subset of
seven. All eight original adaptive candidates succeed for each count. Scalers,
PCA and classifiers fit only on the fitting partition; CNN embedding heads are
refitted at each new count because their input representations change.
Handcrafted dimensions and CNN embedding dimensions remain unchanged.

All **53 regression tests pass**, including nested committee identity and
training-index/recipe checks. Warm replay took **1.430 seconds**, hit all ten
member/model/evaluation caches and retrained zero CNNs. Metrics reproduced
exactly, excluding newly measured file-loading time. Stored weights were
checked bit-for-bit: original three unchanged, and each committee is an exact
prefix of the next. The unchanged handcrafted heads also produce identical
selection metrics for five and seven networks.

## Recommendation and artifacts

**Keep three domain CNNs.** The extra compute is not justified by these results.
This is one fixed split and nested seed sequence, not evidence that larger
domain ensembles must always fail.

Production `A4codes.py` is unchanged by this experiment. It still uses seven
object CNNs with flip + 15% color jitter, 64px/squish object inputs, 64px/pad
domain inputs, three domain CNNs and conservative dynamic calibration.

- `domain_ensemble_count.json` / `.csv`: configuration metrics and provenance.
- `domain_ensemble_count_candidates.csv`: all 24 adaptive candidate rows.
- `domain_ensemble_count_warm.*`: cached replay.
- `domain_ensemble_count_notes.md`: controls, cache keys and reproduction.
- `history/` and `experiment_ledger.csv`: immutable recorded runs.

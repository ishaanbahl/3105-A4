# Frequency features: keep the current submitted configuration

## Result

All four adaptive configurations selected the original `cnn_ensemble_proba`.
None of the new feature families won under the unchanged training-only model
selection rule. **A/B/C/D all score 0.590138 (59.01%)**, exactly matching the
adopted seven-object-CNN, color-jitter, 64px-domain baseline.

- **A:** original eight candidates; no extra features.
- **B:** A + four FFT-augmented candidates; no improvement.
- **C:** A + four sharpness-augmented candidates; no improvement.
- **D:** A + four FFT/sharpness/Haar-augmented candidates; no improvement.

The identical scores are the adaptive selector retaining the same model, not
three independently improved classifiers. We did not force weaker feature
models into production or choose models using evaluation labels.

## Final selected-model metrics, identical for A–D

Training-only held-out domain separation:

- ROC-AUC: **0.821411**.
- TPR at 1% / 2% / 3% / 5% FPR targets:
  **21.90% / 27.62% / 32.38% / 38.10%**.
- Fitting ROC-AUC: **0.931382**; fitting-minus-heldout gap **0.109971**.

Final gated evaluation:

- In-domain accuracy: **69.6350%**.
- Out-domain accuracy: **36.5530%**.
- Assignment score: **59.0138%**.
- Selected FPR budget: **3%**; tau: **0.817628026008606**.
- Actual evaluation FPR: **4.2336%**; FNR: **67.2348%**.
- Evaluation domain ROC-AUC: **0.812287**.
- Object-only accuracies remain **71.6788% in / 51.1364% out**.

Using thresholds calibrated at training FPR targets of 1% / 2% / 3% / 5%:

- Evaluation TPR: **16.67% / 21.40% / 32.77% / 37.88%**.
- Actual evaluation FPR: **0.58% / 1.46% / 4.23% / 5.69%**.

The evaluation operating points use training-only thresholds; they do not
recalibrate on evaluation negatives. A target budget is not a guarantee of
the same FPR on new images.

## What happened to the new features?

Among the four added candidates in each arm, the best under the unchanged
training-only primary score was:

- **B: HGB on CNN+color+HOG+LBP+FFT.** Heldout AUC **0.827459**,
  TPR at 1%/2%/5% **19.05% / 19.05% / 30.48%**; AUC gap **0.172536**;
  primary score **0.266003**, below baseline **0.327990**.
- **C: HGB on CNN+color+HOG+LBP+sharpness.** Heldout AUC **0.822384**,
  TPR **15.24% / 24.76% / 38.10%**; AUC gap **0.177611**;
  primary score **0.295577**.
- **D: logistic regression on CNN+color+HOG+LBP+FFT+sharpness+Haar.**
  Heldout AUC **0.803962**, TPR **11.43% / 14.29% / 31.43%**;
  AUC gap **0.196033**; primary score **0.205478**.

The candidate audit retains the original selector's 1%/2%/5% metrics. The
final A–D reports additionally include the requested 3% operating point.
All 12 new sklearn fits succeeded. Individual feature-family candidates are
fully listed in `frequency_features_candidates.csv`.

The FFT hybrid's AUC was slightly higher than the selected CNN's, but not higher
than the corresponding original hybrid HGB without FFT (**0.827737**).
Compared with the selected CNN, its low-FPR operating region was worse and
its fitting-to-heldout AUC gap larger.
Sharpness improved the original hybrid HGB's primary score
(**0.277717 → 0.295577**), but still lost to the selected CNN. It matched that
CNN's TPR at 5% but did worse at 1% and 2%, with a larger gap.
Adding Haar together with FFT/sharpness did not rescue the combined
representation. Higher AUC alone is insufficient to justify adopting these
candidates. We cannot isolate Haar's individual causal contribution from D.

This is evidence against adopting these particular candidates on this split,
not proof that frequency features can never work. No weights or visual
assumptions about either domain were hardcoded.

## Cost and controls

- Shared research run: **23.10 seconds** internally.
- New object or domain CNN training: **zero**; new object inference: **zero**.
- Additional measured fitting work for B/C/D: **5.65 / 3.01 / 3.01 seconds**,
  with shared feature/CNN-embedding caches.
- Projected component-based fitting totals A/B/C/D:
  **673.90 / 679.55 / 676.91 / 676.91 seconds**
  (**11.23 / 11.33 / 11.28 / 11.28 minutes**).
- Domain evaluation inference A/B/C/D:
  **0.88 / 0.81 / 0.82 / 0.81 seconds**, plus **0.39 seconds** shared loading.
- Gate calibration/report-scoring cost: **1.89 / 1.66 / 1.67 / 1.66 seconds**.

Projected totals sum historical full+temporary object fitting and original domain
fitting costs with this run's measured extra candidate work. They are approximate,
amortize shared feature extraction and exclude separately reported gate
calibration/evaluation. These are local MPS measurements, not Colab timings or
a fresh end-to-end `learn()` run.

New features ignore the known outer padding, use content-edge safeguards, and
pass exact synthetic-padding invariance tests. FFT is windowed and AC-normalized;
sharpness uses log/contrast-normalized statistics; Haar is dependency-free.
Scalers/PCA/classifiers see only fitting rows. See
`frequency_features_notes.md` for definitions, limitations and reproduction.

All **51 regression tests pass**, including new-feature training-only scaler
fitting and train/inference feature consistency. Warm replay took **1.154s**
internally, hit all eight fit/evaluation caches, and exactly reproduced all
metrics (fresh evaluation-loading time excluded). Stored CNN tensors were
checked bit-for-bit against the original checkpoint; no weights changed.
The installed sklearn/SciPy combination emits an existing non-fatal `iprint`
solver-option warning; every candidate fit completed successfully.

## Artifacts and recommendation

- `frequency_features.json` / `.csv`: A–D metrics, settings, split/cache provenance.
- `frequency_features_candidates.csv`: full original/new candidate audit.
- `frequency_features_warm.*`: independent invocation using cached fits/predictions.
- `history/` and `experiment_ledger.csv`: immutable recorded runs.

Keep the submitted object configuration and 64px padded domain classifier
unchanged. New feature kinds remain available only for opt-in experiments.

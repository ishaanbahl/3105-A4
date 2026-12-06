# Anti-top-class weight experiment

Production settings are unchanged. This compares the teammate's adopted
least-likely-class gate, not the earlier random-guess-gating experiments.

## Baseline provenance and calibration correction
- Imported historical adopted 0.3/7 score: **61.1146%**;
  fitting **970.04s**, total **981.45s**.
- Fresh legacy/corrected 0.3 controls share exactly the same full-data final
  CNNs. The correction excludes out-domain validation from temporary anti-loss
  fitting; in-domain validation was already excluded.
- Corrected temporary fits use 546 labelled in/421 unlabelled out images;
  holdouts are 137 in/105 out. Final fits use all 683 in/526 out images.

- **3 models, calibration fix only:** legacy **61.0388%**
  → corrected **61.0388%**
  (+0.0000 percentage points).
  Budgets 3% → 3%;
  tau 0.817628026009 → 0.817628026009.
  Temporary heldout in accuracy 67.8832% → 64.9635%; out mean max probability 0.374060 → 0.441004.
- **7 models, calibration fix only:** legacy **61.1146%**
  → corrected **61.1146%**
  (+0.0000 percentage points).
  Budgets 3% → 3%;
  tau 0.817628026009 → 0.817628026009.
  Temporary heldout in accuracy 67.1533% → 66.4234%; out mean max probability 0.366508 → 0.431478.

## Training-only promotion
Always full-size 0/.3 controls. Up to two other weights with strictly better heldout in accuracy, or tied accuracy and better proxy; rank by in accuracy, then proxy.
Promoted non-control weights: **[0.75, 0.1]**.
Zero and 0.3 are always seven-model controls. No evaluation labels choose
weights, members, promotions or thresholds. All final decisions were frozen
before new evaluation-image access.

## Three-model screen (corrected holdouts)
### anti_weight=0, 3 models
- Temporary fitting/heldout in accuracy: **97.4359% / 64.2336%**; final full-data fitting **99.7072%**.
- Object-only eval in/out: **70.6569% / 52.6515%**; out mean max probability **0.540647**.
- Gated eval in/out: **67.7372% / 32.5758%**;
  assignment score **58.7069%**.
- Tau **0.817628026009**, budget **3%**;
  actual FPR/FNR **4.2336% / 67.2348%**.
- Projected fitting **338.33s (5.64min)**.

### anti_weight=0.1, 3 models
- Temporary fitting/heldout in accuracy: **98.9011% / 66.4234%**; final full-data fitting **99.7072%**.
- Object-only eval in/out: **70.0730% / 46.0227%**; out mean max probability **0.464998**.
- Gated eval in/out: **67.4453% / 28.2197%**;
  assignment score **60.1574%**.
- Tau **0.817628026009**, budget **3%**;
  actual FPR/FNR **4.2336% / 67.2348%**.
- Projected fitting **483.97s (8.07min)**.

### anti_weight=0.3, 3 models
- Temporary fitting/heldout in accuracy: **97.8022% / 64.9635%**; final full-data fitting **99.7072%**.
- Object-only eval in/out: **70.9489% / 44.1288%**; out mean max probability **0.391731**.
- Gated eval in/out: **68.1752% / 27.8409%**;
  assignment score **61.0388%**.
- Tau **0.817628026009**, budget **3%**;
  actual FPR/FNR **4.2336% / 67.2348%**.
- Projected fitting **492.98s (8.22min)**.

### anti_weight=0.5, 3 models
- Temporary fitting/heldout in accuracy: **97.0696% / 65.6934%**; final full-data fitting **99.7072%**.
- Object-only eval in/out: **70.8029% / 41.4773%**; out mean max probability **0.346523**.
- Gated eval in/out: **68.1752% / 27.0833%**;
  assignment score **61.3419%**.
- Tau **0.817628026009**, budget **3%**;
  actual FPR/FNR **4.2336% / 67.2348%**.
- Projected fitting **507.56s (8.46min)**.

### anti_weight=0.75, 3 models
- Temporary fitting/heldout in accuracy: **96.7033% / 66.4234%**; final full-data fitting **99.7072%**.
- Object-only eval in/out: **69.9270% / 40.1515%**; out mean max probability **0.301879**.
- Gated eval in/out: **67.2993% / 26.7045%**;
  assignment score **60.6175%**.
- Tau **0.817628026009**, budget **3%**;
  actual FPR/FNR **4.2336% / 67.2348%**.
- Projected fitting **516.51s (8.61min)**.

### anti_weight=1, 3 models
- Temporary fitting/heldout in accuracy: **95.9707% / 62.0438%**; final full-data fitting **99.7072%**.
- Object-only eval in/out: **70.3650% / 41.6667%**; out mean max probability **0.265760**.
- Gated eval in/out: **67.7372% / 27.4621%**;
  assignment score **60.7524%**.
- Tau **0.817628026009**, budget **3%**;
  actual FPR/FNR **4.2336% / 67.2348%**.
- Projected fitting **517.26s (8.62min)**.


## Seven-model comparisons (corrected holdouts)
### anti_weight=0, 7 models
- Temporary fitting/heldout in accuracy: **98.5348% / 68.6131%**; final full-data fitting **99.7072%**.
- Object-only eval in/out: **71.6788% / 51.1364%**; out mean max probability **0.531493**.
- Gated eval in/out: **68.9051% / 32.7652%**;
  assignment score **59.7990%**.
- Tau **0.817628026009**, budget **3%**;
  actual FPR/FNR **4.2336% / 67.2348%**.
- Projected fitting **673.90s (11.23min)**.

### anti_weight=0.3, 7 models
- Temporary fitting/heldout in accuracy: **98.3516% / 66.4234%**; final full-data fitting **99.7072%**.
- Object-only eval in/out: **70.9489% / 43.3712%**; out mean max probability **0.386631**.
- Gated eval in/out: **68.1752% / 27.6515%**;
  assignment score **61.1146%**.
- Tau **0.817628026009**, budget **3%**;
  actual FPR/FNR **4.2336% / 67.2348%**.
- Projected fitting **1033.61s (17.23min)**.

### anti_weight=0.75, 7 models
- Temporary fitting/heldout in accuracy: **97.4359% / 65.6934%**; final full-data fitting **99.7072%**.
- Object-only eval in/out: **70.3650% / 42.9924%**; out mean max probability **0.300251**.
- Gated eval in/out: **67.5912% / 27.2727%**;
  assignment score **60.6821%**.
- Tau **0.817628026009**, budget **3%**;
  actual FPR/FNR **4.2336% / 67.2348%**.
- Projected fitting **1056.76s (17.61min)**.

### anti_weight=0.1, 7 models
- Temporary fitting/heldout in accuracy: **98.5348% / 66.4234%**; final full-data fitting **99.7072%**.
- Object-only eval in/out: **70.5109% / 47.1591%**; out mean max probability **0.461350**.
- Gated eval in/out: **67.5912% / 28.9773%**;
  assignment score **60.0003%**.
- Tau **0.817628026009**, budget **3%**;
  actual FPR/FNR **4.2336% / 67.2348%**.
- Projected fitting **1024.39s (17.07min)**.


## Observations for review
- Highest measured seven-model score: weight **0.3**,
  **61.1146%**,
  +0.0000 points
  versus the corrected 0.3 baseline. This is report-only ranking, not
  an adaptive choice made inside `learn()`.
- Retain the adopted 0.3 weight: neither training-only-promoted alternative improved the seven-model assignment score.
  Do not select by confidence alone.
- Confidence is mean per-image maximum probability of the averaged final
  ensemble. It is not correctness; compare the separate out-accuracy values.
- Fitting/heldout accuracy uses the same temporary fitting/validation pair.
  Full-data final fitting accuracy is additionally reported and is not
  an independent generalization estimate.
- Single fixed split and matched seeds; these are not independent replications.

## Runtime and artifacts
- Shared research wall: **4100.98s (68.35min)**.
- Per-configuration projected fitting sums final + temporary + unchanged
  cached domain fitting. It is not total research cost or a Colab benchmark.
- The zero-weight control reuses prior valid full/temporary checkpoints;
  AST/behavior/settings checks establish validity. Gated metrics were
  recomputed under least-likely gating, never copied from old random gating.
- No domain fitting. All scalers/normalization and model fitting use training data.
- Production `learn()` still has the adopted out-holdout exposure pending
  review; the correction is isolated here, not silently enabled.
- See `anti_weight_sweep.csv`/`.json`, selection/freeze manifests,
  `anti_weight_sweep_notes.md`, immutable history and experiment ledger.

## Confidence versus correctness
- Weight **0.75** versus 0.3: out confidence **0.386631 → 0.300251**, but object-only out accuracy **43.3712% → 42.9924%**;
  gated in accuracy changes by **-0.5839 points**, and score by **-0.4324 points**.
- Weight **0.1** versus 0.3: out confidence **0.386631 → 0.461350**, but object-only out accuracy **43.3712% → 47.1591%**;
  gated in accuracy changes by **-0.5839 points**, and score by **-1.1142 points**.
- Best three-model evaluation score was weight **0.5**, **61.3419%**.
  Its evaluation ranking did not change the frozen promotions; do not
  extrapolate a three-model result to seven models.
- All configurations selected budget **3%** and tau **0.817628026009** in this run;
  observed evaluation FPR/FNR were **4.2336% / 67.2348%**. These are measured
  holdout-to-evaluation differences, not a recalibration on evaluation data.

## Replay verification
- All **12** comparison rows and training-only selections reproduced exactly.
- Warm run **3.64s**, **109 cache hits**, no new CNN fitting.

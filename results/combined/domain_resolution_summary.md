# Domain resolution results

## Decision

Keep the submitted domain default at **64px/pad**. Neither 96 nor 128px improved
the assignment score in this controlled experiment. Object resolution remains
**64px/squish**, with seven unchanged CNNs, flip + color jitter 0.15 and flip TTA.

Object/domain sizes are now independently configured in `A4codes.py` through
`OBJECT_IMAGE_SIZE` / `DOMAIN_IMAGE_SIZE` and their respective settings dicts.
The numerical submitted configuration is unchanged.

## End-to-end assignment comparison

- **64px baseline:** gated in/out **69.6350% / 36.5530%**;
  score **59.0138%**; actual FPR **4.2336%**, FNR **67.2348%**.
  Selected training-only budget **3%**, tau **0.8176280260**.
- **96px:** gated in/out **69.9270% / 39.5833%**;
  score **58.0937%**, **0.9201 percentage points below baseline**;
  FPR **3.0657%**, FNR **75.0000%**.
  Selected budget **2%**, tau **0.8210005760**.
- **128px:** gated in/out **70.2190% / 41.6667%**;
  score **57.5523%**, **1.4615 points below baseline**;
  FPR **2.1898%**, FNR **81.8182%**.
  Selected budget **1%**, tau **0.8224819303**.

Object-only accuracy is exactly identical in every configuration:
in **71.6788%**, out **51.1364%**. The seven object CNNs were neither retrained
nor inferred again; their cached held-out/final probabilities were reused.

The larger domain models' selected gates lose fewer correct in-domain
predictions but reject fewer out-domain images. Their increased out-domain
penalty outweighs their small in-domain gains.

## Separation at low false-positive rates

Training-holdout domain TPR at target FPR **1% / 2% / 5%**, followed by ROC-AUC:

- **64px:** **21.90% / 27.62% / 38.10%**; AUC **0.8214**.
- **96px:** **21.90% / 31.43% / 39.05%**; AUC **0.8341**.
- **128px:** **25.71% / 27.62% / 35.24%**; AUC **0.8039**.

The 96px validation improvement does not carry over to evaluation:
threshold-free evaluation ROC-AUC is **0.8123 / 0.7940 / 0.7745** for 64/96/128.
Every resolution's adaptive selector chose **`cnn_ensemble_proba`**, not a
handcrafted/hybrid candidate. All candidate rows, including alternatives,
remain available in the candidate CSV/JSON.

Evaluation TPR with **actual evaluation FPR in parentheses**, using the
thresholds calibrated on training data for the 1% / 2% / 5% budgets:

- **64px:** **16.67% (0.58%) / 21.40% (1.46%) / 37.88% (5.69%)**.
- **96px:** **19.13% (1.61%) / 25.00% (3.07%) / 33.90% (4.96%)**.
- **128px:** **18.18% (2.19%) / 20.64% (2.48%) / 28.22% (5.55%)**.

These are not guaranteed fixed population/evaluation FPRs. No threshold was
recalibrated using evaluation data to force an exact evaluation FPR.

Fitting-partition domain AUC was **0.9314 / 0.8796 / 0.8383**, with fit-to-holdout
gaps **0.1100 / 0.0455 / 0.0344**. A smaller gap here accompanies lower fitting
AUC and does not imply better external generalization. The experiment holds
epochs/architecture fixed; it does not establish why larger inputs fare worse.

## Feature dimensions and CNN capacity

For 64 / 96 / 128px:

- HOG: **1764 / 4356 / 8100** features.
- Color histograms: **192 / 192 / 192**.
- LBP: **59 / 59 / 59**.
- Domain CNN embedding: **128 / 128 / 128**.
- All handcrafted: **2015 / 4607 / 8351**.
- Hybrid CNN + handcrafted: **2143 / 4735 / 8479**.

Each domain CNN has **287,714 parameters** at every resolution; three trained
CNNs total **863,142**. Global average pooling fixes embedding/head dimensions.
Larger input activations/compute and larger HOG/PCA/logistic-regression inputs
still cost more memory/time. Existing HGB PCA remains 128 components.

## Runtime and verification

Recorded domain fitting cost:

- 64px: **105.42s (1.76 min)**, reused from the original baseline.
- 96px: **183.22s (3.05 min)**.
- 128px: **372.29s (6.20 min)**.

Projected independent training pipelines, including the same cached original
full + temporary object fitting costs:
**673.90s / 751.70s / 940.77s** (**11.23 / 12.53 / 15.68 min**).
These sum recorded component timings, not new full-`learn()` wall-clock runs.
Domain evaluation including file loading took **1.94 / 3.01 / 4.92s**.

The actual shared research run took **583.11s (9.72 min)**, with zero new
object fitting/inference. Timings are local Apple MPS; Colab was not benchmarked.
The original 64px timings were measured earlier.

All **41 tests** passed, covering independent learn/refinement/fallback sizes,
metadata-driven inference, original-file loading and ordering, feature dimensions,
constant parameter counts, unchanged object settings and existing gate fixes.
The 64px score, accuracies, selected budget and tau reproduced the prior
59.0138% experiment exactly.

Higher-resolution inputs were loaded separately from the original files with
pad resizing, never interpolated from 64px tensors. Shared indices, candidate
policy, architectures, epochs and seeds remained fixed. Calibration used cached
unseen object predictions through the same helper called by production refinement.
All training decisions were frozen before evaluation was loaded.

## Artifacts

- `domain_resolution.json` / `.csv`: original controlled comparison and cold-run timing.
- `domain_resolution_candidates.csv`: every adaptive candidate at each size.
- `domain_resolution_warm.*`: replay, with clearer fitting-AUC column names.
- `domain_resolution_notes.md`: configuration, protocol and reproduction command.
- `history/` and `experiment_ledger.csv`: immutable runs/provenance.

The original cold export names fitting AUC `heldout_train_auc` and its gap
`heldout_auc_gap`; the replay uses the descriptive `fitting_roc_auc` and
`fit_to_holdout_auc_gap`. The numerical measurements are unchanged.

Replay took **1.880s** internally, hit every cache, and matched every metric
exactly (fresh file-loading time excluded). All eight candidates succeeded at
each resolution; no candidate failure changed the comparison.

No larger resolution was adopted. The submitted domain remains 64px/pad and the
adopted seven-CNN object recipe remains unchanged.

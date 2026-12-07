# Results

Local experiment outputs (not submitted to Brightspace).

## Folders
- `object/` — object classifier experiments (`result.txt`: resize, augmentation, size, tricks, ensemble, bigger models)
- `domain/` — domain classifier sweeps (`domain_*_latest.md` / `.csv` newest, `domain_*_YYYYMMDD_HHMMSS.csv` timestamped copies)
- `combined/` — both classifiers together (`gate_strategies_*`, `auto_budget_*`)

## Experiment tracking
- `combined/experiment_ledger.csv` — searchable metrics across recorded runs.
- `combined/history/` — timestamped JSON snapshots. New runs never overwrite old snapshots.
- Snapshots retain raw results, all threshold candidates, settings, fingerprints,
  split indices and cache timing when the originating experiment provides them.
- Future full-evaluation, controlled-calibration and conservative-budget runs
  also record their command, UTC capture time, code hashes, git revision and
  working-tree status. “Latest” outputs remain convenient summaries.
- Existing object/domain/combined reports are archived as historical imports.
  Their original execution time or code revision is not invented when unknown.
- Model weights and prediction caches stay local and gitignored; results and
  history are ordinary project files that can be committed.

To archive existing reports or rebuild the ledger without training:

```bash
python experiments/combined/experiment_tracking.py --import-existing
```

Full details remain in each snapshot; blank ledger fields mean a historical
experiment did not report that metric. Cached reruns are separate runs, not
additional independent training evidence.

## Current adopted recipe
`learn()` uses seven SmallCNNs with **2×2 spatial average pooling**
(`arch="small_pool2"`) and flip + color jitter strength 0.15,
including the temporary calibration ensemble, **anti_weight=0.3**, and
least-likely-class gated predictions. Flip-only TTA and conservative
FPR budgets from calibration D are retained.
Object and domain loading sizes are now independent: object **64px/squish**,
domain **64px/pad**. Neither larger experimental domain size was adopted.
The object-only architecture factory uses the same partial constructor as the
tested object 2×2 experiment. The three domain CNNs now also use **2×2 pooling**
through `DOMAIN_SETTINGS["pool_size"] = 2`, with unchanged 128-dimensional
embeddings. Default `SmallCNN` and direct trainer defaults remain 1×1 for
backward compatibility; adaptive selection, augmentation and training losses
are unchanged. The matched adopted configuration scores **0.627757**;
see `combined/domain_pooling_adoption.md`. The previous object-only adoption
scored **0.621901**; see `combined/spatial_pooling_adoption.md`.

Upstream update `862869d` adds out-domain anti-top-class object training
(`anti_weight=0.3`) and assigns gated predictions to the least likely class,
with matching calibration changes. The **0.590138** baseline and local controlled
domain/augmentation comparisons below predate that update.
The anti-weight study freshly fitted the nonzero-weight object models and reused
verified unchanged domain models, reproducing the imported adopted score
**0.611146**. This is not an uncached end-to-end `learn()` timing.
The production out-holdout calibration exposure is documented and corrected only
in the isolated experiment; neither the fix nor a new weight has been adopted.

## Latest controlled comparisons
- `combined/object_ensemble_calibration_summary.md` — training-only five-fold
  aggregation screen: equal averaging **93/137**, shared temperature
  **94/137**, shrunk member weights **93/137** correct. Temperature improves
  OOF NLL **1.0172 → 0.9269**, but its sole corrected prediction occurs in
  one fold; neither alternative meets the frozen conservative promotion rule.
  Only baseline advances to evaluation, replaying **0.627757** exactly.
  Zero CNN fitting or new image inference; **0.454s** screening and **0.361s**
  initial replay excluding imports. Protocol, folds, OOF predictions, hashes
  and immutable history saved. Production unchanged; all **133 tests** pass
  in original and Colab-compatible environments. No evaluation-based tuning.
- `combined/object_error_audit_summary.md` — current pre-gate object diagnosis:
  **499/685 correct (72.85%)**, 186 errors. Of those errors, **95** have no
  correct CNN member and **91** have at least one correct member overruled by
  averaging; **83** rank the true class second. Ovens/radios and
  pencils/screwdrivers account for 38 errors. Photo/icon and shape variation
  appear in paired examples; small objects/clutter alone do not explain all
  failures. Full confusion matrices, image records, voting/confidence
  diagnostics and matched sheets saved. Zero fitting, new inference or
  calibration; production/checkpoint hashes unchanged; all 122 tests pass
  in original and Colab-compatible environments.
- `combined/domain_checkpoints_summary.md` — snapshots at epochs
  **5/10/15/20/25/30** from three matched trajectories, preserving the original
  30-epoch learning-rate schedule. Training-only low-FPR validation selects
  **30**, so no earlier snapshot advances to evaluation; score stays
  **0.627757**. All three final CNN states match archived weights bit-for-bit.
  Zero object training; **137.76s** shared experiment, **1.44s** exact zero-fit
  replay. All 117 tests pass in original and Colab-compatible environments.
  Full curves, frozen selection, trajectory hashes and history saved;
  no production changes.
- `combined/domain_error_audit_summary.md` — current fixed-model diagnosis:
  **48/685** in false alarms (31 correct object predictions destroyed) and
  **293/528** out misses. Errors correlate with background whiteness and
  framing even within object classes. Training-holdout-only gray-to-white
  padding stress test changes in flagged count **7 → 66/137**, with actual
  content, weights and tau fixed; this is sensitivity evidence, not a new
  accuracy result. Paired image sheets and per-image/class/property CSVs saved.
  Zero fitting or calibration, production/checkpoint hashes unchanged;
  all 113 tests pass in original and Colab-compatible environments.
- `combined/domain_low_fpr_pooling_summary.md` — fixed-object, 2×2 factorial
  domain comparison: baseline/low-FPR-selector **0.621901 / 0.621901**;
  2×2-domain-pooling/both **0.627757 / 0.627757**. Both selectors retain the
  raw three-CNN winner. Pooling improves held-out TPR at 2–5% FPR, but worsens
  1% TPR, increases the AUC generalization gap, and raises evaluation FPR
  **4.23% → 7.01%**. Three new domain CNNs, zero object retraining;
  **102.66s** incremental wall and exact **1.67s** zero-fit replay.
  All 101 tests pass in original and Colab-compatible environments.
  Experiment and checkpoint hashes archived. Production was unchanged during
  the experiment; 2×2 domain pooling was subsequently adopted at the user's
  request, retaining the original selector and calibration policy.
- `combined/spatial_pooling_2x2_followup_summary.md` — **evaluation-motivated
  follow-up**, not the original training-only promotion. Seven-CNN 2×2 pooling
  scores **0.621901** versus matched 1×1 **0.611146** (**+1.0755 points**).
  Object-only in/out **72.8467% / 46.5909%**; gated
  **69.7810% / 28.9773%**. Held-out in **67.8832%** versus **67.1533%**
  (one image out of 137). Same tau **0.817628**, 3% budget, anti-loss,
  augmentation, splits and domain predictions. Exactly eight additional CNNs;
  **7.71min** local follow-up wall, projected all-fitting cost **15.01min**
  from mixed historical/current timing, not a Colab measurement. All 86 tests
  pass; zero-fit replay **1.94s**, 77 hits, six identical metric rows. At the
  experiment's completion production remained 1×1; 2×2 was subsequently
  adopted at the user's request. Prior study/checkpoint hashes are unchanged.
- `combined/score_bottleneck_audit_summary.md` — cached diagnosis, **not new
  fitting evidence**. Baseline **61.1146%** decomposes into **29.0511 points**
  lost to raw in object errors, **2.7737** to net in gate damage, **7.0606**
  to the residual out penalty. Removing the gate scores **57.6004%**.
  Of 199 raw object errors, all seven miss 113; 86 have a correct member
  that averaging fails to exploit. The training-only holdout shows the same
  pattern (24 all-wrong / 21 potentially complementary). Raw diagnostics,
  fixed-threshold comparisons, oracle caveats, source paths and history
  are preserved. No production changes; 84 regression tests pass.
- `combined/spatial_pooling_summary.md` — 1×1/2×2/4×4 object heads screened
  with three matched seeds. Training-only validation promoted 4×4; seven-CNN
  baseline/4×4 scores **0.611146 / 0.608652**. Object-only in accuracy improved
  **70.9489% → 71.5328%**, but gated out accuracy rose enough to lower score.
  Three-CNN 2×2 scored **0.618981** versus matched baseline **0.610388**;
  it was not promoted and had no seven-CNN measurement in that study.
  The separate follow-up above completes it; its 2×2 recipe has since been adopted.
  The new constructor option leaves domain architecture/embeddings unchanged.
  Twenty new object members, **19.96min** shared local research wall; baseline
  weights reused. All 79 tests passed on original and Colab-matching packages;
  five rows replayed exactly in **3.55s**, 51 cache hits. No default adoption.
- `combined/bn_recalibration_summary.md` — forward-only in-domain BN reset/
  recalculation on copies of the saved 0.3/7 checkpoints. Baseline/recalibrated
  scores **0.611146 / 0.609631**; object-only in eval stayed **70.9489%**,
  while gated out accuracy increased **27.6515% → 28.0303%**.
  Held-out in accuracy improved **67.1533% → 68.6131%**, but that did not
  improve evaluation score. Keep the original BN state. All 364 parameter
  tensors across 14 CNN copies were unchanged; only 336 BN buffers changed.
  No CNN fitting; BN work **18.03s**, shared wall **38.56s** on the updated
  Python 3.13.16/PyTorch 2.14.1 stack, locally on MPS. All 74 tests passed;
  exact non-timing replay verified with six cache hits. Production unchanged.
- `combined/anti_weight_sweep_summary.md` — all six weights screened with three
  matched seeds; training-only promotions 0.75/0.1 tested at seven alongside
  0/0.3 controls. Corrected seven-model scores for **0 / 0.1 / 0.3 / 0.75**:
  **0.597990 / 0.600003 / 0.611146 / 0.606821**. Keep the adopted 0.3 weight.
  Correcting out-holdout exposure selected the same tau/budget and score at
  both ensemble sizes. Projected seven-model fitting costs **11.23–17.61 minutes**
  locally, not a Colab benchmark; the shared multi-configuration study took
  **68.35 minutes**. All 66 tests passed; all 12 rows replayed exactly in 3.64s
  with 109 cache hits. Production unchanged.
- `combined/domain_training_augmentation_summary.md` — unaugmented/flip/rotation/
  translation/color domain CNNs scored **0.590138 / 0.588347 / 0.577796 /
  0.574323 / 0.586627**. Keep the unaugmented default; 12 new domain members,
  7.67-minute shared experiment, 60 passing tests and exact cached replay.
  Object models and submitted augmentation settings unchanged.
- `combined/domain_ensemble_count_summary.md` — 3/5/7 domain CNNs scored
  **0.590138 / 0.581766 / 0.577276**. Keep three; only four new members trained
  in a 2.26-minute shared experiment. All 53 tests passed and exact cache replay
  was verified. Object models and submitted defaults unchanged.
- `combined/frequency_features_summary.md` — FFT/sharpness/Haar additions did not
  beat the original adaptive winner: A/B/C/D all **0.590138**. Research sweep
  took 23.10 seconds with no CNN retraining; 51 tests passed and exact cache
  replay was verified. New features remain opt-in; submission unchanged.
- `combined/domain_resolution_summary.md` — domain 64/96/128px with identical
  cached object predictions: scores **0.590138 / 0.580937 / 0.575523**.
  Keep 64px; 41 tests passed and exact cache replay was verified.
- `combined/augmentation_summary.md` — matched three-seed augmentation screening
  and training-only promotion to seven: gentle color **0.590138**, flip baseline
  **0.587495**, rotation **0.578089**. B-7 adopted after review;
  opt-in rotation/translation support added, 33 tests passed and exact cache replay.
- `combined/augmented_seven_summary.md` — adding diversity to seven standard
  CNNs: A/B/C/D scores **0.587495 / 0.579438 / 0.577276 / 0.578034**.
  Baseline seven still wins; cache-only test, no retraining or submission changes.
- `combined/homogeneous_ten_summary.md` — five/seven/ten baseline CNNs:
  scores **0.582303 / 0.587495 / 0.583707**. Ten did not improve on seven;
  incremental test took 3.19 minutes. Production remained at five during that trial.
- `combined/homogeneous_seven_summary.md` — seven baseline CNNs versus five:
  score **0.587495 versus 0.582303**, measured in a two-minute cached trial.
  Production remained at five during that trial; cached replay matched exactly.
- `combined/heterogeneous_objects_summary.md` — fixed five-member homogeneous,
  training-diverse, architecture-diverse and mixed ensembles.
- The existing homogeneous ensemble won: score **0.582303**, versus
  **0.567057 / 0.572194 / 0.562086** for the three alternatives.
- Raw individual, pairwise, contribution, calibration and timing data are in
  `combined/heterogeneous_objects*`. Those earlier trials did not change production.

## Assignment success (what actually matters)
Graders do **not** score domain accuracy, FPR, or FNR.

They train with your `learn()` and score:

`score = in_acc - 0.4 * |out_acc - 0.1|`

Targets in plain language:
- **in_acc** as high as possible (object recognition on in-domain)
- **out_acc** close to **0.1** (random guessing with 10 classes)
- No published numeric cutoff for “A” vs “B”; relative performance on their holdout sets

Domain metrics here are only for tuning the gate before you combine with the object model.

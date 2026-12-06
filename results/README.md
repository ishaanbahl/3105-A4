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
`learn()` uses seven standard CNNs with flip + color jitter strength 0.15,
including the temporary calibration ensemble, **anti_weight=0.3**, and
least-likely-class gated predictions. Flip-only TTA and conservative
FPR budgets from calibration D are retained.
Object and domain loading sizes are now independent: object **64px/squish**,
domain **64px/pad**. Neither larger experimental domain size was adopted.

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

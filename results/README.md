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
including the temporary calibration ensemble. Flip-only TTA and conservative
dynamic calibration D are unchanged. The controlled B-7 experiment scored
**0.590138**; this is not a new uncached full-training measurement after adoption.

## Latest controlled object comparisons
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

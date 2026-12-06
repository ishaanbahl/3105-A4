# Five versus seven baseline CNNs

The seven-member ensemble improved the measured assignment score from
**0.582303 to 0.587495**, a gain of **0.5192 percentage points** on this evaluation.

- Five CNNs: object-only in/out accuracy **70.5109% / 49.8106%**;
  gated in/out **68.3212% / 35.2273%**; score **58.2303%**.
- Seven CNNs: object-only in/out **70.8029% / 49.6212%**;
  gated in/out **68.6131% / 34.6591%**; score **58.7495%**.

Both independently selected **3%** from configuration D's training-only budget
grid, with **tau 0.817628026008606**. Actual evaluation FPR was **4.2336%** and
FNR **67.2348%** for both. Threshold selection and the domain model were unchanged.

## Controlled, fast comparison

The first five members (seeds 42–46), their predictions, and the domain outputs
were reused. Only seeds **47 and 48** were newly trained, once on the full
labelled training set and once on the shared stratified training partition.
Unseen holdout predictions from the matching seven temporary CNNs calibrated
tau before evaluation. No evaluation labels selected members or thresholds.
Architecture, optimizer, epochs, augmentation, flip TTA and equal probability
averaging were unchanged. All models were trained from scratch on permitted data.

Actual script wall time was **120.82s**, about **two minutes**. Recorded fitting
cost for an independent pipeline rises from **429.70s to 547.21s**
(**7.16 to 9.12 minutes**), summing original full-object, temporary-object and
domain fits. Object-plus-domain forward timing on both evaluation sets rises
from **5.53s to 6.94s**, excluding loading and averaging/gating overhead.
These are local MPS measurements, not Colab benchmarks.

The gain is modest: two more in-domain evaluation images were classified
correctly, and out-domain gated accuracy fell by 0.5682 points. This single
split/seed extension does not establish a robust population improvement.
Production remains at five CNNs; this is an isolated trial, not an adoption.

## Artifacts and replay

Run:

```bash
python experiments/combined/experiment_heterogeneous_objects.py --homogeneous-count 7 --result-name homogeneous_seven
```

Raw metrics, candidates, individual accuracies, pairwise diversity and member
contributions are in `homogeneous_seven.json` and the corresponding CSV files.
The history snapshots and experiment ledger retain the run and its provenance.
A separate `homogeneous_seven_warm` run checks cache replay. All **20 unit tests**
passed, including a check that seven is exactly the original five plus seeds
47 and 48, with no changed member recipes. Replay matched all metrics exactly,
hit every cache and took **1.21s** internally, with no fitting or neural inference.

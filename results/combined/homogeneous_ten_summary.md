# Five, seven and ten baseline CNNs

Ten CNNs did not improve on seven in this trial. Seven remains the best measured
homogeneous ensemble, although production is still the original five.

## Assignment results

- **Five:** object-only in/out **70.5109% / 49.8106%**;
  gated in/out **68.3212% / 35.2273%**; score **58.2303%**.
- **Seven:** object-only in/out **70.8029% / 49.6212%**;
  gated in/out **68.6131% / 34.6591%**; score **58.7495%**.
- **Ten:** object-only in/out **70.8029% / 50.5682%**;
  gated in/out **68.6131% / 35.6061%**; score **58.3707%**.

Ten loses **0.3788 score percentage points versus seven**: in-domain accuracy
is unchanged, while gated out-domain accuracy increases by 0.9470 points.
Ten is only **0.1405 points above five**. The extra computation is not justified
by these measured results.

All three independently selected the same **3%** training-only FPR budget and
**tau 0.817628026008606**. Actual evaluation FPR was **4.2336%** and
FNR **67.2348%**. Thus gate decisions are identical across comparisons.

## Controlled incremental test and runtime

Only seeds **49–51** were new; seeds **42–48**, their predictions and the domain
outputs were reused. Each new member had a full-data fit and a temporary fit on
the same stratified training partition. Tau used only unseen training-holdout
predictions from the matching ten-member temporary ensemble. No evaluation
labels selected members or thresholds.

Architecture, 40 epochs, optimizer, augmentation, equal probability averaging,
flip TTA, shared splits and configuration D's calibration policy were unchanged.
No pretrained weights or external data were used.

The incremental experiment took **191.39s (3.19 min)**. Recorded independent
pipeline fitting costs, including temporary objects and domain fitting:

- Five: **429.70s (7.16 min)**; object-plus-domain inference **5.53s**.
- Seven: **547.21s (9.12 min)**; inference **6.94s**.
- Ten: **733.23s (12.22 min)**; inference **9.71s**.

Fitting costs sum original recorded component timings, not new full-`learn()`
wall-clock benchmarks. Inference is on both evaluation datasets, excluding
loading and averaging/gating overhead. These are local MPS times; Colab was
not benchmarked.

Oracle in-domain accuracy increased from **83.36%** at seven to **85.55%** at
ten, but equal averaging captured no additional net correct in-domain images.
Mean error correlation barely changed (**0.6983 to 0.6979**). Adding members
does not guarantee an improvement. This is one seed sequence and evaluation
split, not proof that seven is universally optimal.

## Artifacts

Run:

```bash
python experiments/combined/experiment_heterogeneous_objects.py --homogeneous-count 10 --result-name homogeneous_ten
```

`homogeneous_ten.json` and corresponding CSVs record threshold candidates,
individual accuracies, pairwise diversity, member contributions and runtimes.
Seven's comparison is retained in `homogeneous_seven.*`.
History snapshots and the experiment ledger retain both trials and provenance.
`homogeneous_ten_warm.*` records cache replay: **1.22s**, all caches hit and all
metrics matched exactly. Checks also verified identical splits/settings and
that ten's first seven members are precisely the previous seven. No production
settings or public interfaces were changed.

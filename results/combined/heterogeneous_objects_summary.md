# Heterogeneous object ensembles: results

## Decision

Keep the existing homogeneous five-SmallCNN production ensemble. None of the
three predeclared diverse ensembles improved the assignment score on this
controlled evaluation. `A4codes.py` was not changed by this experiment.

Here A–D name **object ensembles**, not the earlier calibration experiment.
All four use the adopted conservative calibration configuration D.

## End-to-end results

Percentages below are accuracy/score percentages, not relative improvements.
“Before” is object-only; “after” includes domain gating.

- **A — homogeneous baseline:** before in/out **70.5109% / 49.8106%**;
  after **68.3212% / 35.2273%**; score **58.2303%**.
  Pipeline fitting: **429.70s (7.16 min)**.
  Object inference: **4.56s**; including shared domain inference: **5.53s**.
- **B — training diversity:** before **68.6131% / 48.2955%**;
  after **66.5693% / 34.6591%**; score **56.7057%**,
  **1.5246 percentage points below A**.
  Pipeline fitting: **478.63s (7.98 min)**.
  Object inference: **5.21s**; including domain: **6.18s**.
- **C — architecture diversity:** before **69.0511% / 50.3788%**;
  after **67.0073% / 34.4697%**; score **57.2194%**,
  **1.0108 points below A**.
  Pipeline fitting: **592.07s (9.87 min)**.
  Object inference: **7.07s**; including domain: **8.04s**.
- **D — mixed diversity:** before **67.5912% / 48.1061%**;
  after **65.6934% / 33.7121%**; score **56.2086%**,
  **2.0217 points below A**.
  Pipeline fitting: **595.67s (9.93 min)**.
  Object inference: **6.55s**; including domain: **7.52s**.

Each ensemble independently selected **3%** from the unchanged candidate budgets
using only training holdouts. All selected **tau = 0.817628026008606**.
Consequently all used the same gate: actual evaluation **FPR 4.2336%** and
**FNR 67.2348%**. The different final scores therefore come from the different
object predictions, not different gate decisions.

The diverse ensembles reduced out-domain accuracy after gating, but their
in-domain accuracy losses cost more than the weighted out-domain benefit.

## Did diversity actually increase?

Yes. On in-domain evaluation images:

- A: mean prediction agreement **79.47%**, mean binary-error correlation
  **0.6990**, oracle accuracy **81.90%**.
- B: agreement **74.07%**, error correlation **0.6425**, oracle **81.75%**.
- C: agreement **72.00%**, error correlation **0.5949**, oracle **83.50%**.
- D: agreement **69.12%**, error correlation **0.5759**, oracle **84.53%**.

Architectural/mixed diversity created additional potentially complementary
correct predictions, but equal probability averaging did not turn that higher
oracle accuracy into better actual accuracy.

The baseline individuals achieved **67.30–69.34%** in-domain accuracy.
New variants ranged from **60.73%** (three-block CNN) to **68.03%**
(no label smoothing). ResNet achieved **66.13%**, SGD **61.61%**, gentle crops
**64.53%**, dropout 0.5 **65.84%**, width 16 **67.88%**, and width 48 **65.11%**.
Full individual in/out accuracies and timings are in the individual CSV.

Weaker individuals can still help a particular ensemble:

- In D, ResNet uniquely classified **21** images correctly and improved equal-
  average in-domain accuracy by **0.876 points** versus removing it: **19**
  predictions corrected and **13** harmed.
- In C, the inexpensive width-16 member improved in-domain accuracy by
  **1.314 points** versus removing it, despite not being the strongest
  individual network.
- Conversely, D's three-block member had **14** unique rescues but reduced
  ensemble accuracy by **1.314 points**: **4** corrected versus **13** harmed.
  A unique rescue is not necessarily captured by probability averaging.

These are retrospective diagnostics, not evaluation-driven member selection.
No new ensemble assembled from those diagnostics was fitted or deployed.

## Runtime, replay and limitations

The initial shared experiment took **752.31s (12.54 min)** of actual script
wall time, reusing the baseline/domain checkpoints and fitting eight new
variants on both full and temporary training partitions. Per-pipeline fitting
estimates above sum original recorded full-object, temporary-object and domain
fit times; they are not four fresh full-`learn()` wall-clock benchmarks.
The extra cost of B/C/D is not justified by these results.

A replay took approximately **2.7s** internally with no model fitting or object
neural inference. It additionally measured the frozen domain model once:
**0.968s** on both evaluation datasets, with scores checked against cached
outputs. Total inference timings above sum object and domain forward timings;
they exclude image loading, checkpoint loading and tiny averaging/gating costs.

Automated comparison verified exact replay of all recorded prediction metrics,
memberships, splits, individual results, pairwise diagnostics and contribution
counts. The baseline also matched the earlier conservative-calibration result.
All **19 unit tests** passed.

These are local Apple MPS measurements. They are below the 30-minute target
locally, but Colab runtime was not measured. Replaying caches is not an
independent training repetition.

This is one seed set and one training split. In fact, B's temporary held-out
in-domain accuracy was **67.15%**, above A's **62.77%**, despite worse full-model
evaluation performance. A small training holdout is not a guarantee of
generalization; more splits would be needed before introducing adaptive member
selection. These results reject these particular equal-weight configurations,
not heterogeneous ensembles in general.

## Artifacts

- `heterogeneous_objects.json` / `.csv`: original comparison and cold-run timing.
- `heterogeneous_objects_individual.csv`: all 13 individuals, both domains.
- `heterogeneous_objects_pairs.csv`: agreement and error correlations.
- `heterogeneous_objects_contributions.csv`: rescues and leave-one-out changes.
- `heterogeneous_objects_warm.*`: replay, including shared domain/total
  inference timing columns.
- `history/` and `experiment_ledger.csv`: timestamped raw results/provenance.
- `heterogeneous_objects_notes.md`: fixed recipes, leakage controls and command.

Thresholds remain training-only and dynamic; the disabled-gate fixes,
five-member production ensemble, and public interfaces remain unchanged.

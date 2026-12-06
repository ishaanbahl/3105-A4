# Conservative budget results

## Outcome

D and E both selected **3%** using held-out training predictions only, with
tau **0.8176280260**. Both achieved:

- In-domain accuracy: **0.683212**.
- Out-domain accuracy: **0.352273**.
- Assignment score: **0.582303**.
- Actual evaluation FPR: **0.042336**.
- Evaluation FNR: **0.672348**.

The budget remains adaptive; 3% is this run's selection, not a hardcoded
deployment setting. A 3% calibration budget is not a guaranteed 3% population
or evaluation FPR.

## Comparison with A/B/C

- A and B: in **0.665693**, out **0.333333**, score **0.572360**;
  actual FPR **0.056934**, FNR **0.621212**; selected budget **5%**,
  tau **0.7840910554**.
- C: in **0.600000**, out **0.225379**, score **0.549849**;
  actual FPR **0.181022**, FNR **0.367424**; selected budget **20%**,
  tau **0.5533504486**.
- D and E: same result as one another, score **0.582303**.

Thus D/E improve the score by **0.032454** versus C and **0.009943** versus A/B.
In-domain accuracy rises by 8.32 percentage points versus C and 1.75 points
versus A/B. Out-domain accuracy increases too (undesirable), but its weighted
penalty is smaller than the in-domain gain.

The object-only accuracies are identical for every configuration:
in **0.705109**, out **0.498106**. A/B/C reproduced the previous controlled
experiment's accuracies, thresholds and budgets exactly.

This supports conservative candidate grids on this fixed split. It does not
establish robustness on other splits or unseen TA data. E's extra candidates
gave no advantage on this run. No submitted model setting was changed.

## Runtime and cache verification

The first execution created the missing checkpoints and predictions:

- Actual script wall time: **440.54 seconds** (approximately 7.34 minutes).
- Shared full-object plus domain fitting: **271.06 seconds** (needed by A/B).
- Including the temporary object: **429.70 seconds** of fitting (needed by
  C/D/E). This cost is shared, not incurred separately for each configuration.
- Threshold-selection and metric calculations: less than 0.003 seconds per
  configuration once predictions are available.

A second execution reused both prediction caches:

```bash
python experiments/combined/sweep_conservative_budgets.py --result-name calibration_abcde_warm
```

- Warm script wall time: **0.364 seconds**, or approximately **3.1 seconds**
  including interpreter/import/startup overhead measured by the command runner.
- No model fitting and no neural inference.
- All five configurations' accuracies, scores, FPR/FNR, selected budgets and
  thresholds matched the cold run exactly.

Detailed cold results: `calibration_abcde.csv` / `.json`.
Warm verification: `calibration_abcde_warm.csv` / `.json`.
Cache design and methodology: `conservative_budgets_notes.md`.

The assignment's `learn()` still runs fresh and has not adopted D or E. These
are isolated experimental comparisons; no new final full-`learn()` headline
result is claimed.

## Adopted default

After the isolated comparison, configuration D was adopted for the final
object-aware refinement in `learn()`: `GATE_FPR_BUDGETS = (0, .01, .02, .03, .05)`.
The original domain-candidate selection budgets remain unchanged. Neither the
3% budget nor tau 0.817628 is hardcoded; both are selected from training-only
calibration data on each call.

The result above is the cached D experiment, not a new uncached full training
run after adoption. A regression test verifies that refinement passes D's grid
to the selector and stores the dynamically returned threshold and budget.

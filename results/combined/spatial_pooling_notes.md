# Spatial object pooling — controlled protocol

## Baseline and opt-in implementation

The reference is the adopted seven-CNN, anti-weight 0.3, original mixed-BN
configuration, not the unsuccessful BN-recalibrated copies.
The preceding checkpoint-only experiment reproduced its **0.611145785** score.
This study verifies the identities of all original checkpoint files and proves
that the new default 1×1 constructor produces identical initial parameters,
forward results and embeddings to `62875e5`, for both object and domain networks.
The completed run also verifies fresh seven-model baseline evaluation metrics.

`SmallCNN(pool_size=...)` controls only the classification head's pooling grid
and linear input dimension. Default `pool_size=1` is unchanged. `embed()` retains
its existing global-average implementation, so the three-block domain CNN still
has 128-dimensional embeddings. Domain weights and running statistics are reused
without fitting; their state hashes are verified.

Alternative object fits supply an experimental partial constructor through the
existing object architecture factory. The original object trainer, optimizer,
augmentation, anti-loss, BN updates and inference implementation are reused.
The factory override is scoped to an individual object fit and restored afterward.
No new experimental architecture is selected by production `learn()`.

## Fixed settings

- Object input: 64px/squish; four-block SmallCNN, width 32, dropout 0.3.
- Flip plus 15% brightness/contrast/saturation jitter; flip-only TTA.
- 40 epochs, batch size 32, Adam 0.001, weight decay 0.0001, per-step cosine.
- Label smoothing 0.1, mixup disabled, anti-top-class weight 0.3.
- Both in-domain and out-domain fitting passes update BN, as in production.
- Three unchanged domain CNNs, 64px/pad, existing fitted adaptive winner.
- Conservative budgets 0%, 1%, 2%, 3%, 5%; least-likely-class gating.
- Shared stratified in-domain holdout and fixed out-domain split.

Temporary object fits retain production's existing anti-loss scope: in-domain
fitting images only, but all unlabelled out-domain training images. The previously
documented out-holdout exposure is inherited equally, not silently corrected in
this architectural experiment. In-domain validation is unseen. Final object
fits use all permitted training images.

To isolate the pooling change when reusing baseline weights, new fits use the
same local Python 3.12/PyTorch 2.5.1 stack that trained those baseline weights.
The updated Colab requirements remain untouched; this is not a new Colab T4
training benchmark.

## Screening and promotion, fixed before new evaluation access

- Screen 1×1, 2×2, 4×4 using temporary ensembles with seeds 42–44.
- Promote exactly one alternative by highest held-out in-domain accuracy,
  then existing training-only calibration proxy, then smaller pooling grid.
  The best alternative is tested even if neither beats baseline validation.
- Write the promotion manifest before adding members or inspecting new
  alternative evaluation results.
- Full-size comparisons: baseline and promoted alternative, seven seeds 42–48.
- All three configurations also get three-model full-data evaluation committees,
  so their screen evaluation numbers are mutually comparable.
- Three-model and seven-model scores must not be compared as if count were fixed.
- Calibrate tau separately from each matching temporary ensemble and freeze every
  threshold before evaluation-image access. Evaluation labels never choose
  pooling size, seeds, members, thresholds or promotion.

## Metrics and reuse

Training/held-out accuracy and their gap use the same temporary fitting model.
Final full-data fitting accuracy is additionally reported, not treated as an
independent generalization measurement. Parameter counts are reported per CNN
and for the whole committee.

Original 1×1 checkpoints are reused. Alternative checkpoints/predictions are
cached independently per grid, seed, fitting scope, data content, source,
settings and runtime, allowing interruption/resume and expansion without refits.
All baseline files and domain state must retain identical hashes.
Per-configuration projected fitting sums final + temporary + unchanged historical
domain fitting; shared research wall and inference times are separate.

```bash
.venv/bin/python -m unittest discover -s experiments/combined -p 'test_*.py'
.venv/bin/python experiments/combined/spatial_pooling.py
.venv/bin/python experiments/combined/spatial_pooling.py --result-name spatial_pooling_warm
```

Submission defaults remain 1×1/seven networks/anti-weight 0.3 pending review.

## Completed findings

- Fresh seven-network baseline exactly reproduced **61.1146%**.
- Three-network scores for 1×1 / 2×2 / 4×4:
  **61.0388% / 61.8981% / 59.7675%**.
  The 2×2 evaluation result is promising within this matched three-network
  comparison, but it did not alter the frozen promotion.
- Training-only held-out screening selected 4×4: accuracy **67.8832%** tied
  1×1, versus **65.6934%** for 2×2; the existing proxy broke the tie.
- Seven-network 4×4 object-only in accuracy improved
  **70.9489% → 71.5328%**, but object-only out accuracy also increased
  **43.3712% → 46.5909%**.
- Gated in accuracy improved **68.1752% → 68.7591%**; gated out accuracy
  increased **27.6515% → 29.7348%**. The in reward gained **0.5839 points**,
  but the out penalty grew **0.8333 points**. Score decreased
  **61.1146% → 60.8652%** (**−0.2494 points**).
- Seven-network out confidence fell **0.386631 → 0.351511** despite increased
  out correctness. Confidence is not an estimate of correctness here.
- All five comparisons selected the same **3%** budget and
  **tau=0.817628026008606**. No evaluation calibration was performed.

### Generalization and parameter cost

The three-model 2×2 head increased fitting accuracy **97.6190% → 99.4505%**
while held-out accuracy fell **67.8832% → 65.6934%**. Its gap increased
**29.7358 → 33.7571 points**, consistent with additional overfitting on this split.

The 4×4 head does not show the same pattern. At seven models, temporary fitting
and held-out accuracies both fell (**98.7179% → 96.3370%** and
**67.1533% → 65.6934%**). Its slightly smaller gap
(**31.5647 → 30.6436 points**) is not evidence of improved validation performance.
Its modest in-eval improvement did not translate into a higher assignment score.

Per-network head parameters are **2,570 / 10,250 / 40,970** for 1×1/2×2/4×4;
total parameters **1,175,786 / 1,183,466 / 1,214,186**.
The 4×4 head adds 38,400 parameters/CNN (about 3.27% total), while leaving
the feature extractor architecture and domain embeddings unchanged.

### Runtime and verification

- Shared cold research wall **1197.45s (19.96min)**; 20 new object members:
  3 temporary/full 2×2 and 7 temporary/full 4×4. Baseline/domain fits reused.
- Projected seven-network fitting **17.58min** for historical baseline costs,
  **15.44min** for 4×4. These use differently timed runs and are not evidence
  that a larger head inherently trains faster, nor a Colab benchmark.
- Summed seven-member evaluation inference **5.82s / 6.22s**, respectively.
- All 20 new checkpoint metadata/head shapes were verified. Original mixed-BN
  update counts remain **1,440** per BN layer for temporary fits and **1,760**
  for full fits; no BN recalibration or update prevention was introduced.
- Original object/domain files and all fitted domain tensor state are unchanged.
- All **79 regression tests** pass on the original Python 3.12/PyTorch 2.5.1
  stack and Python 3.13.16/PyTorch 2.14.1; no IDE linter errors.
- Warm replay reproduced all five metric rows and promotion exactly in
  **3.55s**, with **51 cache hits** and no fitting. Both runs are archived in
  immutable history and indexed in the existing experiment ledger.

Retain the existing seven-network 1×1 production configuration. The 2×2 grid
has not been measured at seven networks, and its three-network evaluation
ranking must not be presented as a verified seven-network improvement.

## Subsequent exploratory follow-up

The paragraph above records the conclusion of the original predeclared study.
The user subsequently requested a separate seven-CNN 2×2 evaluation specifically
because of its observed three-CNN evaluation gain. That follow-up is completed
in `spatial_pooling_2x2_followup_summary.md`: **62.1901%** versus the matched
seven-CNN baseline **61.1146%**. It does not rewrite the original 4×4 promotion,
nor constitute a new blind evaluation. Tau still uses training-only data.

Only eight additional object CNNs were fitted (seeds 45–48, temporary and full),
with all prior checkpoints and domain scores reused. Current production settings
remain unchanged pending review. Raw results, protocol, frozen calibration,
hash audits, zero-fit warm replay and immutable history are stored separately.

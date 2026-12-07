# Seven-CNN 2×2 pooling — evaluation-motivated follow-up

Production remains seven 1×1 object CNNs; no submitted settings changed.

## Scope and interpretation
This follow-up was explicitly requested after observing the three-CNN
2×2 score **61.8981%**, versus its matched
1×1 baseline **61.0388%**.
It is **evaluation-motivated exploratory work**, not a promotion under the
original predeclared training-only rule. That rule's recorded winner
remains **4×4**; original result files are unchanged.
The evaluation data are reused, not a fresh independent test.

- Seeds 42–48; existing 2×2 seeds 42–44 reused in both fitting scopes.
- Only missing seeds 45–48 can be trained: four temporary plus four full fits.
- All domain weights and cached training/evaluation scores reused, without
  domain forward passes or CNN/head fitting.
- All other settings unchanged: anti-weight 0.3, original mixed-domain BN,
  40 epochs, Adam/cosine, smoothing 0.1, 64px/squish object input,
  horizontal flip + color jitter 0.15, flip TTA, equal probability averaging.
- Same shared splits and training-only FPR budgets 0/1/2/3/5%; tau is
  recalculated from the matching seven-member temporary ensemble.
- Size, seeds and settings are fixed by the follow-up protocol before
  new fits; tau and calibration budget are frozen before new seven-model
  evaluation predictions. Evaluation labels never fit weights or tau.
- As in the original comparison, temporary in validation is unseen but
  production's existing out-holdout anti-loss exposure is preserved,
  not silently corrected in this experiment.

## Seven-model comparison
### 1×1, 7 CNNs
- Temporary fitting / held-out in accuracy: **98.7179% / 67.1533%**; gap **31.5647 points**.
- Final full-data fitting accuracy: **99.7072%**.
- Object-only eval in/out: **70.9489% / 43.3712%**.
- Gated eval in/out: **68.1752% / 27.6515%**.
- Assignment score: **61.1146%**.
- Out-domain mean max probability: **0.386631** (confidence, not correctness).
- Tau **0.817628026009**, FPR budget **3%**;
  actual eval FPR/FNR **4.2336% / 67.2348%**.
- Head features **256**; per-CNN head / total parameters **2,570 / 1,175,786**.
- Committee head / total parameters: **17,990 / 8,230,502**.
- Projected fitting **1054.76s (17.58min)**; summed member eval inference **5.82s**.

### 2×2, 7 CNNs
- Temporary fitting / held-out in accuracy: **99.6337% / 67.8832%**; gap **31.7505 points**.
- Final full-data fitting accuracy: **99.8536%**.
- Object-only eval in/out: **72.8467% / 46.5909%**.
- Gated eval in/out: **69.7810% / 28.9773%**.
- Assignment score: **62.1901%**.
- Out-domain mean max probability: **0.339887** (confidence, not correctness).
- Tau **0.817628026009**, FPR budget **3%**;
  actual eval FPR/FNR **4.2336% / 67.2348%**.
- Head features **1,024**; per-CNN head / total parameters **10,250 / 1,183,466**.
- Committee head / total parameters: **71,750 / 8,284,262**.
- Projected fitting **900.75s (15.01min)**; summed member eval inference **5.39s**.

## Did the observed gain persist?
- Matched three-model score change: **+0.8593 points**.
- Matched seven-model score change: **+1.0755 points**.
- Yes: the seven-model 2×2 committee also improves the measured score.
- Object-only in/out changes: **+1.8978 / +3.2197 points**.
- Gated in reward change: **+1.6058 points**;
  change in out penalty: **+0.5303 points**.
- Held-out in change: **+0.7299 points**;
  fitting/held-out gap change: **+0.1858 points**.
- Held-out performance is from 137 images; one prediction is 0.7299 points.
  It is not replaced by fitting accuracy on the full-data final models.
- Do not extrapolate this reused-evaluation result to unseen TA datasets.
  Production adoption remains a separate review decision.

## Runtime and verification
- Runtime environment: **{'python': '3.12.16', 'torch': '2.5.1', 'device': 'mps'}**. Same original training stack
  as the reused checkpoints; not a new Colab T4 benchmark.
- Actual newly fitted CNNs this run: **8**;
  their cache-build time: **453.88s**
  (includes saving; excludes reused historical fits).
- Follow-up research wall: **462.88s (7.71min)**.
- Projected per-configuration fitting above sums seven temporary plus
  seven final object fits and the unchanged cached domain fit. It mixes
  historical/new timings, so it is not a controlled speed comparison.
- Inference is summed member prediction time, not total production
  inference including loading and domain forwards.
- All 14 2×2 checkpoints verified: 1,024 head features, 10,250 head
  parameters, 1,183,466 total parameters per CNN. Original mixed-BN
  counters remain 1,440 temporary / 1,760 full-data per BN layer.
- All 20 previous alternative checkpoint hashes, 15 original baseline/
  domain files, fitted domain tensor state, original experiment JSON
  and current A4codes.py are unchanged by this follow-up.
- Five prior metric rows reproduce exactly. Raw metrics, all tau
  candidates, hashes, fixed protocol, frozen calibration, immutable
  history and experiment-ledger entry are saved alongside this report.
- Warm replay: **1.94s**, zero fits,
  **77 cache hits**, six identical metric rows,
  identical selection and checkpoint audit.

## Reproduction
```bash
.venv/bin/python experiments/combined/spatial_pooling.py --followup-pool2
.venv/bin/python experiments/combined/spatial_pooling.py --followup-pool2 --result-name spatial_pooling_2x2_followup_warm
.venv/bin/python experiments/combined/summarize_spatial_pooling_followup.py
```
Original predeclared study: `spatial_pooling_summary.md`.

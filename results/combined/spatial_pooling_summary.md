# Spatial object CNN pooling

Production remains 1×1 pooling, seven object CNNs, anti-weight 0.3.
Domain architecture, embeddings, fitted weights and BN statistics are unchanged.
Default constructor initialization, forward output and embeddings were
verified bit-for-bit against the pre-change class. Fresh baseline evaluation
reproduces the preceding 61.11% measurement.

## Protocol
- Same 64px/squish object input, original mixed-domain BN behavior, flip
  and 15% color jitter, 40 epochs, smoothing 0.1, Adam/cosine and flip TTA.
- Original 1×1 checkpoints reused. Alternative CNNs fit from scratch on
  permitted training data, with matched seeds. No domain CNNs are fitted.
- Temporary object fits preserve the adopted production fitting scope,
  including its previously documented out-holdout anti-loss exposure.
  In-domain holdouts remain unseen. No calibration policy change is bundled in.
- Three temporary seeds 42–44 screen all grids; exactly one alternative
  promoted by held-out in accuracy, then existing proxy, then smaller grid.
- Frozen training-only promotion: **4×4**.
- Baseline and promoted grid receive seven-member comparisons (seeds 42–48).
  All grids also receive full-data three-member final fits for fair screen
  evaluation. Do not compare three-member scores directly to seven-member scores.
- All tau choices and fitting decisions frozen before new evaluation-image access.

## Three-model screen
### 1×1, 3 CNNs
- Temporary fitting / held-out in accuracy: **97.6190% / 67.8832%**; gap **29.7358 points**.
- Final full-data fitting accuracy: **99.7072%**.
- Object-only eval in/out: **70.9489% / 44.1288%**.
- Gated eval in/out: **68.1752% / 27.8409%**.
- Assignment score: **61.0388%**.
- Out-domain mean max probability: **0.391731** (confidence, not correctness).
- Tau **0.817628026009**, FPR budget **3%**;
  actual eval FPR/FNR **4.2336% / 67.2348%**.
- Head features **256**; per-CNN head / total parameters **2,570 / 1,175,786**.
- Committee head / total parameters: **7,710 / 3,527,358**.
- Projected fitting **515.42s (8.59min)**; summed member eval inference **2.31s**.

### 2×2, 3 CNNs
- Temporary fitting / held-out in accuracy: **99.4505% / 65.6934%**; gap **33.7571 points**.
- Final full-data fitting accuracy: **99.8536%**.
- Object-only eval in/out: **72.5547% / 44.6970%**.
- Gated eval in/out: **69.4890% / 28.9773%**.
- Assignment score: **61.8981%**.
- Out-domain mean max probability: **0.341000** (confidence, not correctness).
- Tau **0.817628026009**, FPR budget **3%**;
  actual eval FPR/FNR **4.2336% / 67.2348%**.
- Head features **1,024**; per-CNN head / total parameters **10,250 / 1,183,466**.
- Committee head / total parameters: **30,750 / 3,550,398**.
- Projected fitting **446.97s (7.45min)**; summed member eval inference **2.64s**.

### 4×4, 3 CNNs
- Temporary fitting / held-out in accuracy: **94.1392% / 67.8832%**; gap **26.2560 points**.
- Final full-data fitting accuracy: **99.8536%**.
- Object-only eval in/out: **70.2190% / 46.2121%**.
- Gated eval in/out: **67.7372% / 29.9242%**.
- Assignment score: **59.7675%**.
- Out-domain mean max probability: **0.361295** (confidence, not correctness).
- Tau **0.817628026009**, FPR budget **3%**;
  actual eval FPR/FNR **4.2336% / 67.2348%**.
- Head features **4,096**; per-CNN head / total parameters **40,970 / 1,214,186**.
- Committee head / total parameters: **122,910 / 3,642,558**.
- Projected fitting **455.46s (7.59min)**; summed member eval inference **2.69s**.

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

### 4×4, 7 CNNs
- Temporary fitting / held-out in accuracy: **96.3370% / 65.6934%**; gap **30.6436 points**.
- Final full-data fitting accuracy: **99.8536%**.
- Object-only eval in/out: **71.5328% / 46.5909%**.
- Gated eval in/out: **68.7591% / 29.7348%**.
- Assignment score: **60.8652%**.
- Out-domain mean max probability: **0.351511** (confidence, not correctness).
- Tau **0.817628026009**, FPR budget **3%**;
  actual eval FPR/FNR **4.2336% / 67.2348%**.
- Head features **4,096**; per-CNN head / total parameters **40,970 / 1,214,186**.
- Committee head / total parameters: **286,790 / 8,499,302**.
- Projected fitting **926.18s (15.44min)**; summed member eval inference **6.22s**.

## Interpretation
- Seven-model score change: **-0.2494 percentage points**.
- Seven-model object-only in-eval change: **+0.5839 points**.
- Seven-model held-out in accuracy change: **-1.4599 points**.
- Seven-model fitting/held-out gap change: **-0.9211 points**.
- Gated in reward changes by **+0.5839 points**, while the out-accuracy penalty changes by **+0.8333 points**.
- Out-domain confidence **0.386631 → 0.351511** does not track out correctness: object-only out accuracy **43.3712% → 46.5909%**.
- The promoted alternative did not improve the seven-model score; retain 1×1 pooling.
- Larger heads are not assumed to generalize better. Fitting/held-out
  gaps above use the same temporary models and images, not full-fit
  training accuracy versus predictions from a different model.
- A single fixed split and committee do not establish dataset-independent superiority.
- Best three-model evaluation score: **2×2**, **61.8981%**, versus matched baseline **61.0388%**.
  Evaluation ranking did not change the frozen training-only promotion.
  The unpromoted grid has no seven-model measurement in this study.

## Runtime and tracking
- Runtime environment: **{'python': '3.12.16', 'torch': '2.5.1', 'device': 'mps'}**.
- Original checkpoint training stack used to isolate the architecture change;
  updated Colab requirements are unchanged. These are not new T4 training results.
- Shared research wall: **1197.45s (19.96min)** across configurations.
- Per-configuration projected fitting sums full + temporary object members
  and unchanged cached domain fitting. Cached baseline times are historical.
- Inference times sum individually cached member predictions; not an
  optimized production committee benchmark or total data-loading time.
- Original checkpoint hashes and all fitted domain state remain identical.
- Raw metrics, all threshold candidates, split indices and source/cache
  fingerprints are in `spatial_pooling.json`, immutable history and ledger.
- See `spatial_pooling_notes.md` for reproduction and the fixed protocol.
- Three-model **2×2** fitting/held-out gap changes by **+4.0213 points** versus 1×1.
- Three-model **4×4** fitting/held-out gap changes by **-3.4799 points** versus 1×1.
- Warm replay **3.55s**: all **5** rows and promotion match exactly; every cache lookup hit.

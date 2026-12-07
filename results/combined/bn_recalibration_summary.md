# In-domain-only batch normalization recalibration

Production is unchanged. No object or domain CNNs were retrained.
A uses the saved production-weight 0.3/7 CNNs with their original BN state;
B uses independent copies, changing only BN running statistics/counters.

## Protocol
- Same object architecture, anti-loss weight, augmentation recipe, seven
  members, flip TTA, class mapping and shared stratified split.
- Temporary BN pass uses only its original in-domain fitting partition;
  full-data BN pass uses all permitted in-domain training images.
- No evaluation or out-domain images enter BN recalculation.
- Reset running mean/variance/counters, disable dropout, enable training
  only for BN layers, run under `torch.no_grad()`, restore BN momentum
  and evaluation mode afterward.
- One clean-input pass; BN-only train mode; dropout eval; cumulative balanced-batch averaging; maximum batch size 32.
  Balanced random partitions differ by at most one image, avoiding an
  overweight tiny final batch. These are standard cumulative batch
  estimates, not exact whole-dataset population variances.
- Recompute both training-only thresholds with the unchanged conservative
  FPR budgets [0.0, 0.01, 0.02, 0.03, 0.05]; freeze before evaluation access.
- Fitted domain CNNs, their BN statistics and all classifier-head state
  are unchanged. Only the object-aware gate threshold may change.

## Matched calibration provenance
The user chose to leave production's temporary anti-loss fitting scope
unchanged. These are the matching legacy temporary checkpoints: their
original anti-loss fit included all out-domain training images.
In-domain validation is unseen; original out-domain validation exposure
is inherited in both arms, not newly introduced or silently corrected.
BN recalculation itself uses neither validation subset.

- temporary: **546** in-domain fitting images/member;
  **18** balanced batches/member, batch sizes **30–31**.
- full: **683** in-domain fitting images/member;
  **22** balanced batches/member, batch sizes **31–32**.

## Results
### A: original BN
- Held-out in-domain object accuracy: **67.1533%**.
- Object-only eval in/out: **70.9489% / 43.3712%**.
- Gated eval in/out: **68.1752% / 27.6515%**.
- Assignment score: **61.1146%**.
- Out-domain mean max probability: **0.386631** (confidence, not correctness).
- Tau **0.817628085613**; FPR budget **3%**.
- Actual evaluation FPR/FNR: **4.2336% / 67.2348%**.
- BN copy/reset/pass/verification: **0.00s**;
  held-out prediction **1.46s**,
  evaluation object inference **6.34s**.
- Measured processing overhead versus A: **+0.00s**.

### B: in-domain-only recalibrated BN
- Held-out in-domain object accuracy: **68.6131%**.
- Object-only eval in/out: **70.9489% / 44.1288%**.
- Gated eval in/out: **68.1752% / 28.0303%**.
- Assignment score: **60.9631%**.
- Out-domain mean max probability: **0.405373** (confidence, not correctness).
- Tau **0.817628085613**; FPR budget **3%**.
- Actual evaluation FPR/FNR: **4.2336% / 67.2348%**.
- BN copy/reset/pass/verification: **18.03s**;
  held-out prediction **1.40s**,
  evaluation object inference **6.29s**.
- Measured processing overhead versus A: **+17.93s**.

## Interpretation
- Score change B−A: **-0.1515 percentage points**.
- Held-out in accuracy change: **+1.4598 points**.
- Object-only in eval change: **+0.0000 points**.
- BN recalibration did not improve this paired score; retain the current configuration.
- This tests post-training statistics replacement, not training with
  out-domain BN updates prevented. Learned weights may be co-adapted
  to the original mixed-domain statistics.
- One fixed dataset/split/seed committee; not an independent training replication.
- Fresh A versus historical saved production score: **61.1146% / 61.1146%**.

## Verification and runtime
- **14** object CNN copies verified, **364** parameter tensors byte-hashed.
- **336** changed buffers, all BN running means/variances/counters. No affine parameter or other buffer changed.
- Original object checkpoints and the domain checkpoint retain identical
  file SHA-256 hashes; in-memory original/domain state is also unchanged.
- Runtime: **{'python': '3.13.16', 'torch': '2.14.1', 'numpy': '2.4.6', 'device': 'mps'}**. Requirements-matching dependency stack;
  reused checkpoints were originally trained with PyTorch 2.5.1.
- Shared experiment wall: **38.56s**.
- Timing is local, not a Colab T4 benchmark. Cached artifacts retain
  their original operation times; warm-run wall is separate.
- No new assignment training-runtime projection is needed: new CNN fits = 0.
- Raw metrics, training-only threshold candidates, split indices and all
  tensor/file-hash audits are in `bn_recalibration.json` and immutable history;
  headline metrics are indexed in the existing experiment ledger.
- Warm replay: **3.69s**, all **6** cache lookups hit. All non-timing metrics,
  thresholds and recalibrated state audits reproduce exactly.

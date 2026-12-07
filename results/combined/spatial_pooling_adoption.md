# Adopted: seven object CNNs with 2×2 pooling

Adopted at the user's request following the evaluation-motivated follow-up.
The experimental result and its selection caveat remain recorded in
`spatial_pooling_2x2_followup_summary.md`; adoption does not retroactively
change the original training-only promotion or make this a fresh blind test.

## Production implementation

`A4codes.py` registers a named `small_pool2` factory and selects it in
`OBJECT_SETTINGS`. The factory creates `partial(SmallCNN, pool_size=2)` only
when called during training, not during import. This is the same constructor
used in the successful experiment, without a temporary registry override.

All three object-training calls in `learn()` inherit it: the temporary
calibration ensemble, final full-data ensemble, and insufficient-holdout
fallback. Each production ensemble still has seven members. No cache or
experiment-module import is required to train or use the submission.

Default `SmallCNN`, the existing `small` factory, and the domain CNNs retain
1×1 pooling and unchanged embeddings. No training-loop, anti-loss, augmentation,
BN, optimizer, data-split, threshold-policy or inference-gating change is bundled
in. Existing out-holdout anti-loss exposure remains as previously accepted.
`learn()` and `compute_accuracy()` signatures and requirements are unchanged.

## Verification

- **95 regression tests pass** on the original Python 3.12/PyTorch 2.5.1
  stack and Python 3.13.16/PyTorch 2.14.1 with deprecation/future warnings
  treated as errors in the latter.
- A short seeded training test produces bit-for-bit identical parameters,
  BN buffers and predictions under the production factory and original
  experimental factory. Serialization round-trip preserves predictions.
- Tests cover both normal `learn()` training calls, the no-holdout fallback,
  configurable class counts, unchanged domain dimensions and public API smoke.
- Actual `learn()` orchestration and refinement followed by `compute_accuracy()`
  were replayed with the verified 14 compatible cached object fits and fixed
  domain fit. The production paths reproduce **62.1901%** exactly:
  object-only in/out **72.8467% / 46.5909%**;
  gated in/out **69.7810% / 28.9773%**.
- Tau is recalculated only inside `learn()`: **0.817628026008606**, budget
  **3%** for these training data. It is not hardcoded and remains unchanged
  during evaluation. All object/domain parameter and BN states and checkpoint
  files remain identical throughout this replay.
- The latest replay took **14.95s** locally, with **zero new CNN fits**. It is
  verification of cached-weight production execution, not a new complete
  training run or a Colab training-time benchmark.
- Import cleanup and filename/path regressions are additionally documented
  in `colab_compatibility.md`; dataset loading behavior remains unchanged.

Raw replay data: `spatial_pooling_adopted_replay.json`, also archived in
immutable history and indexed in the experiment ledger.

```bash
.venv/bin/python -m unittest discover -s experiments/combined -p 'test_*.py'
.venv/bin/python experiments/combined/verify_spatial_pooling_adoption.py
```

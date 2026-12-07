# Adopted: 2×2 domain CNN pooling

Adopted at the user's request after reviewing the isolated experiment.
Current matched score: **0.6277571404**, versus the previous **0.6219011450**.

## Production change

`DOMAIN_SETTINGS` now specifies `pool_size=2`. `learn()` passes that setting
through `train_domain_adaptive()` to all three `_train_one_domain_net()` calls.
The trainer constructs `SmallCNN(..., pool_size=pool_size)`, equivalent to
the experiment's temporary `partial(SmallCNN, pool_size=2)` constructor.

Only the domain CNN classification-head pooling changes. Each head keeps a
2×2 grid rather than a single global average: 128 → 512 inputs and
258 → 1,026 head parameters per network. `embed()` still globally averages
to 128 dimensions, preserving all downstream feature dimensions.

Default `SmallCNN` and direct trainer defaults remain 1×1 for compatibility.
Reusing a domain backbone now checks its pooling matches the requested value,
in addition to the existing resolution, normalization and member-count checks.

The original adaptive selector is retained; the alternative low-FPR ranking
was not adopted because it selected the same candidate. Three domain CNNs,
64px/pad inputs, all optimizer/epoch settings, seven object CNNs, anti-loss,
augmentation, shared holdouts and conservative calibration are unchanged.
No threshold is hardcoded: it is recalibrated from each supplied training set.
Disabled-gate fallbacks still create no domain networks and use infinite tau.

Public interfaces, image loading and `compute_accuracy()` are unchanged.
`A4codes.py` remains standalone with no experiment/cache imports or comments.
Training from scratch requires no saved checkpoints or other Python files.

## Verification

`verify_domain_pooling_adoption.py` replays the public `learn()` path with
audited cached CNN fits. All eight adaptive candidates are actually refitted/
scored, gate calibration actually runs, and public `compute_accuracy()` uses
the resulting model. Each of the three domain fitting calls is checked for
seed, pooling, unchanged hyperparameters, exact normalized inputs and fitting
indices. Both cached object ensembles are checked against production settings.

The replay reproduces configuration C exactly:

- Object-only in/out accuracy: **72.8467% / 46.5909%**.
- Gated in/out accuracy: **68.3212% / 23.8636%**.
- Assignment score: **62.7757%**.
- Tau **0.8023389578**, selected training-validation FPR budget **5%**.

All 17 CNN states, including BN buffers, and source checkpoint file hashes
remain unchanged. This verification took **22.73s** with no CNN retraining;
it is not a new whole-pipeline training or Colab runtime measurement.
The projected fitting cost remains approximately 15 minutes locally.

All **106 tests** pass in both the original Python 3.12 environment and the
Python 3.13 Colab-compatible environment, with strict deprecation/future
warning checks in the latter.

Replay metrics and checkpoint provenance are saved in
`domain_pooling_adopted_replay.json`, immutable history and the experiment ledger.
The higher false-positive rate and wider fitting/heldout AUC gap from the
experiment remain relevant; adoption does not establish a guaranteed gain
on unseen TA datasets or correct the previously deferred object anti-loss
out-holdout exposure.

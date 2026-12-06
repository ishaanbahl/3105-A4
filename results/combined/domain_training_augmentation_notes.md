# Domain CNN training augmentation: protocol

## Inspection and fixed comparisons

Inspection of `_train_one_domain_net()` found **no existing domain training
augmentation**. It previously fed normalized fitting batches directly into the
network; object augmentation does not apply to domain training.

Predeclared independent configurations:

- **A:** original unaugmented domain CNNs, cached seeds 42–44.
- **B:** horizontal flips with probability 0.5.
- **C:** uniform rotation in [−10°, +10°].
- **D:** independent uniform horizontal/vertical translations up to 5%.
- **E:** brightness, contrast and saturation jitter of 10%.

B–E each train three domain CNNs with the same seeds 42–44. No configuration
combines the four transformations. The original shared holdout partitions remain
546/137 in-domain and 421/105 out-domain fitting/validation images. Splitting
precedes all augmentation.

Fixed training settings are SmallCNN width 32, three blocks, dropout 0.3,
30 epochs, batch size 32, Adam with learning rate 0.001 and weight decay 0.0001,
and per-step cosine scheduling. Domain inputs remain 64px/pad. All object
CNNs and their full-data/held-out/evaluation predictions are unchanged: seven
standard models, 64px/squish, flip + 15% color jitter and flip TTA.

## Padding-safe reuse of augment_batch()

The existing general `augment_batch()` remains unchanged, preserving object
training behavior and object cache validity. New opt-in domain wrappers prepare
content canvases and delegate all stochastic transforms to that same function.

For each fitting image:

1. Detect the content rectangle by removing complete outer rows/columns matching
   the loader's known uniform `(128,128,128)` fill, with half-quantization tolerance.
2. Reflect content across that rectangle's edges to extend over the 64px canvas.
   This is an exact integer gather, not another resize or interpolation.
3. Use `augment_batch()` on the extended canvas. Geometry uses the existing
   bilinear/reflection sampler. Rotation remains within 10° and translation
   within 5%; color strength remains 0.1.
4. Restore exactly the original gray padding mask, then normalize with the
   fitting-partition mean/std before feeding the CNN.

Thus color jitter cannot tint letterbox fill, and rotations/translations cannot
drag gray/black padding wedges into content. Padding dimensions are never
supplied as learned features or augmentation parameters. Both domain labels
use exactly the same code and random-transform distributions.

The content rectangle stays fixed during augmentation; near-border reflected
content is a deliberate edge-handling choice, not a reconstruction of unseen
image material. A genuine uniform border matching the fill is indistinguishable
from padding, and odd-sized centered padding can cause subpixel/one-pixel
content-edge differences after transformations. This does not claim complete
invariance to image acquisition or resizing.

Canvases are computed only for fitting indices and reused across epochs.
Validation and evaluation never construct augmented canvases. No changes were
made to `predict_labels()`, `compute_accuracy()` or test-time augmentation.

The default domain augmentation remains empty. A regression test compares its
weights and batchnorm state **bit-for-bit** against the original unaugmented
training loop, using identical seeds and minibatches. Other tests cover exact
padding preservation, absence of gray wedges for flat colored content, fitting
indices only, tiny/unpadded inputs, and forwarding of fitting statistics.

## Adaptive selection and calibration

The same eight candidates compete in every configuration: CNN probabilities;
color, HOG and handcrafted logistic regression; handcrafted HGB; CNN-embedding
logistic regression; hybrid logistic regression and HGB. Color/HOG/LBP features
are unchanged; frequency/sharpness/Haar experimental features remain disabled.

All heads are refitted for B–E, including CNN-derived heads because embeddings
change after training with augmentation. Feature arrays are cached per recipe
for CNNs and shared for deterministic handcrafted transforms. Scalers, PCA and
classifiers fit only fitting rows. The adaptive low-FPR primary metric, AUC-gap
penalty, orientation and optional score fusion are unchanged.

Object-aware calibration uses cached genuine held-out temporary object
predictions, not predictions from the full-data ensemble. Conservative budgets
remain 0%, 1%, 2%, 3%, 5%, with weak/disabled-gate safeguards unchanged.
**Every A–E model and threshold is frozen before evaluation is read.**
Runtime guards prohibit augmentation during adaptive validation, calibration
or evaluation, and prohibit accidentally retraining a cached backbone.

## Runtime, caching and outputs

Each recipe/seed has an independent checkpoint keyed by data content, split,
normalization provenance, training source, padding handling, augmentation
operations/settings, seed, device and Torch version. Only B–E require training:
12 new domain CNNs in total. The original three-domain-CNN baseline and all
object predictions are reused.

Projected fitting runtime is historical full+temporary object fitting plus
measured domain CNN and adaptive-head fitting for that recipe. A uses its
historical domain fitting cost. Calibration/report scoring and evaluation are
reported separately. Actual shared research wall time and individual member
costs are also recorded. Local Apple MPS times are not measured Colab times.

Reports include fitting/heldout AUC and gap, heldout TPR at 1%, 2%, 3%, 5%,
tau/budget, actual evaluation FPR/FNR, gated accuracies, assignment score and
runtime. Evaluation operating thresholds come from training validation, not
evaluation recalibration. Candidate audits retain the original selector's
1%/2%/5% targets; final configuration reports additionally include 3%.

```bash
.venv/bin/python -m unittest discover -s experiments/combined -p 'test_*.py'
.venv/bin/python experiments/combined/domain_training_augmentation.py
.venv/bin/python experiments/combined/domain_training_augmentation.py --result-name domain_training_augmentation_warm
```

Artifacts are saved as `results/combined/domain_training_augmentation*`,
with immutable snapshots and ledger entries. Submitted settings are not
changed pending review, regardless of which experimental score is highest.

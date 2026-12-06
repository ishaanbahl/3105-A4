# Domain resolution: controlled design

## Submitted defaults and independent configuration

The submitted recipe remains seven standard object CNNs, 64px/squish, flip +
color jitter 0.15, 40 epochs, label smoothing 0.1 and flip-only TTA.
The submitted domain default remains **64px/pad**.

`OBJECT_IMAGE_SIZE` and `DOMAIN_IMAGE_SIZE` are separate module defaults.
`IMAGE_SIZE` remains a backward-compatible alias for the generic/object loader
default. `learn()` uses independent `OBJECT_SETTINGS` and `DOMAIN_SETTINGS`,
explicitly passing domain size/mode into domain fitting and disabled-gate
metadata. This avoids Python's bound-default-argument trap when changing
`DOMAIN_SETTINGS` at runtime.

Model metadata, rather than current globals, governs refinement and inference:
object loading uses `obj.size/resize_mode`, domain loading uses
`dom.size/resize_mode`. Domain fit/score entry points reject incorrectly sized
tensors instead of silently training with inconsistent metadata.

Both pipelines use the same deterministic original-file enumeration. Shared
stratified indices are unchanged across resolutions. Label/class ordering is
checked in `learn()`, refinement and inference; tests verify original-file
loading preserves ordering and is not equivalent to upscaling 64px tensors.

## Isolated comparison

Compare domain **64, 96 and 128px**, always loading directly from original
training/evaluation files with pad resizing. No low-resolution tensor is
interpolated into a higher-resolution domain input.

All three use the same adaptive domain candidates, 3 CNN seeds, widths/depths,
30 domain epochs, batch size, optimizer, low-FPR selection policy and training
partitions. Candidate selection and all scalers/PCA/classifiers remain
training-only. The 64px fitted domain model is reused.

The adopted seven color-jitter object CNNs are not fitted or inferred again:
their temporary held-out and final evaluation probabilities are loaded from
source/content-keyed artifacts from augmentation B-7. The object settings and
object behavior signature are checked before reuse.

Production refinement is shared through `calibrate_domain_gate()`, accepting
those cached unseen object probabilities. Each resolution independently chooses
tau from the same conservative budgets. Weak/zero-budget gating stays disabled.
Fusion is applied only under the existing production policy, not newly enabled.
All resolutions' training decisions are frozen before evaluation is read.

The 64px result must reproduce the measured **0.590138** baseline exactly.
No observed winning resolution is automatically adopted.

## What resolution changes

Feature dimensions before optional downstream PCA:

- RGB/HSV histograms: **192**, independent of resolution.
- LBP histogram: **59**, independent of resolution (existing bins unchanged).
- HOG: **1764 / 4356 / 8100** for 64/96/128px. Its 8×8 pixel cells and 2×2
  cell blocks remain fixed, so the spatial grid expands.
- Domain CNN embedding: **128**, independent of resolution.
- All handcrafted features: **2015 / 4607 / 8351**.
- Hybrid CNN + all handcrafted: **2143 / 4735 / 8479**.

Each domain SmallCNN still has **287,714 trainable parameters**, or **863,142**
across the three trained CNNs. Adaptive global average pooling keeps the
embedding/head width fixed. A selected handcrafted-only model may retain no
CNNs for inference, although the adaptive training algorithm trains three.

Larger inputs increase convolution activations/compute, approximately with
image area (1× / 2.25× / 4×), not CNN parameter count. Logistic-regression
coefficient dimensions and PCA loadings can grow with HOG input dimensions.
Existing HGB pipelines still reduce wide inputs to 128 PCA components; this
transform is fitted on training rows only. Resolution is not a pure increase in
CNN input detail: it also changes HOG spatial granularity, as intended.

## Metrics and timing

Training-holdout domain TPR at 1%, 2%, 5% FPR and ROC-AUC are reported on the
final refined score. Raw candidate rows preserve pre-refinement selection metrics.
Evaluation low-FPR operating points use thresholds learned from the training
holdout; both their actual evaluation FPR and TPR are reported. Evaluation
images never calibrate an operating threshold. Evaluation ROC-AUC is
threshold-free diagnostic information.

The assignment score uses unchanged cached object predictions and each frozen
domain gate. Object-only accuracy must be identical across resolutions.
`domain_fit_seconds` is the recorded independent domain fit cost; combined
`training_seconds` adds the original full + temporary object fit cost.
`wall_seconds` is actual research-script time, including shared/cache work.
Cached timing is not a fresh benchmark, and local MPS times do not establish
Colab runtime. Original 64px timings were measured earlier.

Run:

```bash
python experiments/combined/domain_resolution.py
```

The original adopted-object/baseline snapshot was captured before the size
refactor. Per-resolution fit, calibration and evaluation caches are separate;
threshold replay need not retrain domain models. A separate `--result-name`
archives a replay. Results, candidate rows and history go to `results/combined/`.

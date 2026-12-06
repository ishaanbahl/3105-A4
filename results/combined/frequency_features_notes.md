# Frequency-based domain feature experiment

## Frozen settings

- Seven SmallCNN object models, seeds 42–48, 64px/squish, flip + 15% color
  jitter; original optimizer, epochs, smoothing and flip TTA unchanged.
- Domain inputs remain 64px/pad, loaded from original files. The same three
  domain CNNs, trained from scratch on the domain fitting partition, are reused.
- The original shared stratified split is retained: 546/137 in-domain and
  421/105 out-domain fitting/validation images. Temporary object predictions
  are genuinely held out, not predictions from the full-data object models.
- Gate calibration still uses budgets 0%, 1%, 2%, 3%, 5%, weak-separation and
  disabled-gate safeguards. No changes to candidate scoring, fusion or inference
  policy; evaluation is loaded only after all configurations and tau are frozen.

## Feature definitions

All extractors are deterministic, per-image transforms with no fitted parameters.
Downstream StandardScaler, PCA and classifiers are fitted only on fitting rows.

- **FFT (12 values):** remove grayscale mean, apply a separable Hann window,
  compute orthonormal 2-D FFT power and remove DC. Normalize by total AC energy.
  Summarize eight radial frequency bands, three coarse low/medium/high energy
  ratios and normalized spectral entropy. Zero-contrast images return zeros.
  Radial frequency is normalized to the diagonal Nyquist radius; coarse band
  boundaries are 1/3 and 2/3 of that radius.
- **Sharpness (4 values):** five-point Laplacian variance, its
  contrast-normalized version, normalized mean absolute Laplacian, and normalized
  finite-difference gradient energy. Nonnegative statistics are log-transformed;
  Laplacian variance uses a fixed numerical scale of 1000, not a learned domain
  weight. Training-only scaling subsequently learns feature scales.
- **Wavelet (18 values):** two levels of orthonormal 2-D Haar decomposition,
  three detail orientations per level, with relative energy, normalized absolute
  coefficient magnitude and log-kurtosis per orientation. NumPy implements Haar
  directly; PyWavelets is unavailable and no dependency was installed. Odd
  trailing rows/columns are discarded for each level.

## Padding controls and limitations

Before any new feature extraction, trim only complete outer rows/columns that
match the loader's known uniform `(128,128,128)` fill. Crop one further pixel
inside the content boundary when dimensions allow, removing boundary transitions.
No padding width, content dimensions, aspect ratio or padding fraction is supplied
as a feature. FFT windowing further suppresses crop-edge discontinuities;
Laplacian/gradient statistics use content pixels, not gray-fill transitions.
Tiny content patches are edge-extended to at least 8 pixels, never zero-padded.

Regression tests add different amounts of synthetic padding to identical content
and require every new feature to remain exactly identical. Tests also cover flat
images, blur sensitivity, low-versus-high frequencies, dimensions, tiny inputs and
per-image independence.

This cannot distinguish a genuine exactly fill-colored uniform image border from
loader padding. Resampling within the retained content can still affect frequency
statistics; the experiment does not claim complete invariance to image acquisition
or resizing. The fixed fill test is knowledge of our preprocessing, not an
assumption about which visual domain is in-domain.

## Controlled comparisons

- **A:** original adaptive eight-candidate baseline.
- **B:** A plus handcrafted+FFT and CNN+handcrafted+FFT, each with existing
  logistic regression and regularized HGB pipelines.
- **C:** A plus the corresponding four sharpness-augmented pipelines.
- **D:** A plus four pipelines using FFT + sharpness + Haar together.

Each added family has the original color/HOG/LBP features (2015 dimensions),
optionally the existing 128-dimensional learned CNN embedding. Added dimensions:
B=12, C=4, D=34; handcrafted totals 2027/2019/2049 and hybrid totals
2155/2147/2177. HGB retains its original training-only PCA-128 policy for wide
inputs. Logistic regression uses all standardized dimensions.

The original seven sklearn candidates' selection results are cached unchanged.
Each arm compares the cached winning CNN candidate against its four new
candidates, then restores all original rows in the audit. This is equivalent to
comparing all 12 candidates because the original non-winners, inputs, embeddings,
selection metrics and tie ordering are unchanged. The CNN's newly calculated
selection metrics are checked against the cached baseline to within 1e-6.
No individual member is chosen from evaluation correctness.

## Caching, runtime and reproduction

```bash
.venv/bin/python -m unittest discover -s experiments/combined -p 'test_*.py'
.venv/bin/python experiments/combined/frequency_features.py
.venv/bin/python experiments/combined/frequency_features.py --result-name frequency_features_warm
```

Object predictions are reused from the adopted color-jitter experiment. Domain
CNN weights are reused from the exact original fitting split. Existing/new feature
blocks, including CNN embeddings, are cached by source, content, shared split and
backbone checkpoint. No scaler, PCA or fitted classifier is shared between
different feature sets. Models, thresholds and evaluation scores are also cached.
A hard runtime assertion prevents the runner from retraining any domain CNN.

Projected component-based fitting cost is the recorded full + temporary object cost
plus the original domain fitting cost plus each arm's additional feature/learner
cost. It is not a new uncached `learn()` benchmark. Shared extraction work is
amortized across arms; local MPS times do not establish Colab runtime.

Reports include held-out ROC-AUC and TPR at 1%, 2%, 3%, 5% FPR, fitting-to-heldout
AUC gaps, evaluation AUC, and evaluation TPR/FPR at the same **training-selected**
operating thresholds. Evaluation never determines tau. Small holdouts make the
1% operating point especially noisy; this is one fixed split, not cross-validation.

The new feature kinds are opt-in. Production `learn()` requests no new features;
the submitted object/domain configurations are unchanged pending review.

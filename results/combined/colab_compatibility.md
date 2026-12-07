# Colab submission compatibility — 2026-12-06

## Requirements and dependency audit

`requirements.txt` now pins the seven versions reported in the supplied Colab
runtime: NumPy 2.4.6, Pillow 11.3.0, scikit-image 0.25.2, scikit-learn 1.6.1,
PyTorch 2.14.1, torchvision 0.29.1 and tqdm 4.67.3.

All third-party imports in `A4codes.py`, including imports inside feature
extractors, are covered by these requirements. Its other imports are standard
library modules. tqdm is retained for existing local harnesses; the submission
module itself does not import it. SciPy and packaging are transitive dependencies
of the declared scikit packages, not undeclared direct imports in `A4codes.py`.

The [published release metadata](https://pypi.org/pypi/torchvision/0.29.1/json)
declares `torch>=2.14.0` for torchvision 0.29.1. The pinned torch 2.14.1 satisfies
this requirement, and the pair successfully imported and ran the test suite.
The [PyTorch release metadata](https://pypi.org/pypi/torch/2.14.1/json) also
provides a standard CPython 3.13 Linux x86-64 wheel.

Every direct pin was checked against its PyPI release metadata for a CPython
3.13 Linux wheel or universal Python wheel. No direct package needs a source build.
Target-platform, binary-only Linux resolution also succeeded for all 43 packages,
including the CUDA dependencies and Triton:

```bash
uv pip compile --python-version 3.13 \
  --python-platform x86_64-unknown-linux-gnu \
  --only-binary :all: requirements.txt
```

uv is a local verification tool, not a submission dependency.

## Preserve the installed CUDA builds

Public-version equality pins deliberately omit the local CUDA suffix:

- `torch==2.14.1` accepts installed `2.14.1+cu130`.
- `torchvision==0.29.1` accepts installed `0.29.1+cu130`.

All seven supplied installed Colab versions satisfy the new requirements.
A normal pip install therefore does not need to replace those packages.
There is no custom package index, CPU-only wheel URL or forced reinstall.
The README's Colab command adds `--only-binary=:all:` to prevent accidental
fallback to source compilation.

## Runtime and API verification

- Installed all pins from binary wheels in clean, isolated Python **3.13.16**
  and **3.13.18** environments on macOS ARM64.
- `pip check` reported no broken requirements in either environment.
- All **70 tests passed** in both environments and the existing Python 3.12
  environment. On 3.13.16, both DeprecationWarning and FutureWarning were
  treated as errors.
- The new public-workflow smoke test actually calls `learn()` and
  `compute_accuracy()` on disposable synthetic images. Test-only overrides
  reduce widths, epochs and member counts; no production settings are changed.
  All eight domain candidates fit without errors, and evaluation leaves tau fixed.
- Regression tests cover declared imports, exact public-version pins, and
  acceptance of the supplied CUDA-suffixed torch/torchvision versions.
- A repeat pip dry run in the new 3.13.18 environment found every requirement
  already satisfied and planned no changes.
- No IDE linter errors were found in the added test.

```bash
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
python -W error::DeprecationWarning -W error::FutureWarning \
  -m unittest discover -s experiments/combined -p 'test_*.py'
```

The source audit found no deprecated or removed APIs requiring changes in
`A4codes.py`: it already uses Pillow `Image.Resampling`, torchvision transforms
v2, `torch.linalg.pinv`, explicit interpolation settings, current NumPy dtypes
and supported scikit-learn estimator arguments. `A4codes.py` is unchanged.

One nonfatal dependency warning remains with freshly resolved SciPy 1.18.1:
scikit-learn 1.6.1 passes the ignored legacy `iprint` option to SciPy's optimizer,
which emits `OptimizeWarning`. This is inside scikit-learn, not a deprecated
call in our source. All domain candidates fit successfully despite it.
No warnings are suppressed and no optimizer or classification policy is changed.

These are real Python 3.13 execution tests plus Linux wheel/dependency resolution,
not an actual Colab T4 GPU execution. No full assignment retraining or score
comparison was performed on the new dependency stack; the previous 61.11% score
must not be described as a newly measured Colab result.

Only `A4codes.py` and `requirements.txt` are needed for the code submission.
This verification report and the local test suite are not runtime dependencies.

## Import-time and dataset-path verification after 2×2 adoption

The handout allows imports, constant assignments and function/class definitions
at module scope, with no executable training/data loading at import. Module
assignments now contain no function calls: settings use dictionary literals,
the object registry references a named factory, and TrivialAugmentWide is created
inside its augmentation function only when requested. Its seeded pixels and RNG
state match the previous transform behavior. No loader implementation changed.

All **95 tests pass** on Python 3.12/PyTorch 2.5.1 and Python 3.13.16/PyTorch
2.14.1 (deprecation/future warnings treated as errors for the latter). New tests:

- Copy only `A4codes.py` and `requirements.txt` to a separate directory, then
  import in an isolated Python subprocess from an unrelated working directory.
  Import produces no stdout and does not read images/checkpoints or instantiate
  augmentation. The standalone object factory still creates the correct head.
- Load renamed dataset roots containing spaces and Unicode using both absolute
  and relative paths. Image/label ordering agrees between object and domain
  preprocessing; the recursive unlabelled loader returns the same image order
  for the supplied class-folder structure.
- Verify class-name mapping when an evaluation folder contains only one of the
  trained classes. Changing its root name, including strings such as
  `in-domain` or `out-domain`, does not change predictions.
- Check module-level AST statements to prevent executable import-time
  initialization from being reintroduced.

Paths must identify existing dataset roots. Labelled training/evaluation roots
contain class subfolders with images directly inside, as specified by the handout;
evaluation class names must correspond to the learned labels. Out training may
be flat or nested because its labels are ignored. Directory names are not fixed
and no image-domain decision is based on a path string.

A cached-weight replay of the actual public `learn()` orchestration, calibration
and `compute_accuracy()` still reproduces **62.1901%** exactly after this cleanup;
tau, model parameters and BN state are unchanged. Latest local replay **14.95s**,
zero new CNN fits; this is not a new complete training or Colab T4 benchmark.

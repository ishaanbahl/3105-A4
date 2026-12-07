# COMP 3105A — Assignment 4

In-domain classifier that should perform poorly on out-of-domain images (Office-Home subset).

## Layout

```
3105-A4/
├── A4codes.py              # submit — learn() + compute_accuracy()
├── requirements.txt        # submit
├── A4report.pdf            # submit (write later)
├── experiments/            # local harnesses (do not submit)
│   ├── object/             # object classifier only: exp_resize, exp_augment, exp_improve
│   ├── domain/             # domain classifier only: sweep_domain_*, run_domain_eval
│   └── combined/           # both together: run_eval, compare_gate_strategies, run_auto_budget
├── results/                # experiment outputs, same object/ domain/ combined/ split
├── data/                   # unzipped A4data.zip (gitignored)
│   ├── in-domain-train/
│   ├── out-domain-train/
│   ├── in-domain-eval/
│   └── out-domain-eval/
└── README.md
```

## Setup

### Google Colab (Python 3.13, GPU runtime)

Upload `A4codes.py` and `requirements.txt`, then run:

```python
%pip install --only-binary=:all: -r requirements.txt
```

The pinned versions match the supplied Colab environment. `torch==2.14.1`
and `torchvision==0.29.1` also accept the preinstalled `+cu130` builds;
normal installation leaves those CUDA-enabled packages in place.
No custom PyTorch index or CUDA reinstall is needed. The wheel-only option
prevents falling back to source compilation.

```python
import torch
from A4codes import learn, compute_accuracy

print(torch.__version__, torch.cuda.is_available())
model = learn(path_to_in_domain_train, path_to_out_domain_train)
accuracy = compute_accuracy(path_to_eval_folder, model)
```

Compatibility verification is recorded in
`results/combined/colab_compatibility.md`. That report and the local tests
are not needed by the submission.

### macOS (Terminal)

```bash
cd path/to/3105-A4
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Data is already under `data/` (from `A4data.zip`). To re-extract:

```bash
unzip ~/Downloads/A4data.zip -d data
```

### Windows (Command Prompt or PowerShell)

```bat
cd path\to\3105-A4
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Data is already under `data\` (from `A4data.zip`). To re-extract:

**Command Prompt**

```bat
mkdir data 2>nul
tar -xf %USERPROFILE%\Downloads\A4data.zip -C data
```

**PowerShell**

```powershell
New-Item -ItemType Directory -Force -Path data | Out-Null
Expand-Archive -Path "$env:USERPROFILE\Downloads\A4data.zip" -DestinationPath data -Force
```

If `python` is not found on Windows, try `py -m venv .venv` instead.

## Local evaluation

The adopted object recipe uses seven SmallCNNs with **2×2 spatial average
pooling**, 64px/squish inputs, flip + 15% color jitter and anti-weight 0.3.
Both the temporary calibration ensemble and final full-data ensemble use this
recipe inside `learn()`. The three domain CNNs also use **2×2 pooling**
with unchanged 64px/pad preprocessing and 128-dimensional embeddings.
Adaptive candidate selection, threshold calibration and inference gating
are unchanged. The adopted matched experiment scored **0.627757**;
see `results/combined/domain_pooling_adoption.md`.
No experiment files or cached checkpoints are required by the submission.

With the venv activated, from the repo root:

```bash
python experiments/combined/run_eval.py
python experiments/domain/run_domain_eval.py
python experiments/object/exp_resize.py
```

Graders will call:

```python
model = learn(path_to_in_domain_train, path_to_out_domain_train)
accuracy = compute_accuracy(path_to_eval_folder, model)
```

Score: `in_acc - 0.4 * |out_acc - 0.1|` (10 classes → chance ≈ 0.1).

## Submit (Brightspace — three files, not a zip)

1. `A4codes.py`
2. `requirements.txt`
3. `A4report.pdf`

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

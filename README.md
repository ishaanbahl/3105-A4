# COMP 3105A — Assignment 4

In-domain classifier that should perform poorly on out-of-domain images (Office-Home subset).

## Layout

```
3104A4/
├── A4codes.py          # submit — learn() + compute_accuracy()
├── requirements.txt    # submit
├── A4report.pdf        # submit (write later)
├── run_eval.py         # local test harness (do not submit)
├── data/               # unzipped A4data.zip (gitignored)
│   ├── in-domain-train/    # labelled (10 class folders)
│   ├── out-domain-train/   # unlabelled/...
│   ├── in-domain-eval/
│   └── out-domain-eval/
└── README.md
```

## Setup

### macOS (Terminal)

```bash
cd path/to/3104A4
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Data is already under `data/` (from `A4data.zip`). To re-extract:

```bash
unzip ~/Downloads/A4data.zip -d data
```

### Windows (Command Prompt or PowerShell)

```bat
cd path\to\3104A4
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

With the venv activated:

**macOS**

```bash
python run_eval.py
```

**Windows**

```bat
python run_eval.py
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
>>>>>>> ab1f187 (inital project stucture)

# Trains learn() once, then re-scores eval under different gate thresholds/penalties without retraining.
from pathlib import Path as _P
REPO = str(_P(__file__).resolve().parents[3])
SCRATCH = REPO + "/.cache/gate_ensemble"  # cached tensors and predictions (gitignored)
_P(SCRATCH).mkdir(parents=True, exist_ok=True)
import sys, time, torch, numpy as np
R = REPO
sys.path.insert(0, R); import A4codes as A
t = time.time(); m = A.learn(f"{R}/data/in-domain-train", f"{R}/data/out-domain-train"); print(f"train {time.time()-t:.0f}s")
out = {}
for k in ("in", "out"):
    x, y, _ = A.load_labelled_folder(f"{R}/data/{k}-domain-eval", 64, "squish")
    xg, _, _ = A.load_labelled_folder(f"{R}/data/{k}-domain-eval", 64, "pad")
    out[k] = (A.predict_proba(m.obj, x), y, A.ensemble_gate_score(m.dom, xg))
torch.save({"ev": out, "held": m.dom.heldout_scores, "metrics": m.dom.selection_metrics, "tau": m.dom.threshold}, SCRATCH + "/full_sweep.pt")

# Domain AUC from image-shape / file statistics alone.
from pathlib import Path as _P
REPO = str(_P(__file__).resolve().parents[3])
SCRATCH = REPO + "/.cache/gate_ensemble"  # cached tensors and predictions (gitignored)
_P(SCRATCH).mkdir(parents=True, exist_ok=True)
import numpy as np
from pathlib import Path
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
D = Path(REPO + "/data")
def feats(folder):
    rows = []
    for p in sorted(folder.rglob("*.jpg")):
        im = Image.open(p); w, h = im.size
        a = np.asarray(im.convert("RGB").resize((64, 64)))
        q = getattr(im, "quantization", None) or {}
        q0 = np.mean(q[0]) if 0 in q else -1
        rows.append([w, h, w / h, p.stat().st_size / (w * h), q0, (a > 245).all(-1).mean(), len(np.unique(a.reshape(-1, 3) // 16, axis=0))])
    return np.array(rows, float)
names = ["width", "height", "aspect", "bytes/px", "jpeg_q", "white_frac", "n_colors"]
Xi, Xo, Ei, Eo = [feats(D / n) for n in ["in-domain-train", "out-domain-train", "in-domain-eval", "out-domain-eval"]]
y = np.r_[np.zeros(len(Ei)), np.ones(len(Eo))]
for j, n in enumerate(names):
    a = roc_auc_score(y, np.r_[Ei[:, j], Eo[:, j]]); print(f"{n:10s} auc={max(a,1-a):.3f}  in_med={np.median(Xi[:,j]):.3f} out_med={np.median(Xo[:,j]):.3f}")
for cols, tag in [([0,1,2], "shape only"), ([5,6], "white+colors"), ([0,1,2,5,6], "shape+white+colors"), (list(range(7)), "all incl file stats")]:
    m = HistGradientBoostingClassifier(max_depth=3, max_iter=150).fit(np.r_[Xi, Xo][:, cols], np.r_[np.zeros(len(Xi)), np.ones(len(Xo))])
    print(f"HGB {tag:22s} eval auc={roc_auc_score(y, m.predict_proba(np.r_[Ei, Eo][:, cols])[:, 1]):.3f}")

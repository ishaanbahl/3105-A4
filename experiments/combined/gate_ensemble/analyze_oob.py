# Gate calibration from OOB scores vs eval outcome, for several gate-score combinations.
from pathlib import Path as _P
REPO = str(_P(__file__).resolve().parents[3])
SCRATCH = REPO + "/.cache/gate_ensemble"  # cached tensors and predictions (gitignored)
_P(SCRATCH).mkdir(parents=True, exist_ok=True)
import sys, torch, numpy as np
sys.path.insert(0, REPO)
import A4codes as A
from sklearn.metrics import roc_auc_score
d = torch.load(sys.argv[1], weights_only=False); o, e = d["oob"], d["ev"]
yi, eyi, eyo = d["yi"], d["eyi"], d["eyo"]
print("times", {k: round(v) for k, v in d["T"].items()})
ai_e = (e["obj_pi"].argmax(1) == eyi).float(); ao_e = (e["obj_po"].argmax(1) == eyo).float()
wi_e = (e["obj_pi"].argmin(1) == eyi).float(); wo_e = (e["obj_po"].argmin(1) == eyo).float()
print(f"object-only eval in={ai_e.mean():.3f} out={ao_e.mean():.3f}; OOB in-acc={(o['obj_pi'].argmax(1)==yi).float().mean():.3f}")
ai_o = (o["obj_pi"].argmax(1) == yi).float(); wi_o = (o["obj_pi"].argmin(1) == yi).float(); conf = o["obj_po"].max(1).values
def comb(src, parts):
    # z-score each part by OOB in-domain mean/std of the OOB (single-net) scores
    si = sum((src[f"{p}_si"] - o[f"{p}_si"].mean()) / o[f"{p}_si"].std() for p in parts) / len(parts)
    so = sum((src[f"{p}_so"] - o[f"{p}_si"].mean()) / o[f"{p}_si"].std() for p in parts) / len(parts)
    return si, so
for parts in (["dom"], ["joint"], ["dom", "joint"]):
    osi, oso = comb(o, parts); esi, eso = comb(e, parts)
    auc_o = roc_auc_score(np.r_[np.zeros(len(osi)), np.ones(len(oso))], np.r_[osi, oso])
    auc_e = roc_auc_score(np.r_[np.zeros(len(esi)), np.ones(len(eso))], np.r_[esi, eso])
    print(f"\n== gate {'+'.join(parts)}: OOB auc={auc_o:.3f} eval auc={auc_e:.3f}")
    best_p = (-9, None)
    for f in [0, .01, .02, .03, .04, .05, .06, .08, .10, .12, .15]:
        t = np.inf if f == 0 else np.quantile(osi, 1 - f)
        gi = torch.from_numpy(osi >= t); go = oso >= t
        in_hat = torch.where(gi, wi_o, ai_o).mean().item()
        out_hat = (1 - go.mean()) * (conf[torch.from_numpy(~go)].mean().item() if (~go).any() else .1)
        ph = A.assignment_score(in_hat, out_hat)
        Gi, Go = torch.from_numpy(esi >= t), torch.from_numpy(eso >= t)
        ei_ = torch.where(Gi, wi_e, ai_e).mean().item(); eo_ = torch.where(Go, wo_e, ao_e).mean().item()
        sc = A.assignment_score(ei_, eo_)
        if ph > best_p[0]: best_p = (ph, f, sc)
        print(f"  oob_fpr={f:.2f} proxy={ph:.3f} (in {in_hat:.3f} out {out_hat:.3f}) | eval fpr={Gi.float().mean():.3f} tpr={Go.float().mean():.3f} in={ei_:.3f} out={eo_:.3f} SCORE={sc:.3f}")
    print(f"  -> proxy picks fpr={best_p[1]} => eval SCORE {best_p[2]:.3f}")

# Caches all four data folders as uint8 tensors at a given size/mode.
from pathlib import Path as _P
REPO = str(_P(__file__).resolve().parents[3])
SCRATCH = REPO + "/.cache/gate_ensemble"  # cached tensors and predictions (gitignored)
_P(SCRATCH).mkdir(parents=True, exist_ok=True)
import sys, torch, numpy as np
sys.path.insert(0, REPO)
import A4codes as A
D = REPO + "/data"
S = SCRATCH
size, mode = int(sys.argv[1]), sys.argv[2]
out = {}
for name in ["in-domain-train", "in-domain-eval", "out-domain-eval"]:
    x, y, names = A.load_labelled_folder(f"{D}/{name}", size, mode)
    out[name] = ((x * 255).round().to(torch.uint8), y, names)
x = A.load_unlabelled_folder(f"{D}/out-domain-train", size, mode)
out["out-domain-train"] = ((x * 255).round().to(torch.uint8), None, None)
torch.save(out, f"{S}/cache_{size}_{mode}.pt")
print({k: tuple(v[0].shape) for k, v in out.items()})

# Cross-fitted K-fold: per fold trains obj (squish, anti) + joint (pad, 11-way, anti) + binary dom (pad) nets; saves OOB and eval outputs.
from pathlib import Path as _P
REPO = str(_P(__file__).resolve().parents[3])
SCRATCH = REPO + "/.cache/gate_ensemble"  # cached tensors and predictions (gitignored)
_P(SCRATCH).mkdir(parents=True, exist_ok=True)
import sys, time, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, str(_P(__file__).resolve().parent))
sys.path.insert(0, REPO)
import A4codes as A
from joint import load, train, predict, dev
K = int(sys.argv[1])
sq = load("cache_64_squish.pt"); pd = load("cache_64_pad.pt")
yi = sq[1]; n_in, n_out = len(sq[0]), len(sq[2])
g = torch.Generator().manual_seed(0)
fi = torch.empty(n_in, dtype=torch.long)
for c in yi.unique():
    idx = torch.where(yi == c)[0]; idx = idx[torch.randperm(len(idx), generator=g)]
    fi[idx] = torch.arange(len(idx)) % K
fo = torch.randperm(n_out, generator=g) % K

def train_dom(xi, xo, seed, epochs=30):
    torch.manual_seed(seed)
    x = torch.cat([xi, xo]); y = torch.cat([torch.zeros(len(xi)), torch.ones(len(xo))]).long().to(dev)
    mean, std = A.channel_stats(x)
    net = A.SmallCNN(2, width=32, num_blocks=3).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((len(x) + 31) // 32))
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x), device=dev)
        for s in range(0, len(x), 32):
            idx = perm[s:s+32]
            loss = F.cross_entropy(net(A.normalize(x[idx], mean, std)), y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval(); return net, mean, std

@torch.no_grad()
def dom_score(m, x):
    net, mean, std = m; out = []
    for s in range(0, len(x), 256):
        xb = A.normalize(x[s:s+256].to(dev), mean, std)
        l = (net(xb) + net(xb.flip(3))) / 2
        out.append((l[:, 1] - l[:, 0]).cpu())
    return torch.cat(out).numpy()

R = {k: {} for k in ["obj", "joint", "dom"]}
for k in R:
    R[k]["oob_in"] = None
t0 = time.time(); T = {}
models = {"obj": [], "joint": [], "dom": []}
oob = {"obj_pi": torch.zeros(n_in, 10), "obj_po": torch.zeros(n_out, 10), "joint_si": np.zeros(n_in), "joint_so": np.zeros(n_out), "dom_si": np.zeros(n_in), "dom_so": np.zeros(n_out)}
for k in range(K):
    mi, mo = fi != k, fo != k
    t = time.time(); m = train(sq[0][mi].to(dev), yi[mi].to(dev), sq[2][mo].to(dev), n_cls=10, seed=k, anti=0.3); models["obj"].append(m); T["obj"] = T.get("obj", 0) + time.time() - t
    oob["obj_pi"][~mi] = predict([m], sq[0][~mi], 10)[0]; oob["obj_po"][~mo] = predict([m], sq[2][~mo], 10)[0]
    t = time.time(); m = train(pd[0][mi].to(dev), yi[mi].to(dev), pd[2][mo].to(dev), n_cls=10, seed=100 + k, joint=True, anti=0.3); models["joint"].append(m); T["joint"] = T.get("joint", 0) + time.time() - t
    oob["joint_si"][(~mi).numpy()] = predict([m], pd[0][~mi], 10)[1]; oob["joint_so"][(~mo).numpy()] = predict([m], pd[2][~mo], 10)[1]
    t = time.time(); m = train_dom(pd[0][mi].to(dev), pd[2][mo].to(dev), 200 + k); models["dom"].append(m); T["dom"] = T.get("dom", 0) + time.time() - t
    oob["dom_si"][(~mi).numpy()] = dom_score(m, pd[0][~mi]); oob["dom_so"][(~mo).numpy()] = dom_score(m, pd[2][~mo])
    print(f"fold {k} done {time.time()-t0:.0f}s", flush=True)
ev = {}
ev["obj_pi"], _ = predict(models["obj"], sq[3], 10); ev["obj_po"], _ = predict(models["obj"], sq[5], 10)
ev["joint_si"] = predict(models["joint"], pd[3], 10)[1]; ev["joint_so"] = predict(models["joint"], pd[5], 10)[1]
ev["dom_si"] = np.mean([dom_score(m, pd[3]) for m in models["dom"]], 0); ev["dom_so"] = np.mean([dom_score(m, pd[5]) for m in models["dom"]], 0)
torch.save({"oob": oob, "ev": ev, "yi": yi, "eyi": sq[4], "eyo": sq[6], "T": T, "K": K}, f"{SCRATCH}/oob2_K{K}.pt")
print("times", T)

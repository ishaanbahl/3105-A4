# Trains domain nets (in=0, out=1) with several input schemes; reports eval AUC and TPR at low FPR.
from pathlib import Path as _P
REPO = str(_P(__file__).resolve().parents[3])
SCRATCH = REPO + "/.cache/gate_ensemble"  # cached tensors and predictions (gitignored)
_P(SCRATCH).mkdir(parents=True, exist_ok=True)
import sys, time, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, REPO)
import A4codes as A
from sklearn.metrics import roc_auc_score
S = SCRATCH
dev = A.get_device()

def metrics(si, so):
    y = np.r_[np.zeros(len(si)), np.ones(len(so))]; s = np.r_[si, so]
    r = {"auc": roc_auc_score(y, s)}
    for f in (0.02, 0.05, 0.10):
        t = np.quantile(si, 1 - f); r[f"tpr@{int(f*100)}"] = (so >= t).mean()
    return r

def rand_crop(x, c):
    n, _, h, w = x.shape
    i = torch.randint(0, h - c + 1, (n,)); j = torch.randint(0, w - c + 1, (n,))
    idx_h = (i[:, None] + torch.arange(c))[:, None, :, None].expand(n, 3, c, c)
    idx_w = (j[:, None] + torch.arange(c))[:, None, None, :].expand(n, 3, c, c)
    return x.gather(2, idx_h.to(x.device)).gather(3, idx_w.to(x.device))

def grid_crops(x, c, k):
    h = x.shape[-1]; pos = np.linspace(0, h - c, k).round().astype(int)
    return [x[:, :, a:a+c, b:b+c] for a in pos for b in pos]

def run(name, cache, crop=None, k=3, epochs=30, blocks=3, width=32, aug=(), seeds=(0,), down=None):
    d = torch.load(f"{S}/{cache}")
    xi, xo = d["in-domain-train"][0].float() / 255, d["out-domain-train"][0].float() / 255
    ei, eo = d["in-domain-eval"][0].float() / 255, d["out-domain-eval"][0].float() / 255
    if down:
        xi, xo, ei, eo = [F.interpolate(t, size=down, mode="bilinear", antialias=True, align_corners=False) for t in (xi, xo, ei, eo)]
    x = torch.cat([xi, xo]); y = torch.cat([torch.zeros(len(xi)), torch.ones(len(xo))]).long()
    mean, std = A.channel_stats(x); x, y = x.to(dev), y.to(dev); mean, std = mean.to(dev), std.to(dev)
    t0 = time.time(); scores_i, scores_o = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        net = A.SmallCNN(2, width=width, num_blocks=blocks, dropout=0.3).to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        steps = epochs * ((len(x) + 31) // 32); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        net.train()
        for _ in range(epochs):
            perm = torch.randperm(len(x), device=dev)
            for s in range(0, len(x), 32):
                idx = perm[s:s+32]; xb = x[idx]
                if crop: xb = rand_crop(xb, crop)
                if aug: xb = A.augment_batch(xb, aug)
                loss = F.cross_entropy(net(A.normalize(xb, mean, std)), y[idx])
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            def score(t):
                out = []
                for s in range(0, len(t), 128):
                    tb = t[s:s+128].to(dev)
                    views = grid_crops(tb, crop, k) if crop else [tb]
                    views = views + [v.flip(3) for v in views]
                    lp = torch.stack([F.log_softmax(net(A.normalize(v, mean, std)), 1) for v in views])
                    out.append((lp[..., 1] - lp[..., 0]).mean(0).cpu())
                return torch.cat(out).numpy()
            scores_i.append(score(ei)); scores_o.append(score(eo))
    si, so = np.mean(scores_i, 0), np.mean(scores_o, 0)
    m = metrics(si, so)
    print(f"{name:40s} " + " ".join(f"{k}={v:.3f}" for k, v in m.items()) + f"  {time.time()-t0:.0f}s", flush=True)
    np.save(f"{S}/dom_{name}.npy", np.r_[si, so])

exps = {
 "base64pad": dict(cache="cache_64_pad.pt"),
 "base64squish_flip": dict(cache="cache_64_squish.pt", aug=("flip",)),
 "patch64_of192": dict(cache="cache_192_squish.pt", crop=64, k=3, epochs=40),
 "patch96_of192": dict(cache="cache_192_squish.pt", crop=96, k=3, epochs=40, blocks=4),
 "full128": dict(cache="cache_192_squish.pt", down=128, blocks=4, epochs=30),
 "patch64_of128": dict(cache="cache_192_squish.pt", down=128, crop=64, k=3, epochs=40),
}
for n in sys.argv[1:]:
    run(n, **exps[n])

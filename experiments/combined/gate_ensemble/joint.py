# Trains small object ensembles under several recipes; reports in/out eval acc, gate AUC and best gated score.
from pathlib import Path as _P
REPO = str(_P(__file__).resolve().parents[3])
SCRATCH = REPO + "/.cache/gate_ensemble"  # cached tensors and predictions (gitignored)
_P(SCRATCH).mkdir(parents=True, exist_ok=True)
import sys, time, json, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, REPO)
import A4codes as A
from sklearn.metrics import roc_auc_score
S = SCRATCH
dev = A.get_device()

def load(cache):
    d = torch.load(f"{S}/{cache}", weights_only=False)
    f = lambda k: d[k][0].float() / 255
    return f("in-domain-train"), d["in-domain-train"][1], f("out-domain-train"), f("in-domain-eval"), d["in-domain-eval"][1], f("out-domain-eval"), d["out-domain-eval"][1]

def gate_eval(pi, yi, po, yo, si, so):
    # pi/po: (N,10) probs; si/so: domain scores. Sweeps FPR on in-eval; returns object-only and best gated score.
    ai = (pi.argmax(1) == yi).float(); ao = (po.argmax(1) == yo).float()
    wi = (pi.argmin(1) == yi).float(); wo = (po.argmin(1) == yo).float()
    res = {"in": ai.mean().item(), "out": ao.mean().item()}
    res["obj_score"] = A.assignment_score(res["in"], res["out"])
    if si is None: return res
    res["auc"] = roc_auc_score(np.r_[np.zeros(len(si)), np.ones(len(so))], np.r_[si, so])
    best = (-1, 0, 0, 0)
    for f in np.linspace(0, 0.25, 51):
        t = np.inf if f == 0 else np.quantile(si, 1 - f)
        gi, go = torch.from_numpy(si >= t), torch.from_numpy(so >= t)
        i = torch.where(gi, wi, ai).mean().item(); o = torch.where(go, wo, ao).mean().item()
        sc = A.assignment_score(i, o)
        if sc > best[0]: best = (sc, f, i, o)
    res.update(best_score=best[0], best_fpr=best[1], g_in=best[2], g_out=best[3])
    return res

def train(xi, yi, xo, *, n_cls, seed, epochs=40, joint=False, anti=0.0, dom_w=1.0, ls=0.1, aug=("flip", "color"), jit=0.15, blocks=4, width=32, sgd=False, lr=1e-3):
    torch.manual_seed(seed)
    mean, std = A.channel_stats(xi)
    net = A.SmallCNN(n_cls + (1 if joint else 0), width=width, num_blocks=blocks).to(dev)
    opt = (torch.optim.SGD(net.parameters(), lr, momentum=0.9, nesterov=True, weight_decay=5e-4) if sgd
           else torch.optim.Adam(net.parameters(), lr, weight_decay=1e-4))
    steps = epochs * ((len(xi) + 31) // 32); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    st = dict(color_jitter=jit)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xi), device=dev)
        for s in range(0, len(xi), 32):
            idx = perm[s:s+32]
            xb = A.normalize(A.augment_batch(xi[idx], aug, **st), mean, std)
            need_out = joint or anti > 0
            if need_out:
                oidx = torch.randint(0, len(xo), (len(idx),), device=dev)
                ob = A.normalize(A.augment_batch(xo[oidx], aug, **st), mean, std)
                logits = net(torch.cat([xb, ob])); li, lo = logits[:len(idx)], logits[len(idx):]
            else:
                li = net(xb)
            loss = F.cross_entropy(li, yi[idx], label_smoothing=ls) if not joint else F.cross_entropy(li, yi[idx], label_smoothing=ls)
            if joint:
                loss = loss + dom_w * F.cross_entropy(lo, torch.full((len(lo),), n_cls, device=dev))
            if anti > 0:
                p = F.softmax(lo[:, :n_cls], 1); top = p.detach().argmax(1, keepdim=True)
                loss = loss + anti * -torch.log1p(-p.gather(1, top).clamp(max=1 - 1e-4)).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    return net, mean, std

@torch.no_grad()
def predict(nets, x, n_cls):
    P, D = [], []
    for net, mean, std in nets:
        ps, ds = [], []
        for s in range(0, len(x), 256):
            xb = A.normalize(x[s:s+256].to(dev), mean, std)
            lg = torch.stack([net(xb), net(xb.flip(3))]).mean(0) if False else None
            for v in (xb, xb.flip(3)):
                l = net(v)
                ps.append(F.softmax(l[:, :n_cls], 1).cpu()); ds.append((l[:, n_cls] - torch.logsumexp(l[:, :n_cls], 1)).cpu() if l.shape[1] > n_cls else torch.zeros(len(l)))
        # ps alternates orig/flip per chunk
        P.append(torch.cat([(ps[2*i] + ps[2*i+1]) / 2 for i in range(len(ps)//2)]))
        D.append(torch.cat([(ds[2*i] + ds[2*i+1]) / 2 for i in range(len(ds)//2)]))
    return torch.stack(P).mean(0), torch.stack(D).mean(0).numpy()

def run(name, cache="cache_64_squish.pt", n=3, ext_dom=None, **kw):
    xi, yi, xo, ei, eyi, eo, eyo = load(cache)
    xi, yi, xo = xi.to(dev), yi.to(dev), xo.to(dev)
    t0 = time.time()
    nets = [train(xi, yi, xo, n_cls=10, seed=s, **kw) for s in range(n)]
    tt = time.time() - t0
    pi, si = predict(nets, ei, 10); po, so = predict(nets, eo, 10)
    if not kw.get("joint"):
        si = so = None
        if ext_dom:
            v = np.load(f"{S}/dom_{ext_dom}.npy"); si, so = v[:len(ei)], v[len(ei):]
    r = gate_eval(pi, eyi, po, eyo, si, so)
    print(f"{name:28s} " + " ".join(f"{k}={v:.3f}" for k, v in r.items()) + f"  train={tt:.0f}s", flush=True)
    torch.save({"pi": pi, "po": po, "si": si, "so": so}, f"{S}/pred_{name}.pt")

EXPS = {
  "obj_anti0.3": dict(anti=0.3, ext_dom="base64pad"),
  "obj_anti0": dict(anti=0.0, ext_dom="base64pad"),
  "obj_anti1": dict(anti=1.0, ext_dom="base64pad"),
  "joint": dict(joint=True),
  "joint_anti0.3": dict(joint=True, anti=0.3),
  "joint_pad": dict(joint=True, cache="cache_64_pad.pt"),
  "joint_pad_anti0.3": dict(joint=True, anti=0.3, cache="cache_64_pad.pt"),
}
if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n, **EXPS[n])

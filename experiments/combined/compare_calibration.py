"""Controlled calibration ablation. Eval is used only after tau is frozen.

A preserves the pre-fix calibration behavior; B changes endpoint/disable
handling only; C additionally uses unseen temporary-object predictions.
All runs share the stratified domain split, weights, fusion and deployed object.
The exact pre-fix source is saved in calibration_baseline.py.
"""
import csv
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from experiment_tracking import record_run


def main():
    root = ROOT / "data"
    output = ROOT / "results" / "combined"
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    x, y, names = a.load_labelled_folder(root / "in-domain-train", 64, "squish")
    di, _, _ = a.load_labelled_folder(root / "in-domain-train", 64, "pad")
    do = a.load_unlabelled_folder(root / "out-domain-train", 64, "pad")
    oo = a.load_unlabelled_folder(root / "out-domain-train", 64, "squish")
    split = a.calibration_split(y, len(do))
    tr, va, otr, ova = split
    print("Shared split:", [len(i) for i in split], flush=True)
    t = time.perf_counter()
    obj = a.train_object_classifier(x, y, names, **a.OBJECT_SETTINGS)
    object_s = time.perf_counter() - t
    t = time.perf_counter()
    dom = a.train_domain_adaptive(di, do, split_indices=split)
    domain_s = time.perf_counter() - t
    t = time.perf_counter()
    full_in, full_out = a.predict_proba(obj, x), a.predict_proba(obj, oo)
    # Freeze fusion mapping identically for A/B/C.
    if dom.sk_model is not None and dom.all_nets():
        sk = a._score_sklearn_domain(dom, di)
        sk_o = a._score_sklearn_domain(dom, do)
        cnn = a._score_cnn_domain(dom, di)
        cnn_o = a._score_cnn_domain(dom, do)
        dom.invert_score = bool(sk_o[ova].mean() < sk[va].mean())
        dom.cnn_invert_score = bool(cnn_o[ova].mean() < cnn[va].mean())
        sk = -sk if dom.invert_score else sk
        cnn = -cnn if dom.cnn_invert_score else cnn
        dom.fuse_cnn = True
        dom.fuse_sk_mean, dom.fuse_sk_std = float(sk[tr].mean()), float(sk[tr].std().clamp_min(1e-6))
        dom.fuse_cnn_mean, dom.fuse_cnn_std = float(cnn[tr].mean()), float(cnn[tr].std().clamp_min(1e-6))
    si, so = a.predict_domain_score(dom, di), a.predict_domain_score(dom, do)
    calibration_s = time.perf_counter() - t
    t = time.perf_counter()
    temporary = a.train_object_classifier(x[tr], y[tr], names, **a.OBJECT_SETTINGS)
    temp_s = time.perf_counter() - t
    t = time.perf_counter()
    held_in, held_out = a.predict_proba(temporary, x[va]), a.predict_proba(temporary, oo[ova])
    temp_prediction_s = time.perf_counter() - t
    del temporary
    rows = []
    thresholds = {}
    fixed = a.calibrate_threshold
    weak = dom.selection_metrics.get("gating_disabled", 0.0) >= 1
    for mode in ("A", "B", "C"):
        t = time.perf_counter()
        if mode == "A":
            def legacy(scores, max_fpr=0.1):
                if max_fpr <= 0 or len(scores) == 0:
                    return 1.0
                if max_fpr >= 1:
                    return 0.0
                return fixed(scores, max_fpr)
            a.calibrate_threshold = legacy
        else:
            a.calibrate_threshold = fixed
        pi, po = (held_in, held_out) if mode == "C" else (full_in[va], full_out[ova])
        try:
            tau, budget, candidates = a.auto_select_fpr_budget(si[va], so[ova], pi, y[va], po)
        finally:
            a.calibrate_threshold = fixed
        if mode != "A" and weak:
            tau, budget = float("inf"), 0.0
        thresholds[mode] = (tau, budget)
        row = dict(configuration=mode, tau=tau, selected_fpr_budget=budget,
                   calibration_object_accuracy=float((pi.argmax(1) == y[va]).float().mean()),
                   training_seconds=object_s + domain_s + calibration_s + time.perf_counter() - t
                   + (temp_s + temp_prediction_s if mode == "C" else 0))
        row["proxy_candidates"] = candidates
        rows.append(row)
    # Thresholds above are frozen before loading any evaluation data.
    ei, yi, ni = a.load_labelled_folder(root / "in-domain-eval", 64, "squish")
    eo, yo, no = a.load_labelled_folder(root / "out-domain-eval", 64, "squish")
    mapping = {name: i for i, name in enumerate(names)}
    yi = torch.tensor([mapping.get(ni[i], -1) for i in yi])
    yo = torch.tensor([mapping.get(no[i], -1) for i in yo])
    edi, _, _ = a.load_labelled_folder(root / "in-domain-eval", 64, "pad")
    edo, _, _ = a.load_labelled_folder(root / "out-domain-eval", 64, "pad")
    pi, po = a.predict_proba(obj, ei), a.predict_proba(obj, eo)
    dsi, dso = a.predict_domain_score(dom, edi), a.predict_domain_score(dom, edo)
    def acc(p, labels, scores, tau):
        pred = p.argmax(1).clone()
        gate = scores >= tau
        pred[gate] = torch.randint(0, len(names), (int(gate.sum()),),
                                   generator=torch.Generator().manual_seed(a.RANDOM_SEED))
        return float((pred == labels).float().mean())
    for row in rows:
        tau = row["tau"]
        row.update(object_only_in_accuracy=float((pi.argmax(1) == yi).float().mean()),
                   object_only_out_accuracy=float((po.argmax(1) == yo).float().mean()),
                   in_accuracy=acc(pi, yi, dsi, tau), out_accuracy=acc(po, yo, dso, tau),
                   fpr=float((dsi >= tau).float().mean()), fnr=float((dso < tau).float().mean()))
        row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
        print(json.dumps({k: v for k, v in row.items() if k != "proxy_candidates"}), flush=True)
    record_run("calibration_abc", {
        "rows": rows, "seed": a.RANDOM_SEED, "settings": a.OBJECT_SETTINGS,
        "wall_seconds": time.perf_counter() - start,
        "split_indices": [indices.tolist() for indices in split],
    }, output, source_file=output / "calibration_abc.json")
    (output / "calibration_abc.json").write_text(json.dumps(rows, indent=2))
    flat = [{k: v for k, v in row.items() if k != "proxy_candidates"} for row in rows]
    with (output / "calibration_abc.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(f"Experiment elapsed: {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

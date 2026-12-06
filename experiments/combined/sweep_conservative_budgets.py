"""Isolated A/B/C/D/E threshold sweep with local, invalidation-aware caches.

No experiment changes learn(). Local torch checkpoints are trusted artifacts,
not downloaded weights. Eval predictions are accessed only after tau selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from experiment_tracking import record_run

SCHEMA = 1
RANGES = {
    "A": a.FPR_BUDGETS,
    "B": a.FPR_BUDGETS,
    "C": a.FPR_BUDGETS,
    "D": a.GATE_FPR_BUDGETS,
    "E": (0., .01, .02, .03, .05, .075, .10),
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:24]


def dataset_signature(root):
    """Content-based fingerprint; modification of any image invalidates its cache."""
    h = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in a.IMAGE_EXTS:
            h.update(str(path.relative_to(root)).encode())
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
    return h.hexdigest()


def source_signature(names):
    return digest([inspect.getsource(getattr(a, name)) for name in names])


def atomic_save(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    try:
        torch.save(value, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def cached(path, build, events):
    if path.exists():
        events.append({"path": path.name, "hit": True})
        print(f"cache hit: {path.name}", flush=True)
        return torch.load(path, map_location="cpu", weights_only=False)
    start = time.perf_counter()
    value = build()
    atomic_save(value, path)
    events.append({"path": path.name, "hit": False, "seconds": time.perf_counter() - start})
    print(f"cache saved: {path.name}", flush=True)
    return value


def object_committee(images, labels, names, settings, seed, directory, events):
    """One checkpoint per seed: enlarging a committee reuses existing members."""
    common = {k: v for k, v in settings.items() if k not in ("n_models", "tta", "tta_crop_scale")}
    key = digest(common)
    mean, std = a.channel_stats(images)
    nets, fit_s = [], 0.
    for index in range(settings["n_models"]):
        member_seed = seed + index
        path = directory / f"member-{key}-{member_seed}.pt"
        def build(member_seed=member_seed):
            start = time.perf_counter()
            one = a.train_object_classifier(
                images, labels, names, **common, seed=member_seed, n_models=1
            )
            net = one.nets[0].cpu()
            return {"net": net, "fit_seconds": time.perf_counter() - start}
        member = cached(path, build, events)
        nets.append(member["net"].to(a.get_device()).eval())
        fit_s += member["fit_seconds"]
    return a.ObjectClassifier(
        nets, mean, std, settings["size"], settings["resize_mode"], names,
        settings["tta"], settings.get("tta_crop_scale"),
    ), fit_s


def select_threshold(mode, train):
    """This function has no evaluation data inputs."""
    fixed = a.calibrate_threshold
    def legacy(scores, max_fpr=.1):
        if max_fpr <= 0 or len(scores) == 0:
            return 1.
        return 0. if max_fpr >= 1 else fixed(scores, max_fpr)
    probs_in = train["full_in"] if mode in ("A", "B") else train["held_in"]
    probs_out = train["full_out"] if mode in ("A", "B") else train["held_out"]
    with patch.object(a, "calibrate_threshold", legacy if mode == "A" else fixed):
        tau, budget, candidates = a.auto_select_fpr_budget(
            train["scores_in"], train["scores_out"], probs_in,
            train["labels"], probs_out, budgets=RANGES[mode],
        )
    if mode != "A" and train["disabled"]:
        tau, budget = float("inf"), 0.
    return tau, budget, candidates


def gated_accuracy(probs, labels, scores, tau):
    pred = probs.argmax(1).clone()
    gate = scores >= tau
    pred[gate] = torch.randint(
        0, probs.shape[1], (int(gate.sum()),),
        generator=torch.Generator().manual_seed(a.RANDOM_SEED),
    )
    return float((pred == labels).float().mean())


def cache_context(root, output):
    """Resolve the same cache keys for experiments reusing these exact fits."""
    in_signature = dataset_signature(root / "in-domain-train")
    out_signature = dataset_signature(root / "out-domain-train")
    train_signature = digest([in_signature, out_signature])
    settings = dict(a.OBJECT_SETTINGS)
    object_source = source_signature([
        "ObjectClassifier", "SmallCNN", "_conv_block", "_train_one_net",
        "train_object_classifier", "augment_batch", "_uniform", "_trivial_augment",
        "_load_image", "_resize", "_to_tensor", "channel_stats", "normalize",
    ])
    prediction_source = source_signature([
        "predict_proba", "_predict_views", "_center_crop_resize", "predict_domain_score",
        "_score_cnn_domain", "_score_sklearn_domain", "extract_domain_features",
        "extract_cnn_embed_features", "extract_color_features", "extract_hog_features",
        "extract_lbp_features", "_images_to_nhwc_uint8",
    ])
    domain_source = source_signature([
        "DomainClassifier", "train_domain_adaptive", "_train_one_domain_net",
        "_make_sklearn_domain_model", "domain_separation_metrics",
        "auto_select_fpr_budget_domain", "calibrate_threshold", "_orient_scores",
        "calibration_split", "_sklearn_outness_scores",
    ])
    import sklearn
    environment = (torch.__version__, sklearn.__version__, str(a.get_device()))
    # Budgets for D/E are deliberately NOT in fitted-model keys.
    model_key = digest([SCHEMA, in_signature, object_source, environment, a.RANDOM_SEED])
    model_dir = output / ".cache" / model_key
    domain_key = digest([model_key, train_signature, domain_source, prediction_source, a.FPR_BUDGETS])
    inference_key = digest([domain_key, settings, prediction_source])
    cache_dir = model_dir / inference_key
    return {
        "settings": settings, "model_dir": model_dir, "cache_dir": cache_dir,
        "domain_key": domain_key, "inference_key": inference_key,
        "train_signature": train_signature,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "combined")
    parser.add_argument("--result-name", default="calibration_abcde",
                        help="Output stem; use a different name to preserve a cold-run benchmark")
    args = parser.parse_args()
    start = time.perf_counter()
    root, output = args.data_root, args.out_dir
    output.mkdir(parents=True, exist_ok=True)
    events = []
    context = cache_context(root, output)
    settings, model_dir, cache_dir = (context[k] for k in ("settings", "model_dir", "cache_dir"))
    domain_key, inference_key, train_signature = (
        context[k] for k in ("domain_key", "inference_key", "train_signature")
    )

    def prepare_training():
        x, y, names = a.load_labelled_folder(root / "in-domain-train", settings["size"], settings["resize_mode"])
        di, _, _ = a.load_labelled_folder(root / "in-domain-train", 64, "pad")
        do = a.load_unlabelled_folder(root / "out-domain-train", 64, "pad")
        oo = a.load_unlabelled_folder(root / "out-domain-train", settings["size"], settings["resize_mode"])
        split = a.calibration_split(y, len(do))
        tr, va, _, ova = split
        print(f"Shared split: {[len(v) for v in split]}", flush=True)
        obj, object_s = object_committee(x, y, names, settings, a.RANDOM_SEED, model_dir / "full", events)
        def fit_domain():
            t = time.perf_counter()
            dom = a.train_domain_adaptive(di, do, split_indices=split)
            for net in dom.all_nets():
                net.cpu()
            return {"model": dom, "fit_seconds": time.perf_counter() - t}
        domain = cached(model_dir / f"domain-{domain_key}.pt", fit_domain, events)
        dom = domain["model"]
        for net in dom.all_nets():
            net.to(a.get_device()).eval()
        # Match the frozen fusion mapping in compare_calibration.py exactly.
        if dom.sk_model is not None and dom.all_nets() and not dom.gating_disabled:
            sk, sko = a._score_sklearn_domain(dom, di), a._score_sklearn_domain(dom, do)
            cnn, cnno = a._score_cnn_domain(dom, di), a._score_cnn_domain(dom, do)
            dom.invert_score = bool(sko[ova].mean() < sk[va].mean())
            dom.cnn_invert_score = bool(cnno[ova].mean() < cnn[va].mean())
            sk = -sk if dom.invert_score else sk
            cnn = -cnn if dom.cnn_invert_score else cnn
            dom.fuse_cnn = True
            dom.fuse_sk_mean, dom.fuse_sk_std = float(sk[tr].mean()), float(sk[tr].std().clamp_min(1e-6))
            dom.fuse_cnn_mean, dom.fuse_cnn_std = float(cnn[tr].mean()), float(cnn[tr].std().clamp_min(1e-6))
        # Store a CPU copy, not a live accelerator-dependent checkpoint.
        for net in dom.all_nets():
            net.cpu()
        atomic_save(dom, cache_dir / "domain-for-inference.pt")
        for net in dom.all_nets():
            net.to(a.get_device()).eval()
        full_in, full_out = a.predict_proba(obj, x[va]), a.predict_proba(obj, oo[ova])
        si, so = a.predict_domain_score(dom, di[va]), a.predict_domain_score(dom, do[ova])
        # Release accelerator memory before fitting the temporary committee.
        del obj, dom
        temp, temp_s = object_committee(
            x[tr], y[tr], names, settings, a.RANDOM_SEED,
            model_dir / f"temporary-{digest([tr.tolist(), va.tolist()])}", events,
        )
        return {
            "labels": y[va], "full_in": full_in, "full_out": full_out,
            "held_in": a.predict_proba(temp, x[va]), "held_out": a.predict_proba(temp, oo[ova]),
            "scores_in": si, "scores_out": so, "class_names": names,
            "disabled": bool(domain["model"].gating_disabled),
            "object_fit_seconds": object_s, "domain_fit_seconds": domain["fit_seconds"],
            "temporary_fit_seconds": temp_s,
            "split": split, "settings": settings, "seed": a.RANDOM_SEED,
        }
    train = cached(cache_dir / "training-predictions.pt", prepare_training, events)
    rows = []
    # Finish EVERY training-only decision before even fingerprinting evaluation data.
    for mode in RANGES:
        t = time.perf_counter()
        tau, budget, candidates = select_threshold(mode, train)
        seconds = time.perf_counter() - t
        required_fit = train["object_fit_seconds"] + train["domain_fit_seconds"]
        if mode not in ("A", "B"):
            required_fit += train["temporary_fit_seconds"]
        rows.append({
            "configuration": mode, "tau": tau, "selected_fpr_budget": budget,
            "candidate_budgets": list(RANGES[mode]), "proxy_candidates": candidates,
            "calibration_seconds": seconds, "required_fit_seconds": required_fit,
            "calibration_object_accuracy": float((
                (train["full_in"] if mode in ("A", "B") else train["held_in"]).argmax(1)
                == train["labels"]).float().mean()),
        })
    eval_key = digest([
        dataset_signature(root / "in-domain-eval"), dataset_signature(root / "out-domain-eval")
    ])
    def prepare_evaluation():
        x, y, names = a.load_labelled_folder(root / "in-domain-train", settings["size"], settings["resize_mode"])
        obj, _ = object_committee(x, y, names, settings, a.RANDOM_SEED, model_dir / "full", events)
        dom = torch.load(cache_dir / "domain-for-inference.pt", map_location="cpu", weights_only=False)
        for net in dom.all_nets():
            net.to(a.get_device()).eval()
        result = {}
        mapping = {name: index for index, name in enumerate(train["class_names"])}
        for kind in ("in", "out"):
            folder = root / f"{kind}-domain-eval"
            images, labels, eval_names = a.load_labelled_folder(folder, obj.size, obj.resize_mode)
            domain_images, _, _ = a.load_labelled_folder(folder, dom.size, dom.resize_mode)
            result[f"{kind}_labels"] = torch.tensor([mapping.get(eval_names[i], -1) for i in labels])
            result[f"{kind}_probs"] = a.predict_proba(obj, images)
            result[f"{kind}_scores"] = a.predict_domain_score(dom, domain_images)
        return result
    ev = cached(cache_dir / f"eval-predictions-{eval_key}.pt", prepare_evaluation, events)
    for row in rows:
        t = time.perf_counter()
        tau = row["tau"]
        for kind in ("in", "out"):
            row[f"{kind}_accuracy"] = gated_accuracy(
                ev[f"{kind}_probs"], ev[f"{kind}_labels"], ev[f"{kind}_scores"], tau
            )
            row[f"object_only_{kind}_accuracy"] = float((
                ev[f"{kind}_probs"].argmax(1) == ev[f"{kind}_labels"]).float().mean())
        row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
        row["fpr"] = float((ev["in_scores"] >= tau).float().mean())
        row["fnr"] = float((ev["out_scores"] < tau).float().mean())
        row["evaluation_seconds"] = time.perf_counter() - t
        row["sweep_seconds"] = row["calibration_seconds"] + row["evaluation_seconds"]
        print(json.dumps({k: v for k, v in row.items() if k not in ("proxy_candidates", "candidate_budgets")}), flush=True)
    report = {
        "rows": rows, "wall_seconds": time.perf_counter() - start, "cache_events": events,
        "cache_key": inference_key, "training_data_signature": train_signature,
        "evaluation_data_signature": eval_key, "seed": a.RANDOM_SEED, "settings": settings,
        "split_indices": [indices.tolist() for indices in train["split"]],
    }
    record_run(args.result_name, report, output, source_file=output / f"{args.result_name}.json")
    (output / f"{args.result_name}.json").write_text(json.dumps(report, indent=2) + "\n")
    flat = [{k: v for k, v in row.items() if k != "proxy_candidates"} for row in rows]
    with (output / f"{args.result_name}.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(f"Total wall time: {report['wall_seconds']:.2f}s; cache: {cache_dir}", flush=True)


if __name__ == "__main__":
    main()

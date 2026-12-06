"""Training-only augmentation screening and promotion, with frozen baseline/domain caches."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from experiment_heterogeneous_objects import accuracy, member_cache_directory, write_csv
from experiment_tracking import record_run
from sweep_conservative_budgets import (
    atomic_save, cache_context, cached, dataset_signature, digest, gated_accuracy, source_signature,
)


def invariant_signature():
    """Functions unchanged by the opt-in augmentation extension."""
    return source_signature([
        "SmallCNN", "_conv_block", "_load_image", "_resize", "_to_tensor",
        "normalize", "channel_stats", "predict_proba", "_predict_views",
        "calibration_split", "auto_select_fpr_budget", "calibrate_threshold",
        "train_domain_adaptive", "_train_one_domain_net", "predict_domain_score",
        "extract_domain_features", "_score_cnn_domain", "_score_sklearn_domain",
    ])


def configurations():
    return {
        "A": {"augment": ("flip",), "augmentation_settings": {}},
        "B": {"augment": ("flip", "color"), "augmentation_settings": {"color_jitter": .15}},
        "C": {"augment": ("flip", "rotation"), "augmentation_settings": {"rotation_degrees": 10.}},
        "D": {"augment": ("flip", "translation"),
              "augmentation_settings": {"translation_fraction": (.1, .1)}},
        "E": {"augment": ("flip", "crop"), "crop_scale": (.85, 1.),
              "augmentation_settings": {}},
    }


def promotions(rows, limit=2):
    """Predeclared: up to two strict held-out accuracy improvements; never eval."""
    baseline = rows["A"]["validation_accuracy"]
    eligible = [name for name in rows if name != "A" and rows[name]["validation_accuracy"] > baseline]
    return sorted(eligible, key=lambda name: (-rows[name]["validation_accuracy"], name))[:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--capture-baseline", action="store_true")
    parser.add_argument("--result-name", default="augmentation_screen")
    args = parser.parse_args()
    start = time.perf_counter()
    output = ROOT / "results" / "combined"
    train_signature = digest([
        dataset_signature(args.data_root / "in-domain-train"),
        dataset_signature(args.data_root / "out-domain-train"),
    ])
    snapshot_path = output / ".cache" / f"augmentation-baseline-{train_signature}.pt"
    if args.capture_baseline:
        if snapshot_path.exists():
            raise RuntimeError("Baseline snapshot already exists; preserve its original provenance")
        context = cache_context(args.data_root, output)
        train = torch.load(context["cache_dir"] / "training-predictions.pt",
                           map_location="cpu", weights_only=False)
        source = inspect.getsource(a.augment_batch)
        snapshot = {
            "context": context, "train_signature": train_signature,
            "directory": member_cache_directory(context, context["settings"], train["split"]),
            "invariants": invariant_signature(),
            "baseline_augment_source": source,
            "baseline_augment_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "baseline_a4codes_sha256": hashlib.sha256((ROOT / "A4codes.py").read_bytes()).hexdigest(),
            "budget_policy": a.GATE_FPR_BUDGETS, "domain_budgets": a.FPR_BUDGETS,
        }
        atomic_save(snapshot, snapshot_path)
        print(f"Preserved baseline cache provenance: {snapshot_path}", flush=True)
        return
    snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    assert snapshot["invariants"] == invariant_signature(), "Non-augmentation behavior changed"
    assert snapshot["budget_policy"] == a.GATE_FPR_BUDGETS
    assert snapshot["domain_budgets"] == a.FPR_BUDGETS
    run_experiment(args, snapshot, output, start)


def run_experiment(args, snapshot, output, start):
    context, events = snapshot["context"], []
    train = torch.load(context["cache_dir"] / "training-predictions.pt",
                       map_location="cpu", weights_only=False)
    # Keep historical comparisons reproducible after adopting a winning recipe.
    settings = dict(context["settings"])
    x, y, names = a.load_labelled_folder(
        args.data_root / "in-domain-train", settings["size"], settings["resize_mode"])
    out = a.load_unlabelled_folder(
        args.data_root / "out-domain-train", settings["size"], settings["resize_mode"])
    split = a.calibration_split(y, len(out))
    assert all(torch.equal(first, second) for first, second in zip(split, train["split"]))
    tr, va, _, ova = split
    configs = configurations()
    common = {k: v for k, v in settings.items() if k not in ("n_models", "tta", "tta_crop_scale")}
    source = source_signature([
        "augment_batch", "_uniform", "_train_one_net", "train_object_classifier",
        "SmallCNN", "_conv_block", "normalize", "channel_stats", "predict_proba", "_predict_views",
    ])
    directory = output / ".cache" / "augmentation-members" / digest([
        1, snapshot["train_signature"], source, common, [v.tolist() for v in split],
        torch.__version__, str(a.get_device()),
    ])

    def path_for(mode, seed, suffix):
        return directory / f"{mode}-{digest(configs[mode])}-{seed}-{suffix}.pt"

    def model(mode, seed, subset):
        images, labels = (x, y) if subset == "full" else (x[tr], y[tr])
        if mode == "A":
            base_dir = context["model_dir"] / (
                "full" if subset == "full" else f"temporary-{digest([tr.tolist(), va.tolist()])}")
            path = base_dir / f"member-{digest(common)}-{seed}.pt"
            artifact = torch.load(path, map_location="cpu", weights_only=False)
            events.append({"path": str(path), "hit": True, "baseline_checkpoint": True})
            mean, std = a.channel_stats(images)
            clf = a.ObjectClassifier([artifact["net"]], mean, std, settings["size"],
                                     settings["resize_mode"], names, settings["tta"],
                                     settings.get("tta_crop_scale"))
        else:
            def fit():
                t = time.perf_counter()
                clf = a.train_object_classifier(
                    images, labels, names, **{**common, **configs[mode]},
                    seed=seed, n_models=1, tta=settings["tta"],
                    tta_crop_scale=settings.get("tta_crop_scale"),
                )
                clf.nets[0].cpu()
                return {"model": clf, "fit_seconds": time.perf_counter() - t}
            artifact = cached(path_for(mode, seed, f"{subset}-model"), fit, events)
            clf = artifact["model"]
        clf.nets[0].to(a.get_device()).eval()
        return clf, artifact["fit_seconds"]

    def temporary(mode, seed):
        def predict():
            clf, fit_seconds = model(mode, seed, "temporary")
            t = time.perf_counter()
            result = {"train": a.predict_proba(clf, x[tr]), "fit_seconds": fit_seconds}
            if mode == "A":
                old = torch.load(snapshot["directory"] / (
                    f"base{seed}-{digest({'seed': seed})}-calibration.pt"),
                    map_location="cpu", weights_only=False)
                result.update({"in": old["in"], "out": old["out"]})
            else:
                result.update({"in": a.predict_proba(clf, x[va]),
                               "out": a.predict_proba(clf, out[ova])})
            result["prediction_seconds"] = time.perf_counter() - t
            clf.nets[0].cpu()
            return result
        return cached(path_for(mode, seed, "temporary-probabilities"), predict, events)

    held = {}
    for mode in configs:
        held[mode] = [temporary(mode, seed) for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + 3)]
        print(f"Completed three-model training-only screen {mode}", flush=True)

    def calibrate(mode, count):
        members = held[mode][:count]
        mean = lambda key: torch.stack([p[key] for p in members]).mean(0)
        ti, vi, vo = mean("train"), mean("in"), mean("out")
        tau, budget, candidates = a.auto_select_fpr_budget(
            train["scores_in"], train["scores_out"], vi, y[va], vo, budgets=a.GATE_FPR_BUDGETS)
        if train["disabled"]:
            tau, budget = float("inf"), 0.
        train_accuracy, validation_accuracy = accuracy(ti, y[tr]), accuracy(vi, y[va])
        return {
            "configuration": f"{mode}-{count}", "augmentation": mode, "n_models": count,
            "temporary_training_accuracy": train_accuracy, "validation_accuracy": validation_accuracy,
            "generalization_gap": train_accuracy - validation_accuracy,
            "tau": tau, "selected_fpr_budget": budget, "proxy_candidates": candidates,
            "temporary_fit_seconds": sum(p["fit_seconds"] for p in members),
        }

    screen = {mode: calibrate(mode, 3) for mode in configs}
    promoted = promotions(screen)
    selection = {
        "policy": "At most two strict three-model held-out accuracy improvements over A; rank by accuracy",
        "promoted": promoted, "screen_training_only": screen,
    }
    # Persist the decision before full-data fitting or reading evaluation predictions.
    (output / f"{args.result_name}_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(f"Training-only promotion decision: {promoted}", flush=True)
    rows = list(screen.values())
    for mode in ["A", *promoted]:
        held[mode].extend(temporary(mode, seed) for seed in range(a.RANDOM_SEED + 3, a.RANDOM_SEED + 7))
        rows.append(calibrate(mode, 7))

    full = {}
    for row in rows:
        mode, count = row["augmentation"], row["n_models"]
        for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + count):
            if (mode, seed) in full:
                continue
            def predict_training(mode=mode, seed=seed):
                clf, fit_seconds = model(mode, seed, "full")
                probs = a.predict_proba(clf, x)
                clf.nets[0].cpu()
                return {"train": probs, "fit_seconds": fit_seconds}
            full[mode, seed] = cached(path_for(mode, seed, "full-training-probabilities"),
                                      predict_training, events)
        members = [full[mode, seed] for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + count)]
        row["training_accuracy"] = accuracy(torch.stack([p["train"] for p in members]).mean(0), y)
        row["object_fit_seconds"] = sum(p["fit_seconds"] for p in members)
        row["domain_fit_seconds"] = train["domain_fit_seconds"]
        row["training_seconds"] = (
            row["object_fit_seconds"] + row["temporary_fit_seconds"] + row["domain_fit_seconds"])

    # Every configuration, promotion, and tau is now fixed using training data only.
    eval_key = digest([
        dataset_signature(args.data_root / "in-domain-eval"),
        dataset_signature(args.data_root / "out-domain-eval"),
    ])
    ev = torch.load(context["cache_dir"] / f"eval-predictions-{eval_key}.pt",
                    map_location="cpu", weights_only=False)
    eval_images = {
        kind: a.load_labelled_folder(args.data_root / f"{kind}-domain-eval",
                                     settings["size"], settings["resize_mode"])[0]
        for kind in ("in", "out")
    }
    predicted = {}
    for mode, seed in full:
        def predict_evaluation(mode=mode, seed=seed):
            if mode == "A":
                return torch.load(snapshot["directory"] / (
                    f"base{seed}-{digest({'seed': seed})}-eval-{eval_key}.pt"),
                    map_location="cpu", weights_only=False)
            clf, _ = model(mode, seed, "full")
            result = {}
            for kind in ("in", "out"):
                t = time.perf_counter()
                result[kind] = a.predict_proba(clf, eval_images[kind])
                result[f"{kind}_seconds"] = time.perf_counter() - t
            clf.nets[0].cpu()
            return result
        predicted[mode, seed] = cached(path_for(mode, seed, f"eval-{eval_key}"),
                                       predict_evaluation, events)
    for row in rows:
        mode, count = row["augmentation"], row["n_models"]
        for kind in ("in", "out"):
            probs = torch.stack([predicted[mode, seed][kind]
                                 for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + count)]).mean(0)
            row[f"object_only_{kind}_accuracy"] = accuracy(probs, ev[f"{kind}_labels"])
            row[f"{kind}_accuracy"] = gated_accuracy(
                probs, ev[f"{kind}_labels"], ev[f"{kind}_scores"], row["tau"])
        row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
        row["fpr"] = float((ev["in_scores"] >= row["tau"]).float().mean())
        row["fnr"] = float((ev["out_scores"] < row["tau"]).float().mean())
        print(json.dumps({k: v for k, v in row.items() if k != "proxy_candidates"}), flush=True)
    reference = json.loads((output / "homogeneous_seven.json").read_text())["rows"][1]
    baseline = next(row for row in rows if row["configuration"] == "A-7")
    for key in ("in_accuracy", "out_accuracy", "assignment_score", "tau", "selected_fpr_budget"):
        assert baseline[key] == reference[key], f"Baseline changed: {key}"
    report = {
        "rows": rows, "selection": selection, "configurations": configs,
        "settings": settings, "seed": a.RANDOM_SEED,
        "split_indices": [value.tolist() for value in split],
        "training_data_signature": snapshot["train_signature"],
        "evaluation_data_signature": eval_key, "domain_cache_key": context["inference_key"],
        "baseline_a4codes_sha256": snapshot["baseline_a4codes_sha256"],
        "baseline_augment_sha256": snapshot["baseline_augment_sha256"],
        "augmentation_source_key": source, "cache_events": events,
        "wall_seconds": time.perf_counter() - start, "production_configuration_changed": False,
    }
    path = output / f"{args.result_name}.json"
    record_run(args.result_name, report, output, source_file=path)
    path.write_text(json.dumps(report, indent=2) + "\n")
    write_csv(output / f"{args.result_name}.csv",
              [{k: v for k, v in row.items() if k != "proxy_candidates"} for row in rows])
    print(f"Saved {path}; wall time {report['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

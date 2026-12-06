"""Vary only domain resolution, reusing the adopted seven-CNN object predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from experiment_heterogeneous_objects import accuracy, write_csv
from experiment_tracking import record_run
from sweep_conservative_budgets import (
    atomic_save, cached, dataset_signature, digest, gated_accuracy, source_signature,
)


def object_signature():
    # Numerical object configuration is checked separately, including size.
    return source_signature([
        "SmallCNN", "_conv_block", "augment_batch", "_uniform", "_predict_views",
        "predict_proba", "channel_stats", "normalize", "_load_image", "_resize", "_to_tensor",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--capture-baseline", action="store_true")
    parser.add_argument("--result-name", default="domain_resolution")
    args = parser.parse_args()
    start = time.perf_counter()
    output = ROOT / "results/combined"
    train_signature = digest([
        dataset_signature(args.data_root / "in-domain-train"),
        dataset_signature(args.data_root / "out-domain-train"),
    ])
    path = output / ".cache" / f"resolution-object-baseline-{train_signature}.pt"
    if args.capture_baseline:
        if path.exists():
            raise RuntimeError("Preserve the existing frozen object/baseline snapshot")
        previous = json.loads((output / "augmentation_screen.json").read_text())
        assert previous["training_data_signature"] == train_signature
        expected = {**previous["settings"], **previous["configurations"]["B"], "n_models": 7}
        assert json.loads(json.dumps(a.OBJECT_SETTINGS)) == expected
        original = torch.load(
            output / ".cache" / f"augmentation-baseline-{train_signature}.pt",
            map_location="cpu", weights_only=False,
        )
        common = {k: v for k, v in previous["settings"].items()
                  if k not in ("n_models", "tta", "tta_crop_scale")}
        directory = output / ".cache/augmentation-members" / digest([
            1, train_signature, previous["augmentation_source_key"], common,
            previous["split_indices"], torch.__version__, str(a.get_device()),
        ])
        recipe_key = digest(previous["configurations"]["B"])
        temporary_paths = [directory / f"B-{recipe_key}-{seed}-temporary-probabilities.pt"
                           for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + 7)]
        for member in temporary_paths:
            assert member.exists(), member
        snapshot = {
            "train_signature": train_signature, "object_settings": dict(a.OBJECT_SETTINGS),
            "object_signature": object_signature(), "directory": directory,
            "recipe_key": recipe_key, "temporary_paths": temporary_paths,
            "original_context": original["context"],
            "reference_metrics": next(row for row in previous["rows"] if row["configuration"] == "B-7"),
            "split_indices": previous["split_indices"],
            "baseline_a4codes_sha256": hashlib.sha256((ROOT / "A4codes.py").read_bytes()).hexdigest(),
        }
        atomic_save(snapshot, path)
        print(f"Captured frozen adopted objects and 64px domain provenance: {path}", flush=True)
        return
    snapshot = torch.load(path, map_location="cpu", weights_only=False)
    assert snapshot["object_signature"] == object_signature(), "Object behavior changed"
    assert snapshot["object_settings"] == a.OBJECT_SETTINGS
    run(args, snapshot, output, start)


def run(args, snapshot, output, start):
    from sklearn.metrics import roc_auc_score
    import numpy as np

    events = []
    context = snapshot["original_context"]
    training = torch.load(context["cache_dir"] / "training-predictions.pt",
                          map_location="cpu", weights_only=False)
    split = tuple(torch.tensor(v, dtype=torch.long) for v in snapshot["split_indices"])
    tr, va, _, ova = split
    objects = [torch.load(path, map_location="cpu", weights_only=False)
               for path in snapshot["temporary_paths"]]
    obj_in = torch.stack([p["in"] for p in objects]).mean(0)
    obj_out = torch.stack([p["out"] for p in objects]).mean(0)
    source = source_signature([
        "train_domain_adaptive", "_train_one_domain_net", "_make_sklearn_domain_model",
        "extract_domain_features", "extract_color_features", "extract_hog_features",
        "extract_lbp_features", "extract_cnn_embed_features", "domain_separation_metrics",
        "_score_cnn_domain", "_score_sklearn_domain", "calibrate_threshold",
        "predict_domain_score", "calibration_split", "SmallCNN", "_conv_block",
    ])
    directory = output / ".cache/domain-resolution" / digest([
        1, source, snapshot["train_signature"], snapshot["split_indices"],
        a.FPR_BUDGETS, a.RANDOM_SEED, torch.__version__, str(a.get_device()),
    ])
    calibration_key = digest([
        source_signature(["calibrate_domain_gate", "auto_select_fpr_budget"]),
        snapshot["object_settings"], a.GATE_FPR_BUDGETS,
    ])

    def device_model(dom):
        for net in dom.all_nets():
            net.to(a.get_device()).eval()
        return dom

    def cpu_model(dom):
        for net in dom.all_nets():
            net.cpu()
        return dom

    # One direct original-file loading per resolution; never interpolate a 64px tensor.
    prepared = {}
    for size in (64, 96, 128):
        def fit(size=size):
            if size == 64:
                return {
                    "model": torch.load(context["cache_dir"] / "domain-for-inference.pt",
                                        map_location="cpu", weights_only=False),
                    "fit_seconds": training["domain_fit_seconds"], "reused_baseline": True,
                }
            t = time.perf_counter()
            dom = a.train_domain_adaptive(
                images_in, images_out, size=size, resize_mode="pad",
                seed=a.RANDOM_SEED, split_indices=split,
            )
            return {"model": cpu_model(dom), "fit_seconds": time.perf_counter() - t,
                    "reused_baseline": False}

        t = time.perf_counter()
        images_in, labels, names = a.load_labelled_folder(args.data_root / "in-domain-train", size, "pad")
        images_out = a.load_unlabelled_folder(args.data_root / "out-domain-train", size, "pad")
        loading_seconds = time.perf_counter() - t
        fresh_split = a.calibration_split(labels, len(images_out))
        assert all(torch.equal(first, second) for first, second in zip(split, fresh_split))
        assert torch.equal(labels[va], training["labels"]) and names == training["class_names"]
        fitted = cached(directory / f"{size}-fitted.pt", fit, events)

        def calibrate():
            dom = device_model(fitted["model"])
            t = time.perf_counter()
            dom = a.calibrate_domain_gate(
                dom, images_in, images_out, obj_in, labels[va], obj_out,
                in_train_idx=tr, in_val_idx=va, out_val_idx=ova,
            )
            si, so = a.predict_domain_score(dom, images_in[va]), a.predict_domain_score(dom, images_out[ova])
            train_si = a.predict_domain_score(dom, images_in[tr])
            train_so = a.predict_domain_score(dom, images_out[split[2]])
            metrics = a.domain_separation_metrics(si, so)
            train_metrics = a.domain_separation_metrics(train_si, train_so)
            return {
                "model": cpu_model(dom), "scores_in": si, "scores_out": so,
                "metrics": metrics, "train_auc": train_metrics["roc_auc"],
                "auc_gap": train_metrics["roc_auc"] - metrics["roc_auc"],
                "calibration_seconds": time.perf_counter() - t,
                "low_fpr_thresholds": {str(b): a.calibrate_threshold(si, b) for b in (.01, .02, .05)},
            }
        calibrated = cached(directory / f"{size}-calibrated-{calibration_key}.pt", calibrate, events)
        dom = calibrated["model"]
        if size == 64:
            assert torch.allclose(calibrated["scores_in"], training["scores_in"], atol=1e-6)
            assert torch.allclose(calibrated["scores_out"], training["scores_out"], atol=1e-6)
        prototype = a.SmallCNN(num_classes=2, width=32, num_blocks=3)
        dimensions = {
            "color": a.extract_color_features(images_in[:1]).shape[1],
            "hog": a.extract_hog_features(images_in[:1]).shape[1],
            "lbp": a.extract_lbp_features(images_in[:1]).shape[1],
            "cnn": prototype.head[-1].in_features,
        }
        prepared[size] = {
            **calibrated, "fit_seconds": fitted["fit_seconds"],
            "loading_seconds": loading_seconds, "reused_baseline": fitted["reused_baseline"],
            "feature_dimensions": dimensions,
            "handcrafted_dimensions": dimensions["color"] + dimensions["hog"] + dimensions["lbp"],
            "hybrid_dimensions": sum(dimensions.values()),
            "cnn_parameters_per_net": sum(p.numel() for p in prototype.parameters()),
        }
        print(f"Frozen {size}px training-only calibration: {dom.candidate_name}, "
              f"tau={dom.threshold}, budget={dom.selected_max_fpr}", flush=True)
        del images_in, images_out

    # All resolutions' models and thresholds are frozen before loading evaluation predictions.
    eval_key = digest([
        dataset_signature(args.data_root / "in-domain-eval"),
        dataset_signature(args.data_root / "out-domain-eval"),
    ])
    eval_objects = [
        torch.load(snapshot["directory"] / (
            f"B-{snapshot['recipe_key']}-{seed}-eval-{eval_key}.pt"),
            map_location="cpu", weights_only=False)
        for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + 7)
    ]
    ev = torch.load(context["cache_dir"] / f"eval-predictions-{eval_key}.pt",
                    map_location="cpu", weights_only=False)
    object_fit_seconds = (snapshot["reference_metrics"]["object_fit_seconds"]
                          + snapshot["reference_metrics"]["temporary_fit_seconds"])
    rows, candidates = [], []
    for size, data in prepared.items():
        dom = device_model(data["model"])
        def predict_evaluation():
            result = {}
            for kind in ("in", "out"):
                t = time.perf_counter()
                images, eval_labels, eval_names = a.load_labelled_folder(
                    args.data_root / f"{kind}-domain-eval", size, "pad")
                mapping = {name: index for index, name in enumerate(training["class_names"])}
                mapped = torch.tensor([mapping.get(eval_names[i], -1) for i in eval_labels])
                assert torch.equal(mapped, ev[f"{kind}_labels"])
                result[kind] = a.predict_domain_score(dom, images)
                result[f"{kind}_seconds"] = time.perf_counter() - t
            return result
        pred = cached(directory / f"{size}-eval-{calibration_key}-{eval_key}.pt",
                      predict_evaluation, events)
        row = {
            "configuration": f"domain-{size}", "domain_size": size, "object_size": 64,
            "candidate": dom.candidate_name, "tau": dom.threshold,
            "selected_fpr_budget": dom.selected_max_fpr, "gating_disabled": dom.gating_disabled,
            "domain_fit_seconds": data["fit_seconds"],
            "calibration_seconds": data["calibration_seconds"],
            "domain_loading_seconds": data["loading_seconds"],
            "training_seconds": object_fit_seconds + data["fit_seconds"],
            "object_fit_seconds_including_temporary": object_fit_seconds,
            "reused_domain_baseline": data["reused_baseline"],
            "fitting_roc_auc": data["train_auc"], "fit_to_holdout_auc_gap": data["auc_gap"],
            **{f"heldout_{k}": data["metrics"][k] for k in
               ("roc_auc", "tpr_at_fpr_1", "tpr_at_fpr_2", "tpr_at_fpr_5")},
            **{f"features_{k}": v for k, v in data["feature_dimensions"].items()},
            "features_handcrafted": data["handcrafted_dimensions"],
            "features_hybrid": data["hybrid_dimensions"],
            "cnn_parameters_per_net": data["cnn_parameters_per_net"],
            "trained_cnn_count": 3, "retained_cnn_count": len(dom.all_nets()),
        }
        for kind in ("in", "out"):
            probs = torch.stack([obj[kind] for obj in eval_objects]).mean(0)
            row[f"object_only_{kind}_accuracy"] = accuracy(probs, ev[f"{kind}_labels"])
            row[f"{kind}_accuracy"] = gated_accuracy(probs, ev[f"{kind}_labels"], pred[kind], dom.threshold)
        row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
        row["fpr"] = float((pred["in"] >= dom.threshold).float().mean())
        row["fnr"] = float((pred["out"] < dom.threshold).float().mean())
        row["eval_roc_auc"] = float(roc_auc_score(
            np.r_[np.zeros(len(pred["in"])), np.ones(len(pred["out"]))],
            torch.cat([pred["in"], pred["out"]]).numpy()))
        # Evaluation operating points use training-calibrated thresholds, never evaluation calibration.
        for budget, tau in data["low_fpr_thresholds"].items():
            pct = int(round(float(budget) * 100))
            row[f"eval_tpr_at_train_fpr_{pct}"] = float((pred["out"] >= tau).float().mean())
            row[f"eval_fpr_at_train_fpr_{pct}"] = float((pred["in"] >= tau).float().mean())
        row["domain_eval_seconds_including_loading"] = pred["in_seconds"] + pred["out_seconds"]
        candidates.extend({"domain_size": size, **item} for item in dom.candidate_rows)
        rows.append(row)
        print(json.dumps(row), flush=True)
        cpu_model(dom)
    for key in ("in_accuracy", "out_accuracy", "assignment_score", "tau", "selected_fpr_budget"):
        assert rows[0][key] == snapshot["reference_metrics"][key], f"64px baseline changed: {key}"
    report = {
        "rows": rows, "candidate_rows": candidates,
        "object_settings": snapshot["object_settings"], "domain_settings": dict(a.DOMAIN_SETTINGS),
        "training_data_signature": snapshot["train_signature"],
        "evaluation_data_signature": eval_key, "split_indices": snapshot["split_indices"],
        "seed": a.RANDOM_SEED, "cache_events": events, "new_object_fit_seconds": 0.,
        "new_object_inference_seconds": 0., "wall_seconds": time.perf_counter() - start,
        "production_configuration_changed": False,
    }
    path = output / f"{args.result_name}.json"
    record_run(args.result_name, report, output, source_file=path)
    path.write_text(json.dumps(report, indent=2) + "\n")
    write_csv(output / f"{args.result_name}.csv", rows)
    write_csv(output / f"{args.result_name}_candidates.csv", candidates)
    print(f"Saved {path}; wall time {report['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

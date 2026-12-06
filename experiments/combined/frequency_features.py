"""Opt-in A/B/C/D frequency experiment; reuse frozen objects and domain CNNs."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from domain_resolution import object_signature
from experiment_heterogeneous_objects import accuracy, write_csv
from experiment_tracking import record_run
from sweep_conservative_budgets import (
    cached, dataset_signature, digest, gated_accuracy, source_signature,
)

BANDS = (.01, .02, .03, .05)
ADDITIONS = {"A": (), "B": ("fft",), "C": ("sharpness",),
             "D": ("fft", "sharpness", "wavelet")}
EXTRACTORS = ("extract_color_features", "extract_hog_features", "extract_lbp_features",
              "extract_cnn_embed_features", "extract_fft_features",
              "extract_sharpness_features", "extract_wavelet_features")


def move_model(model, device):
    for net in model.all_nets():
        net.to(device).eval()
    return model


class FeatureMemo:
    """Source/data/backbone keyed feature arrays; never cache fitted transforms."""
    def __init__(self, directory, events):
        self.directory, self.events = directory, events
        self.memory = {}

    def wrap(self, name, extractor):
        def extract(images, *args, **kwargs):
            # Only default extractor settings are used in this experiment.
            array = images.detach().cpu().contiguous().numpy()
            key = digest([name, list(array.shape), str(array.dtype),
                          hashlib.sha256(array.tobytes()).hexdigest()])
            if key not in self.memory:
                self.memory[key] = cached(
                    self.directory / f"{name}-{key}.pt",
                    lambda: extractor(images, *args, **kwargs), self.events)
            return self.memory[key]
        return extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--result-name", default="frequency_features")
    args = parser.parse_args()
    start = time.perf_counter()
    output = ROOT / "results/combined"
    train_signature = digest([
        dataset_signature(args.data_root / "in-domain-train"),
        dataset_signature(args.data_root / "out-domain-train"),
    ])
    snapshot = torch.load(
        output / ".cache" / f"resolution-object-baseline-{train_signature}.pt",
        map_location="cpu", weights_only=False)
    assert snapshot["object_signature"] == object_signature(), "Object behavior changed"
    assert snapshot["object_settings"] == a.OBJECT_SETTINGS
    assert a.DOMAIN_SETTINGS == {"size": 64, "resize_mode": "pad"}
    context = snapshot["original_context"]
    training = torch.load(context["cache_dir"] / "training-predictions.pt",
                          map_location="cpu", weights_only=False)
    backbone_path = context["cache_dir"] / "domain-for-inference.pt"
    backbone = torch.load(backbone_path, map_location="cpu", weights_only=False)
    # Provenance: this original winning CNN was fitted with exactly these split
    # indices/seed/settings, not with calibration or evaluation images.
    assert backbone.candidate_name == "cnn_ensemble_proba"
    assert len(backbone.all_nets()) == 3 and len(backbone.candidate_rows) == 8
    assert not backbone.fuse_cnn
    split = tuple(torch.tensor(v, dtype=torch.long) for v in snapshot["split_indices"])
    tr, va, otr, ova = split
    images_in, labels, names = a.load_labelled_folder(args.data_root / "in-domain-train", 64, "pad")
    images_out = a.load_unlabelled_folder(args.data_root / "out-domain-train", 64, "pad")
    assert all(torch.equal(x, y) for x, y in zip(split, a.calibration_split(labels, len(images_out))))
    assert names == training["class_names"] and torch.equal(labels[va], training["labels"])
    originals = [torch.load(path, map_location="cpu", weights_only=False)
                 for path in snapshot["temporary_paths"]]
    obj_in = torch.stack([p["in"] for p in originals]).mean(0)
    obj_out = torch.stack([p["out"] for p in originals]).mean(0)
    sources = source_signature([
        *EXTRACTORS, "_frequency_gray_patches", "extract_domain_features",
        "train_domain_adaptive", "_make_sklearn_domain_model", "domain_separation_metrics",
        "calibrate_domain_gate", "auto_select_fpr_budget", "auto_select_fpr_budget_domain",
        "_score_sklearn_domain", "_score_cnn_domain", "predict_domain_score",
        "calibrate_threshold", "_images_to_nhwc_uint8",
    ])
    directory = output / ".cache/frequency-features" / digest([
        1, sources, hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        train_signature, snapshot["split_indices"],
        hashlib.sha256(backbone_path.read_bytes()).hexdigest(),
        a.FPR_BUDGETS, a.GATE_FPR_BUDGETS, a.OBJECT_SETTINGS,
        torch.__version__, str(a.get_device()),
    ])
    events, prepared = [], {}
    memo = FeatureMemo(directory / "features", events)
    with ExitStack() as stack:
        for name in EXTRACTORS:
            stack.enter_context(patch.object(a, name, memo.wrap(name, getattr(a, name))))
        # A hard failure if any experiment accidentally attempts CNN training.
        stack.enter_context(patch.object(
            a, "_train_one_domain_net", side_effect=AssertionError("CNN retraining is forbidden")))
        for configuration, additions in ADDITIONS.items():
            def fit(configuration=configuration, additions=additions):
                t = time.perf_counter()
                base = move_model(backbone, a.get_device())
                if configuration == "A":
                    # Preserve the cached baseline exactly, including all 8
                    # original candidates' training-only selection results.
                    model = base
                else:
                    hand = ("color", "hog", "lbp") + additions
                    new_candidates = tuple((method, fs) for fs in (hand, ("cnn",) + hand)
                                           for method in ("logreg", "hgb"))
                    model = a.train_domain_adaptive(
                        images_in, images_out, **a.DOMAIN_SETTINGS, seed=a.RANDOM_SEED,
                        split_indices=split, reuse_backbone=base,
                        sklearn_candidates=new_candidates)
                    # Unchanged original candidates cannot beat their cached
                    # winner. Compare that same CNN winner + four new learners,
                    # then restore original losers for a complete 12-row audit.
                    cached_cnn = base.candidate_rows[0]
                    fresh_cnn = model.candidate_rows[0]
                    assert cached_cnn["candidate"] == fresh_cnn["candidate"] == "cnn_ensemble_proba"
                    for key in ("roc_auc", "primary", "tpr_at_fpr_1", "tpr_at_fpr_2", "tpr_at_fpr_5"):
                        assert abs(cached_cnn[key] - fresh_cnn[key]) < 1e-6, key
                    assert not any("error" in row for row in model.candidate_rows)
                    model.candidate_rows = list(base.candidate_rows) + model.candidate_rows[1:]
                    model.selection_metrics["n_candidates"] = float(len(model.candidate_rows))
                extra_fit_seconds = time.perf_counter() - t
                t = time.perf_counter()
                model = a.calibrate_domain_gate(
                    model, images_in, images_out, obj_in, labels[va], obj_out,
                    in_train_idx=tr, in_val_idx=va, out_val_idx=ova)
                si = a.predict_domain_score(model, images_in[va])
                so = a.predict_domain_score(model, images_out[ova])
                tsi = a.predict_domain_score(model, images_in[tr])
                tso = a.predict_domain_score(model, images_out[otr])
                metrics = a.domain_separation_metrics(si, so, fpr_targets=BANDS)
                fitting_auc = a.domain_separation_metrics(tsi, tso)["roc_auc"]
                thresholds = {str(b): a.calibrate_threshold(si, b) for b in BANDS}
                if configuration == "A":
                    assert torch.allclose(si, training["scores_in"], atol=1e-6)
                    assert torch.allclose(so, training["scores_out"], atol=1e-6)
                return {
                    "model": move_model(model, "cpu"), "scores_in": si, "scores_out": so,
                    "metrics": metrics, "fitting_roc_auc": fitting_auc,
                    "fit_to_holdout_auc_gap": fitting_auc - metrics["roc_auc"],
                    "extra_fit_seconds": extra_fit_seconds,
                    "calibration_seconds": time.perf_counter() - t,
                    "thresholds": thresholds,
                }
            prepared[configuration] = cached(directory / f"{configuration}-trained.pt", fit, events)
            model = prepared[configuration]["model"]
            print(f"FROZEN {configuration}: {model.candidate_name}, tau={model.threshold}, "
                  f"budget={model.selected_max_fpr}", flush=True)

        # No evaluation data or labels are accessed until ALL models/tau are frozen.
        eval_key = digest([
            dataset_signature(args.data_root / "in-domain-eval"),
            dataset_signature(args.data_root / "out-domain-eval"),
        ])
        eval_objects = [
            torch.load(snapshot["directory"] / (
                f"B-{snapshot['recipe_key']}-{seed}-eval-{eval_key}.pt"),
                map_location="cpu", weights_only=False)
            for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + 7)]
        ev = torch.load(context["cache_dir"] / f"eval-predictions-{eval_key}.pt",
                        map_location="cpu", weights_only=False)
        eval_images = {}
        t = time.perf_counter()
        for kind in ("in", "out"):
            images, eval_labels, eval_names = a.load_labelled_folder(
                args.data_root / f"{kind}-domain-eval", 64, "pad")
            mapping = {name: index for index, name in enumerate(names)}
            mapped = torch.tensor([mapping.get(eval_names[i], -1) for i in eval_labels])
            assert torch.equal(mapped, ev[f"{kind}_labels"])
            eval_images[kind] = images
        eval_loading_seconds = time.perf_counter() - t
        object_fit_seconds = (snapshot["reference_metrics"]["object_fit_seconds"]
                              + snapshot["reference_metrics"]["temporary_fit_seconds"])
        baseline_fit_seconds = training["domain_fit_seconds"]
        rows, candidates = [], []
        for configuration, data in prepared.items():
            model = move_model(data["model"], a.get_device())
            def evaluate():
                t = time.perf_counter()
                scores = {kind: a.predict_domain_score(model, images)
                          for kind, images in eval_images.items()}
                return {**scores, "seconds": time.perf_counter() - t}
            predicted = cached(directory / f"{configuration}-eval-{eval_key}.pt", evaluate, events)
            # A's tiny cache-loading cost isn't additional fitting. Others add
            # the measured four-new-learner sweep to the original domain fit.
            extra = 0. if configuration == "A" else data["extra_fit_seconds"]
            row = {
                "configuration": configuration, "additions": "+".join(ADDITIONS[configuration]),
                "candidate": model.candidate_name, "tau": model.threshold,
                "selected_fpr_budget": model.selected_max_fpr,
                "gating_disabled": model.gating_disabled,
                "domain_fit_seconds": baseline_fit_seconds + extra,
                "additional_domain_fit_seconds": extra,
                "training_seconds": object_fit_seconds + baseline_fit_seconds + extra,
                "calibration_seconds": data["calibration_seconds"],
                "domain_inference_seconds": predicted["seconds"],
                "eval_loading_seconds": eval_loading_seconds,
                "fitting_roc_auc": data["fitting_roc_auc"],
                "fit_to_holdout_auc_gap": data["fit_to_holdout_auc_gap"],
                "selection_roc_auc": model.selection_metrics["roc_auc"],
                "n_candidates": len(model.candidate_rows),
                **{f"heldout_{k}": data["metrics"][k] for k in (
                    "roc_auc", "tpr_at_fpr_1", "tpr_at_fpr_2", "tpr_at_fpr_3", "tpr_at_fpr_5")},
            }
            for kind in ("in", "out"):
                probabilities = torch.stack([p[kind] for p in eval_objects]).mean(0)
                row[f"object_only_{kind}_accuracy"] = accuracy(probabilities, ev[f"{kind}_labels"])
                row[f"{kind}_accuracy"] = gated_accuracy(
                    probabilities, ev[f"{kind}_labels"], predicted[kind], model.threshold)
            row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
            row["fpr"] = float((predicted["in"] >= model.threshold).float().mean())
            row["fnr"] = float((predicted["out"] < model.threshold).float().mean())
            eval_metrics = a.domain_separation_metrics(
                predicted["in"], predicted["out"], fpr_targets=BANDS)
            row["eval_roc_auc"] = eval_metrics["roc_auc"]
            for budget, tau in data["thresholds"].items():
                pct = round(float(budget) * 100)
                row[f"eval_tpr_at_train_fpr_{pct}"] = float((predicted["out"] >= tau).float().mean())
                row[f"eval_fpr_at_train_fpr_{pct}"] = float((predicted["in"] >= tau).float().mean())
            # Fixed-FPR ROC summaries above are descriptive only. Actual eval
            # operating points ALWAYS use the stored training-only thresholds.
            candidates.extend({"configuration": configuration, **item} for item in model.candidate_rows)
            rows.append(row)
            print(json.dumps(row), flush=True)
            move_model(model, "cpu")
    for key in ("in_accuracy", "out_accuracy", "assignment_score", "tau", "selected_fpr_budget"):
        assert rows[0][key] == snapshot["reference_metrics"][key], f"Baseline changed: {key}"
    report = {
        "rows": rows, "candidate_rows": candidates,
        "feature_dimensions": {"color": 192, "hog": 1764, "lbp": 59, "cnn": 128,
                               "fft": 12, "sharpness": 4, "wavelet": 18},
        "configurations": ADDITIONS, "object_settings": snapshot["object_settings"],
        "domain_settings": dict(a.DOMAIN_SETTINGS), "split_indices": snapshot["split_indices"],
        "training_data_signature": train_signature, "evaluation_data_signature": eval_key,
        "seed": a.RANDOM_SEED, "source_signature": sources, "cache_directory": str(directory),
        "backbone_checkpoint": str(backbone_path), "cache_events": events,
        "new_object_fit_seconds": 0., "new_object_inference_seconds": 0., "new_cnn_fit_seconds": 0.,
        "wall_seconds": time.perf_counter() - start, "production_configuration_changed": False,
        "runtime_note": "Projected fit = historical objects + baseline domain + measured extra candidates; "
                        "local MPS, not a fresh learn() or Colab benchmark.",
    }
    path = output / f"{args.result_name}.json"
    record_run(args.result_name, report, output, source_file=path)
    path.write_text(json.dumps(report, indent=2) + "\n")
    write_csv(output / f"{args.result_name}.csv", rows)
    write_csv(output / f"{args.result_name}_candidates.csv", candidates)
    print(f"Saved {path}; research wall {report['wall_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

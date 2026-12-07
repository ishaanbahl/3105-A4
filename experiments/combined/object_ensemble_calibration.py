"""Small, cross-validated object aggregation study; never changes production."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from anti_weight_sweep import least_likely_accuracy
from audit_object_errors import load, write_csv
from bn_recalibration import file_hash
from experiment_tracking import record_run
from sweep_conservative_budgets import dataset_signature, digest, source_signature

METHODS = ("baseline", "shared_temperature", "shrunk_weights")
TEMPERATURE_BOUNDS = (.5, 3.)
TEMPERATURE_PENALTY = .05
WEIGHT_SHRINKAGE = .25


def nll(probabilities, labels):
    p = np.asarray(probabilities, dtype=np.float64)
    return float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1.)).mean())


def combine(probabilities, parameters):
    """Transform TTA-averaged member probabilities, not unavailable raw logits."""
    source = np.asarray(probabilities)
    if parameters["method"] == "baseline":
        return torch.from_numpy(source).mean(0).numpy()
    logs = np.log(np.clip(source.astype(np.float64), 1e-12, 1.))
    logits = logs / parameters["temperature"]
    logits -= logits.max(2, keepdims=True)
    softened = np.exp(logits)
    softened /= softened.sum(2, keepdims=True)
    return np.einsum("m,mnc->nc", parameters["weights"], softened).astype(np.float32)


def fit_calibrator(probabilities, labels, method):
    """Only labelled in-domain calibration-fitting rows can enter this function."""
    p = np.asarray(probabilities)
    labels = np.asarray(labels)
    if method not in METHODS:
        raise ValueError(method)
    if p.ndim != 3 or not len(labels) or p.shape[1] != len(labels):
        raise ValueError("Expected members x nonempty images x classes and aligned labels")
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(2), 1., atol=1e-5):
        raise ValueError("Invalid cached probabilities")
    if (labels < 0).any() or (labels >= p.shape[2]).any():
        raise ValueError("Class labels must index the cached probability columns")
    parameters = {"method": method, "temperature": 1., "weights": [1./len(p)]*len(p)}
    if method == "shared_temperature":
        def objective(log_temperature):
            candidate = {**parameters, "temperature": float(np.exp(log_temperature))}
            return nll(combine(p, candidate), labels) + TEMPERATURE_PENALTY*log_temperature**2
        fitted = minimize_scalar(
            objective, bounds=tuple(np.log(TEMPERATURE_BOUNDS)), method="bounded",
            options={"xatol": 1e-5})
        if fitted.success and objective(fitted.x) < objective(0.):
            parameters["temperature"] = float(np.exp(fitted.x))
    elif method == "shrunk_weights":
        inverse_loss = 1./np.maximum([nll(member, labels) for member in p], 1e-6)
        fitted_weights = inverse_loss/inverse_loss.sum()
        parameters["weights"] = (
            (1.-WEIGHT_SHRINKAGE)/len(p) + WEIGHT_SHRINKAGE*fitted_weights).tolist()
    return parameters


def paired_comparison(baseline, candidate, labels):
    correct_base = baseline.argmax(1) == labels
    correct_new = candidate.argmax(1) == labels
    wins = int((correct_new & ~correct_base).sum())
    losses = int((correct_base & ~correct_new).sum())
    return {
        "wins": wins, "losses": losses, "net_correct_gain": wins-losses,
        "one_sided_exact_p": float(binomtest(wins, wins+losses, alternative="greater").pvalue)
        if wins+losses else 1.,
    }


def cross_validate(probabilities, labels):
    labels = np.asarray(labels)
    counts = np.unique(labels, return_counts=True)[1]
    n_splits = min(5, int(counts.min()))
    if n_splits < 2:
        raise ValueError("Calibration CV requires at least two held-out examples per class")
    folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=42).split(
        np.zeros(len(labels)), labels))
    outputs = {method: np.zeros(probabilities.shape[1:], dtype=np.float32) for method in METHODS}
    fold_rows, fold_indices = [], []
    for fold, (fit, test) in enumerate(folds):
        assert not np.intersect1d(fit, test).size
        fold_indices.append({"fold": fold, "fit": fit.tolist(), "test": test.tolist()})
        for method in METHODS:
            parameters = fit_calibrator(probabilities[:, fit], labels[fit], method)
            predicted = combine(probabilities[:, test], parameters)
            outputs[method][test] = predicted
            fold_rows.append({
                "fold": fold, "method": method, "fit_n": len(fit), "test_n": len(test),
                "accuracy": float((predicted.argmax(1) == labels[test]).mean()),
                "nll": nll(predicted, labels[test]), "parameters": parameters,
            })
    baseline = outputs["baseline"]
    rows = []
    for method in METHODS:
        positive = 0
        for _, test in folds:
            positive += int((outputs[method][test].argmax(1) == labels[test]).sum()
                            > (baseline[test].argmax(1) == labels[test]).sum())
        rows.append({
            "method": method, "n": len(labels),
            "correct": int((outputs[method].argmax(1) == labels).sum()),
            "accuracy": float((outputs[method].argmax(1) == labels).mean()),
            "nll": nll(outputs[method], labels), "positive_folds": positive,
            **paired_comparison(baseline, outputs[method], labels),
        })
    return rows, fold_rows, fold_indices, outputs


def select_method(rows):
    """Predeclared conservative screen; never accepts evaluation metrics."""
    base = next(row for row in rows if row["method"] == "baseline")
    eligible = [
        row for row in rows if row["method"] != "baseline"
        and row["net_correct_gain"] >= 2 and row["positive_folds"] >= 3
        and row["nll"] <= base["nll"]
        and row["one_sided_exact_p"] <= .05/(len(METHODS)-1)]
    return min(eligible, key=lambda row: (-row["correct"], row["nll"], row["method"]))["method"] \
        if eligible else "baseline"


def gate_validation_probabilities(method, probabilities, oof, fold_rows):
    """Keep calibration-fit labels out of the predictions used to choose tau."""
    out = combine(probabilities["out"], {
        "method": "baseline", "temperature": 1., "weights": []})
    if method != "baseline":
        parameters = [row["parameters"] for row in fold_rows if row["method"] == method]
        out = np.stack([combine(probabilities["out"], p) for p in parameters]).mean(0)
    return {"in": torch.from_numpy(oof[method]), "out": torch.from_numpy(out)}


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def save_json(path, value):
    path.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False)+"\n")


def protocol():
    return {
        "methods": METHODS, "folds": 5, "fold_seed": 42,
        "shared_temperature": {
            "bounds": TEMPERATURE_BOUNDS, "log_temperature_squared_penalty": TEMPERATURE_PENALTY,
            "fit_objective": "In-domain ensemble NLL, one scalar shared by all members/classes.",
            "application": "Power transform each member's already flip-TTA-averaged probabilities "
                           "before ensemble averaging; not raw-logit temperature scaling."},
        "shrunk_weights": {
            "formula": "(1-.25)*uniform + .25*normalized_inverse_member_NLL",
            "class_specific_weights": False, "temperature": 1.},
        "selection_rule": "At least 2 net extra OOF correct images, strict improvement on at least "
                          "3/5 folds, no worse OOF NLL, and nominal one-sided exact paired p <= .025 "
                          "(Bonferroni for 2 alternatives). Ties: accuracy, NLL, method name. "
                          "Otherwise retain baseline. A conservative screening heuristic, not "
                          "a guarantee of significance/generalization with overlapping CV fits.",
        "evaluation": "Only baseline and at most one training-selected method; parameters and "
                      "gate thresholds frozen before opening evaluation prediction caches.",
        "gate_policy": "Unchanged conservative budgets, weak-separation guard and out-MSP proxy.",
        "gate_calibration_inputs": "OOF in-domain probabilities, so each image's label is excluded "
                                   "from fitting its calibrator. For out-domain proxy, average "
                                   "predictions from the fold calibrators without any out labels. "
                                   "Refit selected calibrator on all 137 in-domain holdout images "
                                   "only for deployment to the existing full-data CNN ensemble.",
        "production_changes": False, "new_cnn_fits": 0,
        "limitations": [
            "Only 137 in-domain calibration images; low power to detect small accuracy gains.",
            "Previously examined holdout/evaluation sets are not fresh blind tests.",
            "OOF refers to calibration folds over cached temporary-net predictions, not new CNN fits.",
            "Final full-data CNNs differ from temporary CNNs: calibration may not transfer exactly.",
            "Existing out-holdout anti-loss exposure remains unchanged; out confidence is not correctness.",
            "Domain selection already used the shared holdout; object CV does not independently "
            "validate domain selection or gate calibration.",
        ],
    }


def screen(output, name):
    started = time.perf_counter()
    production_hash = file_hash(ROOT / "A4codes.py")
    spec = {**protocol(), "production_sha256": production_hash,
            "runner_sha256": file_hash(Path(__file__))}
    save_json(output / f"{name}_protocol.json", spec)
    objects = json.loads((output / "spatial_pooling_2x2_followup.json").read_text())
    domain = json.loads((output / "domain_low_fpr_pooling.json").read_text())
    adopted = json.loads((output / "domain_pooling_adopted_replay.json").read_text())
    assert json.loads(json.dumps(a.OBJECT_SETTINGS)) == adopted["object_settings"]
    assert a.DOMAIN_SETTINGS == adopted["domain_settings"]
    source_checkpoints = adopted["source_checkpoints"]
    assert all(file_hash(p) == sha for p, sha in source_checkpoints.items())
    signature = digest([dataset_signature(ROOT / "data" / f"{kind}-domain-train")
                        for kind in ("in", "out")])
    assert signature == objects["training_data_signature"] == domain["training_data_signature"]
    folders = a._list_class_folders(ROOT / "data/in-domain-train")
    labels = torch.tensor([label for label, folder in enumerate(folders)
                           for _ in a._collect_image_paths(folder)])
    split = tuple(torch.tensor(indices) for indices in objects["split_indices"])
    tr, va, otr, ova = split
    assert all(torch.equal(one, two) for one, two in
               zip(split, a.calibration_split(labels, len(otr)+len(ova))))
    key = source_signature(["predict_proba", "_predict_views", "_center_crop_resize"])
    directory = Path(objects["cache_directory"])
    paths = [directory / f"{digest([(2, seed, 'temporary'), key])}-training.pt"
             for seed in range(42, 49)]
    held = [load(path) for path in paths]
    probabilities = {kind: torch.stack([p[kind] for p in held]).numpy() for kind in ("in", "out")}
    assert probabilities["in"].shape[1] == len(va)
    assert probabilities["out"].shape[1] == len(ova)
    labels = labels[va].numpy()
    rows, folds, indices, oof = cross_validate(probabilities["in"], labels)
    selected = select_method(rows)
    domain_dir = Path(domain["cache_directory"])
    domain_path = domain_dir / "C-calibrated.pt"
    bundle_path = domain_dir / "2-candidates.pt"
    calibrated = load(domain_path)["model"]
    assert not calibrated.fuse_cnn and calibrated.candidate_name == "cnn_ensemble_proba"
    bundle = load(bundle_path)
    candidate = next(c for c in bundle["candidates"]
                     if c["model"].candidate_name == calibrated.candidate_name)
    si, so = candidate["scores_in"], candidate["scores_out"]
    fitted = {}
    for method in dict.fromkeys(("baseline", selected)):
        parameters = fit_calibrator(probabilities["in"], labels, method)
        val = gate_validation_probabilities(method, probabilities, oof, folds)
        resubstitution = combine(probabilities["in"], parameters)
        model, budgets = a.apply_auto_fpr_budget(
            deepcopy(calibrated), si, so, val["in"], torch.from_numpy(labels), val["out"],
            budgets=a.GATE_FPR_BUDGETS)
        fitted[method] = {
            "parameters": parameters, "tau": model.threshold, "budget": model.selected_max_fpr,
            "threshold_candidates": budgets, "gating_disabled": model.gating_disabled,
            "heldout_oof_accuracy": float((val["in"].argmax(1).numpy() == labels).mean()),
            "heldout_resubstitution_accuracy": float((resubstitution.argmax(1) == labels).mean()),
            "heldout_resubstitution_nll": nll(resubstitution, labels),
            "heldout_out_mean_max_probability": float(val["out"].max(1).values.mean()),
        }
    assert fitted["baseline"]["tau"] == calibrated.threshold
    assert fitted["baseline"]["budget"] == calibrated.selected_max_fpr
    paths += [domain_path, bundle_path]
    frozen = {
        "selected_method": selected, "evaluated_methods": list(fitted), "fitted": fitted,
        "cv_rows": rows, "fold_rows": folds, "fold_indices": indices,
        "oof_predictions": {method: p.tolist() for method, p in oof.items()},
        "labels": labels.tolist(), "protocol": spec, "production_sha256": production_hash,
        "source_checkpoints": source_checkpoints,
        "training_cache_hashes": {str(path): file_hash(path) for path in paths},
        "training_data_signature": signature, "split_indices": objects["split_indices"],
        "prediction_signature": key, "object_cache": str(directory), "domain_cache": str(domain_dir),
        "screen_seconds": time.perf_counter()-started,
    }
    save_json(output / f"{name}_selection.json", frozen)
    write_csv(output / f"{name}_cv.csv", rows)
    write_csv(output / f"{name}_folds.csv", [
        {**row, "parameters": json.dumps(row["parameters"], sort_keys=True)} for row in folds])
    print(json.dumps({"selected_method": selected, "cv_rows": rows}, indent=2), flush=True)
    return frozen


def evaluate(output, name, frozen):
    started = time.perf_counter()
    assert file_hash(ROOT / "A4codes.py") == frozen["production_sha256"]
    assert file_hash(Path(__file__)) == frozen["protocol"]["runner_sha256"]
    assert all(file_hash(path) == sha for path, sha in frozen["training_cache_hashes"].items())
    objects = json.loads((output / "spatial_pooling_2x2_followup.json").read_text())
    adopted = json.loads((output / "domain_pooling_adopted_replay.json").read_text())
    domain = json.loads((output / "domain_low_fpr_pooling.json").read_text())
    eval_key = digest([dataset_signature(ROOT / "data" / f"{kind}-domain-eval")
                       for kind in ("in", "out")])
    assert eval_key == objects["evaluation_data_signature"] == domain["evaluation_data_signature"]
    original_dir = next(Path(p).parent for p in objects["source_checkpoints"]
                        if Path(p).name == "domain-for-inference.pt")
    evaluation = load(original_dir / f"eval-predictions-{eval_key}.pt")
    directory, key = Path(frozen["object_cache"]), frozen["prediction_signature"]
    members = [load(directory / f"{digest([(2, seed), key, eval_key])}-evaluation.pt")
               for seed in range(42, 49)]
    probabilities = {kind: torch.stack([p[kind] for p in members]).numpy() for kind in ("in", "out")}
    scores = load(Path(frozen["domain_cache"]) / f"C-eval-{eval_key}.pt")
    production_reference = next(row for row in domain["rows"] if row["configuration"] == "C")
    rows = []
    for method in frozen["evaluated_methods"]:
        fit = frozen["fitted"][method]
        tau = float(fit["tau"])
        row = {"configuration": method, "training_selected": method == frozen["selected_method"],
               "tau": tau, "selected_fpr_budget": fit["budget"],
               "training_seconds": production_reference["training_seconds"],
               "new_cnn_training_seconds": 0.}
        for kind in ("in", "out"):
            p = torch.from_numpy(combine(probabilities[kind], fit["parameters"]))
            labels = evaluation[f"{kind}_labels"]
            row[f"object_only_{kind}_accuracy"] = float((p.argmax(1) == labels).float().mean())
            row[f"inference_{kind}_nll"] = nll(p.numpy(), labels.numpy())
            row[f"{kind}_mean_max_probability"] = float(p.max(1).values.mean())
            row[f"{kind}_accuracy"] = least_likely_accuracy(p, labels, scores[kind], tau)
        row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
        row["fpr"] = float((scores["in"] >= tau).float().mean())
        row["fnr"] = float((scores["out"] < tau).float().mean())
        rows.append(row)
    baseline = rows[0]
    for field in ("object_only_in_accuracy", "object_only_out_accuracy",
                  "in_accuracy", "out_accuracy", "assignment_score", "tau", "selected_fpr_budget"):
        assert baseline[field] == adopted["rows"][0][field], field
    assert file_hash(ROOT / "A4codes.py") == frozen["production_sha256"]
    assert all(file_hash(path) == sha for path, sha in frozen["source_checkpoints"].items())
    report = {
        "rows": rows, "selection": frozen, "production_changed": False, "new_cnn_fits": 0,
        "new_inference": False, "checkpoint_hashes_verified_unchanged": True, "seed": 42,
        "evaluation_data_signature": eval_key, "baseline_exact_replay": True,
        "evaluation_seconds": time.perf_counter()-started,
        "wall_seconds": frozen["screen_seconds"] + time.perf_counter()-started,
    }
    prior = output / f"{name}.json"
    if prior.exists():
        previous = json.loads(prior.read_text())
        assert rows == previous["rows"] and frozen["cv_rows"] == previous["selection"]["cv_rows"]
        report["exact_cached_replay_verified"] = True
    report = json_safe(report)
    record_run("object_ensemble_calibration", report, output, source_file=prior)
    save_json(prior, report)
    write_csv(output / f"{name}.csv", rows)
    print("FROZEN EVALUATION " + json.dumps(rows, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("screen", "evaluate", "both"), default="both")
    parser.add_argument("--result-name", default="object_ensemble_calibration")
    args = parser.parse_args()
    output = ROOT / "results/combined"
    if args.stage in ("screen", "both"):
        screen(output, args.result_name)
    if args.stage in ("evaluate", "both"):
        frozen = json.loads((output / f"{args.result_name}_selection.json").read_text())
        evaluate(output, args.result_name, frozen)


if __name__ == "__main__":
    main()

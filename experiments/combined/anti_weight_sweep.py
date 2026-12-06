"""Matched anti-loss sweep on the adopted object recipe; production is untouched."""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from domain_resolution import object_signature
from experiment_heterogeneous_objects import accuracy, write_csv
from experiment_tracking import record_run
from sweep_conservative_budgets import (
    cached, dataset_signature, digest, source_signature,
)

WEIGHTS = (0., .1, .3, .5, .75, 1.)
LEGACY_COMMIT = "ee4cdb1"


def zero_weight_source_proof():
    """Prove old zero-loss checkpoints still implement the current zero branch."""
    old_source = subprocess.check_output(
        ["git", "show", f"{LEGACY_COMMIT}:A4codes.py"], cwd=ROOT, text=True)
    old = next(node for node in ast.parse(old_source).body
               if isinstance(node, ast.FunctionDef) and node.name == "_train_one_net")
    current_source = inspect.getsource(a._train_one_net)
    current = ast.parse(current_source).body[0]
    assert [arg.arg for arg in current.args.args[-2:]] == ["out_images", "anti_weight"]
    current.args.args = current.args.args[:-2]
    current.args.defaults = current.args.defaults[:-2]

    class RemoveInactiveAntiBranch(ast.NodeTransformer):
        removed = 0
        def visit_If(self, node):
            if ast.unparse(node.test) == "out_images is not None and anti_weight > 0":
                self.removed += 1
                return None
            return self.generic_visit(node)

    transformer = RemoveInactiveAntiBranch()
    current = transformer.visit(current)
    assert transformer.removed == 1
    assert ast.dump(old, include_attributes=False) == ast.dump(current, include_attributes=False), \
        "Zero-weight trainer changed beyond the inactive anti-loss branch"
    return {"legacy_commit": LEGACY_COMMIT, "ast_equivalent": True,
            "current_trainer_sha256": hashlib.sha256(current_source.encode()).hexdigest()}


def anti_training_subset(out_images, split, subset, calibration):
    """Only the explicit historical control may expose out validation to fitting."""
    if subset == "full" or calibration == "legacy":
        return out_images
    if subset != "temporary" or calibration != "corrected":
        raise ValueError("Unknown anti-loss fitting scope")
    return out_images[split[2]]


def least_likely_accuracy(probabilities, labels, scores, tau):
    predictions = probabilities.argmax(1).clone()
    gate = scores >= tau
    predictions[gate] = probabilities[gate].argmin(1)
    return float((predictions == labels).float().mean())


def promotions(screen, baseline_weight=.3, limit=2):
    """Training-only: strict held-out accuracy gain, or tied accuracy + proxy gain."""
    baseline = next(row for row in screen if row["anti_weight"] == baseline_weight
                    and row["calibration"] == "corrected")
    eligible = [
        row for row in screen if row["calibration"] == "corrected"
        and row["anti_weight"] not in (0., baseline_weight)
        and (row["heldout_in_accuracy"] > baseline["heldout_in_accuracy"]
             or (row["heldout_in_accuracy"] == baseline["heldout_in_accuracy"]
                 and row["selected_proxy_score"] > baseline["selected_proxy_score"]))]
    eligible.sort(key=lambda row: (-row["heldout_in_accuracy"],
                                   -row["selected_proxy_score"], row["anti_weight"]))
    return [row["anti_weight"] for row in eligible[:limit]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--result-name", default="anti_weight_sweep")
    args = parser.parse_args()
    wall_start = time.perf_counter()
    output = ROOT / "results/combined"
    settings = deepcopy(a.OBJECT_SETTINGS)
    assert settings["anti_weight"] == .3 and settings["n_models"] == 7
    assert a.DOMAIN_SETTINGS == {"size": 64, "resize_mode": "pad"}
    historical = json.loads((output / "full_eval_latest.json").read_text())
    assert historical["settings"] == json.loads(json.dumps(settings))
    signature = digest([
        dataset_signature(args.data_root / "in-domain-train"),
        dataset_signature(args.data_root / "out-domain-train")])
    snapshot = torch.load(output / ".cache" / f"resolution-object-baseline-{signature}.pt",
                          map_location="cpu", weights_only=False)
    assert snapshot["object_signature"] == object_signature()
    assert snapshot["object_settings"] == {k: v for k, v in settings.items() if k != "anti_weight"}
    zero_proof = zero_weight_source_proof()
    context = snapshot["original_context"]
    domain_train = torch.load(context["cache_dir"] / "training-predictions.pt",
                              map_location="cpu", weights_only=False)
    domain = torch.load(context["cache_dir"] / "domain-for-inference.pt",
                        map_location="cpu", weights_only=False)
    assert domain.candidate_name == "cnn_ensemble_proba" and not domain.fuse_cnn
    split = tuple(torch.tensor(v, dtype=torch.long) for v in snapshot["split_indices"])
    tr, va, otr, ova = split
    x, y, names = a.load_labelled_folder(
        args.data_root / "in-domain-train", settings["size"], settings["resize_mode"])
    out = a.load_unlabelled_folder(
        args.data_root / "out-domain-train", settings["size"], settings["resize_mode"])
    assert all(torch.equal(first, second) for first, second in zip(split, a.calibration_split(y, len(out))))
    assert torch.equal(y[va], domain_train["labels"]) and names == domain_train["class_names"]
    # Domain weights/preprocessing did not change; verify heldout cached scores.
    for net in domain.all_nets():
        net.to(a.get_device()).eval()
    din = a.load_labelled_folder(args.data_root / "in-domain-train", 64, "pad")[0]
    dout = a.load_unlabelled_folder(args.data_root / "out-domain-train", 64, "pad")
    assert torch.allclose(a.predict_domain_score(domain, din[va]), domain_train["scores_in"], atol=1e-6)
    assert torch.allclose(a.predict_domain_score(domain, dout[ova]), domain_train["scores_out"], atol=1e-6)
    for net in domain.all_nets():
        net.cpu()
    del din, dout
    training_source = source_signature([
        "_train_one_net", "_anti_top_class_loss", "train_object_classifier", "SmallCNN", "_conv_block",
        "augment_batch", "_uniform", "normalize", "channel_stats", "_load_image", "_resize", "_to_tensor"])
    member_directory = output / ".cache/anti-weight-members" / digest([
        1, signature, snapshot["split_indices"], training_source, settings,
        inspect.getsource(anti_training_subset), torch.__version__, str(a.get_device())])
    directory = output / ".cache/anti-weight-sweep" / digest([
        training_source, source_signature(["predict_proba", "_predict_views", "auto_select_fpr_budget",
                                          "calibrate_threshold"]),
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), settings,
        signature, snapshot["split_indices"], a.GATE_FPR_BUDGETS])
    events, models, predictions = [], {}, {}

    def member(weight, seed, subset, calibration="corrected"):
        # Full-data fits are shared between the leaky and corrected tau controls.
        key = (weight, seed, subset, "full" if subset == "full" else calibration)
        if weight == 0:
            path = snapshot["directory"] / (
                f"B-{snapshot['recipe_key']}-{seed}-{subset}-model.pt")
            def read_zero():
                return torch.load(path, map_location="cpu", weights_only=False)
            if key not in models:
                models[key] = read_zero()
                events.append({"path": str(path), "hit": True, "zero_weight_reuse": True})
        elif key not in models:
            path = member_directory / f"{digest(key)}-model.pt"
            def fit():
                started = time.perf_counter()
                images, labels = (x, y) if subset == "full" else (x[tr], y[tr])
                anti_out = anti_training_subset(out, split, subset, calibration)
                config = {**settings, "n_models": 1, "anti_weight": weight}
                clf = a.train_object_classifier(
                    images, labels, names, **config, seed=seed, out_images=anti_out)
                clf.nets[0].cpu()
                return {"model": clf, "fit_seconds": time.perf_counter() - started,
                        "key": key, "in_fit_count": len(images), "out_fit_count": len(anti_out)}
            print(f"Preparing weight={weight}, {subset}/{calibration}, seed={seed}", flush=True)
            models[key] = cached(path, fit, events)
            assert tuple(models[key]["key"]) == key
        artifact = models[key]
        clf = artifact["model"]
        clf.nets[0].to(a.get_device()).eval()
        return clf, artifact["fit_seconds"]

    prediction_source = source_signature(["predict_proba", "_predict_views"])

    def training_predictions(weight, seed, subset, calibration="corrected"):
        key = (weight, seed, subset, "full" if subset == "full" else calibration)
        if key in predictions:
            return predictions[key]
        def predict():
            clf, fit_seconds = member(weight, seed, subset, calibration)
            if subset == "temporary":
                result = {"fit": a.predict_proba(clf, x[tr]),
                          "in": a.predict_proba(clf, x[va]), "out": a.predict_proba(clf, out[ova])}
            else:
                result = {"fit": a.predict_proba(clf, x)}
            clf.nets[0].cpu()
            return {**result, "fit_seconds": fit_seconds}
        # Old probabilities are valid at zero; no old gated scores are reused.
        if weight == 0:
            suffix = "temporary-probabilities" if subset == "temporary" else "full-training-probabilities"
            old_path = snapshot["directory"] / f"B-{snapshot['recipe_key']}-{seed}-{suffix}.pt"
            old = torch.load(old_path, map_location="cpu", weights_only=False)
            result = {"fit": old["train"], "fit_seconds": old["fit_seconds"]}
            if subset == "temporary":
                result.update(in_=old["in"], out=old["out"])
                result["in"] = result.pop("in_")
            events.append({"path": str(old_path), "hit": True, "zero_weight_reuse": True})
        else:
            result = cached(member_directory / f"{digest([key, prediction_source])}-train-predictions.pt",
                            predict, events)
        predictions[key] = result
        return result

    def calibrate(weight, count, calibration="corrected"):
        held = [training_predictions(weight, seed, "temporary", calibration)
                for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + count)]
        mean = lambda key: torch.stack([p[key] for p in held]).mean(0)
        tau, budget, candidates = a.auto_select_fpr_budget(
            domain_train["scores_in"], domain_train["scores_out"], mean("in"), y[va], mean("out"),
            budgets=a.GATE_FPR_BUDGETS)
        if domain_train["disabled"]:
            tau, budget = float("inf"), 0.
        selected = next(row for row in candidates if row["max_fpr"] == budget)
        return {
            "configuration": f"anti-{weight:g}-{count}-{calibration}",
            "anti_weight": weight, "n_models": count, "calibration": calibration,
            "fitting_in_accuracy": accuracy(mean("fit"), y[tr]),
            "heldout_in_accuracy": accuracy(mean("in"), y[va]),
            "heldout_out_mean_max_probability": float(mean("out").max(1).values.mean()),
            "tau": tau, "selected_fpr_budget": budget, "selected_proxy_score": selected["score_proxy"],
            "proxy_candidates": candidates,
            "temporary_fit_seconds": sum(p["fit_seconds"] for p in held),
            "temporary_out_fit_count": len(out) if calibration == "legacy" else len(otr),
            "independent_out_holdout": calibration == "corrected" or weight == 0,
        }

    screen = [calibrate(weight, 3) for weight in WEIGHTS]
    legacy_screen = calibrate(.3, 3, "legacy")
    promoted = promotions(screen)
    selection = {
        "policy": "Always full-size 0/.3 controls. Up to two other weights with strictly better heldout "
                  "in accuracy, or tied accuracy and better proxy; rank by in accuracy, then proxy.",
        "promoted": promoted, "full_weights": [0., .3, *promoted],
        "screen_training_only": screen, "legacy_screen_training_only": legacy_screen,
    }
    (output / f"{args.result_name}_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(f"FROZEN training-only promotions: {promoted}", flush=True)
    rows = [*screen, legacy_screen]
    for weight in selection["full_weights"]:
        rows.append(calibrate(weight, settings["n_models"]))
    rows.append(calibrate(.3, settings["n_models"], "legacy"))
    for row in rows:
        full = [training_predictions(row["anti_weight"], seed, "full")
                for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + row["n_models"])]
        row["full_fitting_in_accuracy"] = accuracy(torch.stack([p["fit"] for p in full]).mean(0), y)
        row["object_fit_seconds"] = sum(p["fit_seconds"] for p in full)
        row["domain_fit_seconds"] = domain_train["domain_fit_seconds"]
        row["training_seconds"] = row["object_fit_seconds"] + row["temporary_fit_seconds"] + row["domain_fit_seconds"]
        row["generalization_gap"] = row["fitting_in_accuracy"] - row["heldout_in_accuracy"]
    # Every promotion and every threshold is frozen before ANY new eval access.
    (output / f"{args.result_name}_frozen.json").write_text(json.dumps(rows, indent=2) + "\n")
    eval_key = digest([
        dataset_signature(args.data_root / "in-domain-eval"),
        dataset_signature(args.data_root / "out-domain-eval")])
    ev = torch.load(context["cache_dir"] / f"eval-predictions-{eval_key}.pt",
                    map_location="cpu", weights_only=False)
    eval_images = {}
    for kind in ("in", "out"):
        images, labels, eval_names = a.load_labelled_folder(
            args.data_root / f"{kind}-domain-eval", settings["size"], settings["resize_mode"])
        mapping = {name: index for index, name in enumerate(names)}
        mapped = torch.tensor([mapping.get(eval_names[i], -1) for i in labels])
        assert torch.equal(mapped, ev[f"{kind}_labels"])
        eval_images[kind] = images
        domain_images = a.load_labelled_folder(args.data_root / f"{kind}-domain-eval", 64, "pad")[0]
        for net in domain.all_nets():
            net.to(a.get_device()).eval()
        assert torch.allclose(a.predict_domain_score(domain, domain_images), ev[f"{kind}_scores"], atol=1e-6)
    for net in domain.all_nets():
        net.cpu()
    evaluated = {}
    for row in rows:
        weight, count = row["anti_weight"], row["n_models"]
        for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + count):
            key = (weight, seed)
            if key in evaluated:
                continue
            if weight == 0:
                path = snapshot["directory"] / f"B-{snapshot['recipe_key']}-{seed}-eval-{eval_key}.pt"
                evaluated[key] = torch.load(path, map_location="cpu", weights_only=False)
                events.append({"path": str(path), "hit": True, "zero_weight_reuse": True})
            else:
                def predict_evaluation(weight=weight, seed=seed):
                    started = time.perf_counter()
                    clf, _ = member(weight, seed, "full")
                    result = {kind: a.predict_proba(clf, images) for kind, images in eval_images.items()}
                    clf.nets[0].cpu()
                    return {**result, "seconds": time.perf_counter() - started}
                evaluated[key] = cached(
                    member_directory / f"{digest([key, prediction_source, eval_key])}-eval.pt",
                    predict_evaluation, events)
        for kind in ("in", "out"):
            probs = torch.stack([evaluated[weight, seed][kind]
                                 for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + count)]).mean(0)
            row[f"object_only_{kind}_accuracy"] = accuracy(probs, ev[f"{kind}_labels"])
            row[f"{kind}_mean_max_probability"] = float(probs.max(1).values.mean())
            row[f"{kind}_accuracy"] = least_likely_accuracy(
                probs, ev[f"{kind}_labels"], ev[f"{kind}_scores"], row["tau"])
        row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
        row["fpr"] = float((ev["in_scores"] >= row["tau"]).float().mean())
        row["fnr"] = float((ev["out_scores"] < row["tau"]).float().mean())
        print(json.dumps({k: v for k, v in row.items() if k != "proxy_candidates"}), flush=True)
    assert a.OBJECT_SETTINGS == settings, "Production settings mutated"
    report = {
        "rows": rows, "selection": selection, "historical_adopted_baseline": historical,
        "settings": settings, "effective_object_defaults": {
            name: p.default for name, p in inspect.signature(a.train_object_classifier).parameters.items()
            if p.default is not inspect.Parameter.empty and name not in settings},
        "weights": WEIGHTS, "seed": a.RANDOM_SEED, "split_indices": snapshot["split_indices"],
        "training_data_signature": signature, "evaluation_data_signature": eval_key,
        "zero_checkpoint_reuse_proof": zero_proof, "source_signature": training_source,
        "member_cache_directory": str(member_directory), "cache_directory": str(directory),
        "cache_events": events, "new_domain_fit_seconds": 0.,
        "production_configuration_changed": False, "production_calibration_fix_adopted": False,
        "wall_seconds": time.perf_counter() - wall_start,
    }
    path = output / f"{args.result_name}.json"
    record_run(args.result_name, report, output, source_file=path)
    path.write_text(json.dumps(report, indent=2) + "\n")
    write_csv(output / f"{args.result_name}.csv",
              [{k: v for k, v in row.items() if k != "proxy_candidates"} for row in rows])
    print(f"Saved {path}; research wall {report['wall_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

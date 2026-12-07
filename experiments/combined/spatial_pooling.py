"""Matched spatial-head experiment; default object/domain recipes stay unchanged."""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from functools import partial
import hashlib
import inspect
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from anti_weight_sweep import least_likely_accuracy
from bn_recalibration import file_hash, state_hash, tensor_hash
from experiment_heterogeneous_objects import accuracy, write_csv
from experiment_tracking import record_run
from sweep_conservative_budgets import cached, dataset_signature, digest, source_signature


def baseline_pooling_proof():
    source = subprocess.check_output(
        ["git", "show", "62875e5:A4codes.py"], cwd=ROOT, text=True)
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.ClassDef) and n.name == "SmallCNN")
    namespace = dict(vars(a))
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<reference SmallCNN>", "exec"), namespace)
    for blocks, classes in ((4, 10), (3, 2)):
        torch.manual_seed(42)
        old = namespace["SmallCNN"](classes, num_blocks=blocks).eval()
        torch.manual_seed(42)
        new = a.SmallCNN(classes, num_blocks=blocks).eval()
        assert state_hash(old) == state_hash(new)
        inputs = torch.rand(2, 3, 64, 64)
        with torch.no_grad():
            assert torch.equal(old(inputs), new(inputs))
            assert torch.equal(old.embed(inputs), new.embed(inputs))
    return {"reference_commit": "62875e5", "default_initial_state_identical": True,
            "default_forward_bitwise_identical": True,
            "domain_initial_state_and_embeddings_identical": True}


def train_spatial_member(images, labels, names, out_images, settings, pool_size, seed):
    factory = partial(a.SmallCNN, pool_size=pool_size)
    with patch.dict(a.ARCHITECTURES, {"small": factory}):
        return a.train_object_classifier(
            images, labels, names, out_images=out_images, seed=seed,
            **{**settings, "n_models": 1})


def choose_pool(screen):
    alternatives = [row for row in screen if row["pool_size"] != 1]
    return min(alternatives, key=lambda row: (
        -row["heldout_in_accuracy"], -row["selected_proxy_score"], row["pool_size"]))["pool_size"]


def study_plan(screen, followup_pool2=False):
    promoted = choose_pool(screen)
    selection = {
        "policy": "Exactly one alternative: highest heldout in accuracy; proxy then smaller pool break ties.",
        "promoted_pool_size": promoted, "screen_training_only": screen,
    }
    full = [(1, 7), (promoted, 7)]
    if followup_pool2:
        selection["followup"] = {
            "pool_size": 2, "n_models": 7,
            "motivation": "User-directed follow-up motivated by observed three-CNN evaluation "
                          "performance; NOT the original predeclared training-only promotion.",
            "seeds": list(range(a.RANDOM_SEED, a.RANDOM_SEED + 7)),
            "tau_selection": "Unchanged training-only conservative calibration",
        }
        if (2, 7) not in full:
            full.append((2, 7))
    return selection, full


def parameter_counts(net):
    return {"head_parameters_per_model": sum(p.numel() for p in net.head.parameters()),
            "total_parameters_per_model": sum(p.numel() for p in net.parameters()),
            "head_feature_dimension": net.head[-1].in_features}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--result-name")
    parser.add_argument("--followup-pool2", action="store_true")
    args = parser.parse_args()
    if args.result_name is None:
        args.result_name = "spatial_pooling_2x2_followup" if args.followup_pool2 else "spatial_pooling"
    if args.followup_pool2 and args.result_name in ("spatial_pooling", "spatial_pooling_warm"):
        parser.error("Use a separate result name to preserve the original predeclared experiment")
    start = time.perf_counter()
    output = ROOT / "results/combined"
    settings = deepcopy(a.OBJECT_SETTINGS)
    assert settings["n_models"] == 7 and settings["anti_weight"] == .3
    assert a.DOMAIN_SETTINGS == {"size": 64, "resize_mode": "pad"}
    code_hash = file_hash(ROOT / "A4codes.py")
    proof = baseline_pooling_proof()
    baseline = json.loads((output / "anti_weight_sweep.json").read_text())
    recent = json.loads((output / "bn_recalibration.json").read_text())
    assert json.loads(json.dumps(settings)) == baseline["settings"]
    reference = next(row for row in recent["rows"] if row["configuration"] == "A")
    assert reference["assignment_score"] == next(
        row["assignment_score"] for row in baseline["rows"]
        if row["n_models"] == 7 and row["anti_weight"] == .3 and row["calibration"] == "legacy")
    assert recent["original_checkpoint_files_unchanged"]
    source_files = recent["source_checkpoints"]
    assert all(file_hash(path) == expected for path, expected in source_files.items())
    print(f"Verified original checkpoint identity and unchanged 1x1 behavior; "
          f"last paired baseline score={reference['assignment_score']:.9f}", flush=True)
    signature = digest([dataset_signature(args.data_root / f"{kind}-domain-train")
                        for kind in ("in", "out")])
    assert signature == baseline["training_data_signature"] == recent["training_data_signature"]
    x, y, names = a.load_labelled_folder(
        args.data_root / "in-domain-train", settings["size"], settings["resize_mode"])
    out = a.load_unlabelled_folder(
        args.data_root / "out-domain-train", settings["size"], settings["resize_mode"])
    split = tuple(torch.tensor(v, dtype=torch.long) for v in baseline["split_indices"])
    tr, va, _, ova = split
    assert all(torch.equal(one, two) for one, two in
               zip(split, a.calibration_split(y, len(out))))
    device = a.get_device()
    domain_path = next(Path(path) for path in source_files if Path(path).name == "domain-for-inference.pt")
    domain = torch.load(domain_path, map_location="cpu", weights_only=False)
    domain_hashes = [state_hash(net) for net in domain.all_nets()]
    domain_train = torch.load(domain_path.parent / "training-predictions.pt",
                              map_location="cpu", weights_only=False)
    assert domain.candidate_name == "cnn_ensemble_proba" and not domain.fuse_cnn
    assert names == domain_train["class_names"] and torch.equal(y[va], domain_train["labels"])
    if not args.followup_pool2:
        for net in domain.all_nets():
            net.to(device).eval()
        dx, dy, dn = a.load_labelled_folder(args.data_root / "in-domain-train", domain.size, domain.resize_mode)
        do = a.load_unlabelled_folder(args.data_root / "out-domain-train", domain.size, domain.resize_mode)
        assert names == dn and torch.equal(y, dy)
        assert torch.allclose(a.predict_domain_score(domain, dx[va]), domain_train["scores_in"], atol=1e-6)
        assert torch.allclose(a.predict_domain_score(domain, do[ova]), domain_train["scores_out"], atol=1e-6)
        del dx, do
        for net in domain.all_nets():
            net.cpu()
    training_source = source_signature([
        "SmallCNN", "_conv_block", "_train_one_net", "_anti_top_class_loss",
        "train_object_classifier", "augment_batch", "_uniform", "normalize", "channel_stats",
        "_load_image", "_resize", "_to_tensor"])
    directory = output / ".cache/spatial-pooling" / digest([
        1, signature, baseline["split_indices"], training_source,
        inspect.getsource(train_spatial_member), settings, torch.__version__, str(device)])
    prediction_key = source_signature(["predict_proba", "_predict_views", "_center_crop_resize"])
    events, artifacts, predictions = [], {}, {}
    prior_path = output / "spatial_pooling.json"
    prior_hash, prior_models = None, {}
    if args.followup_pool2:
        prior_hash = file_hash(prior_path)
        prior = json.loads(prior_path.read_text())
        assert prior["cache_directory"] == str(directory), "Training cache provenance changed"
        assert prior["settings"] == json.loads(json.dumps(settings))
        assert prior["split_indices"] == baseline["split_indices"]
        assert prior["runtime"] == {
            "python": platform.python_version(), "torch": torch.__version__, "device": str(device)}
        for pool, count in ((2, 3), (4, 7)):
            for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + count):
                for subset in ("temporary", "full"):
                    path = directory / f"{digest((pool, seed, subset))}-model.pt"
                    prior_models[str(path)] = file_hash(path)
        (output / f"{args.result_name}_protocol.json").write_text(json.dumps({
            "study_type": "Evaluation-motivated exploratory follow-up, not predeclared promotion",
            "original_study_sha256": prior_hash,
            "original_promoted_pool_size": prior["selection"]["promoted_pool_size"],
            "requested_pool_size": 2, "n_models": 7,
            "new_seeds_if_missing": list(range(a.RANDOM_SEED + 3, a.RANDOM_SEED + 7)),
            "fitting_scopes": ["temporary", "full"],
            "settings": settings, "fpr_budgets": a.GATE_FPR_BUDGETS,
            "split_indices": baseline["split_indices"],
            "training_data_signature": signature,
            "production_configuration_changed": False,
        }, indent=2) + "\n")

    def member(pool_size, seed, subset):
        key = (pool_size, seed, subset)
        if key in artifacts:
            return artifacts[key]
        images, labels = (x, y) if subset == "full" else (x[tr], y[tr])
        if pool_size == 1:
            old_key = (.3, seed, subset, "full" if subset == "full" else "legacy")
            path = Path(baseline["member_cache_directory"]) / f"{digest(old_key)}-model.pt"
            assert str(path) in source_files
            result = torch.load(path, map_location="cpu", weights_only=False)
            assert tuple(result["key"]) == old_key
            events.append({"path": str(path), "hit": True, "baseline_checkpoint": True})
        else:
            def fit():
                if args.followup_pool2:
                    assert pool_size == 2 and a.RANDOM_SEED + 3 <= seed < a.RANDOM_SEED + 7, \
                        "Follow-up may fit only the eight missing seed/scope combinations"
                print(f"Fitting pool={pool_size}, {subset}, seed={seed}", flush=True)
                fit_start = time.perf_counter()
                clf = train_spatial_member(images, labels, names, out, settings, pool_size, seed)
                clf.nets[0].cpu()
                return {"model": clf, "fit_seconds": time.perf_counter() - fit_start,
                        "key": key, "in_fit_count": len(images), "out_fit_count": len(out)}
            result = cached(directory / f"{digest(key)}-model.pt", fit, events)
            assert tuple(result["key"]) == key
        clf = result["model"]
        mean, std = a.channel_stats(images)
        assert torch.equal(clf.mean, mean) and torch.equal(clf.std, std)
        assert result["in_fit_count"] == len(images) and result["out_fit_count"] == len(out)
        assert clf.class_names == names and len(clf.nets) == 1
        assert clf.nets[0].head[0].output_size == pool_size
        assert (clf.size, clf.resize_mode, clf.tta, clf.tta_crop_scale) == (
            settings["size"], settings["resize_mode"], settings["tta"], settings["tta_crop_scale"])
        artifacts[key] = result
        return result

    def training_predictions(pool_size, seed, subset):
        key = (pool_size, seed, subset)
        if key not in predictions:
            def predict():
                artifact = member(pool_size, seed, subset)
                clf = artifact["model"]
                clf.nets[0].to(device).eval()
                prediction_start = time.perf_counter()
                images = x if subset == "full" else x[tr]
                result = {"fit": a.predict_proba(clf, images)}
                if subset == "temporary":
                    result.update(in_=a.predict_proba(clf, x[va]),
                                  out=a.predict_proba(clf, out[ova]))
                    result["in"] = result.pop("in_")
                clf.nets[0].cpu()
                return {**result, "fit_seconds": artifact["fit_seconds"],
                        "prediction_seconds": time.perf_counter() - prediction_start,
                        **parameter_counts(clf.nets[0])}
            predictions[key] = cached(
                directory / f"{digest([key, prediction_key])}-training.pt", predict, events)
        return predictions[key]

    def calibrate(pool_size, count):
        held = [training_predictions(pool_size, seed, "temporary")
                for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + count)]
        mean = lambda key: torch.stack([p[key] for p in held]).mean(0)
        tau, budget, candidates = a.auto_select_fpr_budget(
            domain_train["scores_in"], domain_train["scores_out"], mean("in"), y[va], mean("out"),
            budgets=a.GATE_FPR_BUDGETS)
        if domain_train["disabled"]:
            tau, budget = float("inf"), 0.
        selected = next(row for row in candidates if row["max_fpr"] == budget)
        fit_accuracy, held_accuracy = accuracy(mean("fit"), y[tr]), accuracy(mean("in"), y[va])
        return {
            "configuration": f"pool-{pool_size}-{count}", "pool_size": pool_size,
            "n_models": count, "fitting_in_accuracy": fit_accuracy,
            "heldout_in_accuracy": held_accuracy, "generalization_gap": fit_accuracy - held_accuracy,
            "heldout_out_mean_max_probability": float(mean("out").max(1).values.mean()),
            "tau": tau, "selected_fpr_budget": budget, "selected_proxy_score": selected["score_proxy"],
            "proxy_candidates": candidates, "temporary_fit_seconds": sum(p["fit_seconds"] for p in held),
            **{name: held[0][name] for name in (
                "head_parameters_per_model", "total_parameters_per_model", "head_feature_dimension")},
        }

    screen = [calibrate(pool, 3) for pool in (1, 2, 4)]
    selection, full_plan = study_plan(screen, args.followup_pool2)
    (output / f"{args.result_name}_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(f"FROZEN original training-only promotion: {selection['promoted_pool_size']}x"
          f"{selection['promoted_pool_size']}; full-size plan={full_plan}", flush=True)
    rows = [*screen, *(calibrate(pool, count) for pool, count in full_plan)]
    for row in rows:
        full = [training_predictions(row["pool_size"], seed, "full")
                for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + row["n_models"])]
        row["full_fitting_in_accuracy"] = accuracy(torch.stack([p["fit"] for p in full]).mean(0), y)
        row["object_fit_seconds"] = sum(p["fit_seconds"] for p in full)
        row["domain_fit_seconds"] = domain_train["domain_fit_seconds"]
        row["training_seconds"] = row["object_fit_seconds"] + row["temporary_fit_seconds"] + row["domain_fit_seconds"]
        row["ensemble_head_parameters"] = row["head_parameters_per_model"] * row["n_models"]
        row["ensemble_total_parameters"] = row["total_parameters_per_model"] * row["n_models"]
    checkpoint_audit = []
    if args.followup_pool2:
        for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + 7):
            for subset in ("temporary", "full"):
                artifact = member(2, seed, subset)
                net = artifact["model"].nets[0]
                expected_updates = 2 * settings["epochs"] * ((artifact["in_fit_count"] + 31) // 32)
                counters = [int(layer.num_batches_tracked) for layer in net.modules()
                            if isinstance(layer, torch.nn.BatchNorm2d)]
                assert counters and all(value == expected_updates for value in counters)
                path = directory / f"{digest((2, seed, subset))}-model.pt"
                checkpoint_audit.append({
                    "seed": seed, "subset": subset, "path": str(path),
                    "sha256": file_hash(path), "bn_counters": counters,
                    "in_fit_count": artifact["in_fit_count"], "out_fit_count": artifact["out_fit_count"],
                    **parameter_counts(net),
                })
    (output / f"{args.result_name}_frozen.json").write_text(json.dumps(rows, indent=2) + "\n")
    eval_key = digest([dataset_signature(args.data_root / f"{kind}-domain-eval")
                       for kind in ("in", "out")])
    assert eval_key == baseline["evaluation_data_signature"]
    cached_domain_eval = None
    if args.followup_pool2:
        cached_domain_eval = torch.load(
            domain_path.parent / f"eval-predictions-{eval_key}.pt",
            map_location="cpu", weights_only=False)
    eval_images = {}
    for kind in ("in", "out"):
        images, labels, folders = a.load_labelled_folder(
            args.data_root / f"{kind}-domain-eval", settings["size"], settings["resize_mode"])
        mapping = {name: index for index, name in enumerate(names)}
        mapped = torch.tensor([mapping.get(folders[index], -1) for index in labels])
        if args.followup_pool2:
            assert torch.equal(mapped, cached_domain_eval[f"{kind}_labels"])
            eval_images[kind] = (images, mapped, cached_domain_eval[f"{kind}_scores"])
            continue
        dx, dy, dn = a.load_labelled_folder(
            args.data_root / f"{kind}-domain-eval", domain.size, domain.resize_mode)
        assert torch.equal(labels, dy) and folders == dn
        for net in domain.all_nets():
            net.to(device).eval()
        eval_images[kind] = (images, mapped, a.predict_domain_score(domain, dx))
    evaluated = {}
    for row in rows:
        pool = row["pool_size"]
        for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + row["n_models"]):
            key = (pool, seed)
            if key not in evaluated:
                def predict(pool=pool, seed=seed):
                    clf = member(pool, seed, "full")["model"]
                    clf.nets[0].to(device).eval()
                    prediction_start = time.perf_counter()
                    result = {kind: a.predict_proba(clf, values[0]) for kind, values in eval_images.items()}
                    clf.nets[0].cpu()
                    return {**result, "seconds": time.perf_counter() - prediction_start}
                evaluated[key] = cached(
                    directory / f"{digest([key, prediction_key, eval_key])}-evaluation.pt", predict, events)
        for kind, (_, labels, scores) in eval_images.items():
            probs = torch.stack([evaluated[pool, seed][kind]
                                 for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + row["n_models"])]).mean(0)
            row[f"object_only_{kind}_accuracy"] = accuracy(probs, labels)
            row[f"{kind}_accuracy"] = least_likely_accuracy(probs, labels, scores, row["tau"])
            row[f"{kind}_mean_max_probability"] = float(probs.max(1).values.mean())
        row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
        row["fpr"] = float((eval_images["in"][2] >= row["tau"]).float().mean())
        row["fnr"] = float((eval_images["out"][2] < row["tau"]).float().mean())
        row["inference_seconds"] = sum(evaluated[pool, seed]["seconds"]
                                       for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + row["n_models"]))
        print(json.dumps({k: v for k, v in row.items() if k != "proxy_candidates"}), flush=True)
    current_baseline = next(row for row in rows if row["pool_size"] == 1 and row["n_models"] == 7)
    for name in ("assignment_score", "object_only_in_accuracy", "object_only_out_accuracy",
                 "in_accuracy", "out_accuracy"):
        assert current_baseline[name] == reference[name], f"Baseline changed: {name}"
    assert [state_hash(net) for net in domain.all_nets()] == domain_hashes
    assert all(file_hash(path) == expected for path, expected in source_files.items())
    assert a.OBJECT_SETTINGS == settings and file_hash(ROOT / "A4codes.py") == code_hash
    if args.followup_pool2:
        assert file_hash(prior_path) == prior_hash
        assert all(file_hash(path) == expected for path, expected in prior_models.items())
        previous_rows = {row["configuration"]: row for row in prior["rows"]}
        for row in rows:
            if row["configuration"] in previous_rows:
                assert row == previous_rows[row["configuration"]], "Prior comparison changed"
    report = {
        "rows": rows, "selection": selection, "settings": settings,
        "seed": a.RANDOM_SEED, "split_indices": baseline["split_indices"],
        "training_data_signature": signature, "evaluation_data_signature": eval_key,
        "baseline_proof": proof, "baseline_fresh_metrics_verified": True,
        "source_checkpoints": source_files, "original_checkpoint_files_unchanged": True,
        "domain_state_unchanged": True, "production_configuration_changed": False,
        "temporary_fitting_scope": "Matches production: in fitting partition, all out images for anti-loss",
        "temporary_out_holdout_independent": False,
        "new_domain_fits": 0, "cache_events": events, "cache_directory": str(directory),
        "evaluation_motivated_followup": args.followup_pool2,
        "original_study_sha256": prior_hash,
        "prior_alternative_checkpoint_files_unchanged": all(
            file_hash(path) == expected for path, expected in prior_models.items()),
        "prior_alternative_checkpoint_hashes": prior_models,
        "followup_checkpoint_audit": checkpoint_audit,
        "new_object_fits": sum(not event["hit"] and event["path"].endswith("-model.pt")
                               for event in events),
        "new_object_fit_seconds": sum(event["seconds"] for event in events
                                      if not event["hit"] and event["path"].endswith("-model.pt")),
        "domain_predictions_reused_without_forward_passes": args.followup_pool2,
        "runtime": {"python": platform.python_version(), "torch": torch.__version__, "device": str(device)},
        "training_stack_note": "Original checkpoint training stack retained for matched-seed comparisons; Colab requirements unchanged.",
        "wall_seconds": time.perf_counter() - start,
    }
    destination = output / f"{args.result_name}.json"
    record_run(args.result_name, report, output, source_file=destination)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    write_csv(output / f"{args.result_name}.csv",
              [{k: v for k, v in row.items() if k != "proxy_candidates"} for row in rows])
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()

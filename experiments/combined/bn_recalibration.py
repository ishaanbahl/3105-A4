"""Paired, forward-only in-domain BN experiment; never changes production."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from torch.nn.modules.batchnorm import _BatchNorm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from anti_weight_sweep import least_likely_accuracy
from experiment_heterogeneous_objects import accuracy, write_csv
from experiment_tracking import record_run
from sweep_conservative_budgets import cached, dataset_signature, digest


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_hash(tensor):
    value = tensor.detach().cpu().contiguous()
    header = f"{value.dtype}:{tuple(value.shape)}:".encode()
    return hashlib.sha256(
        header + value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def state_hash(module):
    return digest({name: tensor_hash(value) for name, value in module.state_dict().items()})


def recalibrate_object_bn(original, images, *, batch_size=32, seed=42, device=None):
    """Clone, then reset/update only BN buffers with shuffled, balanced batches.

    Standard cumulative batch averaging is used (momentum=None). Balanced splits
    differ in size by at most one, preventing a tiny last batch from receiving
    the same weight as a full batch. No augmentation or TTA is applied.
    """
    if not len(images) or batch_size < 1:
        raise ValueError("BN recalibration needs fitting images and a positive batch size")
    device = torch.device(device) if device is not None else a.get_device()
    started = time.perf_counter()
    result = deepcopy(original)
    audits = []
    for member_index, (source, net) in enumerate(zip(original.nets, result.nets)):
        source_hash = state_hash(source)
        parameter_hashes = {name: tensor_hash(p) for name, p in source.named_parameters()}
        buffer_hashes = {name: tensor_hash(b) for name, b in source.named_buffers()}
        batch_norms = [(name, layer) for name, layer in net.named_modules()
                       if isinstance(layer, _BatchNorm)]
        if not batch_norms or any(not layer.track_running_stats for _, layer in batch_norms):
            raise ValueError("Every object CNN must have tracked batch normalization")
        allowed = {
            f"{name}.{buffer}".lstrip(".")
            for name, _ in batch_norms
            for buffer in ("running_mean", "running_var", "num_batches_tracked")
        }
        momenta = [layer.momentum for _, layer in batch_norms]
        net.to(device).eval()
        try:
            for _, layer in batch_norms:
                layer.reset_running_stats()
                layer.momentum = None
                layer.train()
            generator = torch.Generator().manual_seed(seed + member_index)
            order = torch.randperm(len(images), generator=generator)
            batches = torch.tensor_split(order, math.ceil(len(images) / batch_size))
            with torch.no_grad():
                for indices in batches:
                    batch = a.normalize(images[indices], result.mean, result.std).to(device)
                    net(batch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elif device.type == "mps":
                torch.mps.synchronize()
        finally:
            for (_, layer), momentum in zip(batch_norms, momenta):
                layer.momentum = momentum
            net.eval().cpu()
        assert parameter_hashes == {name: tensor_hash(p) for name, p in net.named_parameters()}
        changed = [name for name, value in net.named_buffers()
                   if tensor_hash(value) != buffer_hashes[name]]
        assert set(changed) <= allowed
        assert state_hash(source) == source_hash, "Original model was modified"
        assert all(int(layer.num_batches_tracked) == len(batches) for _, layer in batch_norms)
        assert not any(layer.training for layer in net.modules())
        audits.append({
            "member_index": member_index, "parameters_bitwise_identical": True,
            "original_state_unchanged": True, "only_bn_buffers_changed": True,
            "parameter_hashes": parameter_hashes, "source_state_hash": source_hash,
            "recalibrated_state_hash": state_hash(net), "changed_buffers": changed,
            "bn_layers": len(batch_norms), "batches": len(batches),
            "batch_sizes": [len(indices) for indices in batches],
            "bn_momenta_restored": [layer.momentum for _, layer in batch_norms] == momenta,
        })
    return {"model": result, "audits": audits, "image_count": len(images),
            "seconds": time.perf_counter() - started}


def move_classifier(clf, device):
    for net in clf.nets:
        net.to(device).eval()


def combine_members(artifacts, images, labels, names, expected_settings):
    classifiers = [artifact["model"] for artifact in artifacts]
    first = classifiers[0]
    expected_mean, expected_std = a.channel_stats(images)
    assert torch.equal(first.mean, expected_mean) and torch.equal(first.std, expected_std)
    for clf in classifiers:
        assert len(clf.nets) == 1 and clf.class_names == names
        assert torch.equal(clf.mean, first.mean) and torch.equal(clf.std, first.std)
        assert (clf.size, clf.resize_mode, clf.tta, clf.tta_crop_scale) == (
            expected_settings["size"], expected_settings["resize_mode"],
            expected_settings["tta"], expected_settings["tta_crop_scale"])
        expected = a.SmallCNN(num_classes=len(names))
        assert {k: v.shape for k, v in expected.state_dict().items()} == {
            k: v.shape for k, v in clf.nets[0].state_dict().items()}
        assert all(layer.p == .3 for layer in clf.nets[0].modules()
                   if isinstance(layer, torch.nn.Dropout))
    assert len(labels) == len(images)
    return a.ObjectClassifier(
        [clf.nets[0] for clf in classifiers], first.mean, first.std, first.size,
        first.resize_mode, names, first.tta, first.tta_crop_scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--result-name", default="bn_recalibration")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    started = time.perf_counter()
    output = ROOT / "results/combined"
    original_code_hash = file_hash(ROOT / "A4codes.py")
    settings = deepcopy(a.OBJECT_SETTINGS)
    baseline = json.loads((output / "anti_weight_sweep.json").read_text())
    assert json.loads(json.dumps(settings)) == baseline["settings"]
    assert settings["n_models"] == 7 and settings["anti_weight"] == .3
    assert a.DOMAIN_SETTINGS == {"size": 64, "resize_mode": "pad"}
    signature = digest([dataset_signature(args.data_root / f"{kind}-domain-train")
                        for kind in ("in", "out")])
    assert signature == baseline["training_data_signature"]
    x, y, names = a.load_labelled_folder(
        args.data_root / "in-domain-train", settings["size"], settings["resize_mode"])
    out = a.load_unlabelled_folder(
        args.data_root / "out-domain-train", settings["size"], settings["resize_mode"])
    split = tuple(torch.tensor(v, dtype=torch.long) for v in baseline["split_indices"])
    assert all(torch.equal(one, two) for one, two in
               zip(split, a.calibration_split(y, len(out))))
    tr, va, _, ova = split
    member_directory = Path(baseline["member_cache_directory"])
    originals, checkpoints = {}, {}
    for subset, scope in (("temporary", "legacy"), ("full", "full")):
        artifacts = []
        for seed in range(a.RANDOM_SEED, a.RANDOM_SEED + settings["n_models"]):
            key = (.3, seed, subset, scope)
            path = member_directory / f"{digest(key)}-model.pt"
            if not path.exists():
                raise FileNotFoundError(f"Compatible checkpoint required; no retraining: {path}")
            checkpoints[str(path)] = file_hash(path)
            artifact = torch.load(path, map_location="cpu", weights_only=False)
            assert tuple(artifact["key"]) == key
            assert artifact["in_fit_count"] == (len(tr) if subset == "temporary" else len(x))
            assert artifact["out_fit_count"] == len(out)
            artifacts.append(artifact)
        indices = tr if subset == "temporary" else torch.arange(len(x))
        originals[subset] = combine_members(artifacts, x[indices], y[indices], names, settings)
    snapshot = torch.load(
        output / ".cache" / f"resolution-object-baseline-{signature}.pt",
        map_location="cpu", weights_only=False)
    context = snapshot["original_context"]
    domain_path = context["cache_dir"] / "domain-for-inference.pt"
    checkpoints[str(domain_path)] = file_hash(domain_path)
    domain = torch.load(domain_path, map_location="cpu", weights_only=False)
    domain_hashes = [state_hash(net) for net in domain.all_nets()]
    domain_train = torch.load(context["cache_dir"] / "training-predictions.pt",
                              map_location="cpu", weights_only=False)
    assert domain.candidate_name == "cnn_ensemble_proba" and not domain.fuse_cnn
    assert names == domain_train["class_names"] and torch.equal(y[va], domain_train["labels"])
    device = a.get_device()
    for net in domain.all_nets():
        net.to(device).eval()
    dx, dy, dn = a.load_labelled_folder(args.data_root / "in-domain-train", domain.size, domain.resize_mode)
    do = a.load_unlabelled_folder(args.data_root / "out-domain-train", domain.size, domain.resize_mode)
    assert torch.equal(y, dy) and names == dn
    scores_in = a.predict_domain_score(domain, dx[va])
    scores_out = a.predict_domain_score(domain, do[ova])
    assert torch.allclose(scores_in, domain_train["scores_in"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(scores_out, domain_train["scores_out"], atol=1e-5, rtol=1e-5)
    del dx, do
    directory = output / ".cache/bn-recalibration" / digest([
        1, checkpoints, signature, baseline["split_indices"], args.batch_size,
        original_code_hash, file_hash(Path(__file__)), torch.__version__, str(device)])
    events, recalibrated = [], {}
    for subset in ("temporary", "full"):
        fitting = x[tr] if subset == "temporary" else x
        print(f"BN-only recalibration: {subset}, {len(fitting)} in-domain images", flush=True)
        recalibrated[subset] = cached(
            directory / f"{subset}-bn.pt",
            lambda subset=subset, fitting=fitting: recalibrate_object_bn(
                originals[subset], fitting, batch_size=args.batch_size,
                seed=a.RANDOM_SEED, device=device),
            events)
    models = {
        "A": originals,
        "B": {subset: artifact["model"] for subset, artifact in recalibrated.items()},
    }
    rows = []
    for mode, pair in models.items():
        def heldout_predictions(pair=pair):
            prediction_start = time.perf_counter()
            move_classifier(pair["temporary"], device)
            result = {"in": a.predict_proba(pair["temporary"], x[va]),
                      "out": a.predict_proba(pair["temporary"], out[ova])}
            move_classifier(pair["temporary"], "cpu")
            return {**result, "seconds": time.perf_counter() - prediction_start}
        probs = cached(directory / f"{mode}-heldout.pt", heldout_predictions, events)
        threshold_start = time.perf_counter()
        tau, budget, candidates = a.auto_select_fpr_budget(
            scores_in, scores_out, probs["in"], y[va], probs["out"], budgets=a.GATE_FPR_BUDGETS)
        if domain_train["disabled"]:
            tau, budget = float("inf"), 0.
        rows.append({
            "configuration": mode, "n_models": settings["n_models"],
            "heldout_in_accuracy": accuracy(probs["in"], y[va]),
            "heldout_out_mean_max_probability": float(probs["out"].max(1).values.mean()),
            "tau": tau, "selected_fpr_budget": budget, "proxy_candidates": candidates,
            "bn_recalibration_seconds": sum(v["seconds"] for v in recalibrated.values()) if mode == "B" else 0.,
            "heldout_prediction_seconds": probs["seconds"],
            "threshold_selection_seconds": time.perf_counter() - threshold_start,
            "training_seconds": 0., "new_cnn_fits": 0,
        })
    # Freeze all BN fitting and training-only thresholds before evaluation access.
    (output / f"{args.result_name}_frozen.json").write_text(json.dumps(rows, indent=2) + "\n")
    eval_signature = digest([dataset_signature(args.data_root / f"{kind}-domain-eval")
                             for kind in ("in", "out")])
    assert eval_signature == baseline["evaluation_data_signature"]
    evaluations = {}
    for kind in ("in", "out"):
        images, labels, folders = a.load_labelled_folder(
            args.data_root / f"{kind}-domain-eval", settings["size"], settings["resize_mode"])
        mapping = {name: index for index, name in enumerate(names)}
        mapped = torch.tensor([mapping.get(folders[index], -1) for index in labels])
        domain_images, domain_labels, domain_names = a.load_labelled_folder(
            args.data_root / f"{kind}-domain-eval", domain.size, domain.resize_mode)
        assert torch.equal(labels, domain_labels) and folders == domain_names
        evaluations[kind] = (images, mapped, a.predict_domain_score(domain, domain_images))
    for row in rows:
        mode = row["configuration"]
        def evaluation_predictions(mode=mode):
            inference_start = time.perf_counter()
            clf = models[mode]["full"]
            move_classifier(clf, device)
            result = {kind: a.predict_proba(clf, values[0]) for kind, values in evaluations.items()}
            move_classifier(clf, "cpu")
            return {**result, "seconds": time.perf_counter() - inference_start}
        probs = cached(directory / f"{mode}-evaluation-{eval_signature}.pt", evaluation_predictions, events)
        for kind, (_, labels, scores) in evaluations.items():
            row[f"object_only_{kind}_accuracy"] = accuracy(probs[kind], labels)
            row[f"{kind}_accuracy"] = least_likely_accuracy(probs[kind], labels, scores, row["tau"])
            row[f"{kind}_mean_max_probability"] = float(probs[kind].max(1).values.mean())
        row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
        row["fpr"] = float((evaluations["in"][2] >= row["tau"]).float().mean())
        row["fnr"] = float((evaluations["out"][2] < row["tau"]).float().mean())
        row["inference_seconds"] = probs["seconds"]
        row["processing_seconds"] = (
            row["bn_recalibration_seconds"] + row["heldout_prediction_seconds"]
            + row["threshold_selection_seconds"] + row["inference_seconds"])
        row["additional_processing_vs_A_seconds"] = row["processing_seconds"] - rows[0]["processing_seconds"]
        print(json.dumps({k: v for k, v in row.items() if k != "proxy_candidates"}), flush=True)
    assert checkpoints == {path: file_hash(path) for path in checkpoints}
    assert domain_hashes == [state_hash(net) for net in domain.all_nets()]
    assert settings == a.OBJECT_SETTINGS and original_code_hash == file_hash(ROOT / "A4codes.py")
    for subset in originals:
        assert [state_hash(net) for net in originals[subset].nets] == [
            audit["source_state_hash"] for audit in recalibrated[subset]["audits"]]
        changed = models["B"][subset]
        original = originals[subset]
        assert torch.equal(changed.mean, original.mean) and torch.equal(changed.std, original.std)
        for old, new, audit in zip(original.nets, changed.nets, recalibrated[subset]["audits"]):
            assert {name: tensor_hash(p) for name, p in old.named_parameters()} == {
                name: tensor_hash(p) for name, p in new.named_parameters()}
            assert state_hash(new) == audit["recalibrated_state_hash"]
            assert {name: tensor_hash(b) for name, b in old.named_buffers()
                    if name not in audit["changed_buffers"]} == {
                name: tensor_hash(b) for name, b in new.named_buffers()
                if name not in audit["changed_buffers"]}
    historical = next(row for row in baseline["rows"] if row["n_models"] == 7
                      and row["anti_weight"] == .3 and row["calibration"] == "legacy")
    report = {
        "rows": rows, "settings": settings, "seed": a.RANDOM_SEED,
        "domain_settings": a.DOMAIN_SETTINGS, "calibration_policy": list(a.GATE_FPR_BUDGETS),
        "split_indices": baseline["split_indices"], "training_data_signature": signature,
        "evaluation_data_signature": eval_signature, "source_checkpoints": checkpoints,
        "recalibration": {subset: {k: v for k, v in artifact.items() if k != "model"}
                          for subset, artifact in recalibrated.items()},
        "method": "One clean-input pass; BN-only train mode; dropout eval; cumulative balanced-batch averaging",
        "batch_size": args.batch_size, "historical_production_baseline": historical,
        "temporary_fitting_scope": "Matches production: in fitting partition, all out images during original anti-loss",
        "temporary_out_holdout_independent": False,
        "bn_recalibration_uses_out_images": False, "bn_recalibration_uses_eval_images": False,
        "original_checkpoint_files_unchanged": True, "domain_state_unchanged": True,
        "production_configuration_changed": False, "new_cnn_fits": 0,
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "numpy": np.__version__, "device": str(device)},
        "cache_events": events, "cache_directory": str(directory),
        "wall_seconds": time.perf_counter() - started,
    }
    destination = output / f"{args.result_name}.json"
    record_run(args.result_name, report, output, source_file=destination)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    write_csv(output / f"{args.result_name}.csv",
              [{k: v for k, v in row.items() if k != "proxy_candidates"} for row in rows])
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()

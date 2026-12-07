"""Select domain epochs using training holdouts; evaluate only the frozen choice."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import inspect
import json
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from anti_weight_sweep import least_likely_accuracy
from bn_recalibration import file_hash, state_hash
from domain_ensemble_count import TRAINING
from experiment_heterogeneous_objects import accuracy, write_csv
from experiment_tracking import record_run
from frequency_features import BANDS, FeatureMemo, move_model
from sweep_conservative_budgets import cached, dataset_signature, digest, source_signature

EPOCHS = (5, 10, 15, 20, 25, 30)


def checkpoint_key(row):
    return row["selection_utility"], row["heldout_roc_auc"], row["epoch"]


def select_epoch(rows):
    return max(rows, key=checkpoint_key)["epoch"]


def capture_trajectory(inputs, labels, indices, device, seed, *, training=None, save_epochs=EPOCHS):
    """Observe the unchanged trainer after optimizer/scheduler steps, without RNG use."""
    settings = dict(TRAINING if training is None else training)
    if not save_epochs or any(ep < 1 or ep > settings["epochs"] for ep in save_epochs):
        raise ValueError("Snapshots must be within the unchanged training schedule")
    steps = max(1, (len(indices)+settings["batch_size"]-1)//settings["batch_size"])
    constructor, scheduler_class = a.SmallCNN, torch.optim.lr_scheduler.CosineAnnealingLR
    captured, snapshots, elapsed, calls = {}, {}, {}, [0]
    started = time.perf_counter()

    def make_net(*args, **kwargs):
        net = constructor(*args, **kwargs)
        captured["net"] = net
        return net

    def make_scheduler(*args, **kwargs):
        scheduler = scheduler_class(*args, **kwargs)
        step = scheduler.step

        def observe(*args, **kwargs):
            result = step(*args, **kwargs)
            calls[0] += 1
            if calls[0] % steps == 0:
                epoch = calls[0]//steps
                if epoch in save_epochs:
                    snapshots[epoch] = {key: value.detach().cpu().clone()
                                        for key, value in captured["net"].state_dict().items()}
                    elapsed[epoch] = time.perf_counter()-started
            return result

        scheduler.step = observe
        return scheduler

    with patch.object(a, "SmallCNN", side_effect=make_net), \
         patch.object(torch.optim.lr_scheduler, "CosineAnnealingLR", side_effect=make_scheduler):
        final = a._train_one_domain_net(
            inputs, labels, indices, device, seed=seed, pool_size=2, **settings)
    assert calls[0] == settings["epochs"]*steps
    assert set(snapshots) == set(save_epochs)
    if settings["epochs"] in save_epochs:
        assert all(torch.equal(value.cpu(), snapshots[settings["epochs"]][key])
                   for key, value in final.state_dict().items())
    return {"seed": seed, "snapshots": snapshots, "elapsed_at_epoch": elapsed,
            "fit_seconds": time.perf_counter()-started, "steps_per_epoch": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-name", default="domain_checkpoints")
    args = parser.parse_args()
    started = time.perf_counter()
    output = ROOT / "results/combined"
    production_hash = file_hash(ROOT / "A4codes.py")
    study = json.loads((output / "domain_low_fpr_pooling.json").read_text())
    objects = json.loads((output / "spatial_pooling_2x2_followup.json").read_text())
    adopted = json.loads((output / "domain_pooling_adopted_replay.json").read_text())
    reference = next(row for row in study["rows"] if row["configuration"] == "C")
    object_reference = next(row for row in objects["rows"] if row["configuration"] == "pool-2-7")
    assert a.DOMAIN_SETTINGS == adopted["domain_settings"] == {"size": 64, "resize_mode": "pad", "pool_size": 2}
    assert json.loads(json.dumps(a.OBJECT_SETTINGS)) == adopted["object_settings"]
    assert study["runtime"] == {
        "python": platform.python_version(), "torch": torch.__version__, "device": str(a.get_device())}
    signature = digest([dataset_signature(ROOT / "data" / f"{kind}-domain-train") for kind in ("in", "out")])
    assert signature == study["training_data_signature"] == objects["training_data_signature"]
    assert all(file_hash(p) == sha for p, sha in adopted["source_checkpoints"].items())
    split = tuple(torch.tensor(v) for v in objects["split_indices"])
    tr, va, otr, ova = split
    x, y, names = a.load_labelled_folder(ROOT / "data/in-domain-train", 64, "pad")
    out = a.load_unlabelled_folder(ROOT / "data/out-domain-train", 64, "pad")
    assert all(torch.equal(left, right) for left, right in zip(split, a.calibration_split(y, len(out))))
    previous_dir = Path(study["cache_directory"])
    previous = load(previous_dir / "C-calibrated.pt")
    baseline = previous["model"]
    mean, std = a.channel_stats(torch.cat([x[tr], out[otr]]))
    assert torch.equal(mean, baseline.mean) and torch.equal(std.clamp_min(1e-6), baseline.std)
    prediction_key = source_signature(["predict_proba", "_predict_views", "_center_crop_resize"])
    object_directory = Path(objects["cache_directory"])
    held = [load(object_directory / f"{digest([(2, s, 'temporary'), prediction_key])}-training.pt")
            for s in range(42, 49)]
    object_val = {kind: torch.stack([p[kind] for p in held]).mean(0) for kind in ("in", "out")}
    source = source_signature([
        "_train_one_domain_net", "SmallCNN", "_conv_block", "normalize", "train_domain_adaptive",
        "domain_separation_metrics", "auto_select_fpr_budget_domain", "calibrate_domain_gate",
        "auto_select_fpr_budget", "calibrate_threshold", "_make_sklearn_domain_model",
        "extract_domain_features", "extract_cnn_embed_features", "extract_color_features",
        "extract_hog_features", "extract_lbp_features", "_sklearn_outness_scores",
        "predict_domain_score", "_score_cnn_domain", "_score_sklearn_domain",
    ])
    common = [signature, objects["split_indices"], a.DOMAIN_SETTINGS, TRAINING, EPOCHS,
              inspect.getsource(capture_trajectory), source, study["runtime"]]
    directory = output / ".cache/domain-checkpoints" / digest([
        common, a.OBJECT_SETTINGS, a.GATE_FPR_BUDGETS, inspect.getsource(checkpoint_key)])
    trajectory_dir = output / ".cache/domain-checkpoint-trajectories" / digest(common)
    protocol = {
        "save_epochs": EPOCHS, "seeds": [42, 43, 44],
        "training": {**TRAINING, "pool_size": 2}, "schedule_horizon_epochs": 30,
        "object_settings": a.OBJECT_SETTINGS, "domain_settings": a.DOMAIN_SETTINGS,
        "selection": "Mean held-out TPR at 1/2/3/5% FPR minus "
                     "0.5*max(0,fitting_AUC-heldout_AUC-0.03), after unchanged adaptive "
                     "candidate selection/fusion/calibration; ties: held-out AUC, later epoch.",
        "evaluation": "Only training-selected epoch and matched 30-epoch control. "
                      "Archived production control also retained if rerun weights differ.",
        "production_changes": False, "threshold_budgets": a.GATE_FPR_BUDGETS,
        "training_data_signature": signature, "split_indices": objects["split_indices"],
        "production_sha256": production_hash,
    }
    (output / f"{args.result_name}_protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    events, trajectories = [], []
    device = a.get_device()
    inputs = a.normalize(torch.cat([x, out]), mean, std).to(device)
    labels = torch.cat([torch.zeros(len(x), dtype=torch.long),
                        torch.ones(len(out), dtype=torch.long)]).to(device)
    indices = torch.cat([tr, otr+len(x)]).to(device)
    for seed in range(42, 45):
        trajectories.append(cached(
            trajectory_dir / f"{seed}-trajectory.pt",
            lambda seed=seed: capture_trajectory(inputs, labels, indices, device, seed), events))
    matches = [
        all(torch.equal(value.cpu(), trajectory["snapshots"][30][key])
            for key, value in net.state_dict().items())
        for net, trajectory in zip(baseline.all_nets(), trajectories)]
    print(f"30-epoch archived weight matches: {matches}", flush=True)
    hand = FeatureMemo(directory / "hand-features", events)
    prepared, training_rows = {}, []
    for epoch in EPOCHS:
        def prepare(epoch=epoch):
            begin = time.perf_counter()
            embed = FeatureMemo(directory / f"embeddings-{epoch}", events)
            with ExitStack() as stack:
                for name in ("extract_color_features", "extract_hog_features", "extract_lbp_features"):
                    stack.enter_context(patch.object(a, name, hand.wrap(name, getattr(a, name))))
                stack.enter_context(patch.object(
                    a, "extract_cnn_embed_features",
                    embed.wrap("extract_cnn_embed_features", a.extract_cnn_embed_features)))
                if epoch == 30 and all(matches):
                    model = move_model(deepcopy(baseline), device)
                    candidate_seconds = 0.
                    reused = True
                else:
                    nets = [a.SmallCNN(2, width=32, num_blocks=3, dropout=.3, pool_size=2)
                            for _ in trajectories]
                    for net, trajectory in zip(nets, trajectories):
                        net.load_state_dict(trajectory["snapshots"][epoch], strict=True)
                    backbone = replace(baseline, net=nets[0], ensemble_nets=tuple(nets[1:]))
                    before = time.perf_counter()
                    with patch.object(a, "_train_one_domain_net", side_effect=AssertionError("duplicate CNN fit")):
                        model = a.train_domain_adaptive(
                            x, out, **a.DOMAIN_SETTINGS, split_indices=split, seed=42,
                            reuse_backbone=move_model(backbone, device))
                    candidate_seconds = time.perf_counter()-before
                    reused = False
                model = a.calibrate_domain_gate(
                    model, x, out, object_val["in"], y[va], object_val["out"],
                    in_train_idx=tr, in_val_idx=va, out_val_idx=ova)
                si, so = a.predict_domain_score(model, x[va]), a.predict_domain_score(model, out[ova])
                fitting = a.domain_separation_metrics(
                    a.predict_domain_score(model, x[tr]), a.predict_domain_score(model, out[otr]))["roc_auc"]
                metrics = a.domain_separation_metrics(si, so, fpr_targets=BANDS)
                gap = max(0., fitting-metrics["roc_auc"])
                utility = sum(metrics[f"tpr_at_fpr_{k}"] for k in (1, 2, 3, 5))/4 - .5*max(0., gap-.03)
                return {
                    "model": move_model(model, "cpu"),
                    "row": {
                        "epoch": epoch, "candidate": model.candidate_name, "fuse_cnn": model.fuse_cnn,
                        "fitting_roc_auc": fitting, "heldout_roc_auc": metrics["roc_auc"],
                        "auc_gap": gap, "selection_utility": utility,
                        **{f"heldout_tpr_at_fpr_{k}": metrics[f"tpr_at_fpr_{k}"] for k in (1, 2, 3, 5)},
                        "tau": model.threshold, "selected_fpr_budget": model.selected_max_fpr,
                        "heldout_actual_fpr": float((si >= model.threshold).float().mean()),
                        "heldout_fnr": float((so < model.threshold).float().mean()),
                        "cnn_training_prefix_seconds": sum(t["elapsed_at_epoch"][epoch] for t in trajectories),
                        "candidate_seconds": candidate_seconds,
                        "selection_and_calibration_seconds": time.perf_counter()-begin,
                        "reused_archived_domain_heads": reused,
                    }}
        prepared[epoch] = cached(directory / f"{epoch}-calibrated.pt", prepare, events)
        training_rows.append(prepared[epoch]["row"])
        print("TRAINING ONLY " + json.dumps(prepared[epoch]["row"]), flush=True)
    selected_epoch = select_epoch(training_rows)
    frozen = {"selected_epoch": selected_epoch, "evaluated_epochs": sorted({selected_epoch, 30}),
              "archived_weights_match": matches, "training_rows": training_rows,
              "criterion": protocol["selection"], "chosen_without_new_evaluation": True}
    (output / f"{args.result_name}_selection.json").write_text(json.dumps(frozen, indent=2)+"\n")
    print(f"FROZEN selected epoch: {selected_epoch}; evaluation follows", flush=True)
    eval_key = digest([dataset_signature(ROOT / "data" / f"{kind}-domain-eval") for kind in ("in", "out")])
    assert eval_key == study["evaluation_data_signature"] == objects["evaluation_data_signature"]
    old_domain_dir = next(Path(p).parent for p in objects["source_checkpoints"]
                          if Path(p).name == "domain-for-inference.pt")
    evaluation = load(old_domain_dir / f"eval-predictions-{eval_key}.pt")
    object_eval = [load(object_directory / f"{digest([(2, s), prediction_key, eval_key])}-evaluation.pt")
                   for s in range(42, 49)]
    probabilities = {kind: torch.stack([p[kind] for p in object_eval]).mean(0) for kind in ("in", "out")}
    images = {}
    for kind in ("in", "out"):
        image, label, folders = a.load_labelled_folder(ROOT / "data" / f"{kind}-domain-eval", 64, "pad")
        mapped = torch.tensor([names.index(folders[i]) for i in label])
        assert torch.equal(mapped, evaluation[f"{kind}_labels"])
        images[kind] = image
    rows = []
    for epoch in frozen["evaluated_epochs"]:
        model = move_model(prepared[epoch]["model"], device)

        def predict(epoch=epoch, model=model):
            if epoch == 30 and all(matches):
                old = load(previous_dir / f"C-eval-{eval_key}.pt")
                return {**old, "reused_archived_predictions": True}
            before = time.perf_counter()
            scores = {kind: a.predict_domain_score(model, image) for kind, image in images.items()}
            return {**scores, "seconds": time.perf_counter()-before, "reused_archived_predictions": False}

        prediction = cached(directory / f"{epoch}-eval-{eval_key}.pt", predict, events)
        row = {
            "configuration": f"epoch-{epoch}", "epoch": epoch, "training_selected": epoch == selected_epoch,
            **prepared[epoch]["row"], "domain_inference_seconds": prediction["seconds"],
            "training_seconds": object_reference["temporary_fit_seconds"] + object_reference["object_fit_seconds"]
                                + sum(t["fit_seconds"] for t in trajectories)
                                + sum(r["selection_and_calibration_seconds"] for r in training_rows),
        }
        for kind in ("in", "out"):
            label = evaluation[f"{kind}_labels"]
            row[f"object_only_{kind}_accuracy"] = accuracy(probabilities[kind], label)
            row[f"{kind}_accuracy"] = least_likely_accuracy(
                probabilities[kind], label, prediction[kind], model.threshold)
        row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
        row["fpr"] = float((prediction["in"] >= model.threshold).float().mean())
        row["fnr"] = float((prediction["out"] < model.threshold).float().mean())
        rows.append(row)
        move_model(model, "cpu")
        print("EVALUATION " + json.dumps(row), flush=True)
    if all(matches):
        control = next(row for row in rows if row["epoch"] == 30)
        for key in ("tau", "selected_fpr_budget", "in_accuracy", "out_accuracy", "assignment_score", "fpr", "fnr"):
            assert control[key] == reference[key], f"Archived control mismatch: {key}"
    assert file_hash(ROOT / "A4codes.py") == production_hash
    assert all(file_hash(p) == sha for p, sha in adopted["source_checkpoints"].items())
    replay_verified = False
    prior_path = output / "domain_checkpoints.json"
    if prior_path.exists():
        prior = json.loads(prior_path.read_text())
        assert rows == prior["rows"] and training_rows == prior["training_rows"]
        assert frozen == prior["selection"]
        replay_verified = True
    report = {
        "rows": rows, "training_rows": training_rows, "selection": frozen, "protocol": protocol,
        "archived_production_reference": reference, "archived_weights_match": matches,
        "source_checkpoint_hashes_unchanged": True, "production_changed": False, "new_object_fits": 0,
        "exact_cached_replay_verified": replay_verified,
        "new_domain_fits": sum(not e["hit"] and e["path"].endswith("-trajectory.pt") for e in events),
        "domain_trajectory_fit_seconds": sum(t["fit_seconds"] for t in trajectories),
        "object_settings": a.OBJECT_SETTINGS, "domain_settings": a.DOMAIN_SETTINGS,
        "training_data_signature": signature, "evaluation_data_signature": eval_key,
        "cache_events": events, "cache_directory": str(directory), "trajectory_directory": str(trajectory_dir),
        "trajectory_checkpoint_audit": [
            {"seed": trajectory["seed"], "path": str(trajectory_dir / f"{trajectory['seed']}-trajectory.pt"),
             "sha256": file_hash(trajectory_dir / f"{trajectory['seed']}-trajectory.pt"),
             "saved_epochs": sorted(trajectory["snapshots"]), "final_matches_archived": matched}
            for trajectory, matched in zip(trajectories, matches)],
        "runtime": study["runtime"], "seed": 42, "wall_seconds": time.perf_counter()-started,
        "notes": "All snapshots are prefixes of the SAME 30-epoch cosine schedule, not independent "
                 "shorter cosine fits. No validation forward passes occur during training. "
                 "Projected full pipeline includes every checkpoint-selection stage, not just selected-prefix "
                 "training. Mixed historical/local MPS timings, not Colab measurements. Existing object "
                 "out-holdout anti-loss exposure unchanged.",
    }
    destination = output / f"{args.result_name}.json"
    record_run("domain_checkpoints", report, output, source_file=destination)
    destination.write_text(json.dumps(report, indent=2)+"\n")
    write_csv(output / f"{args.result_name}.csv", rows)
    write_csv(output / f"{args.result_name}_training.csv", training_rows)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


if __name__ == "__main__":
    main()

"""Verify public learn/inference using audited existing training checkpoints."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from bn_recalibration import file_hash, state_hash
from domain_ensemble_count import TRAINING
from experiment_tracking import record_run
from sweep_conservative_budgets import dataset_signature, digest


def main():
    started = time.perf_counter()
    output = ROOT / "results/combined"
    objects = json.loads((output / "spatial_pooling_2x2_followup.json").read_text())
    domain = json.loads((output / "domain_low_fpr_pooling.json").read_text())
    reference = next(row for row in domain["rows"] if row["configuration"] == "C")
    assert json.loads(json.dumps(a.OBJECT_SETTINGS)) == {**objects["settings"], "arch": "small_pool2"}
    assert a.DOMAIN_SETTINGS == {"size": 64, "resize_mode": "pad", "pool_size": 2}
    for partition, key in (("train", "training_data_signature"), ("eval", "evaluation_data_signature")):
        assert digest([dataset_signature(ROOT / "data" / f"{kind}-domain-{partition}")
                       for kind in ("in", "out")]) == objects[key] == domain[key]
    checkpoints = {row["path"]: row["sha256"]
                   for row in objects["followup_checkpoint_audit"] + domain["new_domain_checkpoint_audit"]}
    assert all(file_hash(path) == expected for path, expected in checkpoints.items())
    ensembles = {}
    for subset in ("temporary", "full"):
        members = [torch.load(row["path"], map_location="cpu", weights_only=False)["model"]
                   for row in sorted(objects["followup_checkpoint_audit"], key=lambda row: row["seed"])
                   if row["subset"] == subset]
        first = members[0]
        assert len(members) == 7
        assert all(member.class_names == first.class_names and torch.equal(member.mean, first.mean)
                   and torch.equal(member.std, first.std) for member in members)
        ensembles[subset] = a.ObjectClassifier(
            [member.nets[0] for member in members], first.mean, first.std,
            first.size, first.resize_mode, first.class_names, first.tta, first.tta_crop_scale)
    nets = [torch.load(row["path"], map_location="cpu", weights_only=False)["net"]
            for row in sorted(domain["new_domain_checkpoint_audit"], key=lambda row: row["seed"])]
    modules = [net for clf in ensembles.values() for net in clf.nets] + nets
    states = [state_hash(net) for net in modules]
    split = tuple(torch.tensor(v) for v in objects["split_indices"])
    tr, _, otr, _ = split
    dx, _, _ = a.load_labelled_folder(ROOT / "data/in-domain-train", 64, "pad")
    do = a.load_unlabelled_folder(ROOT / "data/out-domain-train", 64, "pad")
    mean, std = a.channel_stats(torch.cat([dx[tr], do[otr]]))
    expected_inputs = a.normalize(torch.cat([dx, do]), mean, std)
    expected_indices = torch.cat([tr, otr + len(dx)])
    object_calls, domain_calls = [], []

    def reuse_objects(images, labels, names, **kwargs):
        subset = ("temporary", "full")[len(object_calls)]
        clf = ensembles[subset]
        object_calls.append(subset)
        assert {k: v for k, v in kwargs.items() if k not in ("seed", "out_images")} == a.OBJECT_SETTINGS
        assert kwargs["seed"] == 42 and len(kwargs["out_images"]) == 526
        assert len(images) == (546 if subset == "temporary" else 683)
        assert len(labels) == len(images) and names == clf.class_names
        stats = a.channel_stats(images)
        assert torch.equal(stats[0], clf.mean) and torch.equal(stats[1], clf.std)
        for net in clf.nets:
            assert net.head[0].output_size == 2
            net.to(a.get_device()).eval()
        return clf

    def reuse_domain(inputs, labels, indices, device, **kwargs):
        index = len(domain_calls)
        assert kwargs == {**TRAINING, "seed": 42 + index, "pool_size": 2}
        assert torch.equal(inputs.cpu(), expected_inputs)
        assert torch.equal(indices.cpu(), expected_indices)
        assert torch.equal(labels.cpu(), torch.cat([
            torch.zeros(len(dx), dtype=torch.long), torch.ones(len(do), dtype=torch.long)]))
        domain_calls.append(kwargs)
        assert nets[index].head[-1].in_features == 512
        return nets[index].to(device).eval()

    with patch.object(a, "train_object_classifier", side_effect=reuse_objects), \
         patch.object(a, "_train_one_domain_net", side_effect=reuse_domain):
        model = a.learn(str(ROOT / "data/in-domain-train"), str(ROOT / "data/out-domain-train"))
    assert object_calls == ["temporary", "full"] and len(domain_calls) == 3
    assert model.dom.candidate_name == reference["candidate"] and not model.dom.fuse_cnn
    assert model.dom.threshold == reference["tau"]
    assert model.dom.selected_max_fpr == reference["selected_fpr_budget"]
    assert len(model.dom.all_nets()) == 3
    row = {
        "configuration": "adopted-domain-pool-2-public-api-cached-fits", "n_models": 7,
        "tau": model.dom.threshold, "selected_fpr_budget": model.dom.selected_max_fpr,
        "training_seconds": 0., "new_cnn_fits": 0,
    }
    original_predict, captured = a.predict_proba, []

    def capture(*args, **kwargs):
        probabilities = original_predict(*args, **kwargs)
        captured.append(probabilities)
        return probabilities

    evaluation_path = next(Path(p).parent for p in objects["source_checkpoints"]
                           if Path(p).name == "domain-for-inference.pt")
    evaluation = torch.load(evaluation_path / f"eval-predictions-{objects['evaluation_data_signature']}.pt",
                            map_location="cpu", weights_only=False)
    for kind in ("in", "out"):
        with patch.object(a, "predict_proba", side_effect=capture):
            row[f"{kind}_accuracy"] = a.compute_accuracy(str(ROOT / "data" / f"{kind}-domain-eval"), model)
        row[f"object_only_{kind}_accuracy"] = float(
            (captured[-1].argmax(1) == evaluation[f"{kind}_labels"]).float().mean())
        assert row[f"{kind}_accuracy"] == reference[f"{kind}_accuracy"]
        assert row[f"object_only_{kind}_accuracy"] == reference[f"object_only_{kind}_accuracy"]
        assert model.dom.threshold == reference["tau"]
    row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
    assert row["assignment_score"] == reference["assignment_score"]
    assert states == [state_hash(net) for net in modules]
    assert all(file_hash(path) == expected for path, expected in checkpoints.items())
    report = {
        "rows": [row], "object_settings": a.OBJECT_SETTINGS, "domain_settings": a.DOMAIN_SETTINGS,
        "verification": "Public learn, actual adaptive candidate head fitting/selection, actual "
                        "refine_domain_gate and compute_accuracy. Only CNN fitting calls replaced "
                        "by audited compatible checkpoints; not a new from-scratch or Colab benchmark.",
        "checkpoint_hashes_unchanged": True, "all_parameter_and_bn_states_unchanged": True,
        "threshold_recalibrated_inside_learn_only": True, "production_adopted": True,
        "domain_fit_calls": domain_calls, "source_checkpoints": checkpoints,
        "seed": 42, "wall_seconds": time.perf_counter() - started,
    }
    destination = output / "domain_pooling_adopted_replay.json"
    record_run("domain_pooling_adopted_replay", report, output, source_file=destination)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

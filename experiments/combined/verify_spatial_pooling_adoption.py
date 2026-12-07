"""Replay public learn/compute_accuracy with verified cached training results."""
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
from experiment_tracking import record_run
from sweep_conservative_budgets import dataset_signature, digest


def main():
    started = time.perf_counter()
    output = ROOT / "results/combined"
    study = json.loads((output / "spatial_pooling_2x2_followup.json").read_text())
    reference = next(row for row in study["rows"] if row["configuration"] == "pool-2-7")
    assert json.loads(json.dumps(a.OBJECT_SETTINGS)) == {**study["settings"], "arch": "small_pool2"}
    for partition, key in (("train", "training_data_signature"), ("eval", "evaluation_data_signature")):
        assert digest([dataset_signature(ROOT / "data" / f"{kind}-domain-{partition}")
                       for kind in ("in", "out")]) == study[key]
    checkpoints = {row["path"]: row["sha256"] for row in study["followup_checkpoint_audit"]}
    domain_path = next(path for path in study["source_checkpoints"]
                       if Path(path).name == "domain-for-inference.pt")
    checkpoints[domain_path] = study["source_checkpoints"][domain_path]
    assert all(file_hash(path) == expected for path, expected in checkpoints.items())
    ensembles = {}
    for subset in ("temporary", "full"):
        members = [torch.load(row["path"], map_location="cpu", weights_only=False)["model"]
                   for row in sorted(study["followup_checkpoint_audit"], key=lambda row: row["seed"])
                   if row["subset"] == subset]
        first = members[0]
        assert len(members) == 7
        assert all(member.class_names == first.class_names
                   and torch.equal(member.mean, first.mean)
                   and torch.equal(member.std, first.std) for member in members)
        ensembles[subset] = a.ObjectClassifier(
            [member.nets[0] for member in members], first.mean, first.std,
            first.size, first.resize_mode, first.class_names, first.tta, first.tta_crop_scale)
    domain = torch.load(domain_path, map_location="cpu", weights_only=False)
    original_states = [state_hash(net) for clf in ensembles.values() for net in clf.nets]
    original_domain_states = [state_hash(net) for net in domain.all_nets()]
    for net in domain.all_nets():
        net.to(a.get_device()).eval()
    scopes = []

    def reuse_fit(images, labels, names, **kwargs):
        subset = ("temporary", "full")[len(scopes)]
        clf = ensembles[subset]
        scopes.append(subset)
        assert {k: v for k, v in kwargs.items() if k not in ("seed", "out_images")} == a.OBJECT_SETTINGS
        assert kwargs["seed"] == study["seed"] and len(kwargs["out_images"]) == 526
        assert len(images) == (546 if subset == "temporary" else 683)
        assert len(labels) == len(images) and names == clf.class_names
        mean, std = a.channel_stats(images)
        assert torch.equal(mean, clf.mean) and torch.equal(std, clf.std)
        for net in clf.nets:
            assert net.head[0].output_size == 2
            net.to(a.get_device()).eval()
        return clf

    with patch.object(a, "train_object_classifier", side_effect=reuse_fit), \
         patch.object(a, "train_domain_adaptive", return_value=domain):
        model = a.learn(str(ROOT / "data/in-domain-train"), str(ROOT / "data/out-domain-train"))
    assert scopes == ["temporary", "full"]
    assert model.dom.threshold == reference["tau"]
    assert model.dom.selected_max_fpr == reference["selected_fpr_budget"]
    evaluation = torch.load(
        Path(domain_path).parent / f"eval-predictions-{study['evaluation_data_signature']}.pt",
        map_location="cpu", weights_only=False)
    row = {
        "configuration": "adopted-pool-2-7-public-api-cached-fits", "n_models": 7,
        "tau": model.dom.threshold, "selected_fpr_budget": model.dom.selected_max_fpr,
        "training_seconds": 0., "new_cnn_fits": 0,
    }
    predict = a.predict_proba
    captured = []

    def capture(*args, **kwargs):
        probabilities = predict(*args, **kwargs)
        captured.append(probabilities)
        return probabilities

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
    assert original_states == [state_hash(net) for clf in ensembles.values() for net in clf.nets]
    assert original_domain_states == [state_hash(net) for net in domain.all_nets()]
    assert all(file_hash(path) == expected for path, expected in checkpoints.items())
    report = {
        "rows": [row], "settings": a.OBJECT_SETTINGS,
        "verification": "Public learn orchestration/refinement and compute_accuracy; "
                        "training calls replaced only by verified compatible cached fits. "
                        "Not a fresh 40-epoch retraining or Colab benchmark.",
        "checkpoint_hashes_unchanged": True, "all_parameter_and_bn_states_unchanged": True,
        "threshold_recalibrated_inside_learn_only": True, "production_adopted": True,
        "seed": study["seed"], "wall_seconds": time.perf_counter() - started,
    }
    destination = output / "spatial_pooling_adopted_replay.json"
    record_run("spatial_pooling_adopted_replay", report, output, source_file=destination)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

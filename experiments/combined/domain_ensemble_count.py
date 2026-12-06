"""Controlled 3/5/7 domain-CNN comparison; no object training or adoption."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from domain_resolution import object_signature
from experiment_heterogeneous_objects import accuracy, write_csv
from experiment_tracking import record_run
from frequency_features import BANDS, FeatureMemo, move_model
from sweep_conservative_budgets import (
    cached, dataset_signature, digest, gated_accuracy, source_signature,
)

COUNTS = (3, 5, 7)
TRAINING = dict(width=32, num_blocks=3, dropout=.3, epochs=30,
                batch_size=32, lr=1e-3, weight_decay=1e-4)


def nested_backbone(baseline, extra_nets, count):
    """Keep the original seed ordering and share each additional trained member."""
    original = list(baseline.all_nets())
    if len(original) != 3 or count not in COUNTS or len(extra_nets) < count - 3:
        raise ValueError("Expected three original nets and enough nested extra members")
    nets = original + list(extra_nets[:count - 3])
    return replace(baseline, net=nets[0], ensemble_nets=tuple(nets[1:]),
                   candidate_rows=list(baseline.candidate_rows),
                   selection_metrics=dict(baseline.selection_metrics))


def fit_extra_member(baseline, images_in, images_out, split, seed):
    """Only supplied fitting indices participate in gradients/statistics."""
    device = a.get_device()
    tr, _, otr, _ = split
    inputs = a.normalize(torch.cat([images_in, images_out]), baseline.mean, baseline.std).to(device)
    labels = torch.cat([torch.zeros(len(images_in), dtype=torch.long),
                        torch.ones(len(images_out), dtype=torch.long)]).to(device)
    indices = torch.cat([tr, otr + len(images_in)]).to(device)
    start = time.perf_counter()
    net = a._train_one_domain_net(inputs, labels, indices, device, seed=seed, **TRAINING)
    return {"net": net.cpu(), "seed": seed, "fit_seconds": time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--result-name", default="domain_ensemble_count")
    args = parser.parse_args()
    start = time.perf_counter()
    output = ROOT / "results/combined"
    train_signature = digest([
        dataset_signature(args.data_root / "in-domain-train"),
        dataset_signature(args.data_root / "out-domain-train")])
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
    original = torch.load(backbone_path, map_location="cpu", weights_only=False)
    assert original.candidate_name == "cnn_ensemble_proba" and len(original.all_nets()) == 3
    assert len(original.candidate_rows) == 8 and not original.fuse_cnn
    split = tuple(torch.tensor(v, dtype=torch.long) for v in snapshot["split_indices"])
    tr, va, otr, ova = split
    images_in, labels, names = a.load_labelled_folder(args.data_root / "in-domain-train", 64, "pad")
    images_out = a.load_unlabelled_folder(args.data_root / "out-domain-train", 64, "pad")
    assert all(torch.equal(x, y) for x, y in zip(split, a.calibration_split(labels, len(images_out))))
    assert names == training["class_names"] and torch.equal(labels[va], training["labels"])
    mean, std = a.channel_stats(torch.cat([images_in[tr], images_out[otr]]))
    assert torch.allclose(mean, original.mean, atol=1e-7, rtol=0)
    assert torch.allclose(std.clamp_min(1e-6), original.std, atol=1e-7, rtol=0)
    held_objects = [torch.load(path, map_location="cpu", weights_only=False)
                    for path in snapshot["temporary_paths"]]
    obj_in = torch.stack([p["in"] for p in held_objects]).mean(0)
    obj_out = torch.stack([p["out"] for p in held_objects]).mean(0)
    common = [
        train_signature, snapshot["split_indices"], a.RANDOM_SEED, TRAINING,
        hashlib.sha256(backbone_path.read_bytes()).hexdigest(),
        source_signature(["_train_one_domain_net", "SmallCNN", "_conv_block", "normalize",
                          "channel_stats", "_load_image", "_resize", "_to_tensor"]),
        inspect.getsource(fit_extra_member),
        torch.__version__, str(a.get_device()),
    ]
    member_directory = output / ".cache/domain-count-members" / digest(common)
    source = source_signature([
        "train_domain_adaptive", "_make_sklearn_domain_model", "extract_domain_features",
        "extract_cnn_embed_features", "extract_color_features", "extract_hog_features",
        "extract_lbp_features", "domain_separation_metrics", "calibrate_domain_gate",
        "auto_select_fpr_budget", "auto_select_fpr_budget_domain", "calibrate_threshold",
        "_score_sklearn_domain", "_score_cnn_domain", "predict_domain_score",
    ])
    directory = output / ".cache/domain-ensemble-count" / digest([
        common, source, hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        a.FPR_BUDGETS, a.GATE_FPR_BUDGETS, a.OBJECT_SETTINGS])
    events, prepared, extras, members = [], {}, [], []
    hand_memo = FeatureMemo(directory / "hand-features", events)
    original_embed = a.extract_cnn_embed_features
    with ExitStack() as stack:
        for name in ("extract_color_features", "extract_hog_features", "extract_lbp_features"):
            stack.enter_context(patch.object(a, name, hand_memo.wrap(name, getattr(a, name))))
        for count in COUNTS:
            while len(extras) < count - 3:
                seed = a.RANDOM_SEED + 3 + len(extras)
                print(f"Preparing new domain member seed={seed}", flush=True)
                member = cached(
                    member_directory / f"member-{seed}.pt",
                    lambda seed=seed: fit_extra_member(original, images_in, images_out, split, seed),
                    events)
                assert member["seed"] == seed
                extras.append(member["net"])
                members.append({k: v for k, v in member.items() if k != "net"})
            embed_memo = FeatureMemo(directory / f"embeddings-{count}", events)
            with patch.object(a, "extract_cnn_embed_features",
                              embed_memo.wrap("extract_cnn_embed_features", original_embed)):
                def fit(count=count):
                    start_fit = time.perf_counter()
                    backbone = nested_backbone(original, extras, count)
                    if count == 3:
                        model = move_model(backbone, a.get_device())
                    else:
                        # Every count competes using the same original eight
                        # candidates. CNN embedding heads must be refitted as
                        # the mean embedding changes with the committee size.
                        with patch.object(a, "_train_one_domain_net",
                                          side_effect=AssertionError("duplicate CNN training")):
                            model = a.train_domain_adaptive(
                                images_in, images_out, **a.DOMAIN_SETTINGS,
                                seed=a.RANDOM_SEED, split_indices=split,
                                ensemble_seeds=tuple(range(a.RANDOM_SEED, a.RANDOM_SEED + count)),
                                reuse_backbone=backbone)
                    selection_seconds = time.perf_counter() - start_fit
                    assert len(model.candidate_rows) == 8
                    assert not any("error" in row for row in model.candidate_rows)
                    start_calibration = time.perf_counter()
                    model = a.calibrate_domain_gate(
                        model, images_in, images_out, obj_in, labels[va], obj_out,
                        in_train_idx=tr, in_val_idx=va, out_val_idx=ova)
                    si = a.predict_domain_score(model, images_in[va])
                    so = a.predict_domain_score(model, images_out[ova])
                    tsi = a.predict_domain_score(model, images_in[tr])
                    tso = a.predict_domain_score(model, images_out[otr])
                    metrics = a.domain_separation_metrics(si, so, fpr_targets=BANDS)
                    fitting_auc = a.domain_separation_metrics(tsi, tso)["roc_auc"]
                    if count == 3:
                        assert torch.allclose(si, training["scores_in"], atol=1e-6)
                        assert torch.allclose(so, training["scores_out"], atol=1e-6)
                    return {
                        "model": move_model(model, "cpu"), "scores_in": si, "scores_out": so,
                        "metrics": metrics, "fitting_roc_auc": fitting_auc,
                        "fit_to_holdout_auc_gap": fitting_auc - metrics["roc_auc"],
                        "selection_seconds": selection_seconds,
                        "calibration_seconds": time.perf_counter() - start_calibration,
                        "thresholds": {str(b): a.calibrate_threshold(si, b) for b in BANDS},
                    }
                prepared[count] = cached(directory / f"{count}-trained.pt", fit, events)
                model = prepared[count]["model"]
                print(f"FROZEN {count} domain CNNs: {model.candidate_name}, "
                      f"tau={model.threshold}, budget={model.selected_max_fpr}", flush=True)

        # All count-specific models and tau are frozen before evaluation is read.
        eval_key = digest([
            dataset_signature(args.data_root / "in-domain-eval"),
            dataset_signature(args.data_root / "out-domain-eval")])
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
        loading_seconds = time.perf_counter() - t
        objects_fit = (snapshot["reference_metrics"]["object_fit_seconds"]
                       + snapshot["reference_metrics"]["temporary_fit_seconds"])
        rows, candidates = [], []
        for count, data in prepared.items():
            model = move_model(data["model"], a.get_device())
            def evaluate():
                t = time.perf_counter()
                scores = {kind: a.predict_domain_score(model, images)
                          for kind, images in eval_images.items()}
                return {**scores, "seconds": time.perf_counter() - t}
            predicted = cached(directory / f"{count}-eval-{eval_key}.pt", evaluate, events)
            additional_fit = sum(m["fit_seconds"] for m in members[:count - 3])
            selection_cost = 0. if count == 3 else data["selection_seconds"]
            projected_domain = training["domain_fit_seconds"] + additional_fit + selection_cost
            row = {
                "configuration": f"domain-{count}-cnn", "domain_cnn_count": count,
                "retained_cnn_count": len(model.all_nets()), "candidate": model.candidate_name,
                "tau": model.threshold, "selected_fpr_budget": model.selected_max_fpr,
                "gating_disabled": model.gating_disabled, "additional_cnn_fit_seconds": additional_fit,
                "selection_refit_seconds": selection_cost, "domain_fit_seconds": projected_domain,
                "training_seconds": objects_fit + projected_domain,
                "calibration_seconds": data["calibration_seconds"],
                "domain_inference_seconds": predicted["seconds"], "eval_loading_seconds": loading_seconds,
                "fitting_roc_auc": data["fitting_roc_auc"],
                "fit_to_holdout_auc_gap": data["fit_to_holdout_auc_gap"],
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
            row["eval_roc_auc"] = a.domain_separation_metrics(
                predicted["in"], predicted["out"], fpr_targets=BANDS)["roc_auc"]
            for budget, tau in data["thresholds"].items():
                pct = round(float(budget) * 100)
                row[f"eval_tpr_at_train_fpr_{pct}"] = float((predicted["out"] >= tau).float().mean())
                row[f"eval_fpr_at_train_fpr_{pct}"] = float((predicted["in"] >= tau).float().mean())
            candidates.extend({"domain_cnn_count": count, **item} for item in model.candidate_rows)
            rows.append(row)
            print(json.dumps(row), flush=True)
            move_model(model, "cpu")
    for key in ("in_accuracy", "out_accuracy", "assignment_score", "tau", "selected_fpr_budget"):
        assert rows[0][key] == snapshot["reference_metrics"][key], f"Baseline changed: {key}"
    report = {
        "rows": rows, "candidate_rows": candidates, "members": members,
        "object_settings": snapshot["object_settings"], "domain_settings": dict(a.DOMAIN_SETTINGS),
        "domain_training_settings": TRAINING, "split_indices": snapshot["split_indices"],
        "training_data_signature": train_signature, "evaluation_data_signature": eval_key,
        "seed": a.RANDOM_SEED, "source_signature": source,
        "cache_directory": str(directory), "member_cache_directory": str(member_directory),
        "backbone_checkpoint": str(backbone_path), "cache_events": events,
        "new_object_fit_seconds": 0., "new_object_inference_seconds": 0.,
        "new_domain_members_trained": sum(not e["hit"] and e["path"].startswith("member-") for e in events),
        "wall_seconds": time.perf_counter() - start, "production_configuration_changed": False,
        "runtime_note": "Conservative projected fit = historical objects/baseline domain + extra CNNs + "
                        "replacement selector. Includes superseded baseline selector cost; local MPS, not Colab.",
    }
    path = output / f"{args.result_name}.json"
    record_run(args.result_name, report, output, source_file=path)
    path.write_text(json.dumps(report, indent=2) + "\n")
    write_csv(output / f"{args.result_name}.csv", rows)
    write_csv(output / f"{args.result_name}_candidates.csv", candidates)
    print(f"Saved {path}; research wall {report['wall_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

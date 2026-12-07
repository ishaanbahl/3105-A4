"""Isolated selector x pooling comparison on the adopted object ensemble."""
from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from functools import partial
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
from bn_recalibration import file_hash, state_hash
from domain_ensemble_count import TRAINING
from experiment_heterogeneous_objects import accuracy, write_csv
from experiment_tracking import record_run
from frequency_features import BANDS, FeatureMemo, move_model
from sweep_conservative_budgets import cached, dataset_signature, digest, source_signature

CONFIGURATIONS = {"A": (1, "native"), "B": (1, "low_fpr"),
                  "C": (2, "native"), "D": (2, "low_fpr")}


def low_fpr_key(candidate):
    row, metrics = candidate["selection_row"], candidate["metrics"]
    penalty = .5 * max(0., row["auc_gap"] - .03)
    return (sum(metrics[f"tpr_at_fpr_{k}"] for k in (1, 2, 3, 5)) / 4 - penalty,
            metrics["roc_auc"], -row["auc_gap"])


def select_candidate(bundle, selector):
    if selector == "native":
        return next(c for c in bundle["candidates"]
                    if c["model"].candidate_name == bundle["native_name"])
    if selector != "low_fpr":
        raise ValueError(selector)
    return max(bundle["candidates"], key=low_fpr_key)


def fit_pool2_member(backbone, images_in, images_out, split, seed):
    tr, _, otr, _ = split
    device = a.get_device()
    inputs = a.normalize(torch.cat([images_in, images_out]), backbone.mean, backbone.std).to(device)
    labels = torch.cat([torch.zeros(len(images_in), dtype=torch.long),
                        torch.ones(len(images_out), dtype=torch.long)]).to(device)
    indices = torch.cat([tr, otr + len(images_in)]).to(device)
    start = time.perf_counter()
    with patch.object(a, "SmallCNN", partial(a.SmallCNN, pool_size=2)):
        net = a._train_one_domain_net(inputs, labels, indices, device, seed=seed, **TRAINING)
    return {"net": net.cpu(), "seed": seed, "pool_size": 2,
            "fit_seconds": time.perf_counter() - start}


def configure_candidate(candidate, all_rows):
    model = deepcopy(candidate["model"])
    model.candidate_rows = deepcopy(all_rows)
    row = candidate["selection_row"]
    model.selection_metrics = {key: float(value) for key, value in row.items()
                               if isinstance(value, (int, float))}
    weak = row["roc_auc"] < a.MIN_DOMAIN_AUC and row["tpr_at_fpr_5"] < a.MIN_TPR_AT_5FPR
    if weak:
        tau, budget = float("inf"), 0.
    else:
        tau, budget, _ = a.auto_select_fpr_budget_domain(
            candidate["scores_in"], candidate["scores_out"], budgets=a.FPR_BUDGETS)
    model.threshold, model.selected_max_fpr = tau, budget
    model.gating_disabled = weak or budget <= 0
    model.selection_metrics["gating_disabled"] = float(model.gating_disabled)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--result-name", default="domain_low_fpr_pooling")
    args = parser.parse_args()
    started = time.perf_counter()
    output = ROOT / "results/combined"
    prior_path = output / "domain_low_fpr_pooling.json"
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
    code_hash = file_hash(ROOT / "A4codes.py")
    study = json.loads((output / "spatial_pooling_2x2_followup.json").read_text())
    reference = next(row for row in study["rows"] if row["configuration"] == "pool-2-7")
    assert json.loads(json.dumps(a.OBJECT_SETTINGS)) == {**study["settings"], "arch": "small_pool2"}
    assert a.DOMAIN_SETTINGS == {"size": 64, "resize_mode": "pad"}
    assert study["runtime"] == {
        "python": platform.python_version(), "torch": torch.__version__, "device": str(a.get_device())}
    signature = digest([dataset_signature(args.data_root / f"{kind}-domain-train")
                        for kind in ("in", "out")])
    assert signature == study["training_data_signature"]
    source_files = {row["path"]: row["sha256"] for row in study["followup_checkpoint_audit"]}
    domain_path = next(Path(p) for p in study["source_checkpoints"]
                       if Path(p).name == "domain-for-inference.pt")
    source_files[str(domain_path)] = study["source_checkpoints"][str(domain_path)]
    assert all(file_hash(p) == expected for p, expected in source_files.items())
    original = torch.load(domain_path, map_location="cpu", weights_only=False)
    original_states = [state_hash(net) for net in original.all_nets()]
    assert original.candidate_name == "cnn_ensemble_proba" and not original.fuse_cnn
    assert len(original.all_nets()) == 3 and len(original.candidate_rows) == 8
    train_cache = torch.load(domain_path.parent / "training-predictions.pt",
                             map_location="cpu", weights_only=False)
    split = tuple(torch.tensor(v, dtype=torch.long) for v in study["split_indices"])
    tr, va, otr, ova = split
    x, y, names = a.load_labelled_folder(args.data_root / "in-domain-train", 64, "pad")
    out = a.load_unlabelled_folder(args.data_root / "out-domain-train", 64, "pad")
    assert all(torch.equal(one, two) for one, two in zip(split, a.calibration_split(y, len(out))))
    assert names == train_cache["class_names"] and torch.equal(y[va], train_cache["labels"])
    mean, std = a.channel_stats(torch.cat([x[tr], out[otr]]))
    assert torch.equal(mean, original.mean) and torch.equal(std.clamp_min(1e-6), original.std)
    prediction_key = source_signature(["predict_proba", "_predict_views", "_center_crop_resize"])
    object_directory = Path(study["cache_directory"])
    held = [torch.load(object_directory / f"{digest([(2, seed, 'temporary'), prediction_key])}-training.pt",
                       map_location="cpu", weights_only=False) for seed in range(42, 49)]
    obj_in = torch.stack([p["in"] for p in held]).mean(0)
    obj_out = torch.stack([p["out"] for p in held]).mean(0)
    source = source_signature([
        "SmallCNN", "_train_one_domain_net", "train_domain_adaptive", "_conv_block",
        "extract_color_features", "extract_hog_features", "extract_lbp_features",
        "extract_cnn_embed_features", "_make_sklearn_domain_model", "domain_separation_metrics",
        "calibrate_domain_gate", "auto_select_fpr_budget", "auto_select_fpr_budget_domain",
        "calibrate_threshold", "predict_domain_score", "_score_cnn_domain", "_score_sklearn_domain",
    ])
    common = [signature, study["split_indices"], source, TRAINING,
              source_files[str(domain_path)], torch.__version__, str(a.get_device())]
    directory = output / ".cache/domain-low-fpr-pooling" / digest([
        common, inspect.getsource(low_fpr_key), inspect.getsource(configure_candidate),
        a.OBJECT_SETTINGS, a.GATE_FPR_BUDGETS])
    member_directory = output / ".cache/domain-pool2-members" / digest([
        common, inspect.getsource(fit_pool2_member)])
    protocol = {
        "configurations": CONFIGURATIONS,
        "low_fpr_selection": "Mean TPR at 1/2/3/5% FPR minus unchanged 0.5*max(0,AUCgap-0.03); "
                             "ties: AUC, smaller gap, original order",
        "production_settings": a.OBJECT_SETTINGS, "domain_training": TRAINING,
        "split_indices": study["split_indices"], "training_data_signature": signature,
        "fixed_before_new_evaluation": True, "production_changes": False,
    }
    (output / f"{args.result_name}_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    events, bundles, prepared, members, parameter_counts = [], {}, {}, [], {}
    previous_features = json.loads((output / "frequency_features.json").read_text())
    functions = ("extract_color_features", "extract_hog_features", "extract_lbp_features",
                 "extract_cnn_embed_features", "normalize", "_images_to_nhwc_uint8")
    old_tree = ast.parse(subprocess.check_output(
        ["git", "show", "62875e5:A4codes.py"], cwd=ROOT, text=True))
    old_nodes = {node.name: node for node in old_tree.body if isinstance(node, ast.FunctionDef)}
    same_extractors = all(ast.dump(ast.parse(inspect.getsource(getattr(a, name))).body[0]) ==
                          ast.dump(old_nodes[name]) for name in functions)
    reuse_features = (same_extractors and previous_features["training_data_signature"] == signature
                      and previous_features["split_indices"] == study["split_indices"]
                      and previous_features["backbone_checkpoint"] == str(domain_path))
    hand_path = (Path(previous_features["cache_directory"]) / "features"
                 if reuse_features else directory / "features-pool1")
    hand = FeatureMemo(hand_path, events)
    for pool in (1, 2):
        nets = list(original.all_nets())
        if pool == 2:
            nets = []
            for seed in range(42, 45):
                artifact = cached(member_directory / f"{seed}-model.pt",
                                  lambda seed=seed: fit_pool2_member(original, x, out, split, seed), events)
                assert artifact["seed"] == seed and artifact["pool_size"] == 2
                nets.append(artifact["net"])
                members.append({key: value for key, value in artifact.items() if key != "net"})
        parameter_counts[pool] = {
            "head_feature_dimension": nets[0].head[-1].in_features,
            "head_parameters_per_cnn": sum(p.numel() for p in nets[0].head.parameters()),
            "total_parameters_per_cnn": sum(p.numel() for p in nets[0].parameters()),
            "handcrafted_cnn_embedding_dimension": 128,
        }
        backbone = replace(original, net=nets[0], ensemble_nets=tuple(nets[1:]))
        embed = hand if pool == 1 else FeatureMemo(directory / "embeddings-pool2", events)

        def fit_candidates(backbone=backbone, embed=embed):
            begin = time.perf_counter()
            captured = []
            domain_class = a.DomainClassifier

            def capture(*args, **kwargs):
                model = domain_class(*args, **kwargs)
                captured.append(model)
                return model

            with ExitStack() as stack:
                for name in ("extract_color_features", "extract_hog_features", "extract_lbp_features"):
                    stack.enter_context(patch.object(a, name, hand.wrap(name, getattr(a, name))))
                stack.enter_context(patch.object(
                    a, "extract_cnn_embed_features", embed.wrap("extract_cnn_embed_features", a.extract_cnn_embed_features)))
                with patch.object(a, "DomainClassifier", side_effect=capture), \
                     patch.object(a, "_train_one_domain_net", side_effect=AssertionError("duplicate CNN fit")):
                    best = a.train_domain_adaptive(
                        x, out, **a.DOMAIN_SETTINGS, seed=42, split_indices=split,
                        reuse_backbone=move_model(backbone, a.get_device()))
                assert len(captured) == 8 and not any("error" in row for row in best.candidate_rows)
                by_name = {row["candidate"]: row for row in best.candidate_rows}
                candidates = []
                for model in captured:
                    si, so = a.predict_domain_score(model, x[va]), a.predict_domain_score(model, out[ova])
                    candidates.append({
                        "model": model, "selection_row": by_name[model.candidate_name],
                        "metrics": a.domain_separation_metrics(si, so, fpr_targets=BANDS),
                        "scores_in": si, "scores_out": so})
                for model in captured:
                    move_model(model, "cpu")
            return {"candidates": candidates, "native_name": best.candidate_name,
                    "seconds": time.perf_counter() - begin, "rows": best.candidate_rows}

        bundles[pool] = cached(directory / f"{pool}-candidates.pt", fit_candidates, events)
        bundle = bundles[pool]
        for configuration, (wanted_pool, selector) in CONFIGURATIONS.items():
            if wanted_pool != pool:
                continue

            def prepare(selector=selector):
                begin = time.perf_counter()
                selected = select_candidate(bundle, selector)
                model = move_model(configure_candidate(selected, bundle["rows"]), a.get_device())
                model = a.calibrate_domain_gate(
                    model, x, out, obj_in, y[va], obj_out,
                    in_train_idx=tr, in_val_idx=va, out_val_idx=ova)
                si, so = a.predict_domain_score(model, x[va]), a.predict_domain_score(model, out[ova])
                fitting = a.domain_separation_metrics(
                    a.predict_domain_score(model, x[tr]), a.predict_domain_score(model, out[otr]))["roc_auc"]
                metrics = a.domain_separation_metrics(si, so, fpr_targets=BANDS)
                _, _, candidates = a.auto_select_fpr_budget(
                    si, so, obj_in, y[va], obj_out, budgets=a.GATE_FPR_BUDGETS)
                return {"model": move_model(model, "cpu"), "metrics": metrics,
                        "fitting_roc_auc": fitting, "auc_gap": fitting - metrics["roc_auc"],
                        "raw_selected": selected["model"].candidate_name,
                        "low_fpr_key": low_fpr_key(selected), "proxy_candidates": candidates,
                        "calibration_seconds": time.perf_counter() - begin}

            prepared[configuration] = cached(directory / f"{configuration}-calibrated.pt", prepare, events)
            model = prepared[configuration]["model"]
            print(f"FROZEN {configuration}: pool={pool}, selector={selector}, "
                  f"{model.candidate_name}, tau={model.threshold}, budget={model.selected_max_fpr}", flush=True)
    frozen = {key: {k: v for k, v in data.items() if k != "model"} |
              {"candidate": data["model"].candidate_name, "tau": data["model"].threshold,
               "budget": data["model"].selected_max_fpr} for key, data in prepared.items()}
    (output / f"{args.result_name}_frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    eval_key = digest([dataset_signature(args.data_root / f"{kind}-domain-eval") for kind in ("in", "out")])
    assert eval_key == study["evaluation_data_signature"]
    evaluation = torch.load(domain_path.parent / f"eval-predictions-{eval_key}.pt",
                            map_location="cpu", weights_only=False)
    object_eval = [torch.load(object_directory /
                             f"{digest([(2, seed), prediction_key, eval_key])}-evaluation.pt",
                             map_location="cpu", weights_only=False) for seed in range(42, 49)]
    probs = {kind: torch.stack([p[kind] for p in object_eval]).mean(0) for kind in ("in", "out")}
    eval_images = {}
    for kind in ("in", "out"):
        images, labels, folders = a.load_labelled_folder(args.data_root / f"{kind}-domain-eval", 64, "pad")
        mapped = torch.tensor([{name: i for i, name in enumerate(names)}.get(folders[i], -1) for i in labels])
        assert torch.equal(mapped, evaluation[f"{kind}_labels"])
        eval_images[kind] = images
    rows = []
    for configuration, data in prepared.items():
        pool, selector = CONFIGURATIONS[configuration]
        model = move_model(data["model"], a.get_device())

        def predict():
            begin = time.perf_counter()
            result = {kind: a.predict_domain_score(model, images) for kind, images in eval_images.items()}
            return {**result, "seconds": time.perf_counter() - begin}

        predicted = cached(directory / f"{configuration}-eval-{eval_key}.pt", predict, events)
        domain_seconds = (train_cache["domain_fit_seconds"]
                          if pool == 1 else sum(m["fit_seconds"] for m in members) + bundles[pool]["seconds"])
        row = {
            "configuration": configuration, "domain_pool_size": pool, "selector": selector,
            "candidate": model.candidate_name, "raw_selected": data["raw_selected"],
            "low_fpr_primary": data["low_fpr_key"][0],
            "tau": model.threshold, "selected_fpr_budget": model.selected_max_fpr,
            "gating_disabled": model.gating_disabled, "fitting_roc_auc": data["fitting_roc_auc"],
            "fit_to_holdout_auc_gap": data["auc_gap"], "domain_fit_seconds": domain_seconds,
            "training_seconds": reference["temporary_fit_seconds"] + reference["object_fit_seconds"] + domain_seconds,
            "calibration_seconds": data["calibration_seconds"], "domain_inference_seconds": predicted["seconds"],
            **parameter_counts[pool],
            **{f"heldout_{k}": data["metrics"][k] for k in
               ("roc_auc", "tpr_at_fpr_1", "tpr_at_fpr_2", "tpr_at_fpr_3", "tpr_at_fpr_5")},
        }
        for kind in ("in", "out"):
            labels = evaluation[f"{kind}_labels"]
            row[f"object_only_{kind}_accuracy"] = accuracy(probs[kind], labels)
            row[f"{kind}_accuracy"] = least_likely_accuracy(probs[kind], labels, predicted[kind], model.threshold)
        row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
        row["fpr"] = float((predicted["in"] >= model.threshold).float().mean())
        row["fnr"] = float((predicted["out"] < model.threshold).float().mean())
        rows.append(row)
        print(json.dumps(row), flush=True)
        move_model(model, "cpu")
    for key in ("in_accuracy", "out_accuracy", "assignment_score", "tau", "selected_fpr_budget", "fpr", "fnr"):
        assert rows[0][key] == reference[key], f"Baseline changed: {key}"
    assert original_states == [state_hash(net) for net in original.all_nets()]
    assert all(file_hash(p) == expected for p, expected in source_files.items())
    assert file_hash(ROOT / "A4codes.py") == code_hash
    replay_verified = False
    if prior:
        stable_metrics = (
            "in_accuracy", "out_accuracy", "assignment_score", "tau", "selected_fpr_budget",
            "fpr", "fnr", "heldout_roc_auc", "heldout_tpr_at_fpr_1", "heldout_tpr_at_fpr_2",
            "heldout_tpr_at_fpr_3", "heldout_tpr_at_fpr_5", "fitting_roc_auc",
            "candidate", "raw_selected", "object_only_in_accuracy", "object_only_out_accuracy")
        previous_rows = {row["configuration"]: row for row in prior["rows"]}
        assert all(row[key] == previous_rows[row["configuration"]][key]
                   for row in rows for key in stable_metrics)
        replay_verified = True
    audit = [{"pool_size": pool, **c["selection_row"], "low_fpr_primary": low_fpr_key(c)[0],
              "tpr_at_fpr_3": c["metrics"]["tpr_at_fpr_3"]}
             for pool, bundle in bundles.items() for c in bundle["candidates"]]
    report = {
        "rows": rows, "candidate_rows": audit, "frozen": frozen, "protocol": protocol,
        "members": members, "object_settings": a.OBJECT_SETTINGS, "seed": 42,
        "new_object_fits": 0, "source_files_unchanged": True, "domain_state_unchanged": True,
        "source_files": source_files, "production_configuration_changed": False,
        "new_domain_fits": sum(not e["hit"] and e["path"].endswith("-model.pt") for e in events),
        "feature_cache_reused": reuse_features,
        "training_data_signature": signature, "evaluation_data_signature": eval_key,
        "cache_events": events, "cache_directory": str(directory),
        "exact_replay_verified": replay_verified,
        "member_cache_directory": str(member_directory),
        "new_domain_checkpoint_audit": [
            {"path": str(member_directory / f"{seed}-model.pt"),
             "sha256": file_hash(member_directory / f"{seed}-model.pt"), "seed": seed}
            for seed in range(42, 45)],
        "wall_seconds": time.perf_counter() - started,
        "runtime": study["runtime"],
        "notes": "Original caches retain winner only, so lightweight heads are refitted once "
                 "without baseline CNN retraining. Object out-holdout anti-loss exposure unchanged. "
                 "Domain fitting excludes both calibration holdouts. Projected training runtimes "
                 "combine historical object fits and domain fitting/selection timings on local MPS; "
                 "not measurements of a complete fresh Colab run. Selector B needs no extra fits "
                 "relative to A; both rank the same eight fitted candidates.",
    }
    if prior:
        report["first_run"] = prior.get("first_run", {
            "wall_seconds": prior["wall_seconds"], "new_domain_fits": prior["new_domain_fits"],
            "new_object_fits": prior["new_object_fits"],
            "new_domain_cnn_fit_seconds": sum(member["fit_seconds"] for member in prior["members"]),
        })
    destination = output / f"{args.result_name}.json"
    record_run(args.result_name, report, output, source_file=destination)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    write_csv(output / f"{args.result_name}.csv", rows)
    write_csv(output / f"{args.result_name}_candidates.csv", audit)
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()

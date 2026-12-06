"""Controlled equal-weight object ensembles; final learn() is not modified."""
from __future__ import annotations

import argparse
import csv
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from experiment_tracking import record_run
from sweep_conservative_budgets import (
    cache_context, cached, dataset_signature, digest, gated_accuracy,
    source_signature,
)


def specifications(homogeneous_count=None):
    """Predeclared members, not selected from evaluation correctness."""
    if homogeneous_count is not None:
        if homogeneous_count <= 5:
            raise ValueError("The larger homogeneous ensemble must have more than five members")
        configs = {f"base{s}": {"seed": s} for s in range(42, 42 + homogeneous_count)}
        return configs, {
            "A": [f"base{s}" for s in range(42, 47)],
            f"N{homogeneous_count}": list(configs),
        }
    configs = {f"base{s}": {"seed": s} for s in range(42, 47)}
    configs.update({
        "sgd43": {"seed": 43, "optimizer": "sgd", "lr": .05,
                  "weight_decay": 5e-4, "epochs": 80},
        "crop44": {"seed": 44, "augment": ("flip", "crop"), "crop_scale": (.8, 1.)},
        "smooth45": {"seed": 45, "label_smoothing": 0.},
        "drop46": {"seed": 46, "dropout": .5},
        "narrow43": {"seed": 43, "width": 16},
        "wide44": {"seed": 44, "width": 48},
        "shallow45": {"seed": 45, "num_blocks": 3},
        "resnet46": {"seed": 46, "arch": "resnet"},
    })
    ensembles = {
        "A": [f"base{s}" for s in range(42, 47)],
        "B": ["base42", "sgd43", "crop44", "smooth45", "drop46"],
        "C": ["base42", "narrow43", "wide44", "shallow45", "resnet46"],
        "D": ["base42", "sgd43", "crop44", "shallow45", "resnet46"],
    }
    return configs, ensembles


def accuracy(probs, labels):
    return float((probs.argmax(-1) == labels).float().mean())


def diversity(probs, labels, members):
    """Pairwise, oracle/rescue, and leave-one-out diagnostics; no fitting."""
    predictions = probs.argmax(-1)
    correct = predictions == labels[None, :]
    errors = (~correct).double().numpy()
    full_correct = probs.mean(0).argmax(-1) == labels
    pair_rows, member_rows = [], []
    for i, first in enumerate(members):
        for j in range(i + 1, len(members)):
            ei, ej = errors[i], errors[j]
            correlation = (
                float(np.corrcoef(ei, ej)[0, 1])
                if ei.std() > 0 and ej.std() > 0 else None
            )
            pair_rows.append({
                "first": first, "second": members[j],
                "agreement": float((predictions[i] == predictions[j]).float().mean()),
                "error_correlation": correlation,
            })
        other = [j for j in range(len(members)) if j != i]
        without = probs[other].mean(0).argmax(-1) == labels
        member_rows.append({
            "member": first, "accuracy": float(correct[i].float().mean()),
            "unique_rescues": int((correct[i] & ~correct[other].any(0)).sum()),
            "correct_when_another_wrong": int((correct[i] & ~correct[other].all(0)).sum()),
            "accuracy_without_member": float(without.float().mean()),
            "adding_member_accuracy_delta": float(full_correct.float().mean() - without.float().mean()),
            "adding_member_corrected": int((full_correct & ~without).sum()),
            "adding_member_harmed": int((~full_correct & without).sum()),
        })
    correlations = [row["error_correlation"] for row in pair_rows if row["error_correlation"] is not None]
    return {
        "ensemble_accuracy": float(full_correct.float().mean()),
        "oracle_accuracy": float(correct.any(0).float().mean()),
        "mean_agreement": float(np.mean([row["agreement"] for row in pair_rows])),
        "mean_error_correlation": float(np.mean(correlations)) if correlations else None,
    }, pair_rows, member_rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def member_cache_directory(context, settings, split):
    """Shared checkpoint/prediction namespace; independent of ensemble mixing."""
    member_source = source_signature([
        "SmallCNN", "_conv_block", "SmallResNet", "_ResidualBlock",
        "_train_one_net", "train_object_classifier", "augment_batch",
        "normalize", "channel_stats", "predict_proba", "_predict_views",
    ])
    extra_key = digest([1, member_source, settings, split[0].tolist()])
    return context["model_dir"] / "heterogeneous" / extra_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--result-name", default="heterogeneous_objects")
    parser.add_argument("--homogeneous-count", type=int,
                        help="Compare the baseline five against this many baseline-recipe CNNs")
    args = parser.parse_args()
    if args.homogeneous_count is not None and args.homogeneous_count <= 5:
        parser.error("--homogeneous-count must be greater than five")
    start = time.perf_counter()
    root, output = args.data_root, ROOT / "results" / "combined"
    context = cache_context(root, output)
    train_cache = context["cache_dir"] / "training-predictions.pt"
    if not train_cache.exists():
        # Identical baseline pipeline, only when its required artifacts are absent.
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("sweep_conservative_budgets.py")),
             "--data-root", str(root), "--result-name", "heterogeneous_baseline_setup"],
            check=True,
        )
    train = torch.load(train_cache, map_location="cpu", weights_only=False)
    x, y, names = a.load_labelled_folder(root / "in-domain-train", 64, "squish")
    out = a.load_unlabelled_folder(root / "out-domain-train", 64, "squish")
    split = a.calibration_split(y, len(out))
    assert all(torch.equal(first, second) for first, second in zip(split, train["split"]))
    tr, va, _, ova = split
    configs, ensembles = specifications(args.homogeneous_count)
    settings = dict(a.OBJECT_SETTINGS)
    common = {key: value for key, value in settings.items()
              if key not in ("n_models", "tta", "tta_crop_scale")}
    directory = member_cache_directory(context, settings, split)
    events, prepared = [], {}

    def member_model(member, subset):
        cfg = configs[member]
        images, labels = (x, y) if subset == "full" else (x[tr], y[tr])
        if member.startswith("base"):
            base_dir = context["model_dir"] / (
                "full" if subset == "full" else f"temporary-{digest([tr.tolist(), va.tolist()])}"
            )
            path = base_dir / f"member-{digest(common)}-{cfg['seed']}.pt"
            def fit_baseline():
                t = time.perf_counter()
                model = a.train_object_classifier(
                    images, labels, names, **common, seed=cfg["seed"], n_models=1, tta=True,
                )
                net = model.nets[0].cpu()
                return {"net": net, "fit_seconds": time.perf_counter() - t}
            artifact = cached(path, fit_baseline, events)
            mean, std = a.channel_stats(images)
            clf = a.ObjectClassifier(
                [artifact["net"]], mean, std, 64, "squish", names, True,
            )
        else:
            path = directory / f"{member}-{digest(cfg)}-{subset}.pt"
            def fit():
                options = {**common, **cfg}
                seed = options.pop("seed")
                dropout = options.pop("dropout", .3)
                depth = options.pop("num_blocks", 4)
                arch = options.get("arch", "small")
                factory = partial(
                    a.SmallResNet if arch == "resnet" else a.SmallCNN,
                    dropout=dropout, **({} if arch == "resnet" else {"num_blocks": depth}),
                )
                t = time.perf_counter()
                # Experiment-local constructor override; production defaults untouched.
                with patch.dict(a.ARCHITECTURES, {arch: factory}):
                    model = a.train_object_classifier(
                        images, labels, names, **options, seed=seed, n_models=1, tta=True,
                    )
                model.nets[0].cpu()
                return {"model": model, "fit_seconds": time.perf_counter() - t}
            artifact = cached(path, fit, events)
            clf = artifact["model"]
        clf.nets[0].to(a.get_device()).eval()
        return clf, artifact["fit_seconds"]

    # All fitting and all tau selections precede evaluation loading.
    for member in configs:
        path = directory / f"{member}-{digest(configs[member])}-calibration.pt"
        def prepare(member=member):
            full, fit_full = member_model(member, "full")
            full.nets[0].cpu()
            del full
            temporary, fit_temp = member_model(member, "temporary")
            t = time.perf_counter()
            held_in = a.predict_proba(temporary, x[va])
            held_out = a.predict_proba(temporary, out[ova])
            seconds = time.perf_counter() - t
            temporary.nets[0].cpu()
            return {"in": held_in, "out": held_out, "fit_full": fit_full,
                    "fit_temporary": fit_temp, "calibration_inference_seconds": seconds}
        prepared[member] = cached(path, prepare, events)
        print(f"Prepared {member}: {configs[member]}", flush=True)
    rows, pairs, contributions = [], [], []
    for mode, members in ensembles.items():
        pi = torch.stack([prepared[member]["in"] for member in members])
        po = torch.stack([prepared[member]["out"] for member in members])
        t = time.perf_counter()
        tau, budget, candidates = a.auto_select_fpr_budget(
            train["scores_in"], train["scores_out"], pi.mean(0), y[va], po.mean(0),
            budgets=a.GATE_FPR_BUDGETS,
        )
        if train["disabled"]:
            tau, budget = float("inf"), 0.
        cal_summary, cal_pairs, cal_members = diversity(pi, y[va], members)
        pairs += [{"configuration": mode, "split": "calibration_in", **row} for row in cal_pairs]
        contributions += [{"configuration": mode, "split": "calibration_in", **row} for row in cal_members]
        row = {
            "configuration": mode, "n_models": len(members), "members": members, "tau": tau,
            "selected_fpr_budget": budget, "proxy_candidates": candidates,
            "calibration_accuracy": accuracy(pi.mean(0), y[va]),
            "calibration_seconds": time.perf_counter() - t,
            "training_seconds": train["domain_fit_seconds"] + sum(
                prepared[member]["fit_full"] + prepared[member]["fit_temporary"] for member in members),
            "object_fit_seconds": sum(prepared[member]["fit_full"] for member in members),
            "temporary_fit_seconds": sum(prepared[member]["fit_temporary"] for member in members),
            "calibration_inference_seconds": sum(
                prepared[member]["calibration_inference_seconds"] for member in members),
            "calibration_diversity": cal_summary,
        }
        rows.append(row)
    # Thresholds are now frozen. Evaluation labels never choose membership or tau.
    eval_key = digest([
        dataset_signature(root / "in-domain-eval"), dataset_signature(root / "out-domain-eval")
    ])
    baseline_eval_path = context["cache_dir"] / f"eval-predictions-{eval_key}.pt"
    if not baseline_eval_path.exists():
        raise RuntimeError("Run sweep_conservative_budgets.py once to cache domain evaluation outputs")
    ev = torch.load(baseline_eval_path, map_location="cpu", weights_only=False)
    eval_images = {
        kind: a.load_labelled_folder(root / f"{kind}-domain-eval", 64, "squish")[0]
        for kind in ("in", "out")
    }
    def benchmark_domain():
        if train["disabled"]:
            return {"seconds": 0.}
        dom = torch.load(context["cache_dir"] / "domain-for-inference.pt",
                         map_location="cpu", weights_only=False)
        for net in dom.all_nets():
            net.to(a.get_device()).eval()
        seconds = 0.
        for kind in ("in", "out"):
            images, _, _ = a.load_labelled_folder(
                root / f"{kind}-domain-eval", dom.size, dom.resize_mode)
            t = time.perf_counter()
            scores = a.predict_domain_score(dom, images)
            seconds += time.perf_counter() - t
            assert torch.allclose(scores, ev[f"{kind}_scores"], atol=1e-6)
        for net in dom.all_nets():
            net.cpu()
        return {"seconds": seconds}
    domain_timing = cached(
        context["cache_dir"] / f"eval-domain-timing-{eval_key}.pt",
        benchmark_domain, events,
    )
    predictions, individual = {}, []
    for member in configs:
        path = directory / f"{member}-{digest(configs[member])}-eval-{eval_key}.pt"
        def predict(member=member):
            clf, _ = member_model(member, "full")
            result = {}
            for kind in ("in", "out"):
                t = time.perf_counter()
                result[kind] = a.predict_proba(clf, eval_images[kind])
                result[f"{kind}_seconds"] = time.perf_counter() - t
            clf.nets[0].cpu()
            return result
        pred = cached(path, predict, events)
        predictions[member] = pred
        individual.append({
            "member": member, "seed": configs[member]["seed"],
            "calibration_accuracy": accuracy(prepared[member]["in"], y[va]),
            "in_accuracy": accuracy(pred["in"], ev["in_labels"]),
            "out_accuracy": accuracy(pred["out"], ev["out_labels"]),
            "fit_full_seconds": prepared[member]["fit_full"],
            "fit_temporary_seconds": prepared[member]["fit_temporary"],
            "eval_inference_seconds": pred["in_seconds"] + pred["out_seconds"],
        })
    for row in rows:
        mode, members, tau = row["configuration"], row["members"], row["tau"]
        for kind in ("in", "out"):
            probs = torch.stack([predictions[member][kind] for member in members])
            labels, scores = ev[f"{kind}_labels"], ev[f"{kind}_scores"]
            row[f"object_only_{kind}_accuracy"] = accuracy(probs.mean(0), labels)
            row[f"{kind}_accuracy"] = gated_accuracy(probs.mean(0), labels, scores, tau)
            summary, pair_rows, member_rows = diversity(probs, labels, members)
            row[f"{kind}_diversity"] = summary
            pairs += [{"configuration": mode, "split": f"eval_{kind}", **item} for item in pair_rows]
            contributions += [{"configuration": mode, "split": f"eval_{kind}", **item} for item in member_rows]
        row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
        row["fpr"] = float((ev["in_scores"] >= tau).float().mean())
        row["fnr"] = float((ev["out_scores"] < tau).float().mean())
        row["object_eval_inference_seconds"] = sum(
            predictions[member]["in_seconds"] + predictions[member]["out_seconds"] for member in members)
        row["domain_eval_inference_seconds"] = domain_timing["seconds"]
        row["eval_inference_seconds"] = (
            row["object_eval_inference_seconds"] + row["domain_eval_inference_seconds"])
        print(json.dumps({key: value for key, value in row.items()
                          if key not in ("proxy_candidates", "calibration_diversity", "in_diversity", "out_diversity")}),
              flush=True)
    # Baseline identity is an explicit guard against changing the experiment.
    baseline = rows[0]
    assert torch.allclose(torch.stack([prepared[m]["in"] for m in ensembles["A"]]).mean(0),
                          train["held_in"], atol=1e-6)
    expected_tau, _, _ = a.auto_select_fpr_budget(
        train["scores_in"], train["scores_out"], train["held_in"], train["labels"],
        train["held_out"], budgets=a.GATE_FPR_BUDGETS,
    )
    if train["disabled"]:
        expected_tau = float("inf")
    expected_score = a.assignment_score(*[
        gated_accuracy(ev[f"{kind}_probs"], ev[f"{kind}_labels"], ev[f"{kind}_scores"], expected_tau)
        for kind in ("in", "out")
    ])
    assert abs(baseline["assignment_score"] - expected_score) < 1e-6, "Baseline changed; investigate before interpreting"
    report = {
        "rows": rows, "individual_models": individual, "pairwise": pairs,
        "member_contributions": contributions,
        "configurations": configs, "ensembles": ensembles, "settings": settings,
        "seed": a.RANDOM_SEED, "split_indices": [value.tolist() for value in split],
        "domain_cache_key": context["inference_key"], "calibration_budgets": a.GATE_FPR_BUDGETS,
        "training_data_signature": context["train_signature"],
        "evaluation_data_signature": eval_key, "cache_events": events,
        "wall_seconds": time.perf_counter() - start,
        "production_model_changed": False,
    }
    path = output / f"{args.result_name}.json"
    record_run(args.result_name, report, output, source_file=path)
    path.write_text(json.dumps(report, indent=2) + "\n")
    flat = [{key: value for key, value in row.items()
             if key not in ("proxy_candidates", "calibration_diversity", "in_diversity", "out_diversity")}
            for row in rows]
    write_csv(output / f"{args.result_name}.csv", flat)
    write_csv(output / f"{args.result_name}_individual.csv", individual)
    write_csv(output / f"{args.result_name}_pairs.csv", pairs)
    write_csv(output / f"{args.result_name}_contributions.csv", contributions)
    print(f"Saved {path}; wall time {report['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Cache-only test: augment seven baseline CNNs, without changing learn()."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from experiment_heterogeneous_objects import (
    ROOT, a, accuracy, member_cache_directory, specifications, write_csv,
)
from experiment_tracking import record_run
from sweep_conservative_budgets import cache_context, dataset_signature, digest, gated_accuracy


def recipes():
    configs, _ = specifications()
    configs.update({f"base{s}": {"seed": s} for s in (47, 48)})
    standard = [f"base{s}" for s in range(42, 49)]
    diverse = [member for member in configs if not member.startswith("base")]
    groups = {
        "A": (standard, [], None),
        "B": (standard, ["sgd43", "crop44", "resnet46"], None),
        "C": (standard, diverse, None),
        "D": (standard, diverse, .8),
    }
    return configs, groups


def combine(predictions, standard, diverse, standard_weight=None):
    """Same fixed probability blend for calibration and evaluation."""
    if standard_weight is None:
        return torch.stack([predictions[m] for m in standard + diverse]).mean(0)
    if not diverse or not 0 <= standard_weight <= 1:
        raise ValueError("A group-weighted blend needs two groups and a weight in [0, 1]")
    return (
        standard_weight * torch.stack([predictions[m] for m in standard]).mean(0)
        + (1 - standard_weight) * torch.stack([predictions[m] for m in diverse]).mean(0)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--result-name", default="augmented_seven")
    args = parser.parse_args()
    start = time.perf_counter()
    output = ROOT / "results" / "combined"
    context = cache_context(args.data_root, output)
    events = []

    def load(path):
        # No training/inference fallback: only reuse provenance-keyed predictions.
        if not path.exists():
            raise FileNotFoundError(f"Required cached predictions missing: {path}")
        events.append({"path": str(path.relative_to(output)), "hit": True})
        return torch.load(path, map_location="cpu", weights_only=False)

    train = load(context["cache_dir"] / "training-predictions.pt")
    directory = member_cache_directory(context, context["settings"], train["split"])
    configs, groups = recipes()
    held = {
        member: load(directory / f"{member}-{digest(config)}-calibration.pt")
        for member, config in configs.items()
    }
    rows = []
    for mode, (standard, diverse, weight) in groups.items():
        members = standard + diverse
        pi = combine({m: held[m]["in"] for m in members}, standard, diverse, weight)
        po = combine({m: held[m]["out"] for m in members}, standard, diverse, weight)
        t = time.perf_counter()
        tau, budget, candidates = a.auto_select_fpr_budget(
            train["scores_in"], train["scores_out"], pi, train["labels"], po,
            budgets=a.GATE_FPR_BUDGETS,
        )
        if train["disabled"]:
            tau, budget = float("inf"), 0.
        full_seconds = sum(held[m]["fit_full"] for m in members)
        temp_seconds = sum(held[m]["fit_temporary"] for m in members)
        rows.append({
            "configuration": mode, "n_models": len(members), "members": members,
            "standard_group_weight": weight if weight is not None else len(standard) / len(members),
            "diverse_group_weight": (1 - weight) if weight is not None else len(diverse) / len(members),
            "tau": tau, "selected_fpr_budget": budget, "proxy_candidates": candidates,
            "calibration_accuracy": accuracy(pi, train["labels"]),
            "calibration_seconds": time.perf_counter() - t,
            "object_fit_seconds": full_seconds, "temporary_fit_seconds": temp_seconds,
            "domain_fit_seconds": train["domain_fit_seconds"],
            "training_seconds": full_seconds + temp_seconds + train["domain_fit_seconds"],
        })

    # All four thresholds are frozen before loading any evaluation predictions.
    eval_key = digest([
        dataset_signature(args.data_root / "in-domain-eval"),
        dataset_signature(args.data_root / "out-domain-eval"),
    ])
    ev = load(context["cache_dir"] / f"eval-predictions-{eval_key}.pt")
    predictions = {
        member: load(directory / f"{member}-{digest(config)}-eval-{eval_key}.pt")
        for member, config in configs.items()
    }
    domain_seconds = load(
        context["cache_dir"] / f"eval-domain-timing-{eval_key}.pt")["seconds"]
    for row in rows:
        standard, diverse, weight = groups[row["configuration"]]
        for kind in ("in", "out"):
            probs = combine({m: predictions[m][kind] for m in row["members"]},
                            standard, diverse, weight)
            row[f"object_only_{kind}_accuracy"] = accuracy(probs, ev[f"{kind}_labels"])
            row[f"{kind}_accuracy"] = gated_accuracy(
                probs, ev[f"{kind}_labels"], ev[f"{kind}_scores"], row["tau"])
        row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
        row["fpr"] = float((ev["in_scores"] >= row["tau"]).float().mean())
        row["fnr"] = float((ev["out_scores"] < row["tau"]).float().mean())
        row["eval_inference_seconds"] = domain_seconds + sum(
            predictions[m]["in_seconds"] + predictions[m]["out_seconds"] for m in row["members"])
        print(json.dumps({k: v for k, v in row.items() if k != "proxy_candidates"}), flush=True)

    # Compare dynamically against the existing seven-member experiment.
    reference = json.loads((output / "homogeneous_seven.json").read_text())
    for key in ("training_data_signature", "domain_cache_key"):
        expected = context["train_signature" if key == "training_data_signature" else "inference_key"]
        assert reference[key] == expected, key
    assert reference["evaluation_data_signature"] == eval_key
    assert all(torch.equal(first, torch.tensor(second))
               for first, second in zip(train["split"], reference["split_indices"]))
    previous = reference["rows"][1]
    for key in ("in_accuracy", "out_accuracy", "assignment_score", "tau", "selected_fpr_budget"):
        assert rows[0][key] == previous[key], f"Seven-member baseline changed: {key}"

    report = {
        "rows": rows, "groups": groups, "configurations": configs,
        "settings": context["settings"], "seed": a.RANDOM_SEED,
        "calibration_budgets": a.GATE_FPR_BUDGETS,
        "split_indices": [value.tolist() for value in train["split"]],
        "training_data_signature": context["train_signature"],
        "evaluation_data_signature": eval_key, "domain_cache_key": context["inference_key"],
        "cache_events": events, "new_training_seconds": 0., "new_neural_inference_seconds": 0.,
        "wall_seconds": time.perf_counter() - start, "production_model_changed": False,
    }
    path = output / f"{args.result_name}.json"
    record_run(args.result_name, report, output, source_file=path)
    path.write_text(json.dumps(report, indent=2) + "\n")
    write_csv(output / f"{args.result_name}.csv",
              [{k: v for k, v in row.items() if k != "proxy_candidates"} for row in rows])
    print(f"Saved {path}; wall time {report['wall_seconds']:.3f}s", flush=True)


if __name__ == "__main__":
    main()

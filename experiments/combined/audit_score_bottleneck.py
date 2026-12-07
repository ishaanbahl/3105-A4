"""Read-only cached error audit; never fits, calibrates or selects a model."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from experiment_tracking import record_run
from sweep_conservative_budgets import dataset_signature, digest, source_signature


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def rate(mask):
    return float(mask.double().mean())


def score(in_accuracy, out_accuracy):
    return in_accuracy - .4 * abs(out_accuracy - .1)


def gate_details(probabilities, labels, scores, tau):
    top, bottom = probabilities.argmax(1), probabilities.argmin(1)
    flagged = scores >= tau
    before = top == labels
    after = torch.where(flagged, bottom, top) == labels
    return {
        "n": len(labels), "object_correct": int(before.sum()),
        "gated_correct": int(after.sum()), "flagged": int(flagged.sum()),
        "correct_destroyed": int((before & ~after).sum()),
        "mistakes_rescued": int((~before & after).sum()),
        "object_accuracy": rate(before), "gated_accuracy": rate(after),
        "all_least_likely_accuracy": rate(bottom == labels),
        "mean_max_probability": float(probabilities.max(1).values.double().mean()),
    }


def main():
    started = time.perf_counter()
    output = ROOT / "results/combined"
    reference = json.loads((output / "spatial_pooling.json").read_text())
    baseline = next(row for row in reference["rows"]
                    if row["pool_size"] == 1 and row["n_models"] == 7)
    assert json.loads(json.dumps(a.OBJECT_SETTINGS)) == reference["settings"]
    signatures = {
        part: digest([dataset_signature(ROOT / "data" / f"{kind}-domain-{part}")
                      for kind in ("in", "out")])
        for part in ("train", "eval")}
    assert signatures["train"] == reference["training_data_signature"]
    assert signatures["eval"] == reference["evaluation_data_signature"]
    domain_path = next(Path(p) for p in reference["source_checkpoints"]
                       if Path(p).name == "domain-for-inference.pt")
    training = load(domain_path.parent / "training-predictions.pt")
    evaluation = load(domain_path.parent / f"eval-predictions-{signatures['eval']}.pt")
    names = training["class_names"]
    prediction_key = source_signature(["predict_proba", "_predict_views", "_center_crop_resize"])
    paths = [
        Path(reference["cache_directory"]) /
        f"{digest([(1, seed), prediction_key, signatures['eval']])}-evaluation.pt"
        for seed in range(reference["seed"], reference["seed"] + 7)]
    members = [load(path) for path in paths]
    temporary_paths = [
        Path(reference["cache_directory"]) /
        f"{digest([(1, seed, 'temporary'), prediction_key])}-training.pt"
        for seed in range(reference["seed"], reference["seed"] + 7)]
    temporary = [load(path)["in"] for path in temporary_paths]
    heldout_probs = torch.stack(temporary)
    heldout_labels = training["labels"]
    heldout_correct = heldout_probs.argmax(2) == heldout_labels.unsqueeze(0)
    heldout_ensemble_correct = heldout_probs.mean(0).argmax(1) == heldout_labels
    assert abs(rate(heldout_ensemble_correct) - baseline["heldout_in_accuracy"]) < 1e-7
    probabilities = {
        kind: torch.stack([member[kind] for member in members])
        for kind in ("in", "out")}
    mean = {kind: values.mean(0) for kind, values in probabilities.items()}
    details = {}
    for kind in ("in", "out"):
        labels, scores = evaluation[f"{kind}_labels"], evaluation[f"{kind}_scores"]
        assert mean[kind].shape == (len(labels), len(names))
        assert bool(((labels >= 0) & (labels < len(names))).all())
        assert torch.allclose(mean[kind].sum(1), torch.ones(len(labels)), atol=1e-5)
        details[kind] = gate_details(mean[kind], labels, scores, baseline["tau"])
        for field in ("object_only", ""):
            actual = details[kind]["object_accuracy" if field else "gated_accuracy"]
            expected = baseline[f"{field + '_' if field else ''}{kind}_accuracy"]
            assert abs(actual - expected) < 1e-7

    labels = evaluation["in_labels"]
    preds = probabilities["in"].argmax(2)
    correct = preds == labels.unsqueeze(0)
    average_top = mean["in"].argmax(1)
    ensemble_correct = average_top == labels
    any_correct = correct.any(0)
    votes = torch.bincount(correct.sum(0), minlength=8).tolist()
    pair_rows = []
    for i in range(7):
        for j in range(i + 1, 7):
            errors = (~correct[[i, j]]).double()
            pair_rows.append({
                "seeds": [reference["seed"] + i, reference["seed"] + j],
                "prediction_agreement": rate(preds[i] == preds[j]),
                "error_correlation": float(torch.corrcoef(errors)[0, 1])})
    individual = [{
        "seed": reference["seed"] + i,
        "in_accuracy": rate(correct[i]),
        "out_accuracy": rate(probabilities["out"][i].argmax(1) == evaluation["out_labels"]),
        "sole_correct_in_images": int((correct[i] & (correct.sum(0) == 1)).sum()),
    } for i in range(7)]
    class_rows = []
    for index, name in enumerate(names):
        mask = labels == index
        if mask.any():
            class_rows.append({
                "class": name, "n": int(mask.sum()),
                "object_errors": int((mask & ~ensemble_correct).sum()),
                "object_accuracy": rate(ensemble_correct[mask]),
                "gated_accuracy": details_for_class(
                    mean["in"], labels, evaluation["in_scores"], baseline["tau"], mask)})
    class_rows.sort(key=lambda row: -row["object_errors"])
    confusion_counts = torch.bincount(
        labels * len(names) + average_top, minlength=len(names) ** 2).reshape(len(names), -1)
    confusion = sorted([
        {"actual": names[i], "predicted": names[j], "count": int(confusion_counts[i, j])}
        for i in range(len(names)) for j in range(len(names))
        if i != j and confusion_counts[i, j] > 0
    ], key=lambda row: -row["count"])

    current = score(details["in"]["gated_accuracy"], details["out"]["gated_accuracy"])
    raw_in, raw_out = details["in"]["object_accuracy"], details["out"]["object_accuracy"]
    assert abs(current - baseline["assignment_score"]) < 1e-7
    scenarios = [
        {"name": "Current deployed policy", "in_accuracy": details["in"]["gated_accuracy"],
         "out_accuracy": details["out"]["gated_accuracy"], "kind": "measured"},
        {"name": "No gate", "in_accuracy": raw_in, "out_accuracy": raw_out,
         "kind": "cached counterfactual"},
        {"name": "Remove net in-domain gate damage only", "in_accuracy": raw_in,
         "out_accuracy": details["out"]["gated_accuracy"],
         "kind": "oracle diagnostic; requires knowing domains"},
        {"name": "Out accuracy exactly 10%, current in unchanged",
         "in_accuracy": details["in"]["gated_accuracy"], "out_accuracy": .1,
         "kind": "theoretical headroom, not a deployable policy"},
        {"name": "Perfect domain labels, same least-likely rule",
         "in_accuracy": raw_in, "out_accuracy": details["out"]["all_least_likely_accuracy"],
         "kind": "oracle diagnostic; no in images gated, all out images gated"},
        {"name": "Raw in accuracy retained, out accuracy exactly 10%",
         "in_accuracy": raw_in, "out_accuracy": .1,
         "kind": "theoretical fixed-object reference, not a guaranteed attainable bound"},
    ]
    for row in scenarios:
        row["assignment_score"] = score(row["in_accuracy"], row["out_accuracy"])
        row["score_change_pp"] = 100 * (row["assignment_score"] - current)
    thresholds = []
    for candidate in baseline["proxy_candidates"]:
        tau = candidate["tau"]
        ins = gate_details(mean["in"], labels, evaluation["in_scores"], tau)
        outs = gate_details(mean["out"], evaluation["out_labels"], evaluation["out_scores"], tau)
        thresholds.append({
            "training_fpr_budget": candidate["max_fpr"], "tau": tau,
            "in_accuracy": ins["gated_accuracy"], "out_accuracy": outs["gated_accuracy"],
            "actual_fpr": ins["flagged"] / ins["n"],
            "actual_fnr": 1 - outs["flagged"] / outs["n"],
            "assignment_score": score(ins["gated_accuracy"], outs["gated_accuracy"]),
            "selected_in_production": candidate["max_fpr"] == baseline["selected_fpr_budget"],
        })
    decomposition = {
        "object_recognition_loss_pp": 100 * (1 - raw_in),
        "net_in_gate_loss_pp": 100 * (raw_in - details["in"]["gated_accuracy"]),
        "remaining_out_penalty_pp": 40 * abs(details["out"]["gated_accuracy"] - .1),
    }
    assert abs(sum(decomposition.values()) - 100 * (1 - current)) < 1e-10
    result = {
        "configuration": "cached-baseline-error-audit-no-new-fit",
        "baseline_score": current, "assignment_score": current,
        "in_accuracy": details["in"]["gated_accuracy"],
        "out_accuracy": details["out"]["gated_accuracy"],
        "fpr": details["in"]["flagged"] / details["in"]["n"],
        "fnr": 1 - details["out"]["flagged"] / details["out"]["n"],
        "training_seconds": 0., "seed": reference["seed"], "tau": baseline["tau"],
        "selected_fpr_budget": baseline["selected_fpr_budget"],
        "domain_details": details, "score_loss_decomposition": decomposition,
        "scenarios": scenarios, "training_fixed_threshold_diagnostics": thresholds,
        "object_diagnostics": {
            "individual_models": individual, "pairwise": pair_rows,
            "mean_prediction_agreement": sum(r["prediction_agreement"] for r in pair_rows) / 21,
            "mean_error_correlation": sum(r["error_correlation"] for r in pair_rows) / 21,
            "correct_member_count_histogram": votes,
            "all_seven_wrong_images": votes[0],
            "any_member_correct_accuracy": rate(any_correct),
            "ensemble_wrong_but_some_member_correct": int((~ensemble_correct & any_correct).sum()),
            "ensemble_correct_while_all_member_argmax_wrong": int((ensemble_correct & ~any_correct).sum()),
            "top_k_accuracy": {
                str(k): rate((mean["in"].topk(k, dim=1).indices == labels[:, None]).any(1))
                for k in (1, 2, 3, 5)},
            "per_class": class_rows, "largest_confusions": confusion[:15],
        },
        "training_holdout_diagnostics": {
            "n": len(heldout_labels),
            "temporary_fitting_accuracy": baseline["fitting_in_accuracy"],
            "heldout_accuracy": rate(heldout_ensemble_correct),
            "any_member_correct_accuracy": rate(heldout_correct.any(0)),
            "all_seven_wrong_images": int((~heldout_correct.any(0)).sum()),
            "ensemble_wrong_but_some_member_correct": int(
                (~heldout_ensemble_correct & heldout_correct.any(0)).sum()),
        },
        "provenance": {
            "baseline": "spatial_pooling.json: pool-1-7", "evaluation_data_signature": signatures["eval"],
            "training_data_signature": signatures["train"],
            "prediction_paths": [str(path) for path in paths],
            "temporary_prediction_paths": [str(path) for path in temporary_paths],
            "domain_evaluation_predictions": str(
                domain_path.parent / f"eval-predictions-{signatures['eval']}.pt"),
            "new_training": False, "thresholds_recalibrated": False,
            "production_changed": False,
            "limitation": "Evaluation-label diagnosis only; not training data or an adaptive selector. "
                          "Single previously reused evaluation set; oracle scenarios are not promised gains. "
                          "Preserves existing production out-holdout anti-loss exposure.",
        },
        "wall_seconds": time.perf_counter() - started,
    }
    destination = output / "score_bottleneck_audit.json"
    record_run("score_bottleneck_audit", result, output, source_file=destination)
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("provenance", "object_diagnostics")}, indent=2))
    print(json.dumps({key: value for key, value in result["object_diagnostics"].items()
                      if key not in ("pairwise",)}, indent=2))
    print(f"Saved {destination}")


def details_for_class(probabilities, labels, scores, tau, mask):
    prediction = torch.where(scores >= tau, probabilities.argmin(1), probabilities.argmax(1))
    return rate((prediction == labels)[mask])


if __name__ == "__main__":
    main()

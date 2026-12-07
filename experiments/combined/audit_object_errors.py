"""Cached pre-gate object-error diagnosis; no fitting or adaptive changes."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from audit_domain_errors import wilson
from audit_score_bottleneck import gate_details
from bn_recalibration import file_hash
from experiment_tracking import record_run
from sweep_conservative_budgets import dataset_signature, digest, source_signature

FEATURES = ("brightness", "contrast", "saturation", "edge_energy", "laplacian_variance",
            "aspect_distortion", "original_short_side")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def summarize_objects(probabilities, labels, names):
    """Input shape: members x images x classes, already including unchanged TTA."""
    mean = probabilities.mean(0)
    prediction = mean.argmax(1)
    members = probabilities.argmax(2)
    correct = prediction == labels
    member_correct = members == labels[None]
    votes = torch.nn.functional.one_hot(members, len(names)).sum(0)
    order = mean.argsort(dim=1, descending=True, stable=True)
    rank = (order == labels[:, None]).long().argmax(1)+1
    confusion = torch.bincount(labels*len(names)+prediction,
                               minlength=len(names)**2).reshape(len(names), len(names))
    classes = []
    for i, name in enumerate(names):
        mask = labels == i
        if not mask.any():
            continue
        n, errors = int(mask.sum()), int((mask & ~correct).sum())
        classes.append({"class_name": name, "n": n, "errors": errors,
                        "accuracy": float(correct[mask].double().mean()),
                        "error_rate_wilson_95": wilson(errors, n)})
    confusions = sorted(
        [{"actual": names[i], "predicted": names[j], "count": int(confusion[i, j])}
         for i in range(len(names)) for j in range(len(names))
         if i != j and confusion[i, j]], key=lambda r: (-r["count"], r["actual"], r["predicted"]))
    pairwise = []
    for i in range(len(probabilities)):
        for j in range(i+1, len(probabilities)):
            errors = (~member_correct[[i, j]]).double()
            correlation = float(torch.corrcoef(errors)[0, 1]) if errors.std(1).gt(0).all() else None
            pairwise.append({"seed_a": 42+i, "seed_b": 42+j,
                             "agreement": float((members[i] == members[j]).double().mean()),
                             "error_correlation": correlation})
    maxprob = mean.max(1).values
    buckets = []
    for lower, upper in ((0., .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.000001)):
        mask = (maxprob >= lower) & (maxprob < upper)
        if mask.any():
            buckets.append({"confidence_min": lower, "confidence_max": min(1., upper),
                            "n": int(mask.sum()), "errors": int((mask & ~correct).sum()),
                            "accuracy": float(correct[mask].double().mean())})
    correlations = [r["error_correlation"] for r in pairwise if r["error_correlation"] is not None]
    summary = {
        "n": len(labels), "correct": int(correct.sum()), "errors": int((~correct).sum()),
        "accuracy": float(correct.double().mean()),
        "top_k_accuracy": {str(k): float((rank <= k).double().mean())
                           for k in (1, 2, 3, 5) if k <= len(names)},
        "errors_true_class_second": int((~correct & (rank == 2)).sum()),
        "errors_all_members_wrong": int((~correct & ~member_correct.any(0)).sum()),
        "errors_some_member_correct": int((~correct & member_correct.any(0)).sum()),
        "errors_unanimous_wrong_prediction": int((~correct & (votes.max(1).values == len(probabilities))).sum()),
        "ensemble_correct_all_member_argmax_wrong": int((correct & ~member_correct.any(0)).sum()),
        "any_member_correct_accuracy": float(member_correct.any(0).double().mean()),
        "correct_member_count_histogram": torch.bincount(member_correct.sum(0), minlength=len(probabilities)+1).tolist(),
        "mean_confidence_correct": float(maxprob[correct].mean()) if correct.any() else None,
        "mean_confidence_wrong": float(maxprob[~correct].mean()) if (~correct).any() else None,
        "confidence_buckets": buckets, "per_class": classes, "confusions": confusions,
        "confusion_matrix": confusion.tolist(), "pairwise": pairwise,
        "mean_pairwise_agreement": float(np.mean([r["agreement"] for r in pairwise])) if pairwise else None,
        "mean_error_correlation": float(np.mean(correlations)) if correlations else None,
    }
    return summary, {"mean": mean, "prediction": prediction, "members": members,
                     "member_correct": member_correct, "votes": votes, "rank": rank}


def image_properties(path):
    with Image.open(path) as source:
        width, height = source.size
        rgb = np.asarray(a._resize(source.convert("RGB"), 64, "squish"), dtype=np.float64)/255
    gray = rgb @ np.array([.299, .587, .114])
    maximum, minimum = rgb.max(2), rgb.min(2)
    laplacian = (gray[:-2, 1:-1]+gray[2:, 1:-1]+gray[1:-1, :-2]+gray[1:-1, 2:]
                 - 4*gray[1:-1, 1:-1])
    return {
        "original_width": width, "original_height": height,
        "original_short_side": min(width, height), "aspect_distortion": max(width/height, height/width),
        "brightness": float(gray.mean()), "contrast": float(gray.std()),
        "saturation": float(((maximum-minimum)/np.maximum(maximum, 1e-8)).mean()),
        "edge_energy": float((np.abs(np.diff(gray, axis=0)).mean()
                              + np.abs(np.diff(gray, axis=1)).mean())/2),
        "laplacian_variance": float(laplacian.var()),
    }


def property_comparison(rows, feature):
    errors = [r for r in rows if not r["object_correct"]]
    controls = [r for r in rows if r["object_correct"]]
    if not errors or not controls:
        return None
    bad = np.array([r[feature] for r in errors])
    good = np.array([r[feature] for r in controls])
    deviations = []
    for r in errors:
        same = [c[feature] for c in controls if c["actual"] == r["actual"]]
        if same:
            deviations.append(r[feature]-np.mean(same))
    scale = np.sqrt((bad.var()+good.var())/2)
    return {
        "feature": feature, "error_mean": float(bad.mean()), "correct_mean": float(good.mean()),
        "standardized_difference": float((bad.mean()-good.mean())/scale) if scale else None,
        "within_class_mean_difference": float(np.mean(deviations)) if deviations else None,
        "class_adjustment_coverage": len(deviations)/len(errors),
    }


def pick_examples(rows, confusions):
    common = []
    for confusion in confusions[:6]:
        candidates = [r for r in rows if r["actual"] == confusion["actual"]
                      and r["predicted"] == confusion["predicted"]]
        common.append(max(candidates, key=lambda r: r["confidence"]))
    used = {r["path"] for r in common}
    hard, classes = [], set()
    candidates = sorted((r for r in rows if not r["object_correct"] and r["votes_for_prediction"] == 7
                         and r["path"] not in used), key=lambda r: -r["confidence"])
    for r in candidates:
        if r["actual"] not in classes:
            hard.append(r)
            classes.add(r["actual"])
        if len(hard) == 6:
            break
    if len(hard) < 6:
        hard.extend(r for r in candidates if r not in hard)
    return {"common_confusions": common, "unanimous_errors": hard[:6]}


def make_sheet(examples, all_rows, destination, title):
    if not examples:
        return []
    width, cell_w, cell_h, top = 1080, 180, 236, 58
    canvas = Image.new("RGB", (width, top+((len(examples)+1)//2)*cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title, fill="black")
    draw.text((10, 28), "Each group: original thumbnail | wrong 64px/squish input | SAME-CLASS correct 64px control.", fill="black")
    draw.text((10, 44), "Model input shown unflipped; predictions include the existing horizontal-flip test-time averaging.", fill="black")
    chosen = []
    for index, error in enumerate(examples):
        controls = sorted((r for r in all_rows if r["object_correct"] and r["actual"] == error["actual"]),
                          key=lambda r: r["confidence"])
        control = controls[len(controls)//2] if controls else None
        x, y = (index % 2)*cell_w*3, top+(index//2)*cell_h
        views = []
        with Image.open(ROOT / error["path"]) as source:
            views.append(ImageOps.contain(source.convert("RGB"), (156, 156), Image.Resampling.BILINEAR))
            views.append(a._resize(source.convert("RGB"), 64, "squish").resize((156, 156), Image.Resampling.NEAREST))
        if control:
            with Image.open(ROOT / control["path"]) as source:
                views.append(a._resize(source.convert("RGB"), 64, "squish").resize((156, 156), Image.Resampling.NEAREST))
        for col, image in enumerate(views):
            canvas.paste(image, (x+col*cell_w+(cell_w-image.width)//2, y+(156-image.height)//2))
        for col, label in enumerate(("ORIGINAL", "MODEL INPUT (WRONG)", "CORRECT CONTROL" if control else "")):
            draw.text((x+col*cell_w+5, y+160), label, fill="black")
        draw.text((x+5, y+177), f"Actual {error['actual']} -> predicted {error['predicted']}", fill="black")
        draw.text((x+5, y+192), f"Confidence {error['confidence']:.3f}; true-class rank {error['true_rank']}; "
                  f"correct members {error['correct_members']}/7", fill="black")
        draw.text((x+5, y+207), f"Wrong: {Path(error['path']).name}; "
                  f"control: {Path(control['path']).name if control else 'unavailable'}", fill="black")
        draw.text((x+5, y+222), f"Original size {error['original_width']}x{error['original_height']}", fill="black")
        chosen.append({"error": error["path"], "control": control["path"] if control else None})
    canvas.save(destination)
    return chosen


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    started = time.perf_counter()
    output = ROOT / "results/combined"
    objects = json.loads((output / "spatial_pooling_2x2_followup.json").read_text())
    domain = json.loads((output / "domain_low_fpr_pooling.json").read_text())
    adopted = json.loads((output / "domain_pooling_adopted_replay.json").read_text())
    reference = next(r for r in objects["rows"] if r["configuration"] == "pool-2-7")
    assert json.loads(json.dumps(a.OBJECT_SETTINGS)) == adopted["object_settings"]
    assert a.DOMAIN_SETTINGS == adopted["domain_settings"]
    production_hash = file_hash(ROOT / "A4codes.py")
    checkpoints = adopted["source_checkpoints"]
    assert all(file_hash(p) == sha for p, sha in checkpoints.items())
    for partition, key in (("train", "training_data_signature"), ("eval", "evaluation_data_signature")):
        assert digest([dataset_signature(ROOT / "data" / f"{kind}-domain-{partition}")
                       for kind in ("in", "out")]) == objects[key] == domain[key]
    _, train_labels, names = a.load_labelled_folder(ROOT / "data/in-domain-train")
    tr, va, _, _ = (torch.tensor(v) for v in objects["split_indices"])
    signature = source_signature(["predict_proba", "_predict_views", "_center_crop_resize"])
    directory = Path(objects["cache_directory"])
    held = [load(directory / f"{digest([(2, s, 'temporary'), signature])}-training.pt") for s in range(42, 49)]
    full = [load(directory / f"{digest([(2, s, 'full'), signature])}-training.pt") for s in range(42, 49)]
    eval_key = objects["evaluation_data_signature"]
    evaluation = [load(directory / f"{digest([(2, s), signature, eval_key])}-evaluation.pt") for s in range(42, 49)]
    original_domain_dir = next(Path(p).parent for p in objects["source_checkpoints"]
                               if Path(p).name == "domain-for-inference.pt")
    labels = load(original_domain_dir / f"eval-predictions-{eval_key}.pt")
    domain_dir = Path(domain["cache_directory"])
    domain_scores = load(domain_dir / f"C-eval-{eval_key}.pt")
    calibrated = load(domain_dir / "C-calibrated.pt")["model"]
    gate = gate_details(torch.stack([p["in"] for p in evaluation]).mean(0),
                        labels["in_labels"], domain_scores["in"], calibrated.threshold)
    assert abs(gate["gated_accuracy"]-adopted["rows"][0]["in_accuracy"]) < 1e-7
    fitting = {
        "temporary": float((torch.stack([p["fit"] for p in held]).mean(0).argmax(1) == train_labels[tr]).double().mean()),
        "full": float((torch.stack([p["fit"] for p in full]).mean(0).argmax(1) == train_labels).double().mean()),
    }
    assert abs(fitting["temporary"]-reference["fitting_in_accuracy"]) < 1e-7
    assert abs(fitting["full"]-reference["full_fitting_in_accuracy"]) < 1e-7
    summaries, records, property_rows, class_rows = {}, [], [], []
    predictions = {
        "heldout": (torch.stack([p["in"] for p in held]), train_labels[va]),
        "eval": (torch.stack([p["in"] for p in evaluation]), labels["in_labels"]),
    }
    for partition, (probabilities, actual) in predictions.items():
        summary, arrays = summarize_objects(probabilities, actual, names)
        summaries[partition] = summary
        root = ROOT / "data" / ("in-domain-train" if partition == "heldout" else "in-domain-eval")
        paths = [p for folder in a._list_class_folders(root) for p in a._collect_image_paths(folder)]
        if partition == "heldout":
            paths = [paths[i] for i in va.tolist()]
        assert len(paths) == len(actual)
        for i, path in enumerate(paths):
            target, prediction = int(actual[i]), int(arrays["prediction"][i])
            assert path.parent.name == names[target]
            row = {
                "partition": partition, "path": str(path.relative_to(ROOT)), "actual": names[target],
                "predicted": names[prediction], "object_correct": prediction == target,
                "confidence": float(arrays["mean"][i, prediction]),
                "true_probability": float(arrays["mean"][i, target]), "true_rank": int(arrays["rank"][i]),
                "correct_members": int(arrays["member_correct"][:, i].sum()),
                "votes_for_prediction": int(arrays["votes"][i, prediction]), **image_properties(path),
            }
            records.append(row)
        subset = [r for r in records if r["partition"] == partition]
        for feature in FEATURES:
            comparison = property_comparison(subset, feature)
            if comparison:
                property_rows.append({"partition": partition, **comparison})
        for row in summary["per_class"]:
            lo, hi = row["error_rate_wilson_95"]
            class_rows.append({"partition": partition, **{k: v for k, v in row.items()
                                                        if k != "error_rate_wilson_95"},
                               "error_rate_low_95": lo, "error_rate_high_95": hi})
    assert abs(summaries["eval"]["accuracy"]-reference["object_only_in_accuracy"]) < 1e-7
    assert abs(summaries["heldout"]["accuracy"]-reference["heldout_in_accuracy"]) < 1e-7
    eval_rows = [r for r in records if r["partition"] == "eval"]
    figure_dir = output / "object_error_audit_images"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figures = {}
    for name, examples in pick_examples(eval_rows, summaries["eval"]["confusions"]).items():
        path = figure_dir / f"{name}.png"
        selected = make_sheet(examples, eval_rows, path, name.replace("_", " ").capitalize())
        if selected:
            figures[name] = {"path": str(path), "selected_pairs": selected}
    assert file_hash(ROOT / "A4codes.py") == production_hash
    assert all(file_hash(p) == sha for p, sha in checkpoints.items())
    report = {
        "rows": [{**adopted["rows"][0], "configuration": "current-object-error-audit-no-new-fits",
                  "training_seconds": 0.}], "summaries": summaries, "fitting_accuracy": fitting,
        "in_domain_gate_effect": gate, "image_property_comparisons": property_rows,
        "figures": figures, "class_names": names, "object_settings": a.OBJECT_SETTINGS,
        "domain_settings": a.DOMAIN_SETTINGS, "production_sha256": production_hash,
        "new_fits": 0, "new_inference": False, "threshold_recalibrated": False, "production_changed": False,
        "provenance": {
            "object_cache": str(directory), "checkpoint_hashes_verified_unchanged": True,
            "training_data_signature": objects["training_data_signature"], "evaluation_data_signature": eval_key,
            "limitations": "Descriptive error diagnosis, not adaptive model selection. No object boxes "
                          "or clutter labels: image properties cannot establish object size or causation. "
                          "Top-k/any-member-correct are diagnostics, not deployable accuracy. "
                          "Examples are confidence-selected, not representative random samples. "
                          "Heldout predictions use temporary models excluding those in images. "
                          "Existing object out-holdout anti-loss exposure remains unchanged.",
        },
        "seed": 42, "wall_seconds": time.perf_counter()-started,
    }
    destination = output / "object_error_audit.json"
    record_run("object_error_audit", report, output, source_file=destination)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    write_csv(output / "object_error_audit_images.csv", records)
    write_csv(output / "object_error_audit_classes.csv", class_rows)
    write_csv(output / "object_error_audit_properties.csv", property_rows)
    for partition, summary in summaries.items():
        write_csv(output / f"object_error_audit_{partition}_confusion.csv", [
            {"actual": name, **dict(zip(names, counts))}
            for name, counts in zip(names, summary["confusion_matrix"])])
    print(json.dumps({partition: {key: value for key, value in summary.items()
                                 if key not in ("pairwise", "confusion_matrix")}
                      for partition, summary in summaries.items()}, indent=2))


if __name__ == "__main__":
    main()

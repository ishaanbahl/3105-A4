"""Diagnose cached domain errors; never fit, recalibrate or alter production."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from bn_recalibration import file_hash, state_hash
from experiment_tracking import record_run
from sweep_conservative_budgets import dataset_signature, digest, source_signature

FEATURES = ("brightness", "saturation", "contrast", "white_fraction",
            "border_white_fraction", "edge_energy", "padding_fraction")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def wilson(errors, n):
    if not n:
        return [None, None]
    z, p = 1.959963984540054, errors / n
    center = (p + z*z / (2*n)) / (1 + z*z/n)
    radius = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [float(center - radius), float(center + radius)]


def image_statistics(path):
    with Image.open(path) as source:
        content = ImageOps.contain(source.convert("RGB"), (64, 64), Image.Resampling.BILINEAR)
    rgb = np.asarray(content, dtype=np.float64) / 255.
    h, w = rgb.shape[:2]
    gray = rgb @ np.array([.299, .587, .114])
    maximum, minimum = rgb.max(2), rgb.min(2)
    white = minimum > .9
    yy, xx = np.indices((h, w))
    border = (yy < max(1, round(h*.1))) | (yy >= h-max(1, round(h*.1)))
    border |= (xx < max(1, round(w*.1))) | (xx >= w-max(1, round(w*.1)))
    edges = [np.abs(np.diff(gray, axis=axis)).mean()
             for axis in (0, 1) if gray.shape[axis] > 1]
    return {
        "brightness": float(gray.mean()), "contrast": float(gray.std()),
        "saturation": float(((maximum-minimum) / np.maximum(maximum, 1e-8)).mean()),
        "white_fraction": float(white.mean()), "border_white_fraction": float(white[border].mean()),
        "edge_energy": float(np.mean(edges)) if edges else 0.,
        "padding_fraction": 1. - h*w / 4096,
    }


def paths_for(root, unlabelled=False):
    if unlabelled:
        return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in a.IMAGE_EXTS)
    return [p for folder in a._list_class_folders(root) for p in a._collect_image_paths(folder)]


def group_summary(rows):
    errors = [r for r in rows if r["domain_error"]]
    labelled = [r for r in rows if r["object_correct"] is not None]
    labelled_errors = [r for r in errors if r["object_correct"] is not None]
    return {
        "n": len(rows), "errors": len(errors), "error_rate": len(errors)/len(rows),
        "error_rate_wilson_95": wilson(len(errors), len(rows)),
        "flagged": sum(r["flagged"] for r in rows),
        "n_with_object_labels": len(labelled),
        "errors_object_correct": sum(r["object_correct"] for r in labelled_errors) if labelled else None,
        "errors_gated_correct": sum(r["gated_correct"] for r in labelled_errors) if labelled else None,
        "object_correct": sum(r["object_correct"] for r in labelled) if labelled else None,
        "gated_correct": sum(r["gated_correct"] for r in labelled) if labelled else None,
        "correct_destroyed": sum(r["object_correct"] and not r["gated_correct"] for r in labelled) if labelled else None,
        "mistakes_rescued": sum(not r["object_correct"] and r["gated_correct"] for r in labelled) if labelled else None,
    }


def feature_contrast(rows, feature):
    errors = [r for r in rows if r["domain_error"]]
    controls = [r for r in rows if not r["domain_error"]]
    if not errors or not controls:
        return None
    bad = np.array([r[feature] for r in errors])
    good = np.array([r[feature] for r in controls])
    adjusted = []
    for r in errors:
        if r["class_name"] == "__unlabelled__":
            continue
        same = [c[feature] for c in controls if c["class_name"] == r["class_name"]]
        if same:
            adjusted.append(r[feature] - np.mean(same))
    spread = np.sqrt((bad.var()+good.var())/2)
    values = np.array([r[feature] for r in rows])
    scores = [r["domain_score"] for r in rows]
    correlation = (float(spearmanr(values, scores).statistic)
                   if np.ptp(values) and np.ptp(scores) else None)
    return {
        "feature": feature, "error_mean": float(bad.mean()), "correct_mean": float(good.mean()),
        "standardized_mean_difference": float((bad.mean()-good.mean())/spread) if spread else None,
        "same_class_adjusted_mean_difference": float(np.mean(adjusted)) if adjusted else None,
        "class_adjustment_coverage": len(adjusted)/len(errors),
        "spearman_with_out_score": correlation,
    }


def select_pairs(rows, limit=6):
    errors = sorted((r for r in rows if r["domain_error"]),
                    key=lambda r: r["domain_score"], reverse=rows[0]["domain"] == "in")
    selected, seen = [], set()
    for r in errors:
        if r["class_name"] not in seen:
            selected.append(r)
            seen.add(r["class_name"])
        if len(selected) == limit:
            break
    if len(selected) < limit:
        selected.extend(r for r in errors if r not in selected)
        selected = selected[:limit]
    pairs, used = [], set()
    for r in selected:
        controls = sorted((c for c in rows if not c["domain_error"]
                           and c["class_name"] == r["class_name"] and c["path"] not in used),
                          key=lambda c: c["domain_score"])
        if controls:
            control = controls[len(controls)//2]
            pairs.append((r, control))
            used.add(control["path"])
    return pairs


def contact_sheet(pairs, destination, title):
    width, cell_w, cell_h, top = 960, 240, 240, 56
    canvas = Image.new("RGB", (width, top + ((len(pairs)+1)//2)*cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title, fill="black")
    draw.text((10, 28), "Each pair: mistake, then SAME-CLASS correct control. 64px/pad input enlarged.", fill="black")
    for index, pair in enumerate(pairs):
        for side, row in enumerate(pair):
            col, line = (index % 2)*2 + side, index//2
            x, y = col*cell_w, top + line*cell_h
            with Image.open(ROOT / row["path"]) as source:
                thumb = a._resize(source.convert("RGB"), 64, "pad").resize((176, 176), Image.Resampling.NEAREST)
            canvas.paste(thumb, (x+24, y))
            label = "MISTAKE" if side == 0 else "CORRECT CONTROL"
            draw.text((x+8, y+180), f"{label}: {row['class_name']}", fill="black")
            draw.text((x+8, y+195), f"out-score {row['domain_score']:.3f}; tau {row['tau']:.3f}", fill="black")
            draw.text((x+8, y+210), Path(row["path"]).name[:35], fill="black")
            draw.text((x+8, y+225), f"object {'right' if row['object_correct'] else 'wrong'} -> "
                      f"{'right' if row['gated_correct'] else 'wrong'}", fill="black")
    canvas.save(destination)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def white_padding_probe(model, rows):
    """Artificial-input sensitivity check, not a proposed preprocessing recipe."""
    states = [state_hash(net) for net in model.all_nets()]
    for net in model.all_nets():
        net.to(a.get_device()).eval()
    result = {}
    for domain in ("in", "out"):
        subset = [r for r in rows if r["partition"] == "heldout" and r["domain"] == domain]
        originals, masks = [], []
        for row in subset:
            path = ROOT / row["path"]
            originals.append(a._load_image(path, 64, "pad"))
            with Image.open(path) as source:
                mask = ImageOps.pad(Image.new("L", source.size, 255), (64, 64),
                                    Image.Resampling.BILINEAR, color=0)
            masks.append(torch.from_numpy(np.asarray(mask).copy()).bool())
        original = a._to_tensor(originals)
        mask = torch.stack(masks)[:, None]
        white = torch.where(mask, original, torch.ones_like(original))
        assert torch.equal(white.masked_select(mask.expand_as(white)),
                           original.masked_select(mask.expand_as(original)))
        before = a.predict_domain_score(model, original)
        after = a.predict_domain_score(model, white)
        cached_scores = torch.tensor([r["domain_score"] for r in subset])
        assert torch.allclose(before, cached_scores, atol=1e-6, rtol=0)
        has_padding = ~mask.flatten(1).all(1)
        result[domain] = {
            "n": len(subset), "n_with_padding": int(has_padding.sum()),
            "mean_out_score_before": float(before.mean()), "mean_out_score_white_padding": float(after.mean()),
            "mean_score_delta_padded_images": (float((after-before)[has_padding].mean())
                                               if has_padding.any() else None),
            "flagged_before": int((before >= model.threshold).sum()),
            "flagged_white_padding": int((after >= model.threshold).sum()),
            "kept_to_flagged": int(((before < model.threshold) & (after >= model.threshold)).sum()),
            "flagged_to_kept": int(((before >= model.threshold) & (after < model.threshold)).sum()),
            "square_images_unchanged": bool(torch.equal(original[~has_padding], white[~has_padding])),
        }
    assert states == [state_hash(net) for net in model.all_nets()]
    return {"partition": "training holdout only", "intervention": "Gray padding changed to white; "
            "all actual content pixels, model weights and tau fixed.",
            "limitation": "Artificial out-of-distribution input stress test; not an accuracy improvement "
                          "or proof that padding explains all mistakes.",
            "trainable_parameters_and_bn_unchanged": True, "domains": result}


def main():
    started = time.perf_counter()
    output = ROOT / "results/combined"
    study = json.loads((output / "domain_low_fpr_pooling.json").read_text())
    objects = json.loads((output / "spatial_pooling_2x2_followup.json").read_text())
    adopted = json.loads((output / "domain_pooling_adopted_replay.json").read_text())
    assert a.DOMAIN_SETTINGS == adopted["domain_settings"]
    assert json.loads(json.dumps(a.OBJECT_SETTINGS)) == adopted["object_settings"]
    production_hash = file_hash(ROOT / "A4codes.py")
    for partition, key in (("train", "training_data_signature"), ("eval", "evaluation_data_signature")):
        assert digest([dataset_signature(ROOT / "data" / f"{kind}-domain-{partition}")
                       for kind in ("in", "out")]) == study[key] == objects[key]
    checkpoints = adopted["source_checkpoints"]
    assert all(file_hash(p) == sha for p, sha in checkpoints.items())
    reference = next(row for row in study["rows"] if row["configuration"] == "C")
    tau = reference["tau"]
    directory = Path(study["cache_directory"])
    candidates = load(directory / "2-candidates.pt")
    candidate = next(c for c in candidates["candidates"]
                     if c["model"].candidate_name == reference["raw_selected"])
    calibrated = load(directory / "C-calibrated.pt")["model"]
    assert calibrated.threshold == tau and not calibrated.fuse_cnn and not calibrated.gating_disabled
    for net in calibrated.all_nets():
        assert net.head[0].output_size == 2
    scores = {
        "heldout": {"in": candidate["scores_in"], "out": candidate["scores_out"]},
        "eval": load(directory / f"C-eval-{study['evaluation_data_signature']}.pt"),
    }
    key = source_signature(["predict_proba", "_predict_views", "_center_crop_resize"])
    object_directory = Path(objects["cache_directory"])
    held = [load(object_directory / f"{digest([(2, s, 'temporary'), key])}-training.pt")
            for s in range(42, 49)]
    evaluation = [load(object_directory / f"{digest([(2, s), key, study['evaluation_data_signature']])}-evaluation.pt")
                  for s in range(42, 49)]
    probabilities = {
        "heldout": {kind: torch.stack([p[kind] for p in held]).mean(0) for kind in ("in", "out")},
        "eval": {kind: torch.stack([p[kind] for p in evaluation]).mean(0) for kind in ("in", "out")},
    }
    class_names = next(iter(load(checkpoint)["model"].class_names for checkpoint in checkpoints
                            if "spatial-pooling" in checkpoint))
    rows = []
    for partition in ("heldout", "eval"):
        for kind in ("in", "out"):
            root = ROOT / "data" / f"{kind}-domain-{'train' if partition == 'heldout' else 'eval'}"
            paths = paths_for(root, unlabelled=partition == "heldout" and kind == "out")
            if partition == "heldout":
                indices = objects["split_indices"][1 if kind == "in" else 3]
                paths = [paths[i] for i in indices]
            probs, domain_scores = probabilities[partition][kind], scores[partition][kind]
            assert len(paths) == len(probs) == len(domain_scores)
            for i, path in enumerate(paths):
                name = path.relative_to(root).parts[0]
                if partition == "eval" or kind == "in":
                    assert name in class_names
                label = class_names.index(name) if name in class_names else None
                flagged = bool(domain_scores[i] >= tau)
                before, after = int(probs[i].argmax()), int(probs[i].argmin()) if flagged else int(probs[i].argmax())
                rows.append({
                    "partition": partition, "domain": kind,
                    "class_name": name if label is not None else "__unlabelled__",
                    "path": str(path.relative_to(ROOT)), "tau": tau,
                    "domain_score": float(domain_scores[i]), "flagged": flagged,
                    "domain_error": flagged if kind == "in" else not flagged,
                    "object_prediction": class_names[before], "gated_prediction": class_names[after],
                    "object_correct": before == label if label is not None else None,
                    "gated_correct": after == label if label is not None else None,
                    **image_statistics(path),
                })
    grouped, class_rows, contrasts, figures = {}, [], [], {}
    figure_dir = output / "domain_error_audit_images"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for partition in ("heldout", "eval"):
        grouped[partition] = {}
        for kind in ("in", "out"):
            group = [r for r in rows if r["partition"] == partition and r["domain"] == kind]
            grouped[partition][kind] = group_summary(group)
            for name in sorted({r["class_name"] for r in group}):
                subset = [r for r in group if r["class_name"] == name]
                if subset:
                    summary = group_summary(subset)
                    lo, hi = summary.pop("error_rate_wilson_95")
                    class_rows.append({"partition": partition, "domain": kind, "class_name": name,
                                       **summary, "error_rate_low_95": lo, "error_rate_high_95": hi})
            for feature in FEATURES:
                contrast = feature_contrast(group, feature)
                if contrast:
                    contrasts.append({"partition": partition, "domain": kind, **contrast})
            if partition == "eval":
                pairs = select_pairs(group)
                destination = figure_dir / f"{kind}_mistakes_vs_controls.png"
                contact_sheet(pairs, destination,
                              "In-domain false alarms" if kind == "in" else "Out-domain missed detections")
                figures[kind] = {"path": str(destination),
                                 "pairs": [[r["path"] for r in pair] for pair in pairs]}
    ins, outs = grouped["eval"]["in"], grouped["eval"]["out"]
    row = {
        "configuration": "current-domain-mistake-audit-no-new-fits",
        "in_accuracy": ins["gated_correct"]/ins["n"], "out_accuracy": outs["gated_correct"]/outs["n"],
        "fpr": ins["error_rate"], "fnr": outs["error_rate"], "tau": tau,
        "selected_fpr_budget": reference["selected_fpr_budget"], "training_seconds": 0.,
    }
    row["assignment_score"] = a.assignment_score(row["in_accuracy"], row["out_accuracy"])
    assert abs(row["assignment_score"]-reference["assignment_score"]) < 1e-7
    for kind, group in (("in", ins), ("out", outs)):
        assert abs(group["object_correct"]/group["n"]-reference[f"object_only_{kind}_accuracy"]) < 1e-7
    probe = white_padding_probe(calibrated, rows)
    assert file_hash(ROOT / "A4codes.py") == production_hash
    assert all(file_hash(p) == sha for p, sha in checkpoints.items())
    report = {
        "rows": [row], "groups": grouped, "per_class": class_rows, "feature_contrasts": contrasts,
        "figures": figures, "padding_sensitivity_probe": probe, "production_sha256": production_hash,
        "new_fits": 0, "threshold_recalibrated": False, "production_changed": False,
        "object_settings": a.OBJECT_SETTINGS, "domain_settings": a.DOMAIN_SETTINGS,
        "provenance": {
            "domain_cache": str(directory), "object_cache": str(object_directory),
            "checkpoint_hashes_verified_unchanged": True, "baseline_configuration": "C",
            "training_data_signature": study["training_data_signature"],
            "evaluation_data_signature": study["evaluation_data_signature"],
            "feature_definition": "RGB content resized proportionally within 64px, no artificial padding; "
                                  "border=outer 10%; white=all RGB channels>0.9; "
                                  "padding fraction from actual proportional resize dimensions",
            "limitations": "Descriptive associations, not causal explanations or attention maps. "
                           "Same-class adjustments control class mix only, not all confounders. "
                           "Evaluation labels used for diagnosis only. No adaptive changes or fitting. "
                           "Out training images lack object labels; unknown correctness is null, "
                           "and no class adjustment is reported for that partition. "
                           "Existing temporary-object out-holdout anti-loss exposure remains unchanged. "
                           "No earlier epoch checkpoints were generated or tested.",
            "sampling": "Six confident mistakes, distinct classes first, with same-class correct controls "
                        "at the median domain score among unused controls; not a random representative sample.",
        },
        "seed": 42, "wall_seconds": time.perf_counter()-started,
    }
    destination = output / "domain_error_audit.json"
    record_run("domain_error_audit", report, output, source_file=destination)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    write_csv(output / "domain_error_audit_images.csv", rows)
    write_csv(output / "domain_error_audit_classes.csv", class_rows)
    write_csv(output / "domain_error_audit_features.csv", contrasts)
    print(json.dumps({"groups": grouped, "padding_probe": probe, "saved": str(destination)}, indent=2))


if __name__ == "__main__":
    main()

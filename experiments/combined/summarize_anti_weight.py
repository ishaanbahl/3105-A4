"""Verify and summarize a completed anti-weight sweep without changing any models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import A4codes as a
from anti_weight_sweep import promotions


def verify(report):
    rows = report["rows"]
    assert len(report["weights"]) == 6
    screen = [row for row in rows if row["n_models"] == 3 and row["calibration"] == "corrected"]
    assert {row["anti_weight"] for row in screen} == set(report["weights"])
    assert promotions(screen) == report["selection"]["promoted"]
    for row in rows:
        assert row["assignment_score"] == a.assignment_score(row["in_accuracy"], row["out_accuracy"])
        assert row["independent_out_holdout"] == (row["calibration"] == "corrected" or row["anti_weight"] == 0)
        assert row["selected_fpr_budget"] in a.GATE_FPR_BUDGETS
        assert 0 <= row["out_mean_max_probability"] <= 1
        assert row["training_seconds"] == row["object_fit_seconds"] + row["temporary_fit_seconds"] + row["domain_fit_seconds"]
    for count in (3, 7):
        controls = [row for row in rows if row["n_models"] == count and row["anti_weight"] == .3]
        assert {row["calibration"] for row in controls} == {"legacy", "corrected"}
        first, second = controls
        for key in ("object_only_in_accuracy", "object_only_out_accuracy", "full_fitting_in_accuracy",
                    "in_mean_max_probability", "out_mean_max_probability", "object_fit_seconds"):
            assert first[key] == second[key], key
    assert report["production_configuration_changed"] is False
    assert report["production_calibration_fix_adopted"] is False
    assert report["zero_checkpoint_reuse_proof"]["ast_equivalent"]
    assert a.OBJECT_SETTINGS == {
        **report["settings"], "augment": tuple(report["settings"]["augment"])}
    return rows


def summary(report):
    rows = verify(report)
    historic = report["historical_adopted_baseline"]
    pct = lambda value: f"{100 * value:.4f}%"
    lines = [
        "# Anti-top-class weight experiment",
        "",
        "Production settings are unchanged. This compares the teammate's adopted",
        "least-likely-class gate, not the earlier random-guess-gating experiments.",
        "",
        "## Baseline provenance and calibration correction",
        f"- Imported historical adopted 0.3/7 score: **{pct(historic['assignment_score'])}**;",
        f"  fitting **{historic['train_seconds']:.2f}s**, total **{historic['total_seconds']:.2f}s**.",
        "- Fresh legacy/corrected 0.3 controls share exactly the same full-data final",
        "  CNNs. The correction excludes out-domain validation from temporary anti-loss",
        "  fitting; in-domain validation was already excluded.",
        "- Corrected temporary fits use 546 labelled in/421 unlabelled out images;",
        "  holdouts are 137 in/105 out. Final fits use all 683 in/526 out images.",
        "",
    ]
    for count in (3, 7):
        old = next(r for r in rows if r["anti_weight"] == .3 and r["n_models"] == count and r["calibration"] == "legacy")
        new = next(r for r in rows if r["anti_weight"] == .3 and r["n_models"] == count and r["calibration"] == "corrected")
        lines += [
            f"- **{count} models, calibration fix only:** legacy **{pct(old['assignment_score'])}**",
            f"  → corrected **{pct(new['assignment_score'])}**",
            f"  ({100 * (new['assignment_score'] - old['assignment_score']):+.4f} percentage points).",
            f"  Budgets {100 * old['selected_fpr_budget']:g}% → {100 * new['selected_fpr_budget']:g}%;",
            f"  tau {old['tau']:.12g} → {new['tau']:.12g}.",
            f"  Temporary heldout in accuracy {pct(old['heldout_in_accuracy'])} → "
            f"{pct(new['heldout_in_accuracy'])}; out mean max probability "
            f"{old['heldout_out_mean_max_probability']:.6f} → "
            f"{new['heldout_out_mean_max_probability']:.6f}.",
        ]
    lines += [
        "", "## Training-only promotion",
        report["selection"]["policy"],
        f"Promoted non-control weights: **{report['selection']['promoted']}**.",
        "Zero and 0.3 are always seven-model controls. No evaluation labels choose",
        "weights, members, promotions or thresholds. All final decisions were frozen",
        "before new evaluation-image access.",
        "", "## Three-model screen (corrected holdouts)",
    ]
    for row in rows:
        if row["n_models"] == 3 and row["calibration"] == "corrected":
            lines += metrics(row)
    lines += ["", "## Seven-model comparisons (corrected holdouts)"]
    final = [r for r in rows if r["n_models"] == 7 and r["calibration"] == "corrected"]
    for row in final:
        lines += metrics(row)
    winner = max(final, key=lambda row: row["assignment_score"])
    control = next(row for row in final if row["anti_weight"] == .3)
    lines += [
        "", "## Observations for review",
        f"- Highest measured seven-model score: weight **{winner['anti_weight']:g}**,",
        f"  **{pct(winner['assignment_score'])}**,",
        f"  {100 * (winner['assignment_score'] - control['assignment_score']):+.4f} points",
        "  versus the corrected 0.3 baseline. This is report-only ranking, not",
        "  an adaptive choice made inside `learn()`.",
        ("- Retain the adopted 0.3 weight: neither training-only-promoted alternative"
         " improved the seven-model assignment score."
         if winner["anti_weight"] == .3 else
         "- A promoted alternative improved the measured score; adoption still requires review."),
        "  Do not select by confidence alone.",
        "- Confidence is mean per-image maximum probability of the averaged final",
        "  ensemble. It is not correctness; compare the separate out-accuracy values.",
        "- Fitting/heldout accuracy uses the same temporary fitting/validation pair.",
        "  Full-data final fitting accuracy is additionally reported and is not",
        "  an independent generalization estimate.",
        "- Single fixed split and matched seeds; these are not independent replications.",
        "",
        "## Runtime and artifacts",
        f"- Shared research wall: **{report['wall_seconds']:.2f}s ({report['wall_seconds']/60:.2f}min)**.",
        "- Per-configuration projected fitting sums final + temporary + unchanged",
        "  cached domain fitting. It is not total research cost or a Colab benchmark.",
        "- The zero-weight control reuses prior valid full/temporary checkpoints;",
        "  AST/behavior/settings checks establish validity. Gated metrics were",
        "  recomputed under least-likely gating, never copied from old random gating.",
        "- No domain fitting. All scalers/normalization and model fitting use training data.",
        "- Production `learn()` still has the adopted out-holdout exposure pending",
        "  review; the correction is isolated here, not silently enabled.",
        "- See `anti_weight_sweep.csv`/`.json`, selection/freeze manifests,",
        "  `anti_weight_sweep_notes.md`, immutable history and experiment ledger.",
        "", "## Confidence versus correctness",
    ]
    for row in final:
        if row["anti_weight"] in (0., .3):
            continue
        lines += [
            f"- Weight **{row['anti_weight']:g}** versus 0.3: out confidence "
            f"**{control['out_mean_max_probability']:.6f} → "
            f"{row['out_mean_max_probability']:.6f}**, but object-only out accuracy "
            f"**{pct(control['object_only_out_accuracy'])} → "
            f"{pct(row['object_only_out_accuracy'])}**;",
            f"  gated in accuracy changes by "
            f"**{100*(row['in_accuracy']-control['in_accuracy']):+.4f} points**, "
            f"and score by **{100*(row['assignment_score']-control['assignment_score']):+.4f} points**.",
        ]
    best_screen = max(
        (r for r in rows if r["n_models"] == 3 and r["calibration"] == "corrected"),
        key=lambda r: r["assignment_score"])
    lines += [
        f"- Best three-model evaluation score was weight **{best_screen['anti_weight']:g}**, "
        f"**{pct(best_screen['assignment_score'])}**.",
        "  Its evaluation ranking did not change the frozen promotions; do not",
        "  extrapolate a three-model result to seven models.",
    ]
    if len({(r["tau"], r["selected_fpr_budget"]) for r in rows}) == 1:
        lines += [
            f"- All configurations selected budget **{100*control['selected_fpr_budget']:g}%** "
            f"and tau **{control['tau']:.12g}** in this run;",
            f"  observed evaluation FPR/FNR were **{pct(control['fpr'])} / "
            f"{pct(control['fnr'])}**. These are measured",
            "  holdout-to-evaluation differences, not a recalibration on evaluation data.",
        ]
    return "\n".join(lines) + "\n"


def metrics(row):
    return [
        f"### anti_weight={row['anti_weight']:g}, {row['n_models']} models",
        f"- Temporary fitting/heldout in accuracy: **{100*row['fitting_in_accuracy']:.4f}% / "
        f"{100*row['heldout_in_accuracy']:.4f}%**; final full-data fitting **{100*row['full_fitting_in_accuracy']:.4f}%**.",
        f"- Object-only eval in/out: **{100*row['object_only_in_accuracy']:.4f}% / "
        f"{100*row['object_only_out_accuracy']:.4f}%**; out mean max probability **{row['out_mean_max_probability']:.6f}**.",
        f"- Gated eval in/out: **{100*row['in_accuracy']:.4f}% / {100*row['out_accuracy']:.4f}%**;",
        f"  assignment score **{100*row['assignment_score']:.4f}%**.",
        f"- Tau **{row['tau']:.12g}**, budget **{100*row['selected_fpr_budget']:g}%**;",
        f"  actual FPR/FNR **{100*row['fpr']:.4f}% / {100*row['fnr']:.4f}%**.",
        f"- Projected fitting **{row['training_seconds']:.2f}s ({row['training_seconds']/60:.2f}min)**.",
        "",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("results/combined/anti_weight_sweep.json"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    destination = args.report.with_name("anti_weight_sweep_summary.md")
    text = summary(report)
    replay_path = args.report.with_name(f"{args.report.stem}_warm.json")
    if replay_path.exists():
        replay = json.loads(replay_path.read_text())
        assert replay["rows"] == report["rows"]
        assert replay["selection"] == report["selection"]
        assert all(event["hit"] for event in replay["cache_events"])
        assert replay["new_domain_fit_seconds"] == 0
        text += (
            "\n## Replay verification\n"
            f"- All **{len(report['rows'])}** comparison rows and training-only selections "
            "reproduced exactly.\n"
            f"- Warm run **{replay['wall_seconds']:.2f}s**, "
            f"**{len(replay['cache_events'])} cache hits**, no new CNN fitting.\n"
        )
    destination.write_text(text)
    print(f"Verified all comparisons; saved {destination}")


if __name__ == "__main__":
    main()

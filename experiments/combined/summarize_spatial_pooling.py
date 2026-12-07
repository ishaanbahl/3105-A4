"""Verify and summarize spatial-head screening and full-size comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from spatial_pooling import choose_pool


def verify(report, extra_full=()):
    rows = report["rows"]
    screen = [row for row in rows if row["n_models"] == 3]
    full = [row for row in rows if row["n_models"] == 7]
    promoted = report["selection"]["promoted_pool_size"]
    expected_full = {1, promoted, *extra_full}
    assert len(rows) == 3 + len(expected_full) and {row["pool_size"] for row in screen} == {1, 2, 4}
    assert choose_pool(report["selection"]["screen_training_only"]) == promoted
    assert {row["pool_size"] for row in full} == expected_full
    assert report["baseline_fresh_metrics_verified"]
    assert report["original_checkpoint_files_unchanged"] and report["domain_state_unchanged"]
    assert not report["production_configuration_changed"] and report["new_domain_fits"] == 0
    body_parameters = {row["total_parameters_per_model"] - row["head_parameters_per_model"] for row in rows}
    assert len(body_parameters) == 1
    for row in rows:
        assert row["generalization_gap"] == row["fitting_in_accuracy"] - row["heldout_in_accuracy"]
        assert row["training_seconds"] == (
            row["temporary_fit_seconds"] + row["object_fit_seconds"] + row["domain_fit_seconds"])
        assert row["head_feature_dimension"] == 256 * row["pool_size"] ** 2
        assert row["ensemble_total_parameters"] == row["n_models"] * row["total_parameters_per_model"]
        assert row["ensemble_head_parameters"] == row["n_models"] * row["head_parameters_per_model"]
        assert abs(row["assignment_score"] -
                   (row["in_accuracy"] - .4 * abs(row["out_accuracy"] - .1))) < 1e-12
    return screen, full


def metrics(row):
    pct = lambda value: f"{100 * value:.4f}%"
    return [
        f"### {row['pool_size']}×{row['pool_size']}, {row['n_models']} CNNs",
        f"- Temporary fitting / held-out in accuracy: **{pct(row['fitting_in_accuracy'])} / "
        f"{pct(row['heldout_in_accuracy'])}**; gap **{100*row['generalization_gap']:.4f} points**.",
        f"- Final full-data fitting accuracy: **{pct(row['full_fitting_in_accuracy'])}**.",
        f"- Object-only eval in/out: **{pct(row['object_only_in_accuracy'])} / "
        f"{pct(row['object_only_out_accuracy'])}**.",
        f"- Gated eval in/out: **{pct(row['in_accuracy'])} / {pct(row['out_accuracy'])}**.",
        f"- Assignment score: **{pct(row['assignment_score'])}**.",
        f"- Out-domain mean max probability: **{row['out_mean_max_probability']:.6f}** "
        "(confidence, not correctness).",
        f"- Tau **{row['tau']:.12g}**, FPR budget **{100*row['selected_fpr_budget']:g}%**;",
        f"  actual eval FPR/FNR **{pct(row['fpr'])} / {pct(row['fnr'])}**.",
        f"- Head features **{row['head_feature_dimension']:,}**; per-CNN head / total parameters "
        f"**{row['head_parameters_per_model']:,} / {row['total_parameters_per_model']:,}**.",
        f"- Committee head / total parameters: **{row['ensemble_head_parameters']:,} / "
        f"{row['ensemble_total_parameters']:,}**.",
        f"- Projected fitting **{row['training_seconds']:.2f}s "
        f"({row['training_seconds']/60:.2f}min)**; summed member eval inference "
        f"**{row['inference_seconds']:.2f}s**.",
        "",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("results/combined/spatial_pooling.json"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    screen, full = verify(report)
    promoted = report["selection"]["promoted_pool_size"]
    base = next(row for row in full if row["pool_size"] == 1)
    alternative = next(row for row in full if row["pool_size"] == promoted)
    screen_base = next(row for row in screen if row["pool_size"] == 1)
    screen_best = max(screen, key=lambda row: row["assignment_score"])
    delta = alternative["assignment_score"] - base["assignment_score"]
    lines = [
        "# Spatial object CNN pooling",
        "",
        "Production remains 1×1 pooling, seven object CNNs, anti-weight 0.3.",
        "Domain architecture, embeddings, fitted weights and BN statistics are unchanged.",
        "Default constructor initialization, forward output and embeddings were",
        "verified bit-for-bit against the pre-change class. Fresh baseline evaluation",
        "reproduces the preceding 61.11% measurement.",
        "",
        "## Protocol",
        "- Same 64px/squish object input, original mixed-domain BN behavior, flip",
        "  and 15% color jitter, 40 epochs, smoothing 0.1, Adam/cosine and flip TTA.",
        "- Original 1×1 checkpoints reused. Alternative CNNs fit from scratch on",
        "  permitted training data, with matched seeds. No domain CNNs are fitted.",
        "- Temporary object fits preserve the adopted production fitting scope,",
        "  including its previously documented out-holdout anti-loss exposure.",
        "  In-domain holdouts remain unseen. No calibration policy change is bundled in.",
        "- Three temporary seeds 42–44 screen all grids; exactly one alternative",
        "  promoted by held-out in accuracy, then existing proxy, then smaller grid.",
        f"- Frozen training-only promotion: **{promoted}×{promoted}**.",
        "- Baseline and promoted grid receive seven-member comparisons (seeds 42–48).",
        "  All grids also receive full-data three-member final fits for fair screen",
        "  evaluation. Do not compare three-member scores directly to seven-member scores.",
        "- All tau choices and fitting decisions frozen before new evaluation-image access.",
        "",
        "## Three-model screen",
    ]
    for row in screen:
        lines += metrics(row)
    lines += ["## Seven-model comparison"]
    for row in full:
        lines += metrics(row)
    lines += [
        "## Interpretation",
        f"- Seven-model score change: **{100*delta:+.4f} percentage points**.",
        f"- Seven-model object-only in-eval change: "
        f"**{100*(alternative['object_only_in_accuracy']-base['object_only_in_accuracy']):+.4f} points**.",
        f"- Seven-model held-out in accuracy change: "
        f"**{100*(alternative['heldout_in_accuracy']-base['heldout_in_accuracy']):+.4f} points**.",
        f"- Seven-model fitting/held-out gap change: "
        f"**{100*(alternative['generalization_gap']-base['generalization_gap']):+.4f} points**.",
        f"- Gated in reward changes by **{100*(alternative['in_accuracy']-base['in_accuracy']):+.4f} "
        "points**, while the out-accuracy penalty changes by "
        f"**{40*(abs(alternative['out_accuracy']-.1)-abs(base['out_accuracy']-.1)):+.4f} points**.",
        f"- Out-domain confidence **{base['out_mean_max_probability']:.6f} → "
        f"{alternative['out_mean_max_probability']:.6f}** does not track out correctness: "
        f"object-only out accuracy **{100*base['object_only_out_accuracy']:.4f}% → "
        f"{100*alternative['object_only_out_accuracy']:.4f}%**.",
        ("- The promoted alternative improved the measured seven-model score; review before adoption."
         if delta > 0 else
         "- The promoted alternative did not improve the seven-model score; retain 1×1 pooling."),
        "- Larger heads are not assumed to generalize better. Fitting/held-out",
        "  gaps above use the same temporary models and images, not full-fit",
        "  training accuracy versus predictions from a different model.",
        "- A single fixed split and committee do not establish dataset-independent superiority.",
        f"- Best three-model evaluation score: **{screen_best['pool_size']}×"
        f"{screen_best['pool_size']}**, **{100*screen_best['assignment_score']:.4f}%**, "
        f"versus matched baseline **{100*screen_base['assignment_score']:.4f}%**.",
        "  Evaluation ranking did not change the frozen training-only promotion.",
        "  The unpromoted grid has no seven-model measurement in this study.",
        "",
        "## Runtime and tracking",
        f"- Runtime environment: **{report['runtime']}**.",
        "- Original checkpoint training stack used to isolate the architecture change;",
        "  updated Colab requirements are unchanged. These are not new T4 training results.",
        f"- Shared research wall: **{report['wall_seconds']:.2f}s "
        f"({report['wall_seconds']/60:.2f}min)** across configurations.",
        "- Per-configuration projected fitting sums full + temporary object members",
        "  and unchanged cached domain fitting. Cached baseline times are historical.",
        "- Inference times sum individually cached member predictions; not an",
        "  optimized production committee benchmark or total data-loading time.",
        "- Original checkpoint hashes and all fitted domain state remain identical.",
        "- Raw metrics, all threshold candidates, split indices and source/cache",
        "  fingerprints are in `spatial_pooling.json`, immutable history and ledger.",
        "- See `spatial_pooling_notes.md` for reproduction and the fixed protocol.",
    ]
    for row in screen:
        if row["pool_size"] == 1:
            continue
        lines += [
            f"- Three-model **{row['pool_size']}×{row['pool_size']}** fitting/held-out gap "
            f"changes by **{100*(row['generalization_gap']-screen_base['generalization_gap']):+.4f} "
            "points** versus 1×1.",
        ]
    replay_path = args.report.with_name(f"{args.report.stem}_warm.json")
    if replay_path.exists():
        replay = json.loads(replay_path.read_text())
        verify(replay)
        assert report["rows"] == replay["rows"]
        assert report["selection"] == replay["selection"]
        assert all(event["hit"] for event in replay["cache_events"])
        lines += [
            f"- Warm replay **{replay['wall_seconds']:.2f}s**: all **{len(report['rows'])}** "
            "rows and promotion match exactly; every cache lookup hit.",
        ]
    destination = args.report.with_name("spatial_pooling_summary.md")
    destination.write_text("\n".join(lines) + "\n")
    print(f"Verified five comparisons; saved {destination}")


if __name__ == "__main__":
    main()

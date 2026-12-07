"""Verify the explicitly evaluation-motivated seven-CNN 2x2 follow-up."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from summarize_spatial_pooling import metrics, verify


def verify_followup(report):
    screen, full = verify(report, extra_full=(2,))
    assert report["evaluation_motivated_followup"]
    assert report["selection"]["followup"]["pool_size"] == 2
    assert "observed" in report["selection"]["followup"]["motivation"]
    assert report["domain_predictions_reused_without_forward_passes"]
    assert report["prior_alternative_checkpoint_files_unchanged"]
    assert len(report["prior_alternative_checkpoint_hashes"]) == 20
    assert 0 <= report["new_object_fits"] <= 8
    audit = report["followup_checkpoint_audit"]
    assert len(audit) == 14
    assert {(row["seed"], row["subset"]) for row in audit} == {
        (seed, subset) for seed in range(42, 49) for subset in ("temporary", "full")}
    for row in audit:
        assert row["head_feature_dimension"] == 1024
        assert row["head_parameters_per_model"] == 10250
        assert row["total_parameters_per_model"] == 1183466
        expected = 1440 if row["subset"] == "temporary" else 1760
        assert len(row["bn_counters"]) == 8
        assert all(value == expected for value in row["bn_counters"])
        assert row["in_fit_count"] == (546 if row["subset"] == "temporary" else 683)
        assert row["out_fit_count"] == 526
    return screen, full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path,
                        default=Path("results/combined/spatial_pooling_2x2_followup.json"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    screen, full = verify_followup(report)
    original = json.loads(args.report.with_name("spatial_pooling.json").read_text())
    prior = {row["configuration"]: row for row in original["rows"]}
    assert all(row == prior[row["configuration"]] for row in report["rows"]
               if row["configuration"] in prior)
    base = next(row for row in full if row["pool_size"] == 1)
    alternative = next(row for row in full if row["pool_size"] == 2)
    small_base = next(row for row in screen if row["pool_size"] == 1)
    small_alternative = next(row for row in screen if row["pool_size"] == 2)
    delta = alternative["assignment_score"] - base["assignment_score"]
    lines = [
        "# Seven-CNN 2×2 pooling — evaluation-motivated follow-up",
        "",
        "Production remains seven 1×1 object CNNs; no submitted settings changed.",
        "",
        "## Scope and interpretation",
        "This follow-up was explicitly requested after observing the three-CNN",
        f"2×2 score **{100*small_alternative['assignment_score']:.4f}%**, versus its matched",
        f"1×1 baseline **{100*small_base['assignment_score']:.4f}%**.",
        "It is **evaluation-motivated exploratory work**, not a promotion under the",
        "original predeclared training-only rule. That rule's recorded winner",
        f"remains **{report['selection']['promoted_pool_size']}×"
        f"{report['selection']['promoted_pool_size']}**; original result files are unchanged.",
        "The evaluation data are reused, not a fresh independent test.",
        "",
        "- Seeds 42–48; existing 2×2 seeds 42–44 reused in both fitting scopes.",
        "- Only missing seeds 45–48 can be trained: four temporary plus four full fits.",
        "- All domain weights and cached training/evaluation scores reused, without",
        "  domain forward passes or CNN/head fitting.",
        "- All other settings unchanged: anti-weight 0.3, original mixed-domain BN,",
        "  40 epochs, Adam/cosine, smoothing 0.1, 64px/squish object input,",
        "  horizontal flip + color jitter 0.15, flip TTA, equal probability averaging.",
        "- Same shared splits and training-only FPR budgets 0/1/2/3/5%; tau is",
        "  recalculated from the matching seven-member temporary ensemble.",
        "- Size, seeds and settings are fixed by the follow-up protocol before",
        "  new fits; tau and calibration budget are frozen before new seven-model",
        "  evaluation predictions. Evaluation labels never fit weights or tau.",
        "- As in the original comparison, temporary in validation is unseen but",
        "  production's existing out-holdout anti-loss exposure is preserved,",
        "  not silently corrected in this experiment.",
        "",
        "## Seven-model comparison",
    ]
    for row in (base, alternative):
        lines += metrics(row)
    lines += [
        "## Did the observed gain persist?",
        f"- Matched three-model score change: **"
        f"{100*(small_alternative['assignment_score']-small_base['assignment_score']):+.4f} points**.",
        f"- Matched seven-model score change: **{100*delta:+.4f} points**.",
        ("- Yes: the seven-model 2×2 committee also improves the measured score."
         if delta > 0 else
         "- No: the three-model score improvement did not persist at seven members."),
        f"- Object-only in/out changes: **"
        f"{100*(alternative['object_only_in_accuracy']-base['object_only_in_accuracy']):+.4f} / "
        f"{100*(alternative['object_only_out_accuracy']-base['object_only_out_accuracy']):+.4f} points**.",
        f"- Gated in reward change: **"
        f"{100*(alternative['in_accuracy']-base['in_accuracy']):+.4f} points**;",
        f"  change in out penalty: **"
        f"{40*(abs(alternative['out_accuracy']-.1)-abs(base['out_accuracy']-.1)):+.4f} points**.",
        f"- Held-out in change: **"
        f"{100*(alternative['heldout_in_accuracy']-base['heldout_in_accuracy']):+.4f} points**;",
        f"  fitting/held-out gap change: **"
        f"{100*(alternative['generalization_gap']-base['generalization_gap']):+.4f} points**.",
        "- Held-out performance is from 137 images; one prediction is 0.7299 points.",
        "  It is not replaced by fitting accuracy on the full-data final models.",
        "- Do not extrapolate this reused-evaluation result to unseen TA datasets.",
        "  Production adoption remains a separate review decision.",
        "",
        "## Runtime and verification",
        f"- Runtime environment: **{report['runtime']}**. Same original training stack",
        "  as the reused checkpoints; not a new Colab T4 benchmark.",
        f"- Actual newly fitted CNNs this run: **{report['new_object_fits']}**;",
        f"  their cache-build time: **{report['new_object_fit_seconds']:.2f}s**",
        "  (includes saving; excludes reused historical fits).",
        f"- Follow-up research wall: **{report['wall_seconds']:.2f}s "
        f"({report['wall_seconds']/60:.2f}min)**.",
        "- Projected per-configuration fitting above sums seven temporary plus",
        "  seven final object fits and the unchanged cached domain fit. It mixes",
        "  historical/new timings, so it is not a controlled speed comparison.",
        "- Inference is summed member prediction time, not total production",
        "  inference including loading and domain forwards.",
        "- All 14 2×2 checkpoints verified: 1,024 head features, 10,250 head",
        "  parameters, 1,183,466 total parameters per CNN. Original mixed-BN",
        "  counters remain 1,440 temporary / 1,760 full-data per BN layer.",
        "- All 20 previous alternative checkpoint hashes, 15 original baseline/",
        "  domain files, fitted domain tensor state, original experiment JSON",
        "  and current A4codes.py are unchanged by this follow-up.",
        "- Five prior metric rows reproduce exactly. Raw metrics, all tau",
        "  candidates, hashes, fixed protocol, frozen calibration, immutable",
        "  history and experiment-ledger entry are saved alongside this report.",
    ]
    warm_path = args.report.with_name(f"{args.report.stem}_warm.json")
    if warm_path.exists():
        warm = json.loads(warm_path.read_text())
        verify_followup(warm)
        assert report["rows"] == warm["rows"]
        assert report["selection"] == warm["selection"]
        assert report["followup_checkpoint_audit"] == warm["followup_checkpoint_audit"]
        assert all(event["hit"] for event in warm["cache_events"])
        assert warm["new_object_fits"] == 0
        lines += [
            f"- Warm replay: **{warm['wall_seconds']:.2f}s**, zero fits,",
            f"  **{len(warm['cache_events'])} cache hits**, six identical metric rows,",
            "  identical selection and checkpoint audit.",
        ]
    lines += [
        "",
        "## Reproduction",
        "```bash",
        ".venv/bin/python experiments/combined/spatial_pooling.py --followup-pool2",
        ".venv/bin/python experiments/combined/spatial_pooling.py --followup-pool2 "
        "--result-name spatial_pooling_2x2_followup_warm",
        ".venv/bin/python experiments/combined/summarize_spatial_pooling_followup.py",
        "```",
        "Original predeclared study: `spatial_pooling_summary.md`.",
    ]
    destination = args.report.with_name(f"{args.report.stem}_summary.md")
    destination.write_text("\n".join(lines) + "\n")
    print(f"Verified follow-up and saved {destination}")


if __name__ == "__main__":
    main()

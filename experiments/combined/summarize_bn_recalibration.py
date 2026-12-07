"""Verify and summarize the isolated, checkpoint-only BN comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


TIMING_FIELDS = {
    "threshold_selection_seconds", "processing_seconds",
    "additional_processing_vs_A_seconds",
}


def verify(report):
    rows = {row["configuration"]: row for row in report["rows"]}
    assert set(rows) == {"A", "B"}
    assert report["new_cnn_fits"] == 0
    assert not report["production_configuration_changed"]
    assert report["original_checkpoint_files_unchanged"] and report["domain_state_unchanged"]
    assert not report["bn_recalibration_uses_out_images"]
    assert not report["bn_recalibration_uses_eval_images"]
    for subset, result in report["recalibration"].items():
        assert subset in ("temporary", "full")
        assert len(result["audits"]) == report["settings"]["n_models"]
        for audit in result["audits"]:
            assert audit["parameters_bitwise_identical"]
            assert audit["original_state_unchanged"] and audit["only_bn_buffers_changed"]
            assert audit["bn_momenta_restored"]
            assert sum(audit["batch_sizes"]) == result["image_count"]
            assert max(audit["batch_sizes"]) - min(audit["batch_sizes"]) <= 1
            assert all(name.endswith((".running_mean", ".running_var", ".num_batches_tracked"))
                       for name in audit["changed_buffers"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("results/combined/bn_recalibration.json"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    rows = verify(report)
    old, new = rows["A"], rows["B"]
    pct = lambda value: f"{100 * value:.4f}%"
    delta = new["assignment_score"] - old["assignment_score"]
    historic = report["historical_production_baseline"]
    lines = [
        "# In-domain-only batch normalization recalibration",
        "",
        "Production is unchanged. No object or domain CNNs were retrained.",
        "A uses the saved production-weight 0.3/7 CNNs with their original BN state;",
        "B uses independent copies, changing only BN running statistics/counters.",
        "",
        "## Protocol",
        "- Same object architecture, anti-loss weight, augmentation recipe, seven",
        "  members, flip TTA, class mapping and shared stratified split.",
        "- Temporary BN pass uses only its original in-domain fitting partition;",
        "  full-data BN pass uses all permitted in-domain training images.",
        "- No evaluation or out-domain images enter BN recalculation.",
        "- Reset running mean/variance/counters, disable dropout, enable training",
        "  only for BN layers, run under `torch.no_grad()`, restore BN momentum",
        "  and evaluation mode afterward.",
        f"- {report['method']}; maximum batch size {report['batch_size']}.",
        "  Balanced random partitions differ by at most one image, avoiding an",
        "  overweight tiny final batch. These are standard cumulative batch",
        "  estimates, not exact whole-dataset population variances.",
        "- Recompute both training-only thresholds with the unchanged conservative",
        f"  FPR budgets {report['calibration_policy']}; freeze before evaluation access.",
        "- Fitted domain CNNs, their BN statistics and all classifier-head state",
        "  are unchanged. Only the object-aware gate threshold may change.",
        "",
        "## Matched calibration provenance",
        "The user chose to leave production's temporary anti-loss fitting scope",
        "unchanged. These are the matching legacy temporary checkpoints: their",
        "original anti-loss fit included all out-domain training images.",
        "In-domain validation is unseen; original out-domain validation exposure",
        "is inherited in both arms, not newly introduced or silently corrected.",
        "BN recalculation itself uses neither validation subset.",
        "",
    ]
    for subset, artifact in report["recalibration"].items():
        audit = artifact["audits"][0]
        lines += [
            f"- {subset}: **{artifact['image_count']}** in-domain fitting images/member;",
            f"  **{audit['batches']}** balanced batches/member, "
            f"batch sizes **{min(audit['batch_sizes'])}–{max(audit['batch_sizes'])}**.",
        ]
    lines += ["", "## Results"]
    for mode, row in rows.items():
        lines += [
            f"### {mode}: {'original BN' if mode == 'A' else 'in-domain-only recalibrated BN'}",
            f"- Held-out in-domain object accuracy: **{pct(row['heldout_in_accuracy'])}**.",
            f"- Object-only eval in/out: **{pct(row['object_only_in_accuracy'])} / "
            f"{pct(row['object_only_out_accuracy'])}**.",
            f"- Gated eval in/out: **{pct(row['in_accuracy'])} / {pct(row['out_accuracy'])}**.",
            f"- Assignment score: **{pct(row['assignment_score'])}**.",
            f"- Out-domain mean max probability: **{row['out_mean_max_probability']:.6f}** "
            "(confidence, not correctness).",
            f"- Tau **{row['tau']:.12g}**; FPR budget **{100*row['selected_fpr_budget']:g}%**.",
            f"- Actual evaluation FPR/FNR: **{pct(row['fpr'])} / {pct(row['fnr'])}**.",
            f"- BN copy/reset/pass/verification: **{row['bn_recalibration_seconds']:.2f}s**;",
            f"  held-out prediction **{row['heldout_prediction_seconds']:.2f}s**,",
            f"  evaluation object inference **{row['inference_seconds']:.2f}s**.",
            f"- Measured processing overhead versus A: "
            f"**{row['additional_processing_vs_A_seconds']:+.2f}s**.",
            "",
        ]
    audits = [audit for artifact in report["recalibration"].values() for audit in artifact["audits"]]
    lines += [
        "## Interpretation",
        f"- Score change B−A: **{100*delta:+.4f} percentage points**.",
        f"- Held-out in accuracy change: "
        f"**{100*(new['heldout_in_accuracy']-old['heldout_in_accuracy']):+.4f} points**.",
        f"- Object-only in eval change: "
        f"**{100*(new['object_only_in_accuracy']-old['object_only_in_accuracy']):+.4f} points**.",
        ("- BN recalibration improved this paired score; review before considering adoption."
         if delta > 0 else
         "- BN recalibration did not improve this paired score; retain the current configuration."),
        "- This tests post-training statistics replacement, not training with",
        "  out-domain BN updates prevented. Learned weights may be co-adapted",
        "  to the original mixed-domain statistics.",
        "- One fixed dataset/split/seed committee; not an independent training replication.",
        f"- Fresh A versus historical saved production score: "
        f"**{pct(old['assignment_score'])} / {pct(historic['assignment_score'])}**.",
        "",
        "## Verification and runtime",
        f"- **{len(audits)}** object CNN copies verified, "
        f"**{sum(len(a['parameter_hashes']) for a in audits)}** parameter tensors byte-hashed.",
        f"- **{sum(len(a['changed_buffers']) for a in audits)}** changed buffers, all BN running "
        "means/variances/counters. No affine parameter or other buffer changed.",
        "- Original object checkpoints and the domain checkpoint retain identical",
        "  file SHA-256 hashes; in-memory original/domain state is also unchanged.",
        f"- Runtime: **{report['runtime']}**. Requirements-matching dependency stack;",
        "  reused checkpoints were originally trained with PyTorch 2.5.1.",
        f"- Shared experiment wall: **{report['wall_seconds']:.2f}s**.",
        "- Timing is local, not a Colab T4 benchmark. Cached artifacts retain",
        "  their original operation times; warm-run wall is separate.",
        "- No new assignment training-runtime projection is needed: new CNN fits = 0.",
        "- Raw metrics, training-only threshold candidates, split indices and all",
        "  tensor/file-hash audits are in `bn_recalibration.json` and immutable history;",
        "  headline metrics are indexed in the existing experiment ledger.",
    ]
    warm_path = args.report.with_name(f"{args.report.stem}_warm.json")
    if warm_path.exists():
        warm = json.loads(warm_path.read_text())
        verify(warm)
        clean = lambda row: {k: v for k, v in row.items() if k not in TIMING_FIELDS}
        assert [clean(row) for row in report["rows"]] == [clean(row) for row in warm["rows"]]
        assert report["recalibration"] == warm["recalibration"]
        assert all(event["hit"] for event in warm["cache_events"])
        lines += [
            f"- Warm replay: **{warm['wall_seconds']:.2f}s**, all "
            f"**{len(warm['cache_events'])}** cache lookups hit. All non-timing metrics,",
            "  thresholds and recalibrated state audits reproduce exactly.",
        ]
    destination = args.report.with_name("bn_recalibration_summary.md")
    destination.write_text("\n".join(lines) + "\n")
    print(f"Verified A/B comparison; saved {destination}")


if __name__ == "__main__":
    main()

"""Compare handcrafted/sklearn domain candidates vs CNN ensemble baseline.

Selection uses training holdout only (TPR@low FPR, ROC-AUC). Eval folders are
for reporting end-to-end domain metrics and are never used for fitting or τ.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from A4codes import (
    domain_accuracy,
    domain_separation_metrics,
    load_labelled_folder,
    load_unlabelled_folder,
    predict_domain_score,
    train_domain_adaptive,
    train_domain_classifier,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--resize-mode", type=str, default="pad")
    parser.add_argument("--out-dir", type=Path, default=_ROOT / "results" / "domain")
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Only train the locked CNN ensemble baseline (no adaptive sweep)",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = args.data_root
    mode = args.resize_mode
    size = args.size

    in_tr, _, _ = load_labelled_folder(root / "in-domain-train", size, mode)
    out_tr = load_unlabelled_folder(root / "out-domain-train", size, mode)
    in_ev, _, _ = load_labelled_folder(root / "in-domain-eval", size, mode)
    out_ev = load_unlabelled_folder(root / "out-domain-eval", size, mode)

    rows: list[dict] = []

    def eval_row(name: str, clf, train_s: float) -> dict:
        # Holdout-style probe on train folders (includes train samples — reporting only).
        train_m = domain_accuracy(clf, in_images=in_tr, out_images=out_tr)
        eval_m = domain_accuracy(clf, in_images=in_ev, out_images=out_ev)
        s_in = predict_domain_score(clf, in_ev)
        s_out = predict_domain_score(clf, out_ev)
        sep = domain_separation_metrics(s_in, s_out)
        row = {
            "candidate": name,
            "backend": clf.backend,
            "feature_set": "+".join(clf.feature_set) if clf.feature_set else "cnn_score",
            "train_s": round(train_s, 1),
            "tau": clf.threshold,
            "selected_max_fpr": clf.selected_max_fpr,
            "holdout_primary": clf.selection_metrics.get("primary"),
            "holdout_auc": clf.selection_metrics.get("roc_auc"),
            "holdout_tpr_at_5": clf.selection_metrics.get("tpr_at_fpr_5"),
            "gating_disabled": clf.selection_metrics.get("gating_disabled", 0.0),
            "eval_fpr": eval_m["fpr"],
            "eval_fnr": eval_m["fnr"],
            "eval_tpr": 1.0 - eval_m["fnr"],
            "eval_acc": eval_m["domain_acc"],
            "eval_auc": sep["roc_auc"],
            "eval_tpr_at_1": sep.get("tpr_at_fpr_1"),
            "eval_tpr_at_2": sep.get("tpr_at_fpr_2"),
            "eval_tpr_at_5": sep.get("tpr_at_fpr_5"),
            "eval_primary": sep["primary"],
            "train_probe_fpr": train_m["fpr"],
            "train_probe_fnr": train_m["fnr"],
        }
        rows.append(row)
        print(
            f"{name:40s}  "
            f"eval_fpr={row['eval_fpr']:.3f} fnr={row['eval_fnr']:.3f} "
            f"auc={row['eval_auc']:.3f} tpr@5%={row['eval_tpr_at_5']:.3f}  "
            f"tau={row['tau']:.4f} budget={row['selected_max_fpr']:.2f}  "
            f"{train_s:.0f}s"
        )
        return row

    if args.baseline_only:
        t0 = time.perf_counter()
        baseline = train_domain_classifier(
            in_tr,
            out_tr,
            size=size,
            resize_mode=mode,
            epochs=args.epochs,
            seed=args.seed,
            max_fpr="auto",
            score_mode="proba",
            ensemble_seeds=(args.seed, args.seed + 1, args.seed + 2),
        )
        eval_row("cnn_ensemble_proba_baseline", baseline, time.perf_counter() - t0)
    else:
        t0 = time.perf_counter()
        adaptive = train_domain_adaptive(
            in_tr,
            out_tr,
            size=size,
            resize_mode=mode,
            epochs=args.epochs,
            seed=args.seed,
            max_fpr="auto",
            include_cnn_baseline=True,
        )
        total_s = time.perf_counter() - t0
        print(f"\nSelected: {adaptive.candidate_name}")
        print(f"Holdout metrics: {adaptive.selection_metrics}")
        print(f"Total adaptive train: {total_s:.1f}s\n")

        # Report every candidate's holdout metrics, then eval the winner.
        for crow in adaptive.candidate_rows:
            if "error" in crow:
                print(f"  FAIL {crow['candidate']}: {crow['error']}")
                continue
            print(
                f"  holdout {crow['candidate']:40s}  "
                f"primary={crow.get('primary', float('nan')):.4f}  "
                f"auc={crow.get('roc_auc', float('nan')):.3f}  "
                f"tpr@1={crow.get('tpr_at_fpr_1', float('nan')):.3f}  "
                f"tpr@2={crow.get('tpr_at_fpr_2', float('nan')):.3f}  "
                f"tpr@5={crow.get('tpr_at_fpr_5', float('nan')):.3f}  "
                f"{crow.get('train_s', 0):.1f}s"
            )
            rows.append(
                {
                    "stage": "holdout_select",
                    **{k: v for k, v in crow.items() if k != "error"},
                }
            )

        eval_row(f"adaptive_winner:{adaptive.candidate_name}", adaptive, total_s)

        # Also retrain locked CNN baseline alone for an apples-to-apples eval compare
        # (adaptive already includes CNN on the shared split; this matches prior harness).
        t0 = time.perf_counter()
        baseline = train_domain_classifier(
            in_tr,
            out_tr,
            size=size,
            resize_mode=mode,
            epochs=args.epochs,
            seed=args.seed,
            max_fpr="auto",
            score_mode="proba",
            ensemble_seeds=(args.seed, args.seed + 1, args.seed + 2),
        )
        eval_row("cnn_ensemble_proba_baseline", baseline, time.perf_counter() - t0)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = args.out_dir / f"domain_features_{stamp}.csv"
    latest_csv = args.out_dir / "domain_features_latest.csv"
    md_path = args.out_dir / "domain_features_latest.md"
    json_path = args.out_dir / "domain_features_latest.json"

    # Flatten for CSV: only eval rows + holdout rows that are plain dicts.
    flat_fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in flat_fields:
                flat_fields.append(k)
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=flat_fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in flat_fields})
    latest_csv.write_text(csv_path.read_text())

    eval_rows = [r for r in rows if "eval_fpr" in r]
    eval_rows = sorted(eval_rows, key=lambda r: r.get("eval_primary", 0.0), reverse=True)
    lines = [
        "# Domain feature / adaptive selection",
        "",
        f"Generated: {stamp} UTC",
        "",
        "| candidate | eval FPR | eval FNR | eval AUC | TPR@5%FPR | tau | budget | train_s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in eval_rows:
        lines.append(
            f"| {r['candidate']} | {r['eval_fpr']:.3f} | {r['eval_fnr']:.3f} | "
            f"{r['eval_auc']:.3f} | {r['eval_tpr_at_5']:.3f} | {r['tau']:.4f} | "
            f"{r['selected_max_fpr']:.2f} | {r['train_s']} |"
        )
    md_path.write_text("\n".join(lines) + "\n")
    json_path.write_text(json.dumps(rows, indent=2, default=str))
    print(f"\nwrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()

"""Train domain CNN once, sweep max_fpr / τ, write results (local only)."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from A4codes import (
    calibrate_threshold,
    domain_accuracy,
    load_labelled_folder,
    load_unlabelled_folder,
    predict_domain_proba,
    train_domain_from_folders,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument(
        "--max-fprs",
        type=float,
        nargs="+",
        default=[0.05, 0.10, 0.15, 0.20, 0.30],
    )
    parser.add_argument("--out-dir", type=Path, default=_ROOT / "results" / "domain")
    args = parser.parse_args()

    root = args.data_root
    in_train = root / "in-domain-train"
    out_train = root / "out-domain-train"
    in_eval = root / "in-domain-eval"
    out_eval = root / "out-domain-eval"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    # Train once; initial τ is overwritten per budget below.
    clf = train_domain_from_folders(
        in_train,
        out_train,
        epochs=args.epochs,
        max_fpr=args.max_fprs[0],
        seed=args.seed,
        val_fraction=args.val_fraction,
    )
    train_s = time.perf_counter() - t0

    # Rebuild the same held-out in-domain split used inside train_domain_classifier.
    in_images, _, _ = load_labelled_folder(in_train, clf.size, clf.resize_mode)
    g = torch.Generator().manual_seed(args.seed)
    in_idx = torch.randperm(len(in_images), generator=g)
    n_in_val = max(1, int(round(len(in_images) * args.val_fraction)))
    val_in_images = in_images[in_idx[:n_in_val]]
    p_in_val = predict_domain_proba(clf, val_in_images)

    rows = []
    for max_fpr in args.max_fprs:
        clf.threshold = calibrate_threshold(p_in_val, max_fpr=max_fpr)
        train_m = domain_accuracy(clf, in_dir=in_train, out_dir=out_train)
        eval_m = domain_accuracy(clf, in_dir=in_eval, out_dir=out_eval)
        row = {
            "max_fpr": max_fpr,
            "tau": clf.threshold,
            "train_acc": train_m["domain_acc"],
            "train_fpr": train_m["fpr"],
            "train_fnr": train_m["fnr"],
            "eval_acc": eval_m["domain_acc"],
            "eval_fpr": eval_m["fpr"],
            "eval_fnr": eval_m["fnr"],
            "mean_p_in": eval_m["mean_p_out_in"],
            "mean_p_out": eval_m["mean_p_out_out"],
        }
        rows.append(row)
        print(
            f"max_fpr={max_fpr:.2f}  τ={clf.threshold:.4f}  "
            f"eval_acc={eval_m['domain_acc']:.3f}  "
            f"eval_fpr={eval_m['fpr']:.3f}  eval_fnr={eval_m['fnr']:.3f}"
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = args.out_dir / f"domain_fpr_sweep_{stamp}.csv"
    md_path = args.out_dir / "domain_fpr_sweep_latest.md"
    latest_csv = args.out_dir / "domain_fpr_sweep_latest.csv"

    fieldnames = list(rows[0].keys())
    for path in (csv_path, latest_csv):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    lines = [
        "# Domain classifier — max_fpr sweep",
        "",
        f"- UTC: `{stamp}`",
        f"- epochs: `{args.epochs}`",
        f"- seed: `{args.seed}`",
        f"- train time: `{train_s:.1f}s` (single train, then recalibrate τ)",
        f"- resize: `{clf.resize_mode}`, size: `{clf.size}`",
        "",
        "Assignment note: graders do **not** score domain acc/FPR/FNR.",
        "They score `in_acc - 0.4 * |out_acc - 0.1|` after full gated object prediction.",
        "These metrics only help us tune the domain gate.",
        "",
        "| max_fpr | τ | eval acc | eval FPR | eval FNR | mean p_in | mean p_out |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['max_fpr']:.2f} | {r['tau']:.4f} | {r['eval_acc']:.3f} | "
            f"{r['eval_fpr']:.3f} | {r['eval_fnr']:.3f} | {r['mean_p_in']:.3f} | {r['mean_p_out']:.3f} |"
        )
    lines.append("")
    lines.append(f"CSV: `{csv_path.relative_to(_ROOT)}`")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {md_path}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()

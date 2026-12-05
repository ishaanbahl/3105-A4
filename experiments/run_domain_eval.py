"""Train/evaluate the domain classifier alone (local harness; do not submit)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from A4codes import domain_accuracy, train_domain_from_folders


def main() -> None:
    parser = argparse.ArgumentParser(description="Train domain classifier and report metrics")
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument(
        "--max-fpr",
        default="auto",
        help="FPR budget as a float, or 'auto' to select on a train holdout",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.data_root
    max_fpr: float | str
    if isinstance(args.max_fpr, str) and args.max_fpr.lower() == "auto":
        max_fpr = "auto"
    else:
        max_fpr = float(args.max_fpr)

    in_train = root / "in-domain-train"
    out_train = root / "out-domain-train"
    in_eval = root / "in-domain-eval"
    out_eval = root / "out-domain-eval"

    t0 = time.perf_counter()
    clf = train_domain_from_folders(
        in_train,
        out_train,
        epochs=args.epochs,
        max_fpr=max_fpr,
        seed=args.seed,
        adaptive=True,
    )
    train_s = time.perf_counter() - t0

    holdout = domain_accuracy(clf, in_dir=in_train, out_dir=out_train)
    eval_m = domain_accuracy(clf, in_dir=in_eval, out_dir=out_eval)

    print(f"train time: {train_s:.1f}s")
    print(f"selected max_fpr: {clf.selected_max_fpr:.2f}")
    print(f"threshold τ: {clf.threshold:.4f}")
    print(
        "train-folder probe: "
        f"acc={holdout['domain_acc']:.3f}  fpr={holdout['fpr']:.3f}  fnr={holdout['fnr']:.3f}"
    )
    print(
        "eval folders:       "
        f"acc={eval_m['domain_acc']:.3f}  fpr={eval_m['fpr']:.3f}  fnr={eval_m['fnr']:.3f}  "
        f"mean_p_in={eval_m['mean_p_out_in']:.3f}  mean_p_out={eval_m['mean_p_out_out']:.3f}"
    )


if __name__ == "__main__":
    main()

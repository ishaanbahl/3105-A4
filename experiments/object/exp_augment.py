"""Compares data augmentation settings for the object classifier alone (not submitted).

Usage: python experiments/object/exp_augment.py [--set first|gentle] [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import statistics
import time
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from A4codes import load_labelled_folder, object_accuracy, train_object_classifier

# (label, augmentations, epochs, crop_scale) for each configuration tried, grouped by experiment.
CONFIG_SETS = {
    "first": [
        ("none", (), 40, (0.6, 1.0)),
        ("flip", ("flip",), 40, (0.6, 1.0)),
        ("flip+crop", ("flip", "crop"), 40, (0.6, 1.0)),
        ("flip+crop+color", ("flip", "crop", "color"), 40, (0.6, 1.0)),
        ("flip+crop+color, 80 ep", ("flip", "crop", "color"), 80, (0.6, 1.0)),
    ],
    "gentle": [
        ("flip, 80 ep", ("flip",), 80, (0.8, 1.0)),
        ("flip+crop 0.8, 40 ep", ("flip", "crop"), 40, (0.8, 1.0)),
        ("flip+crop 0.8, 80 ep", ("flip", "crop"), 80, (0.8, 1.0)),
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--set", choices=list(CONFIG_SETS), default="first")
    args = parser.parse_args()

    images, labels, names = load_labelled_folder(args.data_root / "in-domain-train")
    rows = []
    for label, ops, epochs, crop_scale in CONFIG_SETS[args.set]:
        runs = []
        for seed in args.seeds:
            t0 = time.perf_counter()
            clf = train_object_classifier(images, labels, names, epochs=epochs, augment=ops,
                                          crop_scale=crop_scale, seed=seed)
            secs = time.perf_counter() - t0
            train_acc = object_accuracy(clf, args.data_root / "in-domain-train")
            in_acc = object_accuracy(clf, args.data_root / "in-domain-eval")
            out_acc = object_accuracy(clf, args.data_root / "out-domain-eval")
            runs.append((train_acc, in_acc, out_acc, secs))
            print(f"{label:24s} seed={seed}  train={train_acc:.3f}  in-eval={in_acc:.3f}  "
                  f"out-eval={out_acc:.3f}  {secs:.0f}s", flush=True)
        rows.append((label, runs))

    def fmt(vals: list[float]) -> str:
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return f"{statistics.mean(vals):.3f} ± {sd:.3f}"

    print("\n| augmentation | train acc | in-domain eval acc | out-domain eval acc | train time |")
    print("|---|---|---|---|---|")
    for label, runs in rows:
        tr, ie, oe, s = zip(*runs)
        print(f"| {label} | {fmt(list(tr))} | {fmt(list(ie))} | {fmt(list(oe))} | {statistics.mean(s):.0f}s |")


if __name__ == "__main__":
    main()

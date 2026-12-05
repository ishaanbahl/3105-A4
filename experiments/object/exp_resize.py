"""Compares squish / pad / crop resizing for the object classifier alone (not submitted).

Usage: python experiments/object/exp_resize.py [--epochs 40] [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from A4codes import RESIZE_MODES, IMAGE_SIZE, load_labelled_folder, object_accuracy, train_object_classifier


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--modes", nargs="+", default=list(RESIZE_MODES))
    args = parser.parse_args()

    rows = []
    for mode in args.modes:
        images, labels, names = load_labelled_folder(args.data_root / "in-domain-train", IMAGE_SIZE, mode)
        runs = []
        for seed in args.seeds:
            t0 = time.perf_counter()
            clf = train_object_classifier(images, labels, names, resize_mode=mode, epochs=args.epochs, seed=seed)
            secs = time.perf_counter() - t0
            train_acc = object_accuracy(clf, args.data_root / "in-domain-train")
            in_acc = object_accuracy(clf, args.data_root / "in-domain-eval")
            out_acc = object_accuracy(clf, args.data_root / "out-domain-eval")
            runs.append((train_acc, in_acc, out_acc, secs))
            print(f"{mode:6s} seed={seed}  train={train_acc:.3f}  in-eval={in_acc:.3f}  out-eval={out_acc:.3f}  {secs:.0f}s")
        rows.append((mode, runs))

    def fmt(vals: list[float]) -> str:
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return f"{statistics.mean(vals):.3f} ± {sd:.3f}"

    print(f"\n| resize | train acc | in-domain eval acc | out-domain eval acc | train time |")
    print("|---|---|---|---|---|")
    for mode, runs in rows:
        tr, ie, oe, s = zip(*runs)
        print(f"| {mode} | {fmt(list(tr))} | {fmt(list(ie))} | {fmt(list(oe))} | {statistics.mean(s):.0f}s |")


if __name__ == "__main__":
    main()

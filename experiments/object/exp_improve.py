"""Tries image size, extra regularization tricks, and ensembling for the object classifier (not submitted).

Usage:
  python experiments/object/exp_improve.py --stage size
  python experiments/object/exp_improve.py --stage tricks   --size 96
  python experiments/object/exp_improve.py --stage big --seeds 0
  python experiments/object/exp_improve.py --stage ensemble --size 96 --augment trivial flip --label-smoothing 0.1 --mixup 0.2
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


def run_configs(data_root: Path, configs: list[tuple[str, dict]], seeds: list[int]) -> None:
    # Trains and evaluates every (label, train kwargs) config once per seed; prints each run and a summary table.
    cache: dict[int, tuple] = {}
    rows = []
    for label, kwargs in configs:
        size = kwargs["size"]
        if size not in cache:
            cache[size] = load_labelled_folder(data_root / "in-domain-train", size)
        images, labels, names = cache[size]
        runs = []
        for seed in seeds:
            t0 = time.perf_counter()
            clf = train_object_classifier(images, labels, names, seed=seed, **kwargs)
            secs = time.perf_counter() - t0
            train_acc = object_accuracy(clf, data_root / "in-domain-train")
            in_acc = object_accuracy(clf, data_root / "in-domain-eval")
            out_acc = object_accuracy(clf, data_root / "out-domain-eval")
            runs.append((train_acc, in_acc, out_acc, secs))
            print(f"{label:34s} seed={seed:<3d} train={train_acc:.3f}  in-eval={in_acc:.3f}  "
                  f"out-eval={out_acc:.3f}  {secs:.0f}s", flush=True)
        rows.append((label, runs))

    def fmt(vals: tuple[float, ...]) -> str:
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return f"{statistics.mean(vals):.3f} ± {sd:.3f}"

    print("\n| config | train acc | in-domain eval acc | out-domain eval acc | train time |")
    print("|---|---|---|---|---|")
    for label, runs in rows:
        tr, ie, oe, s = zip(*runs)
        print(f"| {label} | {fmt(tr)} | {fmt(ie)} | {fmt(oe)} | {statistics.mean(s):.0f}s |")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--stage", choices=["size", "tricks", "ensemble", "big"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 10, 20])
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--augment", nargs="*", default=["flip"])
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--mixup", type=float, default=0.0)
    args = parser.parse_args()

    flip = ("flip",)
    if args.stage == "size":
        configs = [(f"flip, {s}px", dict(size=s, augment=flip)) for s in (64, 96, 128)]
    elif args.stage == "tricks":
        base = dict(size=args.size, augment=flip)
        configs = [
            (f"flip, {args.size}px", base),
            ("+ label smoothing 0.1", {**base, "label_smoothing": 0.1}),
            ("+ trivialaugment", {**base, "augment": ("trivial", "flip")}),
            ("+ mixup 0.2", {**base, "mixup_alpha": 0.2}),
            ("+ all three", {**base, "augment": ("trivial", "flip"), "label_smoothing": 0.1, "mixup_alpha": 0.2}),
        ]
    elif args.stage == "big":
        zoom = dict(size=64, augment=("flip", "crop"), crop_scale=(0.8, 1.0), label_smoothing=0.1, epochs=150)
        sgd = dict(optimizer="sgd", lr=0.05, weight_decay=5e-4)
        configs = [
            ("small, flip+zoom, 150 ep", zoom),
            ("small, flip+zoom, 150 ep, sgd", {**zoom, **sgd}),
            ("small w64, flip+zoom, 150 ep", {**zoom, "width": 64}),
            ("resnet, flip+zoom, 150 ep", {**zoom, "arch": "resnet"}),
            ("resnet, flip+zoom, 150 ep, sgd", {**zoom, **sgd, "arch": "resnet"}),
            ("resnet, flip+zoom0.6+color, 200 ep, sgd",
             {**zoom, **sgd, "arch": "resnet", "augment": ("flip", "crop", "color"), "crop_scale": (0.6, 1.0),
              "epochs": 200}),
        ]
    else:
        base = dict(size=args.size, augment=tuple(args.augment),
                    label_smoothing=args.label_smoothing, mixup_alpha=args.mixup)
        configs = [
            ("best single model", base),
            ("+ test-time flip", {**base, "tta": True}),
            ("3-model committee", {**base, "n_models": 3}),
            ("3-model committee + test-time flip", {**base, "n_models": 3, "tta": True}),
        ]
    run_configs(args.data_root, configs, args.seeds)


if __name__ == "__main__":
    main()

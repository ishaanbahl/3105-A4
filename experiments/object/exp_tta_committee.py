"""Compare object committee size + multi-crop TTA on in-domain eval only."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from A4codes import RANDOM_SEED, load_labelled_folder, object_accuracy, train_object_classifier


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    root = args.data_root

    images, labels, names = load_labelled_folder(root / "in-domain-train", 64, "squish")
    base = dict(
        size=64,
        resize_mode="squish",
        epochs=40,
        augment=("flip",),
        label_smoothing=0.1,
        seed=args.seed,
    )
    configs = [
        ("3 models + flip TTA (old)", {**base, "n_models": 3, "tta": True, "tta_crop_scale": None}),
        ("5 models + flip TTA", {**base, "n_models": 5, "tta": True, "tta_crop_scale": None}),
        ("5 models + flip+center TTA (new)", {**base, "n_models": 5, "tta": True, "tta_crop_scale": 0.875}),
    ]

    print(f"{'config':40s}  train   in-eval  secs")
    for label, kwargs in configs:
        t0 = time.perf_counter()
        clf = train_object_classifier(images, labels, names, **kwargs)
        dt = time.perf_counter() - t0
        train_acc = object_accuracy(clf, root / "in-domain-train")
        in_acc = object_accuracy(clf, root / "in-domain-eval")
        print(f"{label:40s}  {train_acc:.3f}   {in_acc:.3f}    {dt:.0f}s")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from A4codes import compute_accuracy, learn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A4 learn + evaluate on handout data")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=_ROOT / "data",
        help="Directory containing in/out-domain train/eval folders",
    )
    args = parser.parse_args()
    root: Path = args.data_root

    in_train = root / "in-domain-train"
    out_train = root / "out-domain-train"
    in_eval = root / "in-domain-eval"
    out_eval = root / "out-domain-eval"

    for p in (in_train, out_train, in_eval, out_eval):
        if not p.exists():
            raise FileNotFoundError(f"Missing dataset folder: {p}")

    t0 = time.perf_counter()
    model = learn(str(in_train), str(out_train))
    train_s = time.perf_counter() - t0

    in_acc = compute_accuracy(str(in_eval), model)
    out_acc = compute_accuracy(str(out_eval), model)
    score = in_acc - 0.4 * abs(out_acc - 0.1)

    print(f"train time: {train_s:.1f}s")
    print(f"in-domain accuracy:  {in_acc:.4f}")
    print(f"out-domain accuracy: {out_acc:.4f}")
    print(f"score (in - 0.4*|out-0.1|): {score:.4f}")


if __name__ == "__main__":
    main()

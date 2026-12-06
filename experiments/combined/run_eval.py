from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from A4codes import OBJECT_SETTINGS, RANDOM_SEED, compute_accuracy, domain_accuracy, learn
from experiment_tracking import record_run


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
    domain = (
        {"fpr": 0.0, "fnr": 1.0} if model.dom.gating_disabled
        else domain_accuracy(model.dom, in_dir=in_eval, out_dir=out_eval)
    )
    result = {
        "in_accuracy": in_acc, "out_accuracy": out_acc, "assignment_score": score,
        "train_seconds": train_s, "total_seconds": time.perf_counter() - t0,
        "fpr": domain["fpr"], "fnr": domain["fnr"], "tau": model.dom.threshold,
        "selected_fpr_budget": model.dom.selected_max_fpr,
        "domain_candidate": model.dom.candidate_name,
        "gating_disabled": model.dom.gating_disabled,
        "object_models": len(model.obj.nets),
        "settings": dict(OBJECT_SETTINGS), "seed": RANDOM_SEED,
    }
    output = _ROOT / "results" / "combined" / "full_eval_latest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    record_run("full_eval", result, output.parent, source_file=output)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"FPR={domain['fpr']:.4f} FNR={domain['fnr']:.4f} "
          f"tau={model.dom.threshold:.6g} budget={model.dom.selected_max_fpr:.2f}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

"""Domain-only general improvements: resize/size, score mode, ensemble."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from A4codes import (
    domain_accuracy,
    load_labelled_folder,
    load_unlabelled_folder,
    train_domain_classifier,
)


def eval_domain(clf, in_x, out_x) -> dict[str, float]:
    m = domain_accuracy(clf, in_images=in_x, out_images=out_x)
    return {
        "domain_acc": m["domain_acc"],
        "fpr": m["fpr"],
        "fnr": m["fnr"],
        "tpr": 1.0 - m["fnr"],
        "mean_p_in": m["mean_p_out_in"],
        "mean_p_out": m["mean_p_out_out"],
        "sep": m["mean_p_out_out"] - m["mean_p_out_in"],
        "tau": m["threshold"],
        "selected_max_fpr": clf.selected_max_fpr,
        # Domain utility used by auto-budget (same λ=2.5).
        "utility": (1.0 - m["fnr"]) - 2.5 * m["fpr"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=_ROOT / "results" / "domain")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = args.data_root

    rows: list[dict] = []

    def run_cfg(size: int, mode: str, score_mode: str, ensemble: bool) -> dict:
        in_tr, _, _ = load_labelled_folder(root / "in-domain-train", size, mode)
        out_tr = load_unlabelled_folder(root / "out-domain-train", size, mode)
        in_ev, _, _ = load_labelled_folder(root / "in-domain-eval", size, mode)
        out_ev = load_unlabelled_folder(root / "out-domain-eval", size, mode)
        seeds = (args.seed, args.seed + 1, args.seed + 2) if ensemble else (args.seed,)
        t0 = time.perf_counter()
        clf = train_domain_classifier(
            in_tr,
            out_tr,
            size=size,
            resize_mode=mode,
            epochs=args.epochs,
            seed=args.seed,
            max_fpr="auto",
            score_mode=score_mode,
            ensemble_seeds=seeds,
        )
        dt = time.perf_counter() - t0
        metrics = eval_domain(clf, in_ev, out_ev)
        row = {
            "size": size,
            "resize_mode": mode,
            "score_mode": score_mode,
            "ensemble": int(ensemble),
            "ensemble_n": len(seeds),
            "train_s": round(dt, 1),
            **metrics,
        }
        rows.append(row)
        print(
            f"size={size} mode={mode:6s} score={score_mode:13s} ens={ensemble}  "
            f"acc={metrics['domain_acc']:.3f} fpr={metrics['fpr']:.3f} "
            f"fnr={metrics['fnr']:.3f} sep={metrics['sep']:.3f} "
            f"util={metrics['utility']:.3f} budget={metrics['selected_max_fpr']:.2f}  {dt:.0f}s"
        )
        return row

    print("=== Phase A: size × resize (proba, single) ===")
    for size in (64, 96):
        for mode in ("squish", "pad", "crop"):
            run_cfg(size, mode, "proba", False)

    best_a = max(rows, key=lambda r: r["utility"])
    size_b, mode_b = best_a["size"], best_a["resize_mode"]
    print(f"\nPhase A winner: size={size_b}, mode={mode_b}\n")

    print("=== Phase B: score modes ===")
    for score_mode in ("proba", "logit_margin", "energy", "mahalanobis"):
        if score_mode == "proba" and size_b == 64 and mode_b == "squish":
            # already have baseline-ish; still rerun for fair compare at winner size/mode
            pass
        run_cfg(size_b, mode_b, score_mode, False)

    phase_b = [r for r in rows if r["size"] == size_b and r["resize_mode"] == mode_b and r["ensemble"] == 0]
    best_b = max(phase_b, key=lambda r: r["utility"])
    score_b = best_b["score_mode"]
    print(f"\nPhase B winner: score_mode={score_b}\n")

    print("=== Phase C: ensemble ===")
    run_cfg(size_b, mode_b, score_b, True)

    rows_sorted = sorted(rows, key=lambda r: r["utility"], reverse=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = args.out_dir / f"domain_general_{stamp}.csv"
    latest_csv = args.out_dir / "domain_general_latest.csv"
    md_path = args.out_dir / "domain_general_latest.md"
    fields = list(rows_sorted[0].keys())
    for path in (csv_path, latest_csv):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_sorted)

    lines = [
        "# Domain general improvement sweep",
        "",
        f"- UTC: `{stamp}`",
        "- Objective: maximize eval utility = TPR - 2.5*FPR (domain-only)",
        "- No handout-specific color rules; CNN + score/ensemble/resize only",
        "",
        "| size | mode | score | ens | acc | FPR | FNR | sep | util | budget |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows_sorted:
        lines.append(
            f"| {r['size']} | {r['resize_mode']} | {r['score_mode']} | {r['ensemble_n']} | "
            f"{r['domain_acc']:.3f} | {r['fpr']:.3f} | {r['fnr']:.3f} | {r['sep']:.3f} | "
            f"{r['utility']:.3f} | {r['selected_max_fpr']:.2f} |"
        )
    best = rows_sorted[0]
    lines += [
        "",
        "**Best:** "
        f"size={best['size']}, mode={best['resize_mode']}, score={best['score_mode']}, "
        f"ensemble_n={best['ensemble_n']} → util={best['utility']:.3f}, "
        f"FPR={best['fpr']:.3f}, FNR={best['fnr']:.3f}, sep={best['sep']:.3f}",
        "",
        f"CSV: `{csv_path.relative_to(_ROOT)}`",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()

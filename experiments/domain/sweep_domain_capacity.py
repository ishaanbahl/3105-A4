"""Sweep domain CNN width / depth; report domain metrics + gated assignment score."""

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
    IMAGE_SIZE,
    RANDOM_SEED,
    domain_accuracy,
    load_labelled_folder,
    load_unlabelled_folder,
    predict_domain_proba,
    predict_proba,
    train_domain_classifier,
    train_object_classifier,
)


def assignment_score(in_acc: float, out_acc: float) -> float:
    return in_acc - 0.4 * abs(out_acc - 0.1)


def hard_gate_preds(
    obj_probs: torch.Tensor, p_out: torch.Tensor, tau: float, generator: torch.Generator
) -> torch.Tensor:
    preds = obj_probs.argmax(dim=1).clone()
    gate = p_out >= tau
    n_gate = int(gate.sum().item())
    if n_gate:
        preds[gate] = torch.randint(0, obj_probs.shape[1], (n_gate,), generator=generator)
    return preds


def gated_acc(
    obj_probs: torch.Tensor,
    p_out: torch.Tensor,
    labels: torch.Tensor,
    tau: float,
    seed: int,
) -> float:
    g = torch.Generator().manual_seed(seed)
    preds = hard_gate_preds(obj_probs, p_out, tau, g)
    return (preds == labels).float().mean().item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data")
    parser.add_argument("--obj-epochs", type=int, default=40)
    parser.add_argument("--domain-epochs", type=int, default=30)
    parser.add_argument("--max-fpr", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--widths", type=int, nargs="+", default=[16, 32, 48, 64])
    parser.add_argument("--blocks", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--out-dir", type=Path, default=_ROOT / "results" / "domain")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = args.data_root

    in_tr_x, in_tr_y, names = load_labelled_folder(root / "in-domain-train", IMAGE_SIZE, "squish")
    out_tr_x = load_unlabelled_folder(root / "out-domain-train", IMAGE_SIZE, "squish")
    in_ev_x, in_ev_y, _ = load_labelled_folder(root / "in-domain-eval", IMAGE_SIZE, "squish")
    out_ev_x, out_ev_y, _ = load_labelled_folder(root / "out-domain-eval", IMAGE_SIZE, "squish")

    t0 = time.perf_counter()
    obj = train_object_classifier(
        in_tr_x, in_tr_y, names, epochs=args.obj_epochs, seed=args.seed, resize_mode="squish"
    )
    t_obj = time.perf_counter() - t0
    obj_in = predict_proba(obj, in_ev_x)
    obj_out = predict_proba(obj, out_ev_x)
    base_in = (obj_in.argmax(1) == in_ev_y).float().mean().item()
    base_out = (obj_out.argmax(1) == out_ev_y).float().mean().item()
    base_score = assignment_score(base_in, base_out)

    rows = []
    for width in args.widths:
        for num_blocks in args.blocks:
            t1 = time.perf_counter()
            dom = train_domain_classifier(
                in_tr_x,
                out_tr_x,
                epochs=args.domain_epochs,
                seed=args.seed,
                max_fpr=args.max_fpr,
                width=width,
                num_blocks=num_blocks,
            )
            dt = time.perf_counter() - t1
            metrics = domain_accuracy(
                dom, in_images=in_ev_x, out_images=out_ev_x
            )
            p_in = predict_domain_proba(dom, in_ev_x)
            p_out = predict_domain_proba(dom, out_ev_x)
            in_acc = gated_acc(obj_in, p_in, in_ev_y, dom.threshold, args.seed)
            out_acc = gated_acc(obj_out, p_out, out_ev_y, dom.threshold, args.seed + 1)
            score = assignment_score(in_acc, out_acc)
            row = {
                "width": width,
                "num_blocks": num_blocks,
                "train_s": round(dt, 1),
                "tau": dom.threshold,
                "domain_acc": metrics["domain_acc"],
                "eval_fpr": metrics["fpr"],
                "eval_fnr": metrics["fnr"],
                "mean_p_in": metrics["mean_p_out_in"],
                "mean_p_out": metrics["mean_p_out_out"],
                "sep": metrics["mean_p_out_out"] - metrics["mean_p_out_in"],
                "in_acc": in_acc,
                "out_acc": out_acc,
                "score": score,
                "delta_vs_object_only": score - base_score,
            }
            rows.append(row)
            print(
                f"w={width:<2} blocks={num_blocks}  sep={row['sep']:.3f}  "
                f"fnr={row['eval_fnr']:.3f}  score={score:.3f}  "
                f"(Δ={row['delta_vs_object_only']:+.3f})  {dt:.0f}s"
            )

    rows.sort(key=lambda r: r["score"], reverse=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = args.out_dir / f"domain_capacity_{stamp}.csv"
    latest_csv = args.out_dir / "domain_capacity_latest.csv"
    md_path = args.out_dir / "domain_capacity_latest.md"

    fields = list(rows[0].keys())
    for path in (csv_path, latest_csv):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    lines = [
        "# Domain CNN capacity sweep",
        "",
        f"- UTC: `{stamp}`",
        f"- object-only: in={base_in:.3f} out={base_out:.3f} score={base_score:.3f} ({t_obj:.0f}s)",
        f"- domain epochs: `{args.domain_epochs}`, max_fpr: `{args.max_fpr}`, seed: `{args.seed}`",
        "",
        "| width | blocks | sep | eval FNR | eval FPR | in_acc | out_acc | score | Δ vs obj |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['width']} | {r['num_blocks']} | {r['sep']:.3f} | {r['eval_fnr']:.3f} | "
            f"{r['eval_fpr']:.3f} | {r['in_acc']:.3f} | {r['out_acc']:.3f} | {r['score']:.3f} | "
            f"{r['delta_vs_object_only']:+.3f} |"
        )
    best = rows[0]
    lines += [
        "",
        f"**Best by score:** width={best['width']}, blocks={best['num_blocks']} "
        f"(score={best['score']:.3f}, sep={best['sep']:.3f}, FNR={best['eval_fnr']:.3f})",
        "",
        f"CSV: `{csv_path.relative_to(_ROOT)}`",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()

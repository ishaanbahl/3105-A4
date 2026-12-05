"""Train domain (+ object); compare auto-selected FPR budgets to fixed ones."""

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
    FPR_BUDGETS,
    IMAGE_SIZE,
    RANDOM_SEED,
    assignment_score,
    auto_select_fpr_budget,
    auto_select_fpr_budget_domain,
    calibrate_threshold,
    domain_accuracy,
    load_labelled_folder,
    load_unlabelled_folder,
    predict_domain_proba,
    predict_proba,
    train_domain_classifier,
    train_object_classifier,
)


def gated_split_acc(obj_probs, p_out, labels, tau, seed):
    g = torch.Generator().manual_seed(seed)
    preds = obj_probs.argmax(dim=1).clone()
    gate = p_out >= tau
    n = int(gate.sum().item())
    if n:
        preds[gate] = torch.randint(0, obj_probs.shape[1], (n,), generator=g)
    return (preds == labels).float().mean().item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data")
    parser.add_argument("--obj-epochs", type=int, default=40)
    parser.add_argument("--domain-epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--out-dir", type=Path, default=_ROOT / "results" / "combined")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = args.data_root

    in_tr_x, in_tr_y, names = load_labelled_folder(root / "in-domain-train", IMAGE_SIZE, "squish")
    out_tr_x = load_unlabelled_folder(root / "out-domain-train", IMAGE_SIZE, "squish")
    in_ev_x, in_ev_y, _ = load_labelled_folder(root / "in-domain-eval", IMAGE_SIZE, "squish")
    out_ev_x, out_ev_y, _ = load_labelled_folder(root / "out-domain-eval", IMAGE_SIZE, "squish")

    g = torch.Generator().manual_seed(args.seed)
    in_perm = torch.randperm(len(in_tr_x), generator=g)
    out_perm = torch.randperm(len(out_tr_x), generator=g)
    n_in_val = max(1, int(round(len(in_tr_x) * 0.2)))
    n_out_val = max(1, int(round(len(out_tr_x) * 0.2)))
    in_val_x, in_val_y = in_tr_x[in_perm[:n_in_val]], in_tr_y[in_perm[:n_in_val]]
    out_val_x = out_tr_x[out_perm[:n_out_val]]

    t0 = time.perf_counter()
    obj = train_object_classifier(in_tr_x, in_tr_y, names, epochs=args.obj_epochs, seed=args.seed)
    # Train weights only; threshold set below via auto selectors.
    dom = train_domain_classifier(
        in_tr_x, out_tr_x, epochs=args.domain_epochs, seed=args.seed, max_fpr=0.10
    )
    train_s = time.perf_counter() - t0

    p_in_val = predict_domain_proba(dom, in_val_x)
    p_out_val = predict_domain_proba(dom, out_val_x)
    obj_in_val = predict_proba(obj, in_val_x)
    obj_out_val = predict_proba(obj, out_val_x)

    tau_d, bud_d, _ = auto_select_fpr_budget_domain(p_in_val, p_out_val, FPR_BUDGETS)
    tau_o, bud_o, rows_o = auto_select_fpr_budget(
        p_in_val, p_out_val, obj_in_val, in_val_y, obj_out_val, FPR_BUDGETS, args.seed
    )

    # What train_domain_classifier(..., max_fpr='auto') would pick (domain-only).
    dom_auto = train_domain_classifier(
        in_tr_x, out_tr_x, epochs=args.domain_epochs, seed=args.seed, max_fpr="auto"
    )

    obj_in_ev = predict_proba(obj, in_ev_x)
    obj_out_ev = predict_proba(obj, out_ev_x)
    p_in_ev = predict_domain_proba(dom, in_ev_x)
    p_out_ev = predict_domain_proba(dom, out_ev_x)

    eval_rows = []
    for budget in FPR_BUDGETS:
        tau = calibrate_threshold(p_in_val, max_fpr=float(budget))
        dom.threshold = tau
        m = domain_accuracy(dom, in_images=in_ev_x, out_images=out_ev_x)
        in_acc = gated_split_acc(obj_in_ev, p_in_ev, in_ev_y, tau, args.seed)
        out_acc = gated_split_acc(obj_out_ev, p_out_ev, out_ev_y, tau, args.seed + 1)
        eval_rows.append(
            {
                "max_fpr": float(budget),
                "tau": tau,
                "eval_fpr": m["fpr"],
                "eval_fnr": m["fnr"],
                "in_acc": in_acc,
                "out_acc": out_acc,
                "score": assignment_score(in_acc, out_acc),
            }
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = args.out_dir / f"auto_budget_{stamp}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
        w.writeheader()
        w.writerows(eval_rows)

    def score_for(budget: float) -> float:
        return next(r["score"] for r in eval_rows if r["max_fpr"] == float(budget))

    lines = [
        "# Auto FPR budget selection",
        "",
        f"- UTC: `{stamp}`",
        f"- train time: `{train_s:.1f}s` (+ one extra domain train for max_fpr='auto')",
        f"- `train_domain_classifier(..., max_fpr='auto')` picked: "
        f"max_fpr=`{dom_auto.selected_max_fpr:.2f}`, τ=`{dom_auto.threshold:.4f}`",
        f"- domain-only selector on holdout: max_fpr=`{bud_d:.2f}`, τ=`{tau_d:.4f}` "
        f"(eval score `{score_for(bud_d):.3f}`)",
        f"- object-aware selector on holdout: max_fpr=`{bud_o:.2f}`, τ=`{tau_o:.4f}` "
        f"(eval score `{score_for(bud_o):.3f}`)",
        "",
        "## Object-aware holdout proxy",
        "",
        "| max_fpr | τ | in_acc_proxy | out_acc_proxy | score_proxy |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in rows_o:
        lines.append(
            f"| {r['max_fpr']:.2f} | {r['tau']:.4f} | {r['in_acc_proxy']:.3f} | "
            f"{r['out_acc_proxy']:.3f} | {r['score_proxy']:.3f} |"
        )
    lines += [
        "",
        "## Eval assignment scores",
        "",
        "| max_fpr | τ | FPR | FNR | in_acc | out_acc | score | note |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in eval_rows:
        notes = []
        if r["max_fpr"] == float(bud_d):
            notes.append("domain-auto")
        if r["max_fpr"] == float(bud_o):
            notes.append("object-auto")
        if r["max_fpr"] == float(dom_auto.selected_max_fpr):
            notes.append("train-auto")
        lines.append(
            f"| {r['max_fpr']:.2f} | {r['tau']:.4f} | {r['eval_fpr']:.3f} | {r['eval_fnr']:.3f} | "
            f"{r['in_acc']:.3f} | {r['out_acc']:.3f} | {r['score']:.3f} | "
            f"{','.join(notes)} |"
        )
    lines += ["", f"CSV: `{csv_path.relative_to(_ROOT)}`", ""]
    md_path = args.out_dir / "auto_budget_latest.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

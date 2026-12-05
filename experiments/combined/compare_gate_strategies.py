"""Compare domain-gating strategies on the real assignment score (local only).

Trains object + domain once, then evaluates:
  - object-only (no gate)
  - hard gate by max_fpr / max_fnr / fixed τ
  - soft mix: (1-p_out)*object + p_out*uniform
  - τ chosen to maximize a train-holdout proxy score

Usage:
  python experiments/combined/compare_gate_strategies.py --obj-epochs 40 --domain-epochs 30
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from A4codes import (
    IMAGE_SIZE,
    RANDOM_SEED,
    calibrate_threshold,
    load_labelled_folder,
    load_unlabelled_folder,
    predict_domain_proba,
    predict_proba,
    train_domain_classifier,
    train_object_classifier,
)


def assignment_score(in_acc: float, out_acc: float) -> float:
    return in_acc - 0.4 * abs(out_acc - 0.1)


def accuracy(preds: torch.Tensor, labels: torch.Tensor) -> float:
    return (preds == labels).float().mean().item()


def hard_gate_preds(
    obj_probs: torch.Tensor,
    p_out: torch.Tensor,
    tau: float,
    generator: torch.Generator,
) -> torch.Tensor:
    # If p_out >= τ, sample a uniform class; else argmax object probs.
    n_classes = obj_probs.shape[1]
    preds = obj_probs.argmax(dim=1).clone()
    gate = p_out >= tau
    n_gate = int(gate.sum().item())
    if n_gate > 0:
        preds[gate] = torch.randint(0, n_classes, (n_gate,), generator=generator)
    return preds


def soft_mix_preds(obj_probs: torch.Tensor, p_out: torch.Tensor, power: float = 1.0) -> torch.Tensor:
    # Mix object distribution with uniform using w = p_out**power as out weight.
    n_classes = obj_probs.shape[1]
    w = p_out.clamp(0, 1).pow(power).unsqueeze(1)
    uniform = torch.full_like(obj_probs, 1.0 / n_classes)
    mixed = (1.0 - w) * obj_probs + w * uniform
    return mixed.argmax(dim=1)


def eval_split(
    name: str,
    obj_probs: torch.Tensor,
    p_out: torch.Tensor,
    labels: torch.Tensor,
    mode: str,
    tau: float = 1.0,
    power: float = 1.0,
    seed: int = 0,
) -> float:
    g = torch.Generator().manual_seed(seed)
    if mode == "object_only":
        preds = obj_probs.argmax(dim=1)
    elif mode == "hard":
        preds = hard_gate_preds(obj_probs, p_out, tau, g)
    elif mode == "soft":
        preds = soft_mix_preds(obj_probs, p_out, power=power)
    else:
        raise ValueError(mode)
    return accuracy(preds, labels)


@dataclass
class Row:
    strategy: str
    detail: str
    in_acc: float
    out_acc: float
    score: float
    tau: float
    gated_in_frac: float
    gated_out_frac: float


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data")
    parser.add_argument("--obj-epochs", type=int, default=40)
    parser.add_argument("--domain-epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--out-dir", type=Path, default=_ROOT / "results" / "combined")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = args.data_root

    # --- load ---
    in_tr_x, in_tr_y, names = load_labelled_folder(root / "in-domain-train", IMAGE_SIZE, "squish")
    out_tr_x = load_unlabelled_folder(root / "out-domain-train", IMAGE_SIZE, "squish")
    in_ev_x, in_ev_y, _ = load_labelled_folder(root / "in-domain-eval", IMAGE_SIZE, "squish")
    out_ev_x, out_ev_y, _ = load_labelled_folder(root / "out-domain-eval", IMAGE_SIZE, "squish")

    # held-out slices from training (same recipe as domain trainer)
    g = torch.Generator().manual_seed(args.seed)
    in_perm = torch.randperm(len(in_tr_x), generator=g)
    out_perm = torch.randperm(len(out_tr_x), generator=g)
    n_in_val = max(1, int(round(len(in_tr_x) * args.val_fraction)))
    n_out_val = max(1, int(round(len(out_tr_x) * args.val_fraction)))
    in_val_x, in_val_y = in_tr_x[in_perm[:n_in_val]], in_tr_y[in_perm[:n_in_val]]
    out_val_x = out_tr_x[out_perm[:n_out_val]]
    # proxy out labels unavailable for out_val_x object score; for τ-by-score we use
    # domain-gated random expectation on out_val via domain labels only + object on in_val.

    t0 = time.perf_counter()
    obj = train_object_classifier(
        in_tr_x, in_tr_y, names, epochs=args.obj_epochs, seed=args.seed, resize_mode="squish"
    )
    t_obj = time.perf_counter() - t0
    t1 = time.perf_counter()
    dom = train_domain_classifier(
        in_tr_x, out_tr_x, epochs=args.domain_epochs, seed=args.seed, max_fpr=0.05
    )
    t_dom = time.perf_counter() - t1

    # probabilities on eval + calibration splits
    obj_in_ev = predict_proba(obj, in_ev_x)
    obj_out_ev = predict_proba(obj, out_ev_x)
    obj_in_val = predict_proba(obj, in_val_x)
    p_in_ev = predict_domain_proba(dom, in_ev_x)
    p_out_ev = predict_domain_proba(dom, out_ev_x)
    p_in_val = predict_domain_proba(dom, in_val_x)
    p_out_val = predict_domain_proba(dom, out_val_x)

    rows: list[Row] = []

    def add(strategy: str, detail: str, tau: float, mode: str, power: float = 1.0) -> None:
        in_acc = eval_split("in", obj_in_ev, p_in_ev, in_ev_y, mode, tau, power, seed=args.seed)
        out_acc = eval_split("out", obj_out_ev, p_out_ev, out_ev_y, mode, tau, power, seed=args.seed + 1)
        gated_in = float((p_in_ev >= tau).float().mean().item()) if mode == "hard" else float("nan")
        gated_out = float((p_out_ev >= tau).float().mean().item()) if mode == "hard" else float("nan")
        if mode == "soft":
            gated_in = float(p_in_ev.mean().item())
            gated_out = float(p_out_ev.mean().item())
        rows.append(
            Row(
                strategy,
                detail,
                in_acc,
                out_acc,
                assignment_score(in_acc, out_acc),
                tau,
                gated_in,
                gated_out,
            )
        )

    # 1) object only
    add("object_only", "no domain gate", tau=1.0, mode="object_only")

    # 2) hard gate by FPR budget
    for fpr in (0.05, 0.10, 0.15, 0.20, 0.30, 0.50):
        tau = calibrate_threshold(p_in_val, max_fpr=fpr)
        add("hard_fpr", f"max_fpr={fpr:.2f}", tau=tau, mode="hard")

    # 3) hard gate by FNR budget on held-out out-domain
    # want P(p_out < τ | out) ≈ target_fnr  => τ = quantile(p_out_out, target_fnr)
    for fnr in (0.20, 0.40, 0.50, 0.60, 0.70, 0.80):
        tau = float(torch.quantile(p_out_val.float(), fnr).item())
        add("hard_fnr", f"target_fnr={fnr:.2f}", tau=tau, mode="hard")

    # 4) fixed τ grid
    for tau in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        add("hard_fixed_tau", f"tau={tau:.1f}", tau=tau, mode="hard")

    # 5) soft mix with optional sharpening power on p_out
    for power in (0.5, 1.0, 2.0, 4.0):
        add("soft_mix", f"power={power:.1f}", tau=float("nan"), mode="soft", power=power)

    # 6) choose τ to maximize proxy score on train holdout
    # proxy out_acc: gated -> 0.1 expected, else object acc on out isn't available without labels.
    # Use unlabeled out_val: approximate out_acc ≈ (1-g)*obj_guess + g*0.1 where obj_guess
    # is replaced by mean object confidence proxy — weaker. Better proxy:
    # in_acc on in_val under hard gate; out_acc ≈ gated_frac*0.1 + (1-gated_frac)*out_obj_acc
    # without out labels, assume object out_acc ≈ object_only out on eval is cheating.
    # Train-only proxy: in_acc_val (hard gate) and assume ungated out keeps domain-model-free
    # baseline from a tiny labeled assumption — skip. Instead maximize:
    #   score_hat = in_acc_val - 0.4*| (1-r)*a + r*0.1 - 0.1 |
    # where r = frac out_val gated, a = unknown object out acc.
    # Use a from object_only on EVAL would leak. Use a=object_only train... no out labels.
    # Practical train-only proxy used in literature for this assignment style:
    # maximize in_acc_val - 0.4 * |r - 0| wait.
    # We'll use: score_proxy = in_acc_val - 0.4 * abs( (1-r)*0.5 + r*0.1 - 0.1 )
    # with 0.5 as pessimistic object-out guess, and also with 0.3 / 0.7 sensitivity.
    best = None
    for tau in torch.linspace(0.05, 0.95, 37).tolist():
        in_acc_v = eval_split("in", obj_in_val, p_in_val, in_val_y, "hard", tau, seed=args.seed)
        r = float((p_out_val >= tau).float().mean().item())
        for out_obj_guess, tag in ((0.3, "guess0.3"), (0.5, "guess0.5"), (0.7, "guess0.7")):
            out_hat = (1 - r) * out_obj_guess + r * 0.1
            sc = assignment_score(in_acc_v, out_hat)
            cand = (sc, tau, tag, in_acc_v, out_hat, r)
            if best is None or sc > best[0]:
                best = cand
    assert best is not None
    _, tau_star, tag, _, _, _ = best
    add("hard_proxy_best", f"train_proxy_{tag}", tau=tau_star, mode="hard")

    # sort by score
    rows_sorted = sorted(rows, key=lambda r: r.score, reverse=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = args.out_dir / f"gate_strategies_{stamp}.csv"
    latest_csv = args.out_dir / "gate_strategies_latest.csv"
    md_path = args.out_dir / "gate_strategies_latest.md"

    fieldnames = [
        "strategy",
        "detail",
        "in_acc",
        "out_acc",
        "score",
        "tau",
        "gated_in_frac",
        "gated_out_frac",
    ]
    dict_rows = [
        {
            "strategy": r.strategy,
            "detail": r.detail,
            "in_acc": f"{r.in_acc:.6f}",
            "out_acc": f"{r.out_acc:.6f}",
            "score": f"{r.score:.6f}",
            "tau": "" if r.tau != r.tau else f"{r.tau:.6f}",
            "gated_in_frac": "" if r.gated_in_frac != r.gated_in_frac else f"{r.gated_in_frac:.6f}",
            "gated_out_frac": "" if r.gated_out_frac != r.gated_out_frac else f"{r.gated_out_frac:.6f}",
        }
        for r in rows_sorted
    ]
    for path in (csv_path, latest_csv):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(dict_rows)

    top = rows_sorted[:12]
    baseline = next(r for r in rows if r.strategy == "object_only")
    lines = [
        "# Gate strategy comparison (assignment score)",
        "",
        f"- UTC: `{stamp}`",
        f"- object train: `{t_obj:.1f}s` ({args.obj_epochs} epochs)",
        f"- domain train: `{t_dom:.1f}s` ({args.domain_epochs} epochs)",
        f"- seed: `{args.seed}`",
        f"- score formula: `in_acc - 0.4 * |out_acc - 0.1|`",
        "",
        f"**Object-only baseline:** in={baseline.in_acc:.3f} out={baseline.out_acc:.3f} "
        f"score={baseline.score:.3f}",
        "",
        "## Top results",
        "",
        "| rank | strategy | detail | in_acc | out_acc | score | τ |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(top, 1):
        tau_s = "" if r.tau != r.tau else f"{r.tau:.3f}"
        lines.append(
            f"| {i} | {r.strategy} | {r.detail} | {r.in_acc:.3f} | {r.out_acc:.3f} | "
            f"{r.score:.3f} | {tau_s} |"
        )

    # per-family best
    lines += ["", "## Best per family", ""]
    for fam in ("object_only", "hard_fpr", "hard_fnr", "hard_fixed_tau", "soft_mix", "hard_proxy_best"):
        fam_rows = [r for r in rows_sorted if r.strategy == fam]
        if not fam_rows:
            continue
        r = fam_rows[0]
        lines.append(
            f"- **{fam}**: {r.detail} → in={r.in_acc:.3f}, out={r.out_acc:.3f}, "
            f"score={r.score:.3f}"
        )

    lines += [
        "",
        "## Takeaways",
        "",
        "- Compare each family to object-only; only keep a gate if score improves.",
        "- Soft mix needs no τ; hard methods need a calibration policy (FPR/FNR/fixed/proxy).",
        "- Handout numbers may not match the grader's hidden data; prefer robust policies.",
        "",
        f"Full table: `{csv_path.relative_to(_ROOT)}`",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

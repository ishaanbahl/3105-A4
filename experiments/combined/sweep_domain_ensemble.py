"""Ensemble domain scores (CNN + hybrid) + holdout object-aware τ.

Train once via learn(), then calibrate on a train holdout only and report eval
assignment scores. Eval is never used for fitting thresholds.
"""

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
    RANDOM_SEED,
    DomainClassifier,
    assignment_score,
    auto_select_fpr_budget,
    auto_select_fpr_budget_domain,
    calibrate_threshold,
    learn,
    load_labelled_folder,
    load_unlabelled_folder,
    predict_domain_score,
    predict_proba,
)


def gated_acc(
    obj_probs: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor,
    tau: float,
    seed: int = RANDOM_SEED,
) -> float:
    preds = obj_probs.argmax(dim=1).clone()
    gate = scores >= tau
    n = int(gate.sum().item())
    if n > 0:
        g = torch.Generator().manual_seed(seed)
        preds[gate] = torch.randint(0, obj_probs.shape[1], (n,), generator=g)
    return (preds == labels).float().mean().item()


def make_cnn_scorer(dom: DomainClassifier) -> DomainClassifier:
    nets = dom.all_nets()
    if not nets:
        raise RuntimeError("domain model has no CNN nets to ensemble with")
    return DomainClassifier(
        mean=dom.mean,
        std=dom.std,
        size=dom.size,
        resize_mode=dom.resize_mode,
        threshold=1.0,
        net=nets[0],
        ensemble_nets=tuple(nets[1:]),
        score_mode="proba",
        backend="cnn",
        candidate_name="cnn_from_adaptive_nets",
        invert_score=False,
    )


def orient(s_in: torch.Tensor, s_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
    if float(s_out.mean()) < float(s_in.mean()):
        return -s_in, -s_out, True
    return s_in, s_out, False


def zfit(ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return ref.mean(), ref.std().clamp_min(1e-6)


def zapply(x: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    return (x - mu) / sd


def split_holdout(
    n_in: int, n_out: int, frac: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    in_perm = torch.randperm(n_in, generator=g)
    out_perm = torch.randperm(n_out, generator=g)
    n_in_val = max(1, int(round(n_in * frac)))
    n_out_val = max(1, int(round(n_out * frac)))
    return (
        in_perm[n_in_val:],
        in_perm[:n_in_val],
        out_perm[n_out_val:],
        out_perm[:n_out_val],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=_ROOT / "results" / "combined")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = args.data_root

    print("Training learn()…")
    t0 = time.perf_counter()
    model = learn(str(root / "in-domain-train"), str(root / "out-domain-train"))
    print(f"done in {time.perf_counter() - t0:.0f}s  domain={model.dom.candidate_name!r} τ={model.dom.threshold:.4f}")

    cnn_clf = make_cnn_scorer(model.dom)
    # Orient CNN scores using a quick train probe (full train; invert flag only).
    in_dom_all, y_in_all, _ = load_labelled_folder(
        root / "in-domain-train", model.dom.size, model.dom.resize_mode
    )
    out_dom_all = load_unlabelled_folder(
        root / "out-domain-train", model.dom.size, model.dom.resize_mode
    )
    s_cnn_in = predict_domain_score(cnn_clf, in_dom_all)
    s_cnn_out = predict_domain_score(cnn_clf, out_dom_all)
    _, _, inv = orient(s_cnn_in, s_cnn_out)
    cnn_clf.invert_score = inv

    in_obj_all, y_in_obj, _ = load_labelled_folder(
        root / "in-domain-train", model.obj.size, model.obj.resize_mode
    )
    out_obj_all = load_unlabelled_folder(
        root / "out-domain-train", model.obj.size, model.obj.resize_mode
    )
    in_ev_dom, _, _ = load_labelled_folder(
        root / "in-domain-eval", model.dom.size, model.dom.resize_mode
    )
    out_ev_dom, y_out_ev_dom, _ = load_labelled_folder(
        root / "out-domain-eval", model.dom.size, model.dom.resize_mode
    )
    in_ev_obj, y_in_ev, _ = load_labelled_folder(
        root / "in-domain-eval", model.obj.size, model.obj.resize_mode
    )
    out_ev_obj, y_out_ev, _ = load_labelled_folder(
        root / "out-domain-eval", model.obj.size, model.obj.resize_mode
    )

    print("Scoring…")
    obj_in = predict_proba(model.obj, in_obj_all)
    obj_out = predict_proba(model.obj, out_obj_all)
    obj_in_ev = predict_proba(model.obj, in_ev_obj)
    obj_out_ev = predict_proba(model.obj, out_ev_obj)

    hyb_in = predict_domain_score(model.dom, in_dom_all)
    hyb_out = predict_domain_score(model.dom, out_dom_all)
    cnn_in = predict_domain_score(cnn_clf, in_dom_all)
    cnn_out = predict_domain_score(cnn_clf, out_dom_all)
    hyb_in_ev = predict_domain_score(model.dom, in_ev_dom)
    hyb_out_ev = predict_domain_score(model.dom, out_ev_dom)
    cnn_in_ev = predict_domain_score(cnn_clf, in_ev_dom)
    cnn_out_ev = predict_domain_score(cnn_clf, out_ev_dom)

    in_tr_idx, in_val_idx, out_tr_idx, out_val_idx = split_holdout(
        len(hyb_in), len(hyb_out), args.val_fraction, args.seed
    )

    # z-stats from holdout-train only (in-domain ref for calibration stability: use val-in + val-out ranks)
    mu_h, sd_h = zfit(hyb_in[in_tr_idx])
    mu_c, sd_c = zfit(cnn_in[in_tr_idx])

    def ens_mean(h, c):
        return 0.5 * zapply(h, mu_h, sd_h) + 0.5 * zapply(c, mu_c, sd_c)

    def ens_rank(h, c, href, cref):
        # Rank within each split relative to train-in refs: percentile vs in-train scores.
        # Higher rank => more out. Use average of empirical CDFs vs in-train.
        def cdf(x, ref):
            # fraction of ref strictly below x
            return torch.searchsorted(ref.sort().values, x).float() / max(1, len(ref))

        return 0.5 * cdf(h, href) + 0.5 * cdf(c, cref)

    ens_in = ens_mean(hyb_in, cnn_in)
    ens_out = ens_mean(hyb_out, cnn_out)
    ens_in_ev = ens_mean(hyb_in_ev, cnn_in_ev)
    ens_out_ev = ens_mean(hyb_out_ev, cnn_out_ev)

    rank_href, rank_cref = hyb_in[in_tr_idx], cnn_in[in_tr_idx]
    rank_in = ens_rank(hyb_in, cnn_in, rank_href, rank_cref)
    rank_out = ens_rank(hyb_out, cnn_out, rank_href, rank_cref)
    rank_in_ev = ens_rank(hyb_in_ev, cnn_in_ev, rank_href, rank_cref)
    rank_out_ev = ens_rank(hyb_out_ev, cnn_out_ev, rank_href, rank_cref)

    # Temperature on hybrid logits-ish: for scores in (0,1) use logit; else scale.
    def temp_scale(s: torch.Tensor, T: float) -> torch.Tensor:
        s = s.clamp(1e-4, 1 - 1e-4)
        logit = torch.log(s) - torch.log(1 - s)
        return torch.sigmoid(logit / T)

    rows: list[dict] = []

    def eval_row(
        name: str,
        s_in: torch.Tensor,
        s_out: torch.Tensor,
        s_in_ev: torch.Tensor,
        s_out_ev: torch.Tensor,
        tau: float,
        detail: str = "",
    ) -> None:
        in_acc = gated_acc(obj_in_ev, y_in_ev, s_in_ev, tau)
        out_acc = gated_acc(obj_out_ev, y_out_ev, s_out_ev, tau)
        score = assignment_score(in_acc, out_acc)
        row = {
            "strategy": name,
            "detail": detail,
            "tau": round(float(tau), 6),
            "eval_in": round(in_acc, 4),
            "eval_out": round(out_acc, 4),
            "eval_score": round(score, 4),
            "eval_gated_in": round(float((s_in_ev >= tau).float().mean()), 4),
            "eval_gated_out": round(float((s_out_ev >= tau).float().mean()), 4),
        }
        rows.append(row)
        print(
            f"{name:26s} {detail:28s} "
            f"in={row['eval_in']:.3f} out={row['eval_out']:.3f} "
            f"score={row['eval_score']:.3f}  "
            f"gate_in={row['eval_gated_in']:.3f} gate_out={row['eval_gated_out']:.3f}"
        )

    # Baseline: learned τ from learn()
    eval_row(
        "hybrid_learned_tau",
        hyb_in,
        hyb_out,
        hyb_in_ev,
        hyb_out_ev,
        model.dom.threshold,
        detail=f"tau={model.dom.threshold:.4f}",
    )

    score_sets = {
        "hybrid": (hyb_in, hyb_out, hyb_in_ev, hyb_out_ev),
        "cnn": (cnn_in, cnn_out, cnn_in_ev, cnn_out_ev),
        "ens_zmean": (ens_in, ens_out, ens_in_ev, ens_out_ev),
        "ens_rank": (rank_in, rank_out, rank_in_ev, rank_out_ev),
    }

    # Temperature variants of hybrid (scores look like probs for HGB)
    for T in (0.5, 0.75, 1.25, 1.5, 2.0):
        score_sets[f"hybrid_T{T}"] = (
            temp_scale(hyb_in, T),
            temp_scale(hyb_out, T),
            temp_scale(hyb_in_ev, T),
            temp_scale(hyb_out_ev, T),
        )

    for name, (s_in, s_out, s_in_ev, s_out_ev) in score_sets.items():
        # Domain-only auto budget on holdout val
        tau_d, bud_d, _ = auto_select_fpr_budget_domain(
            s_in[in_val_idx], s_out[out_val_idx], budgets=FPR_BUDGETS
        )
        eval_row(
            f"{name}+domain_auto",
            s_in,
            s_out,
            s_in_ev,
            s_out_ev,
            tau_d,
            detail=f"budget={bud_d:.2f}",
        )

        # Object-aware auto budget on holdout val
        # Map object probs: obj was loaded with obj resize; domain indices refer to same image order
        # (both folders sorted the same way) — use same indices.
        tau_o, bud_o, _ = auto_select_fpr_budget(
            s_in[in_val_idx],
            s_out[out_val_idx],
            obj_in[in_val_idx],
            y_in_obj[in_val_idx],
            obj_out[out_val_idx],
            budgets=FPR_BUDGETS,
            seed=args.seed,
        )
        eval_row(
            f"{name}+obj_auto",
            s_in,
            s_out,
            s_in_ev,
            s_out_ev,
            tau_o,
            detail=f"budget={bud_o:.2f}",
        )

        # Fixed low FPR budgets for reference
        for bud in (0.05, 0.10):
            tau = calibrate_threshold(s_in[in_val_idx], max_fpr=bud)
            eval_row(
                f"{name}+fpr{bud:.2f}",
                s_in,
                s_out,
                s_in_ev,
                s_out_ev,
                tau,
                detail=f"holdout_q",
            )

    rows_sorted = sorted(rows, key=lambda r: r["eval_score"], reverse=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = args.out_dir / f"domain_ensemble_{stamp}.csv"
    latest = args.out_dir / "domain_ensemble_latest.csv"
    md = args.out_dir / "domain_ensemble_latest.md"
    fields = list(rows_sorted[0].keys())
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_sorted)
    latest.write_text(csv_path.read_text())
    lines = [
        "# Domain score ensemble + object-aware τ",
        "",
        f"domain winner: `{model.dom.candidate_name}`  learned τ={model.dom.threshold:.4f}",
        "",
        "| rank | strategy | detail | eval in | eval out | score | gate_in | gate_out |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(rows_sorted[:25], 1):
        lines.append(
            f"| {i} | {r['strategy']} | {r['detail']} | {r['eval_in']:.3f} | "
            f"{r['eval_out']:.3f} | **{r['eval_score']:.3f}** | "
            f"{r['eval_gated_in']:.3f} | {r['eval_gated_out']:.3f} |"
        )
    md.write_text("\n".join(lines) + "\n")
    print(f"\nBest: {rows_sorted[0]['strategy']} {rows_sorted[0]['detail']} "
          f"score={rows_sorted[0]['eval_score']:.4f}")
    print(f"wrote {md}")


if __name__ == "__main__":
    main()

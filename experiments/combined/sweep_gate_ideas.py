"""Train once, then sweep smarter gates (MSP / OR / fused) with train-only calibration.

Baseline to beat: current domain τ gate from learn() (~score 0.586 on handout).
Eval folders are for reporting only — thresholds come from train data.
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
    assignment_score,
    calibrate_threshold,
    learn,
    load_labelled_folder,
    load_unlabelled_folder,
    predict_domain_score,
    predict_proba,
)


def gated_preds(
    obj_probs: torch.Tensor, gate: torch.Tensor, seed: int = RANDOM_SEED
) -> torch.Tensor:
    preds = obj_probs.argmax(dim=1).clone()
    n = int(gate.sum().item())
    if n > 0:
        g = torch.Generator().manual_seed(seed)
        preds[gate] = torch.randint(0, obj_probs.shape[1], (n,), generator=g)
    return preds


def eval_acc(obj_probs: torch.Tensor, labels: torch.Tensor | None, gate: torch.Tensor) -> float:
    preds = gated_preds(obj_probs, gate)
    if labels is None:
        # Out-domain train has no labels; report gated fraction only via caller.
        raise ValueError("labels required for accuracy")
    return (preds == labels).float().mean().item()


def score_from_gates(
    obj_in: torch.Tensor,
    labels_in: torch.Tensor,
    obj_out: torch.Tensor,
    gate_in: torch.Tensor,
    gate_out: torch.Tensor,
) -> dict[str, float]:
    in_acc = eval_acc(obj_in, labels_in, gate_in)
    # True out accuracy only when we have folder labels (eval). For train out, approximate
    # with chance on gated + object-argmax rate is unavailable without labels — use
    # gated→0.1 and ungated→mean MSP as proxy only when labels is None.
    preds_out = gated_preds(obj_out, gate_out)
    # Placeholder; caller replaces when true labels exist.
    out_acc = float("nan")
    return {
        "in_acc": in_acc,
        "out_acc": out_acc,
        "gated_in": float(gate_in.float().mean()),
        "gated_out": float(gate_out.float().mean()),
        "preds_out": preds_out,  # type: ignore[dict-item]
    }


def true_out_acc(obj_out: torch.Tensor, labels_out: torch.Tensor, gate_out: torch.Tensor) -> float:
    return eval_acc(obj_out, labels_out, gate_out)


def proxy_out_acc(obj_out: torch.Tensor, gate_out: torch.Tensor) -> float:
    # Train out has no labels: out_hat = r*0.1 + (1-r)*mean(MSP on ungated).
    r = float(gate_out.float().mean())
    ungated = ~gate_out
    if bool(ungated.any()):
        conf = float(obj_out[ungated].max(dim=1).values.mean())
    else:
        conf = 0.1
    return r * 0.1 + (1.0 - r) * conf


def zscore(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    mu, sd = ref.mean(), ref.std().clamp_min(1e-6)
    return (x - mu) / sd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=_ROOT / "results" / "combined")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = args.data_root

    print("Training full system (learn)…")
    t0 = time.perf_counter()
    model = learn(str(root / "in-domain-train"), str(root / "out-domain-train"))
    train_s = time.perf_counter() - t0
    print(f"learn() done in {train_s:.0f}s  domain={model.dom.candidate_name!r} τ={model.dom.threshold:.4f}")

    # Load train + eval with each model's resize settings.
    in_tr_obj, y_in_tr, _ = load_labelled_folder(
        root / "in-domain-train", model.obj.size, model.obj.resize_mode
    )
    in_tr_dom, _, _ = load_labelled_folder(
        root / "in-domain-train", model.dom.size, model.dom.resize_mode
    )
    out_tr_obj = load_unlabelled_folder(
        root / "out-domain-train", model.obj.size, model.obj.resize_mode
    )
    out_tr_dom = load_unlabelled_folder(
        root / "out-domain-train", model.dom.size, model.dom.resize_mode
    )
    in_ev_obj, y_in_ev, _ = load_labelled_folder(
        root / "in-domain-eval", model.obj.size, model.obj.resize_mode
    )
    in_ev_dom, _, _ = load_labelled_folder(
        root / "in-domain-eval", model.dom.size, model.dom.resize_mode
    )
    out_ev_obj, y_out_ev, _ = load_labelled_folder(
        root / "out-domain-eval", model.obj.size, model.obj.resize_mode
    )
    out_ev_dom, _, _ = load_labelled_folder(
        root / "out-domain-eval", model.dom.size, model.dom.resize_mode
    )

    print("Scoring…")
    obj_in_tr = predict_proba(model.obj, in_tr_obj)
    obj_out_tr = predict_proba(model.obj, out_tr_obj)
    obj_in_ev = predict_proba(model.obj, in_ev_obj)
    obj_out_ev = predict_proba(model.obj, out_ev_obj)
    d_in_tr = predict_domain_score(model.dom, in_tr_dom)
    d_out_tr = predict_domain_score(model.dom, out_tr_dom)
    d_in_ev = predict_domain_score(model.dom, in_ev_dom)
    d_out_ev = predict_domain_score(model.dom, out_ev_dom)
    msp_in_tr = obj_in_tr.max(dim=1).values
    msp_out_tr = obj_out_tr.max(dim=1).values
    msp_in_ev = obj_in_ev.max(dim=1).values
    msp_out_ev = obj_out_ev.max(dim=1).values

    rows: list[dict] = []

    def report(
        name: str,
        gate_in_tr: torch.Tensor,
        gate_out_tr: torch.Tensor,
        gate_in_ev: torch.Tensor,
        gate_out_ev: torch.Tensor,
        detail: str = "",
    ) -> None:
        in_tr = eval_acc(obj_in_tr, y_in_tr, gate_in_tr)
        out_tr_hat = proxy_out_acc(obj_out_tr, gate_out_tr)
        score_tr = assignment_score(in_tr, out_tr_hat)
        in_ev = eval_acc(obj_in_ev, y_in_ev, gate_in_ev)
        out_ev = true_out_acc(obj_out_ev, y_out_ev, gate_out_ev)
        score_ev = assignment_score(in_ev, out_ev)
        row = {
            "strategy": name,
            "detail": detail,
            "train_proxy_in": round(in_tr, 4),
            "train_proxy_out": round(out_tr_hat, 4),
            "train_proxy_score": round(score_tr, 4),
            "eval_in": round(in_ev, 4),
            "eval_out": round(out_ev, 4),
            "eval_score": round(score_ev, 4),
            "eval_gated_in": round(float(gate_in_ev.float().mean()), 4),
            "eval_gated_out": round(float(gate_out_ev.float().mean()), 4),
        }
        rows.append(row)
        print(
            f"{name:28s} {detail:22s}  "
            f"eval in={row['eval_in']:.3f} out={row['eval_out']:.3f} "
            f"score={row['eval_score']:.3f}  "
            f"gate_in={row['eval_gated_in']:.3f} gate_out={row['eval_gated_out']:.3f}  "
            f"(train_proxy={row['train_proxy_score']:.3f})"
        )

    # --- Baselines ---
    report(
        "object_only",
        torch.zeros(len(msp_in_tr), dtype=torch.bool),
        torch.zeros(len(msp_out_tr), dtype=torch.bool),
        torch.zeros(len(msp_in_ev), dtype=torch.bool),
        torch.zeros(len(msp_out_ev), dtype=torch.bool),
    )
    tau0 = model.dom.threshold
    report(
        "domain_learned_tau",
        d_in_tr >= tau0,
        d_out_tr >= tau0,
        d_in_ev >= tau0,
        d_out_ev >= tau0,
        detail=f"tau={tau0:.4f}",
    )

    # --- Domain-only retune by FPR budget (train in-domain quantile) ---
    best_dom = None
    for budget in FPR_BUDGETS:
        tau = calibrate_threshold(d_in_tr, max_fpr=float(budget))
        gin, gout = d_in_tr >= tau, d_out_tr >= tau
        proxy = assignment_score(
            eval_acc(obj_in_tr, y_in_tr, gin), proxy_out_acc(obj_out_tr, gout)
        )
        cand = (proxy, budget, tau)
        if best_dom is None or proxy > best_dom[0]:
            best_dom = cand
        report(
            "domain_budget",
            gin,
            gout,
            d_in_ev >= tau,
            d_out_ev >= tau,
            detail=f"max_fpr={budget:.2f}",
        )
    assert best_dom is not None
    _, b_dom, tau_dom = best_dom
    report(
        "domain_budget_best_proxy",
        d_in_tr >= tau_dom,
        d_out_tr >= tau_dom,
        d_in_ev >= tau_dom,
        d_out_ev >= tau_dom,
        detail=f"max_fpr={b_dom:.2f}",
    )

    # --- MSP-only: gate when confidence < τ_msp; τ from in-domain FPR budget ---
    # (conf < q) fraction ≈ budget  =>  q = quantile(msp_in, budget)
    best_msp = None
    for budget in FPR_BUDGETS:
        if budget <= 0:
            tau_m = 0.0  # never gate
            gin = torch.zeros(len(msp_in_tr), dtype=torch.bool)
        else:
            tau_m = float(torch.quantile(msp_in_tr, float(budget)))
            gin = msp_in_tr < tau_m
        gout = msp_out_tr < tau_m if budget > 0 else torch.zeros(len(msp_out_tr), dtype=torch.bool)
        proxy = assignment_score(
            eval_acc(obj_in_tr, y_in_tr, gin), proxy_out_acc(obj_out_tr, gout)
        )
        if best_msp is None or proxy > best_msp[0]:
            best_msp = (proxy, budget, tau_m)
        report(
            "msp_only",
            gin,
            gout,
            (msp_in_ev < tau_m) if budget > 0 else torch.zeros(len(msp_in_ev), dtype=torch.bool),
            (msp_out_ev < tau_m) if budget > 0 else torch.zeros(len(msp_out_ev), dtype=torch.bool),
            detail=f"max_fpr={budget:.2f},t={tau_m:.3f}",
        )
    assert best_msp is not None

    # --- OR fusion: domain high OR msp low; share same FPR budget on the OR event ---
    # Calibrate so P(OR on in-train) ≈ budget by choosing domain quantile then MSP quantile
    # on the remaining in-domain mass (simple grid).
    best_or = None
    for bud_d in (0.0, 0.05, 0.10):
        for bud_m in (0.0, 0.05, 0.10, 0.15):
            if bud_d <= 0 and bud_m <= 0:
                continue
            tau_d = calibrate_threshold(d_in_tr, max_fpr=bud_d) if bud_d > 0 else float("inf")
            tau_m = float(torch.quantile(msp_in_tr, bud_m)) if bud_m > 0 else 0.0
            gin = (d_in_tr >= tau_d) if bud_d > 0 else torch.zeros(len(d_in_tr), dtype=torch.bool)
            gout = (d_out_tr >= tau_d) if bud_d > 0 else torch.zeros(len(d_out_tr), dtype=torch.bool)
            if bud_m > 0:
                gin = gin | (msp_in_tr < tau_m)
                gout = gout | (msp_out_tr < tau_m)
            proxy = assignment_score(
                eval_acc(obj_in_tr, y_in_tr, gin), proxy_out_acc(obj_out_tr, gout)
            )
            if best_or is None or proxy > best_or[0]:
                best_or = (proxy, bud_d, bud_m, tau_d, tau_m)
            gin_e = (d_in_ev >= tau_d) if bud_d > 0 else torch.zeros(len(d_in_ev), dtype=torch.bool)
            gout_e = (d_out_ev >= tau_d) if bud_d > 0 else torch.zeros(len(d_out_ev), dtype=torch.bool)
            if bud_m > 0:
                gin_e = gin_e | (msp_in_ev < tau_m)
                gout_e = gout_e | (msp_out_ev < tau_m)
            report(
                "or_domain_msp",
                gin,
                gout,
                gin_e,
                gout_e,
                detail=f"d={bud_d:.2f},m={bud_m:.2f}",
            )
    assert best_or is not None

    # --- Fused score: z(domain) + z(1-msp); higher => more out; calibrate like domain ---
    ood_tr = zscore(d_in_tr, d_in_tr) + zscore(1.0 - msp_in_tr, 1.0 - msp_in_tr)
    # Fit z from in-train refs, apply to all splits.
    d_mu, d_sd = d_in_tr.mean(), d_in_tr.std().clamp_min(1e-6)
    u_mu, u_sd = (1.0 - msp_in_tr).mean(), (1.0 - msp_in_tr).std().clamp_min(1e-6)

    def fused(d, msp):
        return (d - d_mu) / d_sd + ((1.0 - msp) - u_mu) / u_sd

    f_in_tr = fused(d_in_tr, msp_in_tr)
    f_out_tr = fused(d_out_tr, msp_out_tr)
    f_in_ev = fused(d_in_ev, msp_in_ev)
    f_out_ev = fused(d_out_ev, msp_out_ev)
    best_f = None
    for budget in FPR_BUDGETS:
        tau = calibrate_threshold(f_in_tr, max_fpr=float(budget))
        gin, gout = f_in_tr >= tau, f_out_tr >= tau
        proxy = assignment_score(
            eval_acc(obj_in_tr, y_in_tr, gin), proxy_out_acc(obj_out_tr, gout)
        )
        if best_f is None or proxy > best_f[0]:
            best_f = (proxy, budget, tau)
        report(
            "fused_z_domain_msp",
            gin,
            gout,
            f_in_ev >= tau,
            f_out_ev >= tau,
            detail=f"max_fpr={budget:.2f}",
        )
    assert best_f is not None

    # Rank by eval score
    rows_sorted = sorted(rows, key=lambda r: r["eval_score"], reverse=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = args.out_dir / f"gate_ideas_{stamp}.csv"
    latest = args.out_dir / "gate_ideas_latest.csv"
    md_path = args.out_dir / "gate_ideas_latest.md"
    fields = list(rows_sorted[0].keys())
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_sorted)
    latest.write_text(csv_path.read_text())

    lines = [
        "# Gate ideas sweep (MSP / OR / fused)",
        "",
        f"learn() train time: {train_s:.0f}s  domain={model.dom.candidate_name}  τ={model.dom.threshold:.4f}",
        "",
        "| rank | strategy | detail | eval in | eval out | score | gate_in | gate_out |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(rows_sorted[:20], 1):
        lines.append(
            f"| {i} | {r['strategy']} | {r['detail']} | {r['eval_in']:.3f} | "
            f"{r['eval_out']:.3f} | **{r['eval_score']:.3f}** | "
            f"{r['eval_gated_in']:.3f} | {r['eval_gated_out']:.3f} |"
        )
    md_path.write_text("\n".join(lines) + "\n")
    print(f"\nBest eval: {rows_sorted[0]['strategy']} {rows_sorted[0]['detail']} "
          f"score={rows_sorted[0]['eval_score']:.4f}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()

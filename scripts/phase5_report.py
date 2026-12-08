"""Phase 5 figures from results/tables/phase5_*.csv (no model fitting, no raw data needed).

Run from the repository root after phase5_leon_surrogates.py and phase5_leon_optimise.py:
    python scripts/phase5_report.py
"""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from imqai.leon import TARGET_WEIGHT, VARIABILITY_LIMIT
from imqai.loaders import RESULTS_DIR

plt.switch_backend("Agg")  # file output only, no window

TAB = RESULTS_DIR / "tables"
_OUT = Path(os.environ["IMQAI_REPORT_DIR"]) if os.environ.get("IMQAI_REPORT_DIR") else None
FIG = _OUT or RESULTS_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREY, GREEN = "#2a78d6", "#eb6834", "#8a8984", "#1baf7a"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def surrogate_figure(oof, val, paper):
    cv = val[val.scheme == "random 5-fold CV"].set_index(["target", "model"])
    chosen = oof.groupby("target").model.first()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    specs = [("weight", "part weight [g]"), ("energy", "energy per batch [Wh]"),
             ("variability", "weight variability [g]")]
    for ax, (t, label) in zip(axes, specs, strict=True):
        d = oof[oof.target == t]
        ax.scatter(d.measured[d.grid_point], d.predicted[d.grid_point], s=9, color=BLUE, alpha=0.5, label="grid points")
        ax.scatter(d.measured[~d.grid_point], d.predicted[~d.grid_point], s=9, color=ORANGE, alpha=0.6,
                   label="in-between points")
        lo, hi = np.nanpercentile(np.r_[d.measured, d.predicted], [0.5, 99.5])
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls=":")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        if t == "weight":
            ax.scatter(paper.measured_weight, paper.predicted_weight, marker="x", s=40, color=INK,
                       label="paper's 7 machine-tested points")
        if t == "variability":
            ax.axvline(VARIABILITY_LIMIT, color=GREY, lw=1, ls="--")
            ax.axhline(VARIABILITY_LIMIT, color=GREY, lw=1, ls="--")
        mae = cv.loc[(t, chosen[t]), "mae_mean"]
        base = cv.loc[(t, "mean"), "mae_mean"]
        ax.set_title(f"{label}\nmodel {chosen[t]}: MAE {mae:.3g}  |  constant guess: MAE {base:.3g}", fontsize=9)
        ax.set_xlabel("measured")
        ax.set_ylabel("predicted (cross-validated)")
        ax.grid(color=GRID)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Dataset 3 (León): how well the settings predict each output (random 5-fold CV)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "phase5_surrogates.png", dpi=150)
    plt.close(fig)


def tradeoff_figure(front, sug, paper):
    ns, rs = front[front.method == "NSGA-II"], front[front.method == "random search"]
    paper = paper.assign(weight_error=(paper.predicted_weight - TARGET_WEIGHT).abs(),
                         cycle_time=15.66 + paper.tinj + paper.th)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
    for ax, (col, label) in zip(axes, [("cycle_time", "cycle time [s]"), ("pred_energy", "predicted energy [Wh]")],
                                strict=True):
        ax.scatter(rs.weight_error, rs[col], s=14, color=GREY, alpha=0.7, label="random search (best found)")
        ax.scatter(ns.weight_error, ns[col], s=14, color=BLUE, alpha=0.8, label="NSGA-II trade-off front")
        if col in paper:
            ax.scatter(paper.weight_error, paper[col], marker="x", s=45, color=INK,
                       label="paper's 7 tested points (our prediction)")
        else:
            ax.scatter(paper.weight_error, paper.predicted_energy, marker="x", s=45, color=INK,
                       label="paper's 7 tested points (our prediction)")
        ax.scatter(sug.weight_error, sug[col], s=70, facecolor="none", edgecolor=ORANGE, lw=2, label="suggestions")
        ax.set_xlabel("predicted |weight − 5.645 g| [g]")
        ax.set_ylabel(label)
        ax.grid(color=GRID)
    axes[0].legend(fontsize=7, frameon=False, loc="center")
    axes[1].text(0.98, 0.97, "energy spread on the front is smaller than\nthe energy model's error (MAE ≈ 5 Wh)",
                 transform=axes[1].transAxes, ha="right", va="top", fontsize=7, color=MUTED)
    fig.suptitle("Dataset 3 (León): best trade-offs found (all values are model predictions; "
                 "constraint: P(good part) ≥ 0.9)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "phase5_tradeoffs.png", dpi=150)
    plt.close(fig)


def hv_figure(curves, hv):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for method, color in [("NSGA-II", BLUE), ("random search", GREY)]:
        c = curves[curves.method == method].groupby("n_eval").hypervolume.agg(["mean", "min", "max"])
        ax.plot(c.index, c["mean"], color=color, lw=2, label=f"{method} (mean of 5 seeds)")
        ax.fill_between(c.index, c["min"], c["max"], color=color, alpha=0.2, lw=0)
    tested = hv[hv.method.str.startswith("already-tested")].hypervolume.iloc[0]
    ax.axhline(tested, color=GREEN, lw=1.5, ls="--", label="best of the 1000 already-tested settings")
    ax.set_xlabel("model evaluations")
    ax.set_ylabel("hypervolume (higher = better trade-offs)")
    ax.grid(color=GRID)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("Search efficiency (all candidates judged by the same models)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "phase5_hypervolume.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    oof = pd.read_csv(TAB / "phase5_oof_predictions.csv")
    val = pd.read_csv(TAB / "phase5_surrogate_validation.csv")
    paper = pd.read_csv(TAB / "phase5_paper_points.csv")
    front = pd.read_csv(TAB / "phase5_pareto.csv")
    sug = pd.read_csv(TAB / "phase5_suggestions.csv")
    surrogate_figure(oof, val, paper)
    tradeoff_figure(front, sug, paper)
    hv_figure(pd.read_csv(TAB / "phase5_hv_curves.csv"), pd.read_csv(TAB / "phase5_hv.csv"))
    print("written", FIG / "phase5_surrogates.png", FIG / "phase5_tradeoffs.png", FIG / "phase5_hypervolume.png")

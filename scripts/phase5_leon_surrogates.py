"""Phase 5a: surrogate models for Dataset 3 (León) and how far they can be trusted.

Run from the repository root:  python scripts/phase5_leon_surrogates.py
Writes results/tables/phase5_surrogate_validation.csv, phase5_surrogate_choice.csv,
       phase5_paper_points.csv

Targets: part weight, weight variability, energy per batch, and "good part" (label G).
Two validation schemes:
- random 5-fold CV x 3 seeds. Every row is a different setting combination, so a
  random split does not put the same setting in training and test.
- "grid -> in-between": train on the 768 full-factorial grid points, test on the 232
  space-filling points that lie between the grid levels (a harder, interpolation test).
The best model per target (lowest CV MAE / highest CV AUC) is chosen by that fixed rule.
External check: the 7 settings the paper re-ran on the machine.
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from scipy.stats import spearmanr

from imqai.leon import (CLASSIFICATION_TARGETS, CLS_MODELS, PAPER_VALIDATION, REG_MODELS, REGRESSION_TARGETS,
                        SETTINGS, VARIABILITY_LIMIT, load_leon_targets, make_surrogate, training_rows)
from imqai.loaders import RESULTS_DIR

OUT = RESULTS_DIR / "tables"
SEEDS = [0, 1, 2]
D = load_leon_targets()


def scores(target, y, pred):
    if target in CLASSIFICATION_TARGETS:
        return dict(auc=roc_auc_score(y, pred), bal_acc=balanced_accuracy_score(y, pred >= 0.5))
    out = dict(mae=mean_absolute_error(y, pred), r2=r2_score(y, pred))
    if target == "variability":   # it is used as a pass/fail limit, so also score that decision
        out["limit_bal_acc"] = balanced_accuracy_score(y <= VARIABILITY_LIMIT, pred <= VARIABILITY_LIMIT)
    return out


def predict(model, X, target):
    return model.predict_proba(X)[:, 1] if target in CLASSIFICATION_TARGETS else model.predict(X)


def cv_job(target, name, seed):
    d = training_rows(D, target)
    X, y = d[SETTINGS], d[target].to_numpy()
    cv = (StratifiedKFold if target in CLASSIFICATION_TARGETS else KFold)(5, shuffle=True, random_state=seed)
    pred = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        m = make_surrogate(name, target, seed).fit(X.iloc[tr], y[tr])
        pred[te] = predict(m, X.iloc[te], target)
    return dict(target=target, model=name, scheme="random 5-fold CV", seed=seed, n=len(y), **scores(target, y, pred))


def grid_job(target, name, seed):
    d = training_rows(D, target)
    tr, te = d[d.grid_point], d[~d.grid_point]
    m = make_surrogate(name, target, seed).fit(tr[SETTINGS], tr[target])
    pred = predict(m, te[SETTINGS], target)
    return dict(target=target, model=name, scheme="grid -> in-between points", seed=seed, n=len(te),
                **scores(target, te[target].to_numpy(), pred))


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(t, m) for t in REGRESSION_TARGETS for m in REG_MODELS] + \
           [(t, m) for t in CLASSIFICATION_TARGETS for m in CLS_MODELS]
    rows = Parallel(n_jobs=-1)(delayed(f)(t, m, s) for t, m in jobs for s in SEEDS for f in (cv_job, grid_job))
    runs = pd.DataFrame(rows)
    metrics = ["mae", "r2", "limit_bal_acc", "auc", "bal_acc"]
    summ = (runs.groupby(["target", "scheme", "model"], sort=False)[metrics]
            .agg(["mean", "std"]).dropna(axis=1, how="all"))
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(OUT / "phase5_surrogate_validation.csv", index=False)

    # Fixed choice rule: best mean CV score per target
    cv = summ[summ.scheme == "random 5-fold CV"]
    choice = []
    for t in REGRESSION_TARGETS + CLASSIFICATION_TARGETS:
        s = cv[cv.target == t]
        best = s.loc[s.auc_mean.idxmax()] if t in CLASSIFICATION_TARGETS else s.loc[s.mae_mean.idxmin()]
        choice.append(dict(target=t, model=best.model))
    choice = pd.DataFrame(choice)
    choice.to_csv(OUT / "phase5_surrogate_choice.csv", index=False)

    # Out-of-fold predictions of the chosen models (seed 0), so the report figures need no raw data
    oof = []
    for _, c in choice.iterrows():
        if c.target in CLASSIFICATION_TARGETS:
            continue
        d = training_rows(D, c.target)
        X, y = d[SETTINGS], d[c.target].to_numpy()
        pred = np.zeros(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
            pred[te] = clone(make_surrogate(c.model, c.target, 0)).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        oof.append(pd.DataFrame(dict(target=c.target, model=c.model, batch=d.batch.to_numpy(), measured=y,
                                     predicted=pred, grid_point=d.grid_point.to_numpy())))
    pd.concat(oof).to_csv(OUT / "phase5_oof_predictions.csv", index=False)

    # External check on the paper's 7 machine-tested settings (models trained on all data)
    pv = PAPER_VALIDATION.copy()
    for _, c in choice.iterrows():
        d = training_rows(D, c.target)
        m = make_surrogate(c.model, c.target, 0).fit(d[SETTINGS], d[c.target])
        pv[f"predicted_{c.target}"] = predict(m, pv[SETTINGS], c.target)
    pv.to_csv(OUT / "phase5_paper_points.csv", index=False)
    rho = spearmanr(pv.predicted_energy, pv.measured_energy_paper_scale).statistic

    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False))
    print("\nchosen models:", dict(zip(choice.target, choice.model, strict=True)))
    print("\npaper's 7 machine-tested settings:")
    cols = ["case", "measured_weight", "predicted_weight", "measured_variability", "predicted_variability",
            "measured_energy_paper_scale", "predicted_energy", "predicted_good_part"]
    print(pv[cols].round(3).to_string(index=False))
    print(f"weight MAE on the 7 points: {mean_absolute_error(pv.measured_weight, pv.predicted_weight):.3f} g; "
          f"energy rank correlation (paper scale vs ours): {rho:.2f}")
    print(f"done in {time.time() - t0:.0f} s")

"""Phase 5b: suggest settings for Dataset 3 (León) with NSGA-II, compared with random search
and with simply picking the best batches that were already measured.

Run from the repository root (after phase5_leon_surrogates.py):  python scripts/phase5_leon_optimise.py
Writes results/tables/phase5_hv.csv, phase5_hv_curves.csv, phase5_pareto.csv, phase5_suggestions.csv,
       phase5_measured_front.csv

Objectives (all minimised):
  f1 = predicted energy per batch [Wh, dataset scale]
  f2 = |predicted part weight - 5.645 g|
  f3 = cycle time = 15.66 + injection time + holding time (exact)
Constraint: predicted probability of a good part (label G) >= 0.9.
Search space: the tested ranges, rounded to the machine's resolution.

Not used as a constraint: weight variability. In phase5_leon_surrogates.py no model predicts it
better than a constant, so a limit on its prediction would not mean anything.
Every suggestion is a hypothesis to be tested on the machine.
"""
import time

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem
from pymoo.indicators.hv import HV
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from imqai.leon import (BOUNDS, SETTINGS, TARGET_WEIGHT, cycle_time, load_leon_targets, make_surrogate,
                        round_to_machine, training_rows)
from imqai.loaders import RESULTS_DIR

OUT = RESULTS_DIR / "tables"
SEEDS = [0, 1, 2, 3, 4]
POP, GENS = 100, 200                     # same budget as the paper: 100 x 200 = 20 000 evaluations
P_GOOD_MIN = 0.9
# Normalisation for the hypervolume: [best possible, worst still counted] per objective
NORM_LO = np.array([20.0, 0.0, 20.16])   # energy [Wh], weight error [g], cycle time [s]
NORM_HI = np.array([60.0, 0.5, 23.66])
HV_IND = HV(ref_point=np.ones(3))

D = load_leon_targets()
CHOICE = dict(pd.read_csv(OUT / "phase5_surrogate_choice.csv").values)
MODELS = {}
for target in ["weight", "energy", "good_part"]:
    rows = training_rows(D, target)
    MODELS[target] = make_surrogate(CHOICE[target], target, 0).fit(rows[SETTINGS].to_numpy(), rows[target])
# A random forest for the weight, used only to estimate uncertainty (spread of its trees)
_w = training_rows(D, "weight")
WEIGHT_RF = make_surrogate("rf", "weight", 0).fit(_w[SETTINGS].to_numpy(), _w["weight"])
LO = np.array([BOUNDS[s][0] for s in SETTINGS], float)
HI = np.array([BOUNDS[s][1] for s in SETTINGS], float)


def evaluate(X):
    """Objectives F (n x 3) and probability of a good part, at machine-rounded settings."""
    X = round_to_machine(X)
    w = MODELS["weight"].predict(X)
    e = MODELS["energy"].predict(X)
    p = MODELS["good_part"].predict_proba(X)[:, 1]
    F = np.column_stack([e, np.abs(w - TARGET_WEIGHT), cycle_time(X[:, 1], X[:, 5])])
    return F, p, w


def hypervolume(F, p):
    """Hypervolume of the feasible, non-dominated points (objectives normalised to [0, 1])."""
    F = F[p >= P_GOOD_MIN]
    if len(F) == 0:
        return 0.0
    F = F[NonDominatedSorting().do(F, only_non_dominated_front=True)]
    Fn = (F - NORM_LO) / (NORM_HI - NORM_LO)
    Fn = Fn[(Fn <= 1).all(axis=1)]
    return float(HV_IND(Fn)) if len(Fn) else 0.0


class SettingsProblem(Problem):
    def __init__(self):
        super().__init__(n_var=len(SETTINGS), n_obj=3, n_ieq_constr=1, xl=LO, xu=HI)

    def _evaluate(self, X, out, *args, **kwargs):
        F, p, _ = evaluate(X)
        out["F"], out["G"] = F, (P_GOOD_MIN - p)[:, None]


class RecordHV(Callback):
    """Hypervolume of everything evaluated so far, every 10 generations."""

    def __init__(self):
        super().__init__()
        self.F, self.p, self.curve = [], [], []

    def notify(self, algorithm):
        pop = algorithm.pop
        X = pop.get("X")
        F, p, _ = evaluate(X)
        self.F.append(F)
        self.p.append(p)
        if algorithm.n_gen % 10 == 0 or algorithm.n_gen == 1:
            self.curve.append((algorithm.evaluator.n_eval, hypervolume(np.vstack(self.F), np.concatenate(self.p))))


def run_nsga2(seed):
    cb = RecordHV()
    res = minimize(SettingsProblem(), NSGA2(pop_size=POP), ("n_gen", GENS), seed=seed, callback=cb, verbose=False)
    X = round_to_machine(res.pop.get("X"))
    return X, cb.curve


def run_random(seed, n_eval):
    rng = np.random.default_rng(seed)
    X = round_to_machine(LO + rng.random((n_eval, len(SETTINGS))) * (HI - LO))
    F, p, _ = evaluate(X)
    checkpoints = sorted(set(range(POP, n_eval + 1, 10 * POP)) | {n_eval})   # always end at the full budget
    curve = [(n, hypervolume(F[:n], p[:n])) for n in checkpoints]
    return X, F, p, curve


def front_table(X):
    F, p, w = evaluate(X)
    keep = p >= P_GOOD_MIN
    X, F, p, w = X[keep], F[keep], p[keep], w[keep]
    nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
    X, F, p, w = X[nd], F[nd], p[nd], w[nd]
    t = pd.DataFrame(X, columns=SETTINGS)
    t["pred_weight"], t["pred_energy"], t["cycle_time"], t["p_good"] = w, F[:, 0], F[:, 2], p
    t["weight_error"] = F[:, 1]
    trees = np.stack([tr.predict(X) for tr in WEIGHT_RF.estimators_])
    t["weight_tree_spread"] = trees.std(axis=0)
    # nearest batch that was actually measured (in range-normalised setting space)
    meas = D[D.weight.notna()]
    Xm = (meas[SETTINGS].to_numpy() - LO) / (HI - LO)
    dist = np.linalg.norm(((X - LO) / (HI - LO))[:, None, :] - Xm[None, :, :], axis=2)
    j = dist.argmin(axis=1)
    t["nearest_batch"], t["nearest_distance"] = meas.batch.to_numpy()[j], dist.min(axis=1)
    t["nearest_measured_weight"] = meas.weight.to_numpy()[j]
    t["nearest_label"] = meas.label_viability.to_numpy()[j]
    return t.drop_duplicates(subset=SETTINGS).sort_values("pred_energy").reset_index(drop=True)


def measured_front():
    """Best batches that were actually measured: label G, weight and energy measured, non-dominated."""
    m = D[(D.label_viability == "G") & D.weight.notna() & D.energy.notna()].copy()
    F = np.column_stack([m.energy, (m.weight - TARGET_WEIGHT).abs(), m.cycle_time])
    nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
    m = m.iloc[nd].assign(weight_error=lambda x: (x.weight - TARGET_WEIGHT).abs())
    Fn = (F[nd] - NORM_LO) / (NORM_HI - NORM_LO)
    hv = float(HV_IND(Fn[(Fn <= 1).all(axis=1)]))
    return m.sort_values("energy"), hv


def pick_suggestions(front, max_weight_error=0.02):
    """Four representative settings from the front, among points within 0.02 g of the target weight."""
    ok = front[front.weight_error <= max_weight_error]
    norm = (ok[["pred_energy", "weight_error", "cycle_time"]] - NORM_LO) / (NORM_HI - NORM_LO)
    picks = {
        "closest to target weight": front.weight_error.idxmin(),
        "lowest energy (weight within 0.02 g)": ok.pred_energy.idxmin(),
        "shortest cycle (weight within 0.02 g)": ok.sort_values(["cycle_time", "pred_energy"]).index[0],
        "balanced (weight within 0.02 g)": norm.sum(axis=1).idxmin(),
    }
    return pd.DataFrame([front.loc[i].rename(name) for name, i in picks.items()]).rename_axis("suggestion")


if __name__ == "__main__":
    t0 = time.time()
    hv_rows, curves, fronts = [], [], []
    for seed in SEEDS:
        Xn, curve_n = run_nsga2(seed)
        n_eval = curve_n[-1][0]
        Xr, Fr, pr, curve_r = run_random(seed, n_eval)
        Fn, pn, _ = evaluate(Xn)
        hv_rows += [dict(method="NSGA-II", seed=seed, n_eval=n_eval, hypervolume=curve_n[-1][1]),
                    dict(method="random search", seed=seed, n_eval=n_eval, hypervolume=curve_r[-1][1])]
        curves += [dict(method="NSGA-II", seed=seed, n_eval=n, hypervolume=h) for n, h in curve_n]
        curves += [dict(method="random search", seed=seed, n_eval=n, hypervolume=h) for n, h in curve_r]
        if seed == 0:
            front = front_table(Xn)
            rand_front = front_table(Xr[pr >= P_GOOD_MIN])
        print(f"seed {seed}: HV NSGA-II {curve_n[-1][1]:.3f} | random {curve_r[-1][1]:.3f} ({time.time() - t0:.0f} s)")
    hv = pd.DataFrame(hv_rows)
    hv.to_csv(OUT / "phase5_hv.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "phase5_hv_curves.csv", index=False)
    front.assign(method="NSGA-II").to_csv(OUT / "phase5_pareto.csv", index=False)
    rand_front.assign(method="random search").to_csv(OUT / "phase5_pareto.csv", mode="a", header=False, index=False)
    mf, hv_meas = measured_front()
    mf.to_csv(OUT / "phase5_measured_front.csv", index=False)
    # Fair comparison: the 1000 settings that were already tested, judged by the same models
    hv_tested = hypervolume(*evaluate(D[SETTINGS].to_numpy())[:2])
    hv = pd.concat([hv, pd.DataFrame([dict(method="already-tested settings (judged by the models)", seed=-1,
                                           n_eval=len(D), hypervolume=hv_tested)])], ignore_index=True)
    hv.to_csv(OUT / "phase5_hv.csv", index=False)
    sug = pick_suggestions(front)
    sug.to_csv(OUT / "phase5_suggestions.csv")

    pd.set_option("display.width", 220)
    print("\nhypervolume (higher = better trade-offs), mean +- std over seeds:")
    print(hv.groupby("method").hypervolume.agg(["mean", "std"]).round(4))
    print(f"hypervolume of the measured batches with their measured values: {hv_meas:.4f} "
          "(not comparable: includes implausibly low energy readings)")
    print(f"\nNSGA-II front: {len(front)} settings; random-search front: {len(rand_front)}")
    print("\nsuggestions (hypotheses):")
    print(sug.round(3).T.to_string())
    print("\nmeasured best batches (first 8 by energy):")
    cols = ["batch", "label_viability"] + SETTINGS + ["weight", "weight_error", "energy", "cycle_time", "variability"]
    print(mf[cols].head(8).round(3).to_string(index=False))
    print(f"done in {time.time() - t0:.0f} s")

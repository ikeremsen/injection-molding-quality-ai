"""Dataset 3 (León): targets, setting limits and helpers for Phase 5 (setting optimisation).

Definitions follow the paper (Pérez-González et al. 2026) so results stay comparable:
- part weight      = mean of the 5 weighed parts of a batch (target 5.645 g)
- weight variability = max |part weight - batch median| over the 5 parts (limit 0.073 g)
- cycle time       = 15.66 s + injection time + holding time (exact in the data, no model needed)
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .loaders import load_leon

SETTINGS = ["Tinj", "tinj", "Pinj", "Ph", "Bp", "th"]
SETTING_NAMES = {
    "Tinj": "melt temperature [°C]", "tinj": "injection time [s]", "Pinj": "injection pressure [bar]",
    "Ph": "holding pressure [bar]", "Bp": "back pressure [bar]", "th": "holding time [s]",
}
# Tested ranges (= search limits; nothing outside them is suggested) and machine resolution
BOUNDS = {"Tinj": (180, 240), "tinj": (0.5, 2.0), "Pinj": (5, 35), "Ph": (5, 35), "Bp": (15, 30), "th": (4.0, 6.0)}
RESOLUTION = {"Tinj": 1.0, "tinj": 0.1, "Pinj": 1.0, "Ph": 1.0, "Bp": 1.0, "th": 0.1}

TARGET_WEIGHT = 5.645        # g, from the paper (mean weight of defect-free parts)
VARIABILITY_LIMIT = 0.073    # g, from the paper (mean variability over all batches)
CYCLE_CONSTANT = 15.66       # s, fixed part of the cycle (from the paper; exact in the data)
ENERGY_RECORDING_ERROR = 200.0   # Wh per batch; one batch reads 268 Wh vs a median of ~43 Wh
N_GRID = 768                 # batches 1-768 = full-factorial grid; 769-1000 = space-filling (maximin) points

PART_WEIGHTS = [f"P{i}_weight" for i in range(1, 6)]


# The 7 settings the paper re-ran on the machine (Table 8), with the measured responses.
# Used only as an external check of our models; energy there is on the paper's scale (~6 Wh),
# not the dataset's per-batch scale (~40 Wh), so only its ranking can be compared.
PAPER_VALIDATION = pd.DataFrame(
    [("weight", 185, 0.6, 30, 9, 22, 4.2, 5.648, 6.03, 0.038),
     ("energy", 190, 0.6, 22, 9, 22, 4.8, 5.569, 6.00, 0.045),
     ("cycle time", 189, 0.5, 23, 9, 22, 4.0, 5.636, 5.75, 0.075),
     ("weight-energy", 190, 0.6, 23, 9, 22, 4.7, 5.623, 6.13, 0.088),
     ("weight-cycle time", 188, 0.6, 30, 9, 22, 4.0, 5.650, 5.97, 0.052),
     ("energy-cycle time", 190, 0.6, 33, 7, 22, 4.0, 5.691, 5.69, 0.075),
     ("global trade-off", 189, 0.6, 30, 8, 22, 4.0, 5.632, 6.01, 0.043)],
    columns=["case"] + SETTINGS + ["measured_weight", "measured_energy_paper_scale", "measured_variability"])

REGRESSION_TARGETS = ["weight", "variability", "energy"]
CLASSIFICATION_TARGETS = ["good_part"]
REG_MODELS = ["mean", "quadratic", "rf", "gb"]
CLS_MODELS = ["majority", "quadratic", "rf", "gb"]


def make_surrogate(name: str, target: str, seed: int = 0):
    """Candidate models. 'quadratic' = classic response-surface model (all squares and pairwise products)."""
    if target in CLASSIFICATION_TARGETS:
        if name == "majority":
            return DummyClassifier(strategy="prior")
        if name == "quadratic":
            return make_pipeline(StandardScaler(), PolynomialFeatures(2), StandardScaler(),
                                 LogisticRegression(C=1.0, max_iter=5000))
        if name == "rf":
            return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=1, random_state=seed)
        if name == "gb":
            return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, random_state=seed)
    else:
        # energy and variability are skewed with a few odd values -> absolute-error loss for boosting
        loss = "squared_error" if target == "weight" else "absolute_error"
        if name == "mean":
            return DummyRegressor(strategy="median" if loss == "absolute_error" else "mean")
        if name == "quadratic":
            return make_pipeline(StandardScaler(), PolynomialFeatures(2), StandardScaler(), Ridge(alpha=1.0))
        if name == "rf":
            return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=1, random_state=seed)
        if name == "gb":
            return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, loss=loss,
                                                 random_state=seed)
    raise ValueError(f"unknown model {name!r} for target {target!r}")


def training_rows(d: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rows a surrogate learns from: weight/variability/energy only where parts were produced (G or Y)."""
    if target in CLASSIFICATION_TARGETS:
        return d
    return d[(d.label_viability != "R") & d[target].notna()]


def cycle_time(tinj, th):
    return CYCLE_CONSTANT + np.asarray(tinj) + np.asarray(th)


def round_to_machine(X: np.ndarray) -> np.ndarray:
    """Round settings to the machine's resolution and clip them to the tested ranges."""
    X = np.atleast_2d(np.asarray(X, dtype=float)).copy()
    for j, s in enumerate(SETTINGS):
        X[:, j] = np.clip(np.round(X[:, j] / RESOLUTION[s]) * RESOLUTION[s], *BOUNDS[s])
    return X


def load_leon_targets() -> pd.DataFrame:
    """One row per batch with settings and the Phase 5 targets.

    weight, variability: only for batches that produced parts (labels G and Y).
    good_part: 1 if the batch is labelled G (part produced without heavy short shots), else 0.
    energy: NaN where missing or above ENERGY_RECORDING_ERROR.
    outlier_part: True if one part is more than 0.5 g away from its batch median (likely a typo).
    """
    df = load_leon()
    w = df[PART_WEIGHTS]
    med = w.median(axis=1)
    out = df[["batch", "label_viability"] + SETTINGS].copy()
    out["weight"] = df["weight_avg"]
    out["variability"] = w.sub(med, axis=0).abs().max(axis=1)
    out["good_part"] = (df["label_viability"] == "G").astype(int)
    out["energy"] = df["energy"].where(df["energy"] <= ENERGY_RECORDING_ERROR)
    out["cycle_time"] = df["cycle_time"]
    out["outlier_part"] = w.sub(med, axis=0).abs().gt(0.5).any(axis=1)
    out["grid_point"] = df["batch"] <= N_GRID
    return out

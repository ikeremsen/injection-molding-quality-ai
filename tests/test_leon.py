"""Dataset 3 (León) helpers, on synthetic data."""
import numpy as np
import pytest

from imqai.leon import (BOUNDS, CLS_MODELS, REG_MODELS, RESOLUTION, SETTINGS, cycle_time, make_surrogate,
                        round_to_machine)


def test_cycle_time_formula():
    assert cycle_time(0.5, 4.0) == pytest.approx(20.16)
    assert cycle_time(2.0, 6.0) == pytest.approx(23.66)


def test_round_to_machine_respects_resolution_and_bounds():
    rng = np.random.default_rng(0)
    X = rng.uniform(-100, 400, size=(200, len(SETTINGS)))
    R = round_to_machine(X)
    for j, s in enumerate(SETTINGS):
        lo, hi = BOUNDS[s]
        assert (R[:, j] >= lo).all() and (R[:, j] <= hi).all()
        steps = R[:, j] / RESOLUTION[s]
        assert np.allclose(steps, np.round(steps))


@pytest.mark.parametrize("name", REG_MODELS)
def test_regression_surrogates_fit_and_predict(name):
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, size=(80, len(SETTINGS)))
    y = X[:, 3] * 2 + rng.normal(0, 0.05, 80)
    for target in ["weight", "energy"]:
        pred = make_surrogate(name, target).fit(X, y).predict(X)
        assert pred.shape == (80,) and np.isfinite(pred).all()


@pytest.mark.parametrize("name", CLS_MODELS)
def test_good_part_classifiers_give_probabilities(name):
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, size=(80, len(SETTINGS)))
    y = (X[:, 2] > 0.4).astype(int)
    p = make_surrogate(name, "good_part").fit(X, y).predict_proba(X)[:, 1]
    assert ((p >= 0) & (p <= 1)).all()

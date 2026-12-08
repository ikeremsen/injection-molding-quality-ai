"""Validation splits must never leak: no group, and no day, on both sides of a split."""
import numpy as np
import pandas as pd
import pytest

from imqai.modeling import cross_day_splits, grouped_splits


def make_groups(n_days=3, per_day=16, parts=12, seed=0):
    """Synthetic stand-in for the Main dataset (SKZ): labels are constant within a group."""
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"day{d}_E{e:02d}" for d in range(n_days) for e in range(per_day)], parts)
    days = np.array([g.split("_")[0] for g in groups])
    y = np.repeat(rng.integers(0, 2, n_days * per_day), parts)
    return y, groups, days


@pytest.mark.parametrize("stratified", [True, False])
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("n_splits", [3, 5])
def test_grouped_splits_keep_each_group_on_one_side(stratified, seed, n_splits):
    y, groups, _ = make_groups()
    seen_in_test = np.zeros(len(y), int)
    for tr, te in grouped_splits(y, groups, seed, n_splits=n_splits, stratified=stratified):
        assert set(groups[tr]).isdisjoint(groups[te])
        assert len(np.intersect1d(tr, te)) == 0
        seen_in_test[te] += 1
    assert (seen_in_test == 1).all(), "every row must be tested exactly once"


def test_grouped_splits_are_reproducible():
    y, groups, _ = make_groups()
    a = [te.tolist() for _, te in grouped_splits(y, groups, seed=3)]
    b = [te.tolist() for _, te in grouped_splits(y, groups, seed=3)]
    assert a == b


def test_cross_day_splits_never_mix_days():
    _, _, days = make_groups()
    df = pd.DataFrame({"day": days})
    tested_days = []
    for scheme, test_day, tr, te in cross_day_splits(df):
        assert scheme == "leave_one_day_out"
        assert set(days[te]) == {test_day}
        assert test_day not in set(days[tr])
        assert len(tr) + len(te) == len(df)
        tested_days.append(test_day)
    assert sorted(tested_days) == sorted(set(days))

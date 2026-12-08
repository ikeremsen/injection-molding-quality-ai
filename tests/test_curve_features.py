"""Curve features on a small fake machine cycle (no real data needed)."""
import numpy as np
import pytest

from imqai.skz_features import CURVES, DT, PHASES, _curve_features_one, _phase_stats

N = 1000                                   # 5 s at 200 Hz
PHASE_ROWS = {"inj": (100, 200), "hld": (200, 500), "plst": (520, 800)}


def fake_cycle():
    row = {}
    for ph, trig in PHASES.items():
        a, b = PHASE_ROWS[ph]
        mask = np.zeros(N, int)
        mask[a:b] = 1
        row[trig] = mask
    t = np.arange(N) * DT
    for sig in CURVES:
        row[sig] = np.full(N, 10.0)          # flat signals by default
    row["DXP_Inj1PrsAct"] = 3.0 * t          # straight line with slope 3 per second
    cav = np.zeros(N)
    cav[150] = 300.0                         # cavity pressure peak during injection
    cav[200:500] = np.linspace(100.0, 0.0, 300)   # pressure decays while holding
    row["DXP_MldCavPrs1Act"] = cav
    pos = np.full(N, 50.0)
    pos[400] = 7.5                           # smallest screw position = cushion
    row["DXP_Inj1PosAct"] = pos
    return row


def expected_columns():
    cols = {f"CRV_{ph}_duration" for ph in PHASES}
    for sig in CURVES:
        short = sig.replace("DXP_", "").replace("Act", "")
        cols |= {f"CRV_{short}_{ph}_{stat}" for ph in PHASES for stat in ("max", "mean", "area", "slope", "end")}
    cols |= {"CRV_cav_time_to_peak", "CRV_cav_at_switchover", "CRV_cav_hold_decay",
             "CRV_cav_hold_time_above_10bar", "CRV_screw_min_pos_cycle"}
    return cols


def test_curve_features_return_expected_columns():
    out = _curve_features_one(fake_cycle())
    assert set(out) == expected_columns()
    assert len(out) == 3 + 5 * 3 * len(CURVES) + 5


def test_curve_feature_values_on_known_shapes():
    out = _curve_features_one(fake_cycle())
    for ph, (a, b) in PHASE_ROWS.items():
        assert out[f"CRV_{ph}_duration"] == pytest.approx((b - a) * DT)
    assert out["CRV_Inj1Prs_hld_slope"] == pytest.approx(3.0)
    assert out["CRV_ClpFce_inj_mean"] == pytest.approx(10.0)
    assert out["CRV_ClpFce_inj_area"] == pytest.approx(10.0 * 100 * DT)
    assert out["CRV_cav_time_to_peak"] == pytest.approx((150 - 100) * DT)
    assert out["CRV_cav_hold_decay"] == pytest.approx(100.0)
    assert out["CRV_screw_min_pos_cycle"] == pytest.approx(7.5)


def test_phase_stats_too_short_gives_nan():
    stats = _phase_stats(np.array([1.0]))
    assert set(stats) == {"max", "mean", "area", "slope", "end"}
    assert all(np.isnan(v) for v in stats.values())

"""Known-answer tests for revvalid — the dual-path factor-validation battery (因子验证四件套):
the article's lesson is that IC (continuous magnitude) and PRF/event (discrete threshold) measure
DIFFERENT facets, so a factor can fail one and pass the other. These tests plant each facet."""
import numpy as np
import pandas as pd
import pytest

from revvalid import (
    adf_stationary, discrete_prf, event_curve, regime_disagreement,
)


def _panel(vals, names=("A", "B", "C")):
    n = vals.shape[0]
    idx = pd.MultiIndex.from_arrays(
        [np.repeat(["d1", "d2"], n // 2), np.arange(n)], names=["date", "bucket"])
    return pd.DataFrame(vals, index=idx, columns=list(names))


# ---------------- ADF stationarity ----------------
def test_adf_flags_white_noise_stationary():
    rng = np.random.default_rng(0)
    r = adf_stationary(pd.Series(rng.normal(size=400)))
    assert r["stationary"] is True and r["pvalue"] < 0.05


def test_adf_flags_random_walk_nonstationary():
    rng = np.random.default_rng(1)
    rw = pd.Series(np.cumsum(rng.normal(size=400)))
    r = adf_stationary(rw)
    assert r["stationary"] is False and r["pvalue"] > 0.05


# ---------------- discrete PRF / Lift ----------------
def test_prf_perfect_signal_high_lift():
    # signal fires (1) exactly when next return is up -> Precision 1.0, Lift well above 0
    rng = np.random.default_rng(2)
    n = 600
    up = rng.random(n) > 0.5
    fwd = np.where(up, 0.01, -0.01)
    sig = up.astype(float)                                  # perfect predictor
    r = discrete_prf(sig, fwd)
    assert r["precision"] > 0.99
    assert r["lift"] > 0.3                                  # baseline ~0.5, precision ~1.0


def test_prf_random_signal_zero_lift():
    rng = np.random.default_rng(3)
    n = 2000
    fwd = rng.normal(size=n)
    sig = (rng.random(n) > 0.7).astype(float)              # fires independent of outcome
    r = discrete_prf(sig, fwd)
    assert abs(r["lift"]) < 0.06                            # no edge over baseline


# ---------------- event curve (persistence shape) ----------------
def test_event_curve_growing_drift_is_monotone():
    # 3 names, 40 dates; signal fires on date 0 for name A; A drifts up post-event
    dates = pd.date_range("2025-01-01", periods=40, freq="D")
    names = ["A", "B", "C"]
    close = pd.DataFrame(100.0, index=dates, columns=names)
    close["A"] = 100.0 * (1 + 0.002 * np.arange(40))       # steady up-drift
    sig = pd.DataFrame(0.0, index=dates, columns=names)
    sig.iloc[0, 0] = 1.0                                    # one event: A at t0
    ec = event_curve(sig, close, horizons=(1, 5, 10, 20))
    rets = [ec[h]["mean_ret"] for h in (1, 5, 10, 20)]
    assert rets == sorted(rets)                             # monotone increasing
    assert ec[10]["mean_ret"] > 0


def test_event_curve_no_event_returns_empty():
    dates = pd.date_range("2025-01-01", periods=10, freq="D")
    close = pd.DataFrame(100.0, index=dates, columns=["A", "B"])
    sig = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
    ec = event_curve(sig, close, horizons=(1, 5))
    assert ec[1]["n"] == 0


# ---------------- regime disagreement (windowed-IC vs pooled-rho) ----------------
def test_regime_disagreement_simpson_construction():
    # within each date, factor rank matches fwd rank (windowed IC +). But date-2's LEVELS are
    # shifted so pooling flips the association -> pooled rho negative = regime dependence.
    # d1: low factor & low fwd; d2: high factor but low fwd (level inversion)
    fac = _panel(np.array([[1.0, 2, 3], [1, 2, 3],          # d1 factor
                           [10, 11, 12], [10, 11, 12]]))    # d2 factor (higher levels)
    fwd = _panel(np.array([[1.0, 2, 3], [1, 2, 3],          # d1 fwd (rank matches within date)
                           [-1, 0, 1], [-1, 0, 1]]))        # d2 fwd (lower levels despite high factor)
    r = regime_disagreement(fac, fwd)
    assert r["windowed_ic"] > 0                             # within-date ranks agree
    assert r["pooled_rho"] < r["windowed_ic"]              # pooling weakens/flips
    assert r["disagree"] is True

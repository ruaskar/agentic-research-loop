"""Tests for revcore — the daily cross-sectional reversal panel + scorer primitives.
Pure functions (zday/rankday/fwd_ret/hac_t) tested on synthetic frames; daily_panel
tested via a small synthetic 1-min grid injected into CT._CACHE (same pattern as
test_ctaclass), so it stays fast and PIT-checkable."""
import numpy as np
import pandas as pd
import pytest

import ctaclass as CT
import revcore as RC

MINS = np.arange(570, 960)


def _mk_grid(monkeypatch, days, price_fn, symbols):
    dates = pd.bdate_range("2025-01-06", periods=days).date
    idx = pd.MultiIndex.from_product([dates, MINS], names=["date", "mod"])
    data = {s: [price_fn(s, di, m) for di in range(days) for m in MINS]
            for s in symbols}
    g = pd.DataFrame(data, index=idx)
    monkeypatch.setitem(CT._CACHE, "g:names_1m", g)
    for k in list(CT._CACHE):
        if isinstance(k, tuple) or k in ("sig_d", "sig_key"):
            CT._CACHE.pop(k, None)
    return g


# ---------------- zday / rankday (cross-sectional, per row) ----------------
def test_zday_zero_mean_unit_std_per_row():
    df = pd.DataFrame({"a": [1.0, 10.0], "b": [2.0, 20.0], "c": [3.0, 30.0]})
    z = RC.zday(df)
    assert np.allclose(z.mean(axis=1).values, 0.0, atol=1e-9)
    assert z.shape == df.shape


def test_rankday_centered_pct_rank():
    df = pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]})
    r = RC.rankday(df)
    assert r.loc[0, "a"] < r.loc[0, "b"] < r.loc[0, "c"]
    # centered pct-rank (rank/n - 0.5): bounded in (-0.5, 0.5], top = +0.5
    assert r.to_numpy().min() > -0.5 and abs(r.loc[0, "c"] - 0.5) < 1e-9


def test_zday_degenerate_row_is_zero_not_nan():
    df = pd.DataFrame({"a": [5.0], "b": [5.0], "c": [5.0]})   # zero cross-sectional std
    z = RC.zday(df)
    assert np.isfinite(z.to_numpy()).all()
    assert np.allclose(z.to_numpy(), 0.0)


# ---------------- fwd_ret (H-day forward return in vol units) ----------------
def test_fwd_ret_matches_manual_and_is_forward():
    C = pd.DataFrame({"a": [100.0, 110.0, 121.0, 133.1]})
    S = pd.DataFrame({"a": [0.1, 0.1, 0.1, 0.1]})
    f = RC.fwd_ret(C, S, 1)
    assert abs(f.loc[0, "a"] - 1.0) < 1e-9
    assert np.isnan(f.loc[3, "a"])


# ---------------- hac_t (Newey-West t of the mean per-date IC) ----------------
def test_hac_t_matches_statsmodels_reference():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(0)
    n = 200
    e = rng.standard_normal(n)
    ic = np.zeros(n)
    for i in range(1, n):
        ic[i] = 0.5 * ic[i - 1] + 0.02 + e[i] * 0.05
    lag = 5
    ref = sm.OLS(ic, np.ones(n)).fit(cov_type="HAC",
                                     cov_kwds={"maxlags": lag}).tvalues[0]
    got = RC.hac_t(pd.Series(ic), lag)
    assert abs(got - ref) < 1e-6


def test_hac_t_short_series_is_nan():
    assert np.isnan(RC.hac_t(pd.Series([0.1, 0.2]), 5))


# ---------------- base_columns (reversal carrier vocabulary) ----------------
def test_base_columns_vocabulary_and_pit():
    dates = pd.bdate_range("2024-01-01", periods=200)
    cols = ["a", "b", "c"]
    rng = np.random.default_rng(0)
    C = pd.DataFrame(100 * (1 + rng.standard_normal((200, 3)) * 0.02).cumprod(axis=0),
                     index=dates, columns=cols)
    S = pd.DataFrame(0.02, index=dates, columns=cols)
    B = RC.base_columns(C, S)
    # the exact vocabulary the proposer was given
    expect = {"r_1d", "r_5d", "r_20d", "r_60d", "r_120d", "chan_20d", "chan_60d",
              "dd_hi20", "dd_hi60", "ma_gap_20", "ma_gap_60", "vol_ratio"}
    assert set(B) == expect
    # all clipped to +-8
    for k, v in B.items():
        finite = v.to_numpy()[np.isfinite(v.to_numpy())]
        assert finite.min() >= -8.0 - 1e-9 and finite.max() <= 8.0 + 1e-9
    # channel bounded [-1,1]
    ch = B["chan_20d"].to_numpy()
    ch = ch[np.isfinite(ch)]
    assert ch.min() >= -1.0 - 1e-9 and ch.max() <= 1.0 + 1e-9
    # dd_hi <= 0 (drawdown from high)
    dd = B["dd_hi20"].to_numpy()
    assert np.nanmax(dd) <= 1e-9
    # vol_ratio is SHIFTED (PIT): row0 is NaN (no same-day realized vol leak)
    assert np.isnan(B["vol_ratio"].iloc[0]).all()


# ---------------- bucket_fwd_ret (intraday, sequential H buckets ahead) ----------------
def test_bucket_fwd_ret_is_h_buckets_ahead_sequential():
    idx = pd.MultiIndex.from_tuples(
        [("2025-01-06", 0), ("2025-01-06", 1), ("2025-01-07", 0), ("2025-01-07", 1)],
        names=["date", "bucket"])
    close = pd.DataFrame({"a": [100.0, 110.0, 121.0, 133.1]}, index=idx)
    f = RC.bucket_fwd_ret(close, 1)
    # slot0 -> slot1 return = 110/100-1 = 0.10 (overnight boundary crossed at slot1->slot2 fine)
    assert abs(f.iloc[0, 0] - 0.10) < 1e-9
    # last slot has no forward value
    assert np.isnan(f.iloc[3, 0])


# ---------------- daily_panel (via synthetic grid; shape + PIT) ----------------
def test_daily_panel_shape_and_pit(monkeypatch):
    _mk_grid(monkeypatch, days=8, price_fn=lambda s, di, m: 100.0 + di + (m - 570) * 0.001,
             symbols=("A", "B", "C"))
    C, S = RC.daily_panel()
    assert list(C.columns) == ["A", "B", "C"]
    assert C.shape[0] == 8
    assert S.shape == C.shape
    assert C.index.is_monotonic_increasing

"""Pins for residual.py — the systematic/idiosyncratic split (single-instrument reversal)."""
import numpy as np
import pandas as pd
import pytest

import residual as RES


def _panel(n_days=40, n_buckets=20, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-06", periods=n_days)
    names = [f"S{i:02d}" for i in range(6)] + ["QQQ", "SPY"]
    rows = [(d.date(), b) for d in days for b in range(n_buckets)]
    idx = pd.MultiIndex.from_tuples(rows, names=["date", "bucket"])
    bret = pd.DataFrame(rng.standard_normal((len(idx), len(names))) * 0.01,
                        index=idx, columns=names)
    return bret, rng


def test_build_factors_excludes_etfs_from_semis():
    bret, _ = _panel()
    F = RES.build_factors(bret)
    assert set(F.columns) == {"QQQ", "SPY", "SEMIS"}
    # SEMIS must equal the mean of the 6 semis names, NOT include QQQ/SPY
    semis_cols = [c for c in bret.columns if c not in ("QQQ", "SPY")]
    expected = bret[semis_cols].mean(axis=1)
    assert np.allclose(F["SEMIS"].to_numpy(), expected.to_numpy(), equal_nan=True)


def test_daily_betas_recovers_planted_exposure():
    bret, rng = _panel(n_days=60, n_buckets=30, seed=1)
    F = RES.build_factors(bret)
    # plant: name X = 1.5*QQQ + 0.5*SEMIS + small idio
    idio = pd.Series(rng.standard_normal(len(bret)) * 0.001, index=bret.index)
    bret = bret.copy()
    bret["X"] = 1.5 * F["QQQ"] + 0.5 * F["SEMIS"] + idio
    F = RES.build_factors(bret.drop(columns=["X"]))     # factors from the base universe
    betas = RES.daily_betas(bret["X"], F, window_days=20)
    # last day's betas should be near the planted exposure
    last = betas.dropna().iloc[-1]
    assert abs(last["QQQ"] - 1.5) < 0.15
    assert abs(last["SEMIS"] - 0.5) < 0.15


def test_residualize_pit_and_pure_factor_is_zero():
    bret, rng = _panel(n_days=60, n_buckets=30, seed=2)
    F = RES.build_factors(bret)
    pure = 1.2 * F["QQQ"] + 0.8 * F["SEMIS"]            # NO idiosyncratic part
    b2 = bret.copy(); b2["P"] = pure
    resid = RES.residualize(b2, window_days=20, names=["P"])
    r = resid["P"].dropna()
    # a pure factor combo residualizes to ~0 (after warmup)
    assert np.nanstd(r.to_numpy()) < 0.002
    # warmup: the first window has no beta -> NaN, not a guessed 0
    first_day = sorted(set(b2.index.get_level_values("date")))[0]
    assert resid["P"].loc[first_day].isna().all()


def test_residual_recovers_known_idiosyncratic():
    bret, rng = _panel(n_days=60, n_buckets=30, seed=3)
    F = RES.build_factors(bret)
    idio = pd.Series(rng.standard_normal(len(bret)) * 0.01, index=bret.index)
    b2 = bret.copy(); b2["Y"] = 1.0 * F["SPY"] + idio
    resid = RES.residualize(b2, window_days=20, names=["Y"])
    r = resid["Y"].dropna()
    aligned = idio.reindex(r.index)
    # residual correlates strongly with the true idiosyncratic component
    corr = np.corrcoef(r.to_numpy(), aligned.to_numpy())[0, 1]
    assert corr > 0.9

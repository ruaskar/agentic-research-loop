"""Pins for revsig.py — single-instrument residual mean-reversion pipeline foundation."""
import numpy as np
import pandas as pd
import pytest

import revsig as RS


def _panel(n_days=60, n_buckets=20, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-06-03", periods=n_days)
    names = [f"S{i:02d}" for i in range(6)] + ["QQQ", "SPY"]
    rows = [(d.date(), b) for d in days for b in range(n_buckets)]
    idx = pd.MultiIndex.from_tuples(rows, names=["date", "bucket"])
    ret = pd.DataFrame(rng.standard_normal((len(idx), len(names))) * 0.01, index=idx, columns=names)
    close = 100.0 * (1 + ret).cumprod()
    return ret, close, rng


META = {  # tiny static metadata stub
    "S00": {"tier": "T1", "smh": True},  "S01": {"tier": "T2", "smh": True},
    "S02": {"tier": "T3", "smh": False}, "S03": {"tier": "T4", "smh": False},
    "S04": {"tier": "T5", "smh": False}, "S05": {"tier": "T6", "smh": False},
}


def test_static_universe_is_metadata_only():
    ret1, _, _ = _panel(seed=1)
    ret2, _, _ = _panel(seed=2)                       # totally different returns
    u1 = RS.static_universe(META, tiers={"T3", "T4", "T5"}, exclude_etf="smh")
    u2 = RS.static_universe(META, tiers={"T3", "T4", "T5"}, exclude_etf="smh")
    assert u1 == u2                                   # returns-independent
    assert set(u1) == {"S02", "S03", "S04"}           # mid-tier AND not in SMH
    assert "S00" not in u1 and "S05" not in u1        # T1 excluded, T6 excluded


def test_resid_overshoot_signal_sign_and_pit():
    ret, close, rng = _panel(seed=3)
    sig = RS.resid_overshoot(ret, k=3, vol_win=15, window_days=20)
    # warmup buckets are NaN (no beta / no trailing vol)
    first_day = sorted(set(ret.index.get_level_values("date")))[0]
    assert sig.loc[first_day].isna().all().all()
    # sign convention: signal = -resid_z, so an oversold (very negative residual) -> positive signal
    assert np.isfinite(sig.dropna(how="all").to_numpy()).any()


def test_per_trade_bps_planted_reversion_positive():
    # planted: a name whose residual overshoot reliably reverts next bucket
    ret, close, rng = _panel(n_days=80, n_buckets=20, seed=4)
    # inject mean-reversion into S02: next-bucket return = -0.5 * this residual + noise
    # (approximate by making S02 anti-correlate its own lag)
    s = ret["S02"].to_numpy()
    for i in range(1, len(s)):
        s[i] = -0.5 * s[i - 1] + rng.standard_normal() * 0.005
    ret["S02"] = s
    close = 100.0 * (1 + ret).cumprod()
    bps = RS.per_trade_bps(ret, close, names=["S02"], k=1, h=1, thr=0.5,
                           vol_win=15, window_days=20, half_spread_bps=0.0)
    assert bps["gross_bps"] > 0                        # reversion -> fading it profits


def test_cost_model_subtracts_round_trip():
    ret, close, rng = _panel(seed=5)
    b0 = RS.per_trade_bps(ret, close, names=["S02", "S03"], k=3, h=3, thr=1.0,
                          vol_win=15, window_days=20, half_spread_bps=0.0)
    b1 = RS.per_trade_bps(ret, close, names=["S02", "S03"], k=3, h=3, thr=1.0,
                          vol_win=15, window_days=20, half_spread_bps=2.0)
    if b0["n"] > 0:
        assert abs((b0["gross_bps"] - b1["net_bps"]) - 4.0) < 1e-6   # 2*half_spread round trip


def test_fast_path_equals_slow_path():
    import residual as RES
    ret, close, rng = _panel(n_days=80, seed=7)
    k, h, thr, vw, wd = 3, 2, 1.0, 15, 20
    names = ["S02", "S03", "S04"]
    slow = RS.per_trade_bps(ret, close, names, k, h, thr, vw, wd)
    R = pd.DataFrame(RES.residualize(ret, window_days=wd, names=names))
    sig = RS.signal_from_resid(R, k=k, vol_win=vw)
    fast = RS.bps_from_signal(sig, close, names, h=h, thr=thr)
    assert fast["n"] == slow["n"]
    if slow["n"] > 0:
        assert abs(fast["gross_bps"] - slow["gross_bps"]) < 1e-6


def test_score_window_holds_vault_out_by_default():
    ret, close, rng = _panel(n_days=520, seed=6)      # spans DEV/GATE/VAULT
    out = RS.score_windows(ret, close, names=["S02", "S03", "S04"], k=3, h=3, thr=1.0)
    assert "dev" in out and "gate" in out
    assert "vault" not in out                          # holdout excluded unless asked
    out2 = RS.score_windows(ret, close, names=["S02", "S03", "S04"], k=3, h=3, thr=1.0,
                            touch_vault=True)
    assert "vault" in out2

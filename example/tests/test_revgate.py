"""The r11-mistake guard: pre-registered gate tests for revgate.score_feature.

Synthetic panels only (no real data). We build a daily close panel C from a returns
matrix so the H-step forward return y = revcore.fwd_ret(C,S,H) is known, then plant a
feature with a controlled relationship to y per window/half, and assert the gate verdict.

The three load-bearing tests:
  1. REAL stable signal            -> SELECT True
  2. REGIME-FLIP (DEV halves oppose, but same_sign(dev,gate) holds) -> devhalf_stable False -> reject
  3. placebo-dirty conjunction     -> SELECT False (the placebo leg of the AND)
Plus: real signal's placebo collapses (clean); a weak-t stable signal is rejected by |gate_t|.
"""
import numpy as np
import pandas as pd
import pytest

import revcore as RC
import revgate as RG
from devtools import DEV_END, GATE_END

DEV_END = pd.Timestamp(DEV_END)
GATE_END = pd.Timestamp(GATE_END)
N_NAMES = 40


def _dates(n=260):
    return pd.bdate_range("2024-10-01", periods=n)


def _panel_from_returns(ret: pd.DataFrame):
    """C = 100*cumprod(1+ret) so fwd_ret(C, S=1, H=1)[t] = ret[t+1]. S is constant 1."""
    C = 100.0 * (1.0 + ret).cumprod()
    S = pd.DataFrame(1.0, index=C.index, columns=C.columns)
    return C, S


def _build(mode: str, seed: int = 0):
    """Return (feat, C, S, H). y = fwd_ret(C,S,1) = ret shifted up by one row.
    We plant feat window-by-window with a controlled sign vs y."""
    rng = np.random.default_rng(seed)
    dates = _dates()
    cols = [f"n{i:02d}" for i in range(N_NAMES)]
    ret = pd.DataFrame(rng.standard_normal((len(dates), N_NAMES)) * 0.02,
                       index=dates, columns=cols)
    C, S = _panel_from_returns(ret)
    H = 1
    y = RC.fwd_ret(C, S, H)                       # y[t] = ret[t+1]/(1*1)

    dev_mask = dates <= DEV_END
    gate_mask = (dates > DEV_END) & (dates <= GATE_END)
    dev_dates = dates[dev_mask]
    half = len(dev_dates) // 2
    devA = dev_dates[:half]
    devB = dev_dates[half:]

    # noise scaled to the SIGNAL magnitude (y ~ N(0, 0.02) vol units); small noise -> strong IC
    z = pd.DataFrame(rng.standard_normal((len(dates), N_NAMES)),
                     index=dates, columns=cols)
    feat = pd.DataFrame(0.0, index=dates, columns=cols)

    if mode == "real":                            # stable strong positive IC everywhere
        feat = y + 0.01 * z
    elif mode == "regime_flip":                   # DEV-A +strong, DEV-B -strong, GATE + ; dev-full slightly +
        feat.loc[devA] = (y.loc[devA] + 0.01 * z.loc[devA])            # strong +
        feat.loc[devB] = (-0.6 * y.loc[devB] + 0.01 * z.loc[devB])     # strong - (devA dominates net)
        gd = dates[gate_mask]
        feat.loc[gd] = (y.loc[gd] + 0.01 * z.loc[gd])
    elif mode == "weak":                          # real but tiny -> |gate_t| below bar
        feat = y + 0.6 * z                        # noise dominates -> near-zero IC
    else:
        raise ValueError(mode)
    return feat, C, S, H


# ---------------- 1. REAL signal SELECTs ----------------
def test_real_stable_signal_selects():
    feat, C, S, H = _build("real")
    r = RG.score_feature(feat, C, S, H)
    assert r["same_sign"] is True
    assert r["devhalf_stable"] is True
    assert r["placebo_clean"] is True
    assert abs(r["gate_t"]) >= 1.5
    assert r["SELECT"] is True


# ---------------- 2. REGIME-FLIP rejected by DEV-half stability ----------------
def test_regime_flip_rejected_by_devhalf_even_when_same_sign():
    feat, C, S, H = _build("regime_flip")
    r = RG.score_feature(feat, C, S, H)
    # the r11 false positive: same_sign(dev,gate) passes ...
    assert r["same_sign"] is True
    # ... but the DEV halves disagree in sign -> devhalf_stable kills it
    assert np.sign(r["devhalf_a_ic"]) != np.sign(r["devhalf_b_ic"])
    assert r["devhalf_stable"] is False
    assert r["SELECT"] is False


# ---------------- 3. placebo leg of the conjunction ----------------
def test_real_signal_placebo_collapses():
    feat, C, S, H = _build("real")
    r = RG.score_feature(feat, C, S, H)
    # within-date shuffle drives the placebo t toward zero, far below the real gate t
    assert abs(r["placebo_t"]) < 1.0
    assert abs(r["placebo_t"]) < abs(r["gate_t"])


def test_conjunction_rejects_when_placebo_dirty():
    # placebo catches SCORING-PROCESS artifacts (noise-floor integrity); test the AND leg
    row = {"same_sign": True, "devhalf_stable": True, "placebo_clean": False, "gate_t": 3.0}
    assert RG.select(row) is False
    row["placebo_clean"] = True
    assert RG.select(row) is True


# ---------------- weak-t stable signal rejected by |gate_t| ----------------
def test_weak_stable_signal_rejected_by_gate_t():
    feat, C, S, H = _build("weak")
    r = RG.score_feature(feat, C, S, H)
    assert abs(r["gate_t"]) < 1.5
    assert r["SELECT"] is False


# ---------------- intraday (bucket-panel) scorer ----------------
def _bucket_panel(seed=0, n_days=520, n_buckets=6):
    """(date,bucket)-indexed close + a planted-reversal feature spanning DEV/GATE/VAULT."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-06-03", periods=n_days)
    cols = [f"n{i:02d}" for i in range(N_NAMES)]
    rows = [(d.date(), b) for d in days for b in range(n_buckets)]
    idx = pd.MultiIndex.from_tuples(rows, names=["date", "bucket"])
    ret = pd.DataFrame(rng.standard_normal((len(idx), N_NAMES)) * 0.01,
                       index=idx, columns=cols)
    close = 100.0 * (1.0 + ret).cumprod()
    return close, ret, idx, cols, rng


def test_intraday_real_signal_selects():
    close, ret, idx, cols, rng = _bucket_panel(0)
    H = 1
    import revcore as RC2
    y = RC2.bucket_fwd_ret(close, H)
    feat = y + 0.01 * pd.DataFrame(rng.standard_normal(y.shape), index=y.index, columns=cols)
    r = RG.score_feature_intraday(feat, ret, H)
    assert r["SELECT"] is True
    assert r["same_sign"] and r["devhalf_stable"] and r["placebo_clean"]


def test_intraday_field_contract():
    close, ret, idx, cols, rng = _bucket_panel(1)
    H = 1
    import revcore as RC2
    y = RC2.bucket_fwd_ret(close, H)
    feat = y + 0.01 * pd.DataFrame(rng.standard_normal(y.shape), index=y.index, columns=cols)
    r = RG.score_feature_intraday(feat, ret, H)
    for k in ("dev_ic", "gate_ic", "gate_t", "vault_ic", "same_sign",
              "devhalf_stable", "placebo_t", "placebo_clean", "SELECT"):
        assert k in r


# ---------------- field presence contract ----------------
def test_score_feature_field_contract():
    feat, C, S, H = _build("real")
    r = RG.score_feature(feat, C, S, H)
    for k in ("dev_ic", "dev_t", "gate_ic", "gate_t", "vault_ic", "vault_t",
              "same_sign", "devhalf_a_ic", "devhalf_b_ic", "devhalf_stable",
              "placebo_t", "placebo_clean", "SELECT", "n_dev_dates", "n_gate_dates"):
        assert k in r, f"missing field {k}"

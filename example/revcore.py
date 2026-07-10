"""Cross-sectional reversal research core — the daily panel + PIT scorer primitives.

Promoted from the r11/r12 scratch harness (%TEMP%/cta_dig/{dig,cs_model}.py) into the
repo so the reversal arc's scoring is version-controlled (the prior arc's reproduction
risk). Daily leg only here; the intraday volume-clock leg lives in volclock.py and reuses
`zday`/`rankday`/`fwd_ret`/`hac_t` on a (date,bucket) panel.

Everything PIT: the daily sigma is shifted; forward returns are strictly forward.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ctaclass as CT


# ---------------- daily close/sigma panel (one decision/day, cadence 390) ----------------
def daily_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-name daily close series -> wide (dates x symbols) close matrix C + shifted
    daily-sigma matrix S. PIT throughout (sigma shifted inside ctaclass._daily_sigma;
    any feature reads history through its row). Lifted from dig.daily_panel."""
    g = CT._grid("names_1m")
    syms = list(g.columns)
    closes, sigmas = {}, {}
    for sym in syms:
        strat = {"class": "cta", "grid": "names_1m", "symbol": sym,
                 "cadence_min": 390, "overnight": True}
        dg = CT._decision_grid(strat)
        px = dg["px"][:, 0]
        dates = pd.to_datetime(dg["dates"])
        sig_d = CT._daily_sigma(dg)[:, 0]
        closes[sym] = pd.Series(px, index=dates)
        sigmas[sym] = pd.Series(sig_d, index=dates)
    C = pd.DataFrame(closes).sort_index()
    S = pd.DataFrame(sigmas).reindex(C.index)
    return C, S


# ---------------- cross-sectional ops (per row = per date/bucket) ----------------
def zday(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize each row across columns (cross-section). Degenerate (zero-std) rows
    -> 0, never NaN (a flat cross-section carries no reversal signal, not a missing one)."""
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0, np.nan)
    z = df.sub(mu, axis=0).div(sd, axis=0)
    return z.fillna(0.0)


def rankday(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank per row, centered to [-0.5, 0.5]."""
    return df.rank(axis=1, pct=True) - 0.5


# ---------------- reversal carrier vocabulary (per-name, PIT) ----------------
def base_columns(C: pd.DataFrame, S: pd.DataFrame) -> dict:
    """The per-name point-in-time carriers a cross-sectional reversal proposer composes
    over. All trailing returns are in the name's daily-vol units (comparable across names)
    and clipped +-8; vol_ratio is shifted (PIT). This is the round vocabulary — versioned
    so a round is reproducible (the r11/r12 scratch defined these ad hoc in %TEMP%)."""
    B = {}
    for L in (1, 5, 20, 60, 120):
        B[f"r_{L}d"] = (C / C.shift(L) - 1.0) / (S * np.sqrt(L))
    for L in (20, 60):
        hi = C.rolling(L, min_periods=L).max()
        lo = C.rolling(L, min_periods=L).min()
        B[f"chan_{L}d"] = 2.0 * (C - lo) / (hi - lo).replace(0, np.nan) - 1.0
        B[f"dd_hi{L}"] = (C / hi - 1.0) / S
        ma = C.rolling(L, min_periods=L).mean()
        B[f"ma_gap_{L}"] = (C / ma - 1.0) / S
    ret1 = C.pct_change(fill_method=None)
    dv = ret1.rolling(20, min_periods=10).std()
    dv_l = ret1.rolling(60, min_periods=30).std()
    B["vol_ratio"] = (dv / dv_l).shift(1)
    # channel stays in [-1,1]; everything else clipped +-8
    return {k: (v if k.startswith("chan_") else v.clip(-8, 8)) for k, v in B.items()}


# ---------------- forward return target ----------------
def fwd_ret(C: pd.DataFrame, S: pd.DataFrame, H: int) -> pd.DataFrame:
    """H-step FORWARD return in vol units, aligned to each row. vol = shifted sigma*sqrt(H).
    The last H rows have no forward value (NaN)."""
    fwd = C.shift(-H) / C - 1.0
    return fwd / (S * np.sqrt(H))


# ---------------- intraday forward return (sequential, H buckets ahead) ----------------
def bucket_fwd_ret(close: pd.DataFrame, H: int) -> pd.DataFrame:
    """H-bucket FORWARD raw return on a (date,bucket)-indexed close panel, in sequential
    slot order (overnight boundary included by design — bucket holds may span the close).
    The last H slots of the panel have no forward value (NaN)."""
    return close.shift(-H) / close - 1.0


# ---------------- HAC (Newey-West) t of the per-date IC mean ----------------
def hac_t(ic_series: pd.Series, lag: int) -> float:
    """Newey-West t-stat of the mean of a per-date IC series, at the given lag. This is
    the CORRECT t for OVERLAPPING H-period forward returns (consecutive daily ICs are
    autocorrelated up to H-1 lags; the naive mean/std t overstates significance).

    Equivalent to OLS of the IC series on a constant with HAC (Bartlett) covariance."""
    x = np.asarray(ic_series, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < max(3, lag + 1):
        return float("nan")
    mu = x.mean()
    u = x - mu                                     # residuals from the mean
    gamma0 = (u @ u) / n                           # variance
    s = gamma0
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)                  # Bartlett kernel
        cov = (u[k:] @ u[:-k]) / n
        s += 2.0 * w * cov
    if s <= 0:
        return float("nan")
    se = np.sqrt(s / n)                            # SE of the mean
    if se == 0:
        return float("nan")
    return float(mu / se)

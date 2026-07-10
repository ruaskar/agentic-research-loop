"""Systematic / idiosyncratic split for single-instrument intraday reversal.

The reframe off cross-sectional books (2026-07-05): the bet is a single ticker's snap-back
after an intraday overshoot, not a 140-name spread. A raw overshoot conflates two moves —
a SYSTEMATIC one (the sector/macro moved and this name has beta) which is real repricing and
does NOT revert, and an IDIOSYNCRATIC one (uninformed/liquidity dislocation) which does. This
module produces the residual = the idiosyncratic part, by regressing each name's bucket
returns on {QQQ, SPY, semis-mean} with PIT (trailing, shifted) betas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_ETFS = ("QQQ", "SPY")


def build_factors(bret: pd.DataFrame) -> pd.DataFrame:
    """{QQQ, SPY, SEMIS}. SEMIS = equal-weight mean of the non-ETF names (the sector factor,
    macro-uncontaminated); QQQ/SPY are the macro legs (they are 2 of the panel columns)."""
    semis_cols = [c for c in bret.columns if c not in _ETFS]
    return pd.DataFrame({
        "QQQ": bret["QQQ"] if "QQQ" in bret else np.nan,
        "SPY": bret["SPY"] if "SPY" in bret else np.nan,
        "SEMIS": bret[semis_cols].mean(axis=1),
    }, index=bret.index)


def daily_betas(name_ret: pd.Series, F: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Per-day OLS betas of a name's bucket returns on the 3 factors over a TRAILING
    window_days of sessions, shifted one day (PIT). Index = date, cols = factor names."""
    facs = list(F.columns)
    days = sorted(set(name_ret.index.get_level_values("date")))
    # per-day design blocks
    rows = {}
    for d in days:
        y = name_ret.loc[d]
        X = F.loc[d]
        rows[d] = (y, X)
    out = {}
    for i, d in enumerate(days):
        if i < window_days:
            out[d] = {f: np.nan for f in facs}
            continue
        win = days[i - window_days:i]                  # STRICTLY prior days (PIT)
        ys, Xs = [], []
        for w in win:
            y, X = rows[w]
            ys.append(y.to_numpy(float))
            Xs.append(X.to_numpy(float))
        yv = np.concatenate(ys)
        Xv = np.vstack(Xs)
        m = np.isfinite(yv) & np.isfinite(Xv).all(axis=1)
        if m.sum() < len(facs) + 2:
            out[d] = {f: np.nan for f in facs}
            continue
        Xd = np.column_stack([np.ones(m.sum()), Xv[m]])  # intercept + factors
        beta, *_ = np.linalg.lstsq(Xd, yv[m], rcond=None)
        out[d] = {f: beta[j + 1] for j, f in enumerate(facs)}
    return pd.DataFrame(out).T


def residualize(bret: pd.DataFrame, window_days: int, names=None) -> dict:
    """{name: residual Series} = actual bucket return - beta.factors, per bucket, using that
    day's PIT betas. Warmup (first window_days) -> NaN. `names` defaults to non-ETF names."""
    F = build_factors(bret)
    facs = list(F.columns)
    tgt = names if names is not None else [c for c in bret.columns if c not in _ETFS]
    out = {}
    for nm in tgt:
        b = daily_betas(bret[nm], F, window_days)        # date x factor
        # broadcast daily betas to each bucket, dot with factors, subtract
        dates = bret.index.get_level_values("date")
        Bexp = b.reindex(dates).to_numpy(float)          # (n_rows x n_fac)
        Fv = F[facs].to_numpy(float)
        systematic = np.nansum(Bexp * Fv, axis=1)
        # where any beta is NaN (warmup), residual is NaN
        warm = np.isnan(Bexp).any(axis=1)
        resid = bret[nm].to_numpy(float) - systematic
        resid[warm] = np.nan
        out[nm] = pd.Series(resid, index=bret.index)
    return out

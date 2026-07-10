"""Single-instrument residual mean-reversion pipeline foundation.

Promotes the scratch pulses into version-controlled code. The bet: fade a name's IDIOSYNCRATIC
overshoot (residual.py systematic/idiosyncratic split), on a STATIC-metadata universe (tier +
ETF membership — returns-independent, so the universe choice carries no data-snooping even
though the vault was peeked at while finding the mid-tier/non-ETF cluster). Scored as per-trade
close-fill bps net of a round-trip cost, with the vault held out unless explicitly touched.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import residual as RES
from devtools import DEV_END, GATE_END

DEV_END = pd.Timestamp(DEV_END)
GATE_END = pd.Timestamp(GATE_END)


def static_universe(meta: dict, tiers: set, exclude_etf: str | None = None) -> list:
    """Universe from METADATA ONLY: names whose tier is in `tiers`, optionally excluding
    members of an ETF (meta[name][exclude_etf] truthy). Returns-independent by construction."""
    out = []
    for name, m in meta.items():
        if m.get("tier") not in tiers:
            continue
        if exclude_etf and m.get(exclude_etf):
            continue
        out.append(name)
    return sorted(out)


def resid_overshoot(ret: pd.DataFrame, k: int, vol_win: int, window_days: int,
                    names=None) -> pd.DataFrame:
    """Signal = -resid_z. resid_z = trailing-k cumulative residual / own trailing residual-cum
    vol (PIT shifted one bucket). Residual from the systematic/idiosyncratic split. Fade sign:
    a very negative residual (idiosyncratic oversold) -> large POSITIVE signal (go long)."""
    R = pd.DataFrame(RES.residualize(ret, window_days=window_days, names=names))
    cum = R.groupby(level="date", group_keys=False).apply(
        lambda g: (1 + g).rolling(k, min_periods=k).apply(np.prod, raw=True) - 1)
    vol = cum.groupby(level="date", group_keys=False).apply(
        lambda g: g.rolling(vol_win, min_periods=max(5, vol_win // 2)).std())
    vol_pit = vol.groupby(level="date", group_keys=False).shift(1)
    resid_z = (cum / vol_pit).clip(-8, 8)
    return -resid_z


def signal_from_resid(R: pd.DataFrame, k: int, vol_win: int) -> pd.DataFrame:
    """Signal = -resid_z from a PRECOMPUTED residual panel R (residualize output as a frame).
    Same math as resid_overshoot but skips the expensive residualization — for sweeps that
    reuse one residual panel across many (k, vol_win) settings."""
    cum = R.groupby(level="date", group_keys=False).apply(
        lambda g: (1 + g).rolling(k, min_periods=k).apply(np.prod, raw=True) - 1)
    vol = cum.groupby(level="date", group_keys=False).apply(
        lambda g: g.rolling(vol_win, min_periods=max(5, vol_win // 2)).std())
    vol_pit = vol.groupby(level="date", group_keys=False).shift(1)
    return (-(cum / vol_pit)).clip(-8, 8)


def bps_from_signal(sig: pd.DataFrame, close: pd.DataFrame, names: list, h: int, thr: float,
                    half_spread_bps: float = 0.0, mask=None) -> dict:
    """Per-trade bps from a PRECOMPUTED signal panel (fast path for sweeps)."""
    names = [n for n in names if n in sig.columns]
    s = sig[names]
    fwd = (close.shift(-h) / close - 1.0)[names]
    if mask is not None:
        s = s[mask]; fwd = fwd[mask]
    sv = s.to_numpy(); fv = fwd.to_numpy()
    ok = np.isfinite(fv) & np.isfinite(sv)
    longs = fv[(sv > thr) & ok]; shorts = fv[(sv < -thr) & ok]
    n = len(longs) + len(shorts)
    if n == 0:
        return {"gross_bps": float("nan"), "net_bps": float("nan"), "n": 0, "se_bps": float("nan")}
    pnl = np.concatenate([longs, -shorts]) * 1e4
    gross = float(pnl.mean())
    return {"gross_bps": gross, "net_bps": gross - 2.0 * half_spread_bps,
            "n": int(n), "se_bps": float(pnl.std() / np.sqrt(len(pnl)))}


def per_trade_bps(ret: pd.DataFrame, close: pd.DataFrame, names: list, k: int, h: int,
                  thr: float, vol_win: int = 30, window_days: int = 20,
                  half_spread_bps: float = 0.0, mask=None) -> dict:
    """Per-trade close-fill bps. Long where signal>+thr (oversold, fade up), short where
    signal<-thr (overbought, fade down). net = gross - 2*half_spread_bps (round trip)."""
    names = [n for n in names if n in ret.columns]
    sig = resid_overshoot(ret, k=k, vol_win=vol_win, window_days=window_days, names=names)
    fwd = (close.shift(-h) / close - 1.0)[names]
    if mask is not None:
        sig = sig[mask]; fwd = fwd[mask]
    sv = sig.to_numpy(); fv = fwd.to_numpy()
    ok = np.isfinite(fv) & np.isfinite(sv)
    longs = fv[(sv > thr) & ok]                        # signal>+thr = oversold = go long
    shorts = fv[(sv < -thr) & ok]                      # signal<-thr = overbought = go short
    n = len(longs) + len(shorts)
    if n == 0:
        return {"gross_bps": float("nan"), "net_bps": float("nan"), "n": 0, "se_bps": float("nan")}
    pnl = np.concatenate([longs, -shorts]) * 1e4      # short PnL = -return
    gross = float(pnl.mean())
    return {"gross_bps": gross, "net_bps": gross - 2.0 * half_spread_bps,
            "n": int(n), "se_bps": float(pnl.std() / np.sqrt(len(pnl)))}


def _wmask(index, which):
    dl = pd.to_datetime(index.get_level_values("date"))
    if which == "dev":
        return dl <= DEV_END
    if which == "gate":
        return (dl > DEV_END) & (dl <= GATE_END)
    return dl > GATE_END


def score_windows(ret: pd.DataFrame, close: pd.DataFrame, names: list, k: int, h: int,
                  thr: float, vol_win: int = 30, window_days: int = 20,
                  half_spread_bps: float = 0.0, touch_vault: bool = False) -> dict:
    """Per-window per-trade bps. VAULT held out unless touch_vault=True."""
    wins = ["dev", "gate"] + (["vault"] if touch_vault else [])
    out = {}
    for w in wins:
        m = _wmask(ret.index, w)
        out[w] = per_trade_bps(ret, close, names, k, h, thr, vol_win, window_days,
                               half_spread_bps, mask=m)
    return out

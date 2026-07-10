#!/usr/bin/env python3
"""CTA v3: the continuous position process on the RAW 1-min grid.

Signals recompute at every decision point (configurable cadence, 1-min to daily) from
history through that minute; positions may carry overnight (multi-day holds native);
`basket` trades the equal-weight universe as ONE instrument (the index-level book of the
intraday-momentum papers). Costs on turnover |dw| with the per-order commission floor.
No entry/exit events, no fixed hold, no stops — orders happen when the target weight
crosses the no-trade band. Deterministic; consistency stat = pos_month_frac.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from costmodel import MIN_ORDER, PER_SHARE
from devtools import DEV_END, GATE_END

_STORE = Path(os.environ.get("MARKET_DATA_1M", "./data/1m-parquet"))
_GRID = Path(__file__).resolve().parent / "_runs" / "price_grid_1m.parquet"
_GRIDS = {"names_1m": _GRID,}
_MARKET = Path(__file__).resolve().parent / "_runs" / "market_daily.parquet"
_PPY = 252
_REBAL_BAND = 0.25
_MIN_RTH, _MAX_RTH = 570, 960            # 09:30..16:00 ET minutes-of-day
_CADENCES = (1, 5, 15, 30, 60, 390)

# INSTRUMENT-AGNOSTIC signal primitives for signal.model="expr": every column computed
# from the ticker's OWN history through the decision point, in vol units or bounded
# ranges (scale-free -> one formula transfers across instruments). All PIT.
SIG_PRIMS = {
    "r1": "return over the last 1 decision step, in step-vol units",
    "r5": "return over the last 5 decision steps, step-vol units",
    "r20": "return over the last 20 decision steps, step-vol units",
    "r_day": "return since the prior session close, in daily-vol units",
    "r_5d": "return over the last 5 sessions, daily-vol units",
    "r_20d": "return over the last 20 sessions, daily-vol units",
    "chan20": "position in the 20-step high-low channel, centered -1..1",
    "chan_5d": "position in the 5-session close channel, centered -1..1",
    "vol_ratio": "short-run vol / long-run vol (20-step rv vs 20-day rv), ~1 = normal",
    "tod": "time of day 0 (open) .. 1 (close)",
}


# ---------------- grid build ----------------

def build_grid(out: Path = _GRID) -> pd.DataFrame:
    """1-min RTH close grid: index=(date, minute-of-day), columns=symbols. Within-day
    ffill only (a gap at the open stays NaN until the first print)."""
    frames = {}
    syms = sorted(p.name for p in _STORE.iterdir() if p.is_dir())
    for i, sym in enumerate(syms):
        fs = sorted(glob.glob(str(_STORE / sym / "*.parquet")))
        if not fs:
            continue
        d = pd.concat([pd.read_parquet(f, columns=["timestamp", "close"]) for f in fs],
                      ignore_index=True)
        ts = pd.to_datetime(d["timestamp"])
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize("UTC")
        et = ts.dt.tz_convert("America/New_York")
        mod = et.dt.hour * 60 + et.dt.minute
        m = (mod >= _MIN_RTH) & (mod < _MAX_RTH)
        s = pd.Series(d["close"].to_numpy(float)[m.to_numpy()],
                      index=pd.MultiIndex.from_arrays(
                          [et.dt.date[m], mod[m]], names=["date", "mod"]))
        frames[sym] = s[~s.index.duplicated(keep="last")]
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(syms)} symbols...", flush=True)
    g = pd.DataFrame(frames).sort_index()
    g = g.groupby(level="date", group_keys=False).ffill()   # within-day ffill only
    out.parent.mkdir(exist_ok=True)
    g.to_parquet(out)
    print(f"wrote {out}: {g.shape[0]:,} minute-rows x {g.shape[1]} symbols, "
          f"{g.index.get_level_values('date').nunique()} days")
    return g



def build_market_grid(symbols=("SPY", "QQQ"), out: Path = _MARKET) -> pd.DataFrame:
    """Daily benchmark returns (SPY, QQQ) for market-alpha attribution. A CTA that longs a
    trending instrument earns SMART BETA, not disguised beta — the correct null is passive
    MARKET exposure, not the timed instrument itself. index=date (naive), cols=daily rets."""
    import yfinance as yf
    frames = {}
    for sym in symbols:
        px = yf.download(sym, period="730d", interval="1d", progress=False, auto_adjust=True)["Close"]
        px = px[sym] if hasattr(px, "columns") else px
        px.index = pd.to_datetime(px.index).tz_localize(None).date
        frames[sym] = px.pct_change()
    g = pd.DataFrame(frames).dropna(how="all")
    out.parent.mkdir(exist_ok=True)
    g.to_parquet(out)
    print(f"wrote {out}: {g.shape[0]:,} days x {list(g.columns)}")
    return g


_CACHE: dict = {}


def _grid(name: str = "names_1m") -> pd.DataFrame:
    key = f"g:{name}"
    if key not in _CACHE:
        _CACHE[key] = pd.read_parquet(_GRIDS[name])
    return _CACHE[key]


def _market() -> pd.DataFrame | None:
    if "mkt" not in _CACHE:
        _CACHE["mkt"] = pd.read_parquet(_MARKET) if _MARKET.exists() else None
    return _CACHE["mkt"]


def _market_alpha(daily_net: pd.Series, benchmark: str) -> dict:
    """Regress the strategy's daily net returns on the market benchmark's daily returns.
    Returns market beta, the alpha INTERCEPT (bps/day), and its Newey-West-free t-stat.
    The honest CTA null: is the strategy's return more than its passive-market share?"""
    mkt = _market()
    if mkt is None or benchmark not in mkt.columns:
        return {}
    m = mkt[benchmark]
    m.index = pd.to_datetime(pd.Index(m.index))
    idx = pd.to_datetime(daily_net.index)
    r = m.reindex(idx).to_numpy(float)
    y = daily_net.to_numpy(float)
    ok = np.isfinite(r) & np.isfinite(y)
    if ok.sum() < 30 or np.nanvar(r[ok]) <= 0:
        return {}
    x, yy = r[ok], y[ok]
    beta = float(np.cov(yy, x, ddof=1)[0, 1] / np.var(x, ddof=1))
    alpha = float(yy.mean() - beta * x.mean())
    resid = yy - (alpha + beta * x)
    se = float(resid.std(ddof=2) / np.sqrt(len(resid)))
    return {"mkt_beta": round(beta, 3),
            "alpha_bps_day": round(alpha * 1e4, 2),
            "alpha_t": round(alpha / se, 2) if se > 0 else float("nan"),
            "benchmark": benchmark, "n_overlap": int(ok.sum())}


# ---------------- grammar ----------------

def validate_cta(s: dict) -> list[str]:
    v = []
    if s.get("class") != "cta":
        return [f"unknown class {s.get('class')!r} (one class: 'cta')"]
    sig = s.get("signal")
    if not isinstance(sig, dict) or sig.get("model") not in ("tsmom", "ewmac", "gapmom", "expr"):
        v.append("signal.model must be tsmom|ewmac|gapmom|expr")
    else:
        if sig["model"] == "tsmom" and not (1 <= int(sig.get("lookback_days", 0)) <= 120):
            v.append("tsmom lookback_days outside [1,120]")
        if sig["model"] == "ewmac":
            f, sl = int(sig.get("fast", 0)), int(sig.get("slow", 0))
            if not (2 <= f <= 200 and 4 <= sl <= 800 and f < sl):
                v.append("ewmac needs 2<=fast<=200, 4<=slow<=800, fast<slow")
        if sig["model"] == "expr":
            from exprc import ExprError, compile_expr
            try:
                _, srcs = compile_expr(str(sig.get("formula", "")), set(SIG_PRIMS))
            except ExprError as e:
                v.append(f"expr formula rejected: {e}")
    if s.get("strength", "sign") not in ("sign", "scaled"):
        v.append("strength must be sign|scaled")
    if s.get("side", "with") not in ("with", "against"):
        v.append("side must be with|against")
    if int(s.get("cadence_min", 30)) not in _CADENCES:
        v.append(f"cadence_min must be one of {_CADENCES}")
    if not isinstance(s.get("overnight", False), bool):
        v.append("overnight must be a bool")
    if s.get("universe", "names") not in ("names", "basket"):
        v.append("universe must be names|basket")
    if s.get("grid", "names_1m") not in _GRIDS:
        v.append(f"grid must be one of {sorted(_GRIDS)}")
    if s.get("symbol") is not None and not isinstance(s["symbol"], str):
        v.append("symbol must be a string (one ticker of the grid)")
    vt = s.get("vol_target")
    if vt is not None and not (0.05 <= float(vt) <= 1.0):
        v.append("vol_target outside [0.05,1.0]")
    tm = s.get("tod_min")
    if tm is not None and not (isinstance(tm, list) and len(tm) == 2
                               and _MIN_RTH <= tm[0] <= tm[1] < _MAX_RTH):
        v.append(f"tod_min must be [lo,hi] within [{_MIN_RTH},{_MAX_RTH})")
    sz = s.get("sizing")
    if sz is not None:
        if not isinstance(sz, dict) or set(sz) - {"max_names"}:
            v.append("sizing supports only {max_names}")
        else:
            mn = sz.get("max_names")
            if mn is not None and not (isinstance(mn, int) and 1 <= mn <= 30):
                v.append("max_names outside [1,30]")
    # ---- calibration pipeline stages (all optional; absent = current behavior) ----
    resp = s.get("response")
    if resp is not None:
        if not isinstance(resp, dict):
            v.append("response must be a dict")
        else:
            if resp.get("shape", "linear") not in ("linear", "tanh", "binary", "deadzone"):
                v.append("response.shape must be linear|tanh|binary|deadzone")
            if resp.get("k") is not None and not (0.1 <= float(resp["k"]) <= 10.0):
                v.append("response.k outside [0.1,10]")
            if resp.get("deadzone") is not None and not (0.0 <= float(resp["deadzone"]) <= 2.0):
                v.append("response.deadzone outside [0,2]")
            if resp.get("smooth") is not None and not (1 <= int(resp["smooth"]) <= 50):
                v.append("response.smooth outside [1,50]")
    gate = s.get("entry_gate")
    if gate is not None:
        v += _validate_gate(gate, "entry_gate")
    ex = s.get("exit")
    if ex is not None:
        if not isinstance(ex, dict):
            v.append("exit must be a dict")
        else:
            if set(ex) - {"trail_atr", "time_stop", "vol_spike"}:
                v.append("exit supports {trail_atr,time_stop,vol_spike}")
            if ex.get("trail_atr") is not None and not (0.5 <= float(ex["trail_atr"]) <= 10.0):
                v.append("exit.trail_atr outside [0.5,10]")
            if ex.get("time_stop") is not None and not (1 <= int(ex["time_stop"]) <= 500):
                v.append("exit.time_stop outside [1,500]")
            if ex.get("vol_spike") is not None and not (1.2 <= float(ex["vol_spike"]) <= 6.0):
                v.append("exit.vol_spike outside [1.2,6]")
    return v


def _validate_gate(gate, name) -> list[str]:
    """A gate is {prim: [lo,hi]} bands over SIG_PRIMS — the value must lie in [lo,hi] for a
    NEW entry to be permitted. Holds/reductions ignore the gate (the entry/exit asymmetry)."""
    if not isinstance(gate, dict) or not gate:
        return [f"{name} must be a non-empty dict of prim:[lo,hi]"]
    out = []
    for k, band in gate.items():
        if k not in SIG_PRIMS:
            out.append(f"{name} key {k!r} not a signal primitive")
        elif not (isinstance(band, list) and len(band) == 2 and band[0] <= band[1]):
            out.append(f"{name}[{k}] must be [lo,hi] with lo<=hi")
    return out


# ---------------- decision-grid machinery ----------------

def _decision_grid(s: dict) -> dict:
    """Prices at decision points. Returns dict with px (D x N), dates (D), mods (D),
    prev_close (D x N session-close of the prior day, ffilled), day_last (bool D —
    last decision of each date)."""
    g = _grid(s.get("grid", "names_1m"))
    cad = int(s.get("cadence_min", 30))
    mods = g.index.get_level_values("mod").to_numpy()
    if cad == 390:
        keep = mods == _MAX_RTH - 1
    else:
        keep = ((mods - _MIN_RTH) % cad == cad - 1) | (mods == _MAX_RTH - 1)
    if s.get("symbol"):
        g = g[[s["symbol"]]]
    if s.get("universe", "names") == "basket":
        # equal-weight member simple returns each minute-step, cumulated to ONE synthetic px
        r = g.pct_change(fill_method=None)
        newday = pd.Series(g.index.get_level_values("date")).ne(
            pd.Series(g.index.get_level_values("date")).shift()).to_numpy()
        r.iloc[newday] = np.nan                            # gap step handled at daily seam
        # overnight gap = today's first print vs YESTERDAY'S LAST (close-to-open).
        # first-to-first would re-add yesterday's intraday move (already accumulated
        # minute-by-minute) — the double-count the r4 sign-parity control exposed.
        gap = (g.groupby(level="date").first()
               / g.groupby(level="date").last().shift(1) - 1.0).mean(axis=1)
        m = r.mean(axis=1).fillna(0.0)
        m[newday] = gap.reindex(pd.Index(g.index.get_level_values("date")[newday])).fillna(0.0).to_numpy()
        px = pd.DataFrame({"BASKET": 100.0 * np.cumprod(1.0 + m.to_numpy())}, index=g.index)
    else:
        px = g
    sub = px[keep]
    dates = sub.index.get_level_values("date").to_numpy()
    submods = sub.index.get_level_values("mod").to_numpy()
    day_last = np.r_[dates[:-1] != dates[1:], True]
    sess_close = sub[day_last].copy()
    sess_close.index = sess_close.index.get_level_values("date")
    prevc = sess_close.shift(1).reindex(pd.Index(dates)).to_numpy(float)
    return {"px": sub.to_numpy(float), "cols": list(sub.columns), "dates": dates,
            "mods": submods, "day_last": day_last, "prev_close": prevc}


def _prims_frame(dg: dict, col: int) -> pd.DataFrame:
    """The primitive columns for ONE instrument (column `col` of the decision grid).
    Everything reads history through each decision point only; vol denominators are
    SHIFTED (never include the step being normalized)."""
    px = pd.Series(dg["px"][:, col])
    dates = pd.Series(dg["dates"])
    day_last = dg["day_last"]
    r = px.pct_change()
    # step vol: trailing 100-step std, shifted
    sv = r.rolling(100, min_periods=30).std().shift(1)
    # daily closes -> daily vol (shifted), mapped back to decision rows
    dc = px[day_last]; dc.index = pd.Index(dg["dates"][day_last])
    dr = dc.pct_change()
    dv = dr.rolling(20, min_periods=10).std().shift(1)
    dv_row = pd.Series(pd.Index(dg["dates"]).map(dv).to_numpy(float))
    prevc = pd.Series(dg["prev_close"][:, col])
    f = pd.DataFrame({
        "r1": r / sv,
        "r5": px.pct_change(5) / (sv * np.sqrt(5)),
        "r20": px.pct_change(20) / (sv * np.sqrt(20)),
        "r_day": (px / prevc - 1.0) / dv_row,
        "r_5d": (px / pd.Series(pd.Index(dg["dates"]).map(dc.shift(5)).to_numpy(float)) - 1.0)
                / (dv_row * np.sqrt(5)),
        "r_20d": (px / pd.Series(pd.Index(dg["dates"]).map(dc.shift(20)).to_numpy(float)) - 1.0)
                 / (dv_row * np.sqrt(20)),
        "chan20": 2.0 * (px - px.rolling(20, min_periods=20).min())
                  / (px.rolling(20, min_periods=20).max()
                     - px.rolling(20, min_periods=20).min()).replace(0.0, np.nan) - 1.0,
        "chan_5d": 2.0 * (px - pd.Series(pd.Index(dg["dates"]).map(
                       dc.rolling(5, min_periods=5).min().shift(1)).to_numpy(float)))
                   .div((pd.Series(pd.Index(dg["dates"]).map(
                       dc.rolling(5, min_periods=5).max().shift(1)).to_numpy(float))
                       - pd.Series(pd.Index(dg["dates"]).map(
                       dc.rolling(5, min_periods=5).min().shift(1)).to_numpy(float)))
                       .replace(0.0, np.nan)) - 1.0,
        # short 20-step vol scaled to daily units vs the 20-day daily vol
        "vol_ratio": (r.rolling(20, min_periods=10).std().shift(1)
                      * np.sqrt(float(np.bincount(pd.factorize(dates)[0]).max()))
                      / dv_row),
        "tod": (pd.Series(dg["mods"]) - _MIN_RTH) / (_MAX_RTH - 1 - _MIN_RTH),
    })
    return f.clip(-8.0, 8.0)


def _prims_all(dg: dict) -> dict:
    """All primitive matrices (T x N), one column per instrument. Cached on the grid id —
    the gate and vol-spike exit read these."""
    key = ("prims", id(dg["px"]), dg["px"].shape)
    if _CACHE.get("prims_key") == key:
        return _CACHE["prims_mats"]
    frames = [_prims_frame(dg, c) for c in range(dg["px"].shape[1])]
    mats = {p: np.column_stack([f[p].to_numpy(float) for f in frames]) for p in SIG_PRIMS}
    _CACHE["prims_key"], _CACHE["prims_mats"] = key, mats
    return mats


def _gate_ok(dg: dict, gate: dict | None) -> np.ndarray | None:
    """Boolean T x N: is a NEW entry permitted at this (row,col)? True everywhere if no gate.
    A row passes iff EVERY banded primitive value lies inside its [lo,hi]."""
    if not gate:
        return None
    mats = _prims_all(dg)
    ok = np.ones(dg["px"].shape, dtype=bool)
    for prim, (lo, hi) in gate.items():
        v = mats[prim]
        ok &= np.isfinite(v) & (v >= lo) & (v <= hi)
    return ok


def _signal_raw(dg: dict, s: dict) -> tuple[np.ndarray, float]:
    """(raw signal at each decision point, span_days for the scaled-strength sigma)."""
    px = dg["px"]
    model = s["signal"]["model"]
    if model == "expr":
        from exprc import compile_expr
        fn, _ = compile_expr(str(s["signal"]["formula"]), set(SIG_PRIMS))
        cols = []
        for c in range(px.shape[1]):
            cols.append(np.asarray(fn(_prims_frame(dg, c)), float))
        # expr output is already in vol-normalized units; strength="scaled" divides by 2
        # via span_days=... — instead expr returns span 0 sentinel: weight = clip(sig/2)
        return np.column_stack(cols), 0.0
    if model == "gapmom":
        return px / dg["prev_close"] - 1.0, 1.0
    if model == "tsmom":
        ld = int(s["signal"]["lookback_days"])
        # close vs the same decision slot ld TRADING DAYS back
        days = pd.factorize(dg["dates"])[0]
        per_day = np.bincount(days)                        # decisions per day
        if len(set(per_day)) == 1:
            k = per_day[0] * ld
            ref = np.full_like(px, np.nan)
            ref[k:] = px[:-k]
        else:                                              # ragged days: shift by median
            k = int(np.median(per_day)) * ld
            ref = np.full_like(px, np.nan)
            ref[k:] = px[:-k]
        return px / ref - 1.0, float(ld)
    if model == "ewmac":
        f, sl = int(s["signal"]["fast"]), int(s["signal"]["slow"])
        d = pd.DataFrame(px)
        sig = (d.ewm(span=f, min_periods=f).mean() - d.ewm(span=sl, min_periods=sl).mean())
        sig = sig / d                                       # scale-free
        days = pd.factorize(dg["dates"])[0]
        span_days = max(1.0, sl / max(1, np.bincount(days).max()))
        return sig.to_numpy(float), span_days
    raise ValueError(model)


def _daily_sigma(dg: dict) -> np.ndarray:
    """Shifted trailing 20d daily-return sigma per (decision row, col): PIT vol ruler."""
    if "sig_d" in _CACHE and _CACHE.get("sig_key") == (id(dg["px"]), dg["px"].shape):
        return _CACHE["sig_d"]
    day_last = dg["day_last"]
    closes = dg["px"][day_last]
    dr = pd.DataFrame(closes).pct_change(fill_method=None)
    sd = dr.rolling(20, min_periods=10).std().shift(1)      # shifted: prior days only
    dates_u = dg["dates"][day_last]
    m = pd.DataFrame(sd.to_numpy(), index=pd.Index(dates_u)).reindex(
        pd.Index(dg["dates"])).to_numpy(float)
    _CACHE["sig_d"], _CACHE["sig_key"] = m, (id(dg["px"]), dg["px"].shape)
    return m


def _response(u: np.ndarray, resp: dict | None) -> np.ndarray:
    """RESPONSE stage: map a normalized signal u (full conviction at |u|=1) to a weight in
    [-1,1]. Default linear-clip. tanh = smooth saturation; binary = sign; deadzone = flat
    until |u| clears a threshold then linear (suppresses chop-trading, the calibration lever)."""
    if not resp:
        return np.clip(u, -1.0, 1.0)
    shape = resp.get("shape", "linear")
    k = float(resp.get("k", 1.0))
    if shape == "tanh":
        return np.tanh(k * u)
    if shape == "binary":
        return np.sign(u)
    if shape == "deadzone":
        dz = float(resp.get("deadzone", 0.5))
        mag = np.maximum(np.abs(u) - dz, 0.0) / max(1.0 - dz, 1e-6)
        return np.clip(np.sign(u) * mag * k, -1.0, 1.0)
    return np.clip(k * u, -1.0, 1.0)


def _target_weights(dg: dict, s: dict) -> np.ndarray:
    raw, span_days = _signal_raw(dg, s)
    sig_d = _daily_sigma(dg)
    resp = s.get("response")
    sm = resp.get("smooth") if resp else None
    if sm and int(sm) > 1:                                  # SMOOTH the raw signal (B-K turnover cut)
        raw = pd.DataFrame(raw).ewm(span=int(sm), min_periods=1).mean().to_numpy()
    if s.get("strength", "sign") == "sign":
        u = np.sign(np.nan_to_num(raw, nan=0.0))
    elif span_days == 0.0:
        u = np.nan_to_num(raw / 2.0, nan=0.0)              # expr: full conviction at |raw|=2
    else:
        scale = 2.0 * sig_d * np.sqrt(max(span_days, 1.0))
        u = np.nan_to_num(np.where(scale > 0, raw / scale, 0.0), nan=0.0)
    w = _response(u, resp)
    w = np.nan_to_num(w, nan=0.0)
    if s.get("side", "with") == "against":
        w = -w
    if s.get("vol_target") is not None:
        ann = sig_d * np.sqrt(_PPY)
        lever = np.minimum(1.0, float(s["vol_target"]) / np.where(ann > 0, ann, np.inf))
        w = w * np.nan_to_num(lever, nan=0.0)
    tm = s.get("tod_min")
    if tm is not None:
        outside = (dg["mods"] < tm[0]) | (dg["mods"] > tm[1])
        w[outside, :] = 0.0
    if not s.get("overnight", False):
        w[dg["day_last"], :] = 0.0                          # flat into every close
    sz = s.get("sizing") or {}
    if sz.get("max_names") and w.shape[1] > int(sz["max_names"]):
        mn = int(sz["max_names"])
        a = np.abs(w)
        kth = np.sort(a, axis=1)[:, -mn][:, None]
        w = np.where((a >= kth) & (a > 0), w, 0.0)
    return w


def _execute(dg: dict, w: np.ndarray, capital: float,
             gate_ok: np.ndarray | None = None, exit_cfg: dict | None = None,
             sig_d: np.ndarray | None = None):
    """Band execution over the decision grid. Optional STAGES:
    - entry gate (asymmetric): where gate_ok is False, a new/increasing/flipping position is
      blocked — the target is clamped between 0 and held (holds and reductions still allowed).
    - exit override: force flat at the row CLOSE (never intrabar) on a trailing-PnL stop
      (drawdown from the position's peak cum-return > trail_atr * daily sigma), a time stop,
      or a vol spike (vol_ratio > threshold). Close-fill-honest by construction.
    PnL accrues on each grid step (overnight included). Returns pnl/cost/turn matrices."""
    px = dg["px"]
    step_ret = np.vstack([px[1:] / px[:-1] - 1.0, np.full((1, px.shape[1]), np.nan)])
    T, N = w.shape
    exit_cfg = exit_cfg or {}
    trail = exit_cfg.get("trail_atr"); tstop = exit_cfg.get("time_stop")
    vspike = exit_cfg.get("vol_spike")
    vr = _prims_all(dg)["vol_ratio"] if vspike else None
    held = np.zeros(N)
    cum = np.zeros(N); peak = np.zeros(N); age = np.zeros(N, int)   # exit state per col
    pnl = np.zeros((T, N)); cost = np.zeros((T, N)); turn = np.zeros((T, N))
    for t in range(T):
        tgt = w[t].copy()
        # ENTRY GATE (asymmetric): block increasing |position| / sign flips when gate false
        if gate_ok is not None:
            blocked = ~gate_ok[t]
            lo = np.minimum(held, 0.0); hi = np.maximum(held, 0.0)
            tgt = np.where(blocked, np.clip(tgt, lo, hi), tgt)
        # EXIT OVERRIDE: force flat this row (evaluated on state THROUGH the prior step)
        if trail is not None:
            tgt = np.where((held != 0) & ((peak - cum) >= trail * np.nan_to_num(
                sig_d[t] if sig_d is not None else 0.0, nan=np.inf)), 0.0, tgt)
        if tstop is not None:
            tgt = np.where(age >= int(tstop), 0.0, tgt)
        if vspike is not None:
            tgt = np.where(np.isfinite(vr[t]) & (vr[t] >= float(vspike)), 0.0, tgt)
        ok = np.isfinite(px[t])                            # no price -> hold, no order
        move = ok & (np.abs(tgt - held) >= _REBAL_BAND)
        dwv = np.where(move, tgt - held, 0.0)
        adw = np.abs(dwv)
        shares = np.where(ok & (px[t] > 0), adw * capital / px[t], 0.0)
        cost[t] = np.where(adw > 0, np.maximum(MIN_ORDER, shares * PER_SHARE) / capital, 0.0)
        turn[t] = adw
        prev_held = held
        held = np.where(move, tgt, held)
        # reset/advance exit state: entry or flip resets cum/peak/age
        reset = move & ((prev_held == 0) | (np.sign(held) != np.sign(prev_held)))
        cum = np.where(held == 0, 0.0, np.where(reset, 0.0, cum))
        peak = np.where(held == 0, 0.0, np.where(reset, 0.0, peak))
        age = np.where(held == 0, 0, np.where(reset, 0, age))
        r = np.nan_to_num(step_ret[t], nan=0.0)
        pnl[t] = held * r
        cum = cum + pnl[t]                                  # position cum-return since entry
        peak = np.maximum(peak, cum)
        age = np.where(held != 0, age + 1, 0)
    return pnl, cost, turn


def evaluate_cta(strat: dict, window="dev", capital=5000.0) -> dict:
    v = validate_cta(strat)
    if v:
        return {"verdict": "rejected-cta", "violations": v}
    dg = _CACHE.setdefault(("dg", json.dumps({k: strat.get(k) for k in
                           ("cadence_min", "universe", "grid", "symbol")}, sort_keys=True)),
                           _decision_grid(strat))
    w = _target_weights(dg, strat)
    pnl, cost, turn = _execute(dg, w, capital,
                               gate_ok=_gate_ok(dg, strat.get("entry_gate")),
                               exit_cfg=strat.get("exit"), sig_d=_daily_sigma(dg))
    dts = pd.to_datetime(pd.Index(dg["dates"]))
    if window == "dev":
        mask = np.asarray(dts <= pd.Timestamp(DEV_END))
    else:
        mask = np.asarray((dts > pd.Timestamp(DEV_END)) & (dts <= pd.Timestamp(GATE_END)))
    net_rows = (pnl - cost)[mask]
    live_cols = turn[mask].sum(axis=0) > 0
    if not live_cols.any():
        return {"verdict": "too-few", "n": 0}
    d = pd.DataFrame({"d": dg["dates"][mask]})
    d["net"] = net_rows[:, live_cols].mean(axis=1)
    d["cost"] = cost[mask][:, live_cols].mean(axis=1)
    d["turn"] = turn[mask][:, live_cols].mean(axis=1)
    daily = d.groupby("d").sum(numeric_only=True)
    n_orders = int((turn[mask] > 0).sum())
    min_orders = 10 if strat.get("universe") == "basket" else 50   # one book vs 140 sleeves
    if n_orders < min_orders:
        return {"verdict": "too-few", "n": n_orders}
    sd = daily["net"].std(ddof=1)
    net_daily = pd.Series(daily["net"].values, index=pd.to_datetime(daily.index))
    months = net_daily.resample("ME").sum()
    out = {"verdict": "measured", "window": window,
           "sharpe": round(float(daily["net"].mean() / sd * np.sqrt(_PPY)), 3) if sd > 0 else float("nan"),
           "net_bps_day": round(float(daily["net"].mean() * 1e4), 2),
           "e_bps": round(float(daily["net"].sum() / max(n_orders, 1) * 1e4), 2),
           "cost_bps_day": round(float(daily["cost"].mean() * 1e4), 2),
           "turnover_day": round(float(daily["turn"].mean()), 3),
           "n_orders": n_orders, "n_days": int(daily.shape[0]),
           "pos_month_frac": round(float((months > 0).mean()), 3),
           "n_months": int(months.shape[0])}
    # market-alpha attribution (SPY + QQQ): the honest CTA null is passive MARKET exposure,
    # never the timed instrument itself (self-benchmarking penalizes correct smart-beta bets)
    for bench in ("SPY", "QQQ"):
        a = _market_alpha(net_daily, bench)
        if a:
            out[f"alpha_{bench}"] = a["alpha_bps_day"]
            out[f"alpha_t_{bench}"] = a["alpha_t"]
            out[f"beta_{bench}"] = a["mkt_beta"]
    return out


_ABLATABLE = ("response", "entry_gate", "exit", "vol_target", "sizing")


def ablate(strat: dict, window="gate", metric="alpha_t_SPY") -> dict:
    """THE OVERFIT SPINE: for each present pipeline stage, re-evaluate the strategy with that
    ONE stage removed and report the metric delta (full minus ablated). A stage that does not
    LIFT the OOS metric has not earned its place. This is also what makes the deliberation
    trace honest — every stage decision carries its measured marginal effect, not a claim."""
    full = evaluate_cta(strat, window=window)
    base = full.get(metric)
    rows = {"full": {metric: base, "sharpe": full.get("sharpe"),
                     "net_bps_day": full.get("net_bps_day")}}
    for stg in _ABLATABLE:
        if strat.get(stg) is None:
            continue
        ab = evaluate_cta({k: v for k, v in strat.items() if k != stg}, window=window)
        val = ab.get(metric)
        rows[f"-{stg}"] = {metric: val, "sharpe": ab.get("sharpe"),
                           "delta": (round(base - val, 3) if base is not None and val is not None
                                     else None)}
    return {"metric": metric, "window": window, "full": base, "ablations": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ctaclass")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("eval")
    ev.add_argument("--strat", required=True)
    ev.add_argument("--window", default="dev", choices=["dev", "gate"])
    ab = sub.add_parser("ablate")
    ab.add_argument("--strat", required=True)
    ab.add_argument("--window", default="gate", choices=["dev", "gate"])
    ab.add_argument("--metric", default="alpha_t_SPY")
    sub.add_parser("build-grid")
    sub.add_parser("build-etf-grid")
    sub.add_parser("build-market")
    a = ap.parse_args(argv)
    if a.cmd == "build-grid":
        build_grid()
        return 0
    if a.cmd == "build-etf-grid":
        build_etf_grid()
        return 0
    if a.cmd == "build-market":
        build_market_grid()
        return 0
    raw = Path(a.strat).read_text(encoding="utf-8") if Path(a.strat).exists() else a.strat
    strat = json.loads(raw)
    if a.cmd == "ablate":
        print(json.dumps(ablate(strat, window=a.window, metric=a.metric), indent=2))
    else:
        print(json.dumps(evaluate_cta(strat, window=a.window), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""The intraday volume-clock substrate for the cross-sectional reversal leg.

Reversal is more stationary in volume-time than clock-time (the r11/r12 30-min TIME buckets
got this wrong). Bars are cut on UNIVERSE-AGGREGATE cumulative volume, so bucket boundaries
are COMMON wall-clock minutes for all names each day (contemporaneous cross-section). The
base bucket = 20% of the first-5-minute universe volume (user spec), taken from the PRIOR
session so the clock is causal.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

import ctaclass as CT

_MIN_RTH, _MAX_RTH = 570, 960          # 09:30..16:00 ET (mod = ET hour*60+minute)
_PANEL = Path(__file__).resolve().parent / "_runs" / "vol_bucket_panel.parquet"


# ---------------- real-data loader (OHLCV incl. volume) ----------------
def load_minute_panel(store: Path = CT._STORE, symbols=None):
    """Per-name 1-min RTH close + volume, index=(date, mod). Reuses ctaclass's UTC->ET,
    mod in [570,960) conversion. The the market-data 140-name store has volume (price_grid_1m does not)."""
    store = Path(store)
    syms = symbols or sorted(p.name for p in store.iterdir() if p.is_dir())
    closes, vols = {}, {}
    for i, sym in enumerate(syms):
        fs = sorted(glob.glob(str(store / sym / "*.parquet")))
        if not fs:
            continue
        d = pd.concat([pd.read_parquet(f, columns=["timestamp", "close", "volume"])
                       for f in fs], ignore_index=True)
        ts = pd.to_datetime(d["timestamp"])
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize("UTC")
        et = ts.dt.tz_convert("America/New_York")
        mod = et.dt.hour * 60 + et.dt.minute
        m = (mod >= _MIN_RTH) & (mod < _MAX_RTH)
        idx = pd.MultiIndex.from_arrays([et.dt.date[m], mod[m]], names=["date", "mod"])
        cs = pd.Series(d["close"].to_numpy(float)[m.to_numpy()], index=idx)
        vs = pd.Series(d["volume"].to_numpy(float)[m.to_numpy()], index=idx)
        closes[sym] = cs[~cs.index.duplicated(keep="last")]
        vols[sym] = vs[~vs.index.duplicated(keep="last")]
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(syms)} symbols...", flush=True)
    close = pd.DataFrame(closes).sort_index()
    vol = pd.DataFrame(vols).sort_index()
    close = close.groupby(level="date", group_keys=False).ffill()   # within-day ffill only
    vol = vol.fillna(0.0)                                            # no trade = 0 volume
    return close, vol


def agg_volume(vol_wide: pd.DataFrame) -> pd.Series:
    """Universe-aggregate minute volume, index=(date, mod)."""
    return vol_wide.sum(axis=1)


# ---------------- the causal volume clock ----------------
def bucket_edges(agg_vol: pd.Series, first_n: int = 5) -> dict:
    """{date: {"threshold": V, "bounds": [mods]}}. V[d] = 0.2 * prior session's first
    `first_n` mods' aggregate volume (causal). Boundaries: walk day d cumulatively, cut when
    cumulative-since-last >= V. First session (no prior) is dropped (warmup)."""
    dates = sorted(agg_vol.index.get_level_values("date").unique())
    out: dict = {}
    for i, d in enumerate(dates):
        if i == 0:
            continue                                    # warmup: no prior session
        prior = dates[i - 1]
        pv = agg_vol.loc[prior]
        open_mods = sorted(pv.index)[:first_n]
        threshold = 0.2 * float(pv.loc[open_mods].sum())
        if not np.isfinite(threshold) or threshold <= 0:
            continue
        dv = agg_vol.loc[d].sort_index()
        bounds, cum = [], 0.0
        mods = list(dv.index)
        for m in mods:
            cum += float(dv.loc[m])
            if cum >= threshold:
                bounds.append(int(m))
                cum = 0.0
        if not bounds or bounds[-1] != int(mods[-1]):
            bounds.append(int(mods[-1]))                # close the final partial bucket
        out[d] = {"threshold": threshold, "bounds": bounds}
    return out


def build_bucket_panel(close_wide: pd.DataFrame, vol_wide: pd.DataFrame, edges: dict) -> dict:
    """Per (date, bucket) x name: close = last print in the bucket, volume = sum, ret =
    bucket-to-bucket pct_change (overnight gap included). Only clocked (non-warmup) days."""
    close_rows, vol_rows, index = [], [], []
    for d in sorted(edges):
        bounds = edges[d]["bounds"]
        cd = close_wide.loc[d]
        vd = vol_wide.loc[d]
        prev = -1
        for b_idx, ub in enumerate(bounds):
            sel = cd.index[(cd.index > prev) & (cd.index <= ub)]
            prev = ub
            if len(sel) == 0:
                continue
            sub_c = cd.loc[sel].ffill()
            close_rows.append(sub_c.iloc[-1])           # last print in the bucket
            vol_rows.append(vd.loc[sel].sum())
            index.append((d, b_idx))
    mi = pd.MultiIndex.from_tuples(index, names=["date", "bucket"])
    close = pd.DataFrame(close_rows, index=mi).sort_index()
    volume = pd.DataFrame(vol_rows, index=mi).sort_index()
    ret = close.pct_change(fill_method=None)            # bucket-to-bucket (overnight included)
    return {"close": close, "volume": volume, "ret": ret}


def build(store: Path = CT._STORE, first_n: int = 5, out: Path = _PANEL) -> dict:
    """Full build from the real store -> cache the bucket panel. CLI entry."""
    close, vol = load_minute_panel(store)
    edges = bucket_edges(agg_volume(vol), first_n=first_n)
    panel = build_bucket_panel(close, vol, edges)
    out.parent.mkdir(exist_ok=True)
    panel["close"].to_parquet(out.with_name("vol_bucket_close.parquet"))
    panel["volume"].to_parquet(out.with_name("vol_bucket_volume.parquet"))
    panel["ret"].to_parquet(out.with_name("vol_bucket_ret.parquet"))
    n_days = panel["close"].index.get_level_values("date").nunique()
    med_buckets = int(panel["close"].groupby(level="date").size().median())
    print(f"built {n_days} sessions, median {med_buckets} buckets/session -> {out.parent}")
    return panel


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build")
    b.add_argument("--first-n", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "build":
        build(first_n=a.first_n)

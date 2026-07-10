"""Vol-scaled limit-grid + take-profit touch-fill execution simulator for residual reversal.

The phenomenon->executable bridge: a signal trigger posts a ladder of vol-scaled limit entries;
fills are touch-fill on subsequent bucket HIGH/LOW WITHIN THE SAME DAY (intraday day-orders, no
overnight-gap fill fantasy); a vol-scaled take-profit exits on touch, else a time-stop closes at
the bucket close. Entry/TP never use the signal bucket itself (no lookahead).

THE TRIPLE GATE is first-class (feedback_fill_realism_triple_gate, LOCKED): every run reports
gross (touch-fill) + cfill (enter at confirming-bucket close) + placebo (scrambled signal). A
touch-fill number is fantasy until gross >> cfill-floor AND gross >> placebo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _day_slices(index: pd.MultiIndex):
    """Contiguous (start,end) row ranges per date (index is sorted (date,bucket))."""
    dates = index.get_level_values("date").to_numpy()
    slices = []
    i = 0
    n = len(dates)
    while i < n:
        j = i
        while j < n and dates[j] == dates[i]:
            j += 1
        slices.append((i, j))
        i = j
    return slices


def _run(sig, close, high, low, sigma, names, thr, offsets, tp, window, pen_frac,
         time_stop, close_fill):
    """Return array of per-fill PnL (fraction) + counts. Day-bounded, no lookahead."""
    pnls = []
    n_sig = n_fill = n_tp = 0
    idx = close.index
    slices = _day_slices(idx)
    for nm in names:
        c = close[nm].to_numpy(); h = high[nm].to_numpy(); l = low[nm].to_numpy()
        sd = sigma[nm].to_numpy(); sg = sig[nm].to_numpy()
        for a, b in slices:                                    # each day [a,b)
            for i in range(a, b):
                s = sg[i]
                if not np.isfinite(s) or abs(s) < thr or not np.isfinite(c[i]) or not np.isfinite(sd[i]) or sd[i] <= 0:
                    continue
                side = 1 if s > 0 else -1
                n_sig += 1
                ent_end = min(i + window, b - 1)               # entry window (same day, post-signal)
                exit_end = min(i + time_stop, b - 1)
                for g in offsets:
                    if side > 0:
                        limit = c[i] * (1 - g * sd[i])
                        thresh = limit * (1 - pen_frac)
                        fj = -1
                        for j in range(i + 1, ent_end + 1):
                            if np.isfinite(l[j]) and l[j] <= thresh:
                                fj = j; break
                    else:
                        limit = c[i] * (1 + g * sd[i])
                        thresh = limit * (1 + pen_frac)
                        fj = -1
                        for j in range(i + 1, ent_end + 1):
                            if np.isfinite(h[j]) and h[j] >= thresh:
                                fj = j; break
                    if fj < 0:
                        continue
                    n_fill += 1
                    entry = c[fj] if close_fill else limit     # close-fill stress: enter at conf-bucket close
                    tp_px = entry * (1 + tp * sd[i]) if side > 0 else entry * (1 - tp * sd[i])
                    exit_px = None
                    for k in range(fj + 1, exit_end + 1):
                        if side > 0 and np.isfinite(h[k]) and h[k] >= tp_px:
                            exit_px = tp_px; n_tp += 1; break
                        if side < 0 and np.isfinite(l[k]) and l[k] <= tp_px:
                            exit_px = tp_px; n_tp += 1; break
                    if exit_px is None:
                        ce = c[exit_end]
                        if not np.isfinite(ce):
                            continue
                        exit_px = ce
                    pnls.append(side * (exit_px / entry - 1.0))
    return np.array(pnls), n_sig, n_fill, n_tp


def simulate_records(sig, close, high, low, sigma, thr=2.5, offset=1.0, tp=2.0, window=3,
                     penetration=0.0, time_stop=8, features=None, names=None) -> pd.DataFrame:
    """Per-SIGNAL-EVENT records for feature-conditioned execution research. One base offset.
    Each row: date, name, side, resid_z, |resid_z|, <features at signal bucket>, filled,
    fill_delay, touch_pnl (NaN if unfilled), close_pnl (marketable entry, always defined),
    tp_hit. The close_pnl is the taker baseline; touch_pnl is the passive-limit outcome — the
    agent compares them CONDITIONAL on features to learn where passive fills help vs pick losers."""
    names = names if names is not None else [n for n in sig.columns if n in close.columns]
    features = features or {}
    pen_frac = penetration / 1e4
    idx = close.index
    slices = _day_slices(idx)
    recs = []
    for nm in names:
        c = close[nm].to_numpy(); h = high[nm].to_numpy(); l = low[nm].to_numpy()
        sd = sigma[nm].to_numpy(); sg = sig[nm].to_numpy()
        fcols = {fn: fp[nm].to_numpy() for fn, fp in features.items() if nm in fp.columns}
        for a, b in slices:
            for i in range(a, b):
                s = sg[i]
                if not np.isfinite(s) or abs(s) < thr or not np.isfinite(c[i]) or not np.isfinite(sd[i]) or sd[i] <= 0:
                    continue
                side = 1 if s > 0 else -1
                ent_end = min(i + window, b - 1)
                exit_end = min(i + time_stop, b - 1)
                # passive limit fill
                if side > 0:
                    limit = c[i] * (1 - offset * sd[i]); thresh = limit * (1 - pen_frac)
                    fj = next((j for j in range(i+1, ent_end+1) if np.isfinite(l[j]) and l[j] <= thresh), -1)
                else:
                    limit = c[i] * (1 + offset * sd[i]); thresh = limit * (1 + pen_frac)
                    fj = next((j for j in range(i+1, ent_end+1) if np.isfinite(h[j]) and h[j] >= thresh), -1)

                def _exit_pnl(entry, ss):
                    tp_px = entry * (1 + tp * sd[i]) if ss > 0 else entry * (1 - tp * sd[i])
                    for k in range(_fj_or_i + 1, exit_end + 1):
                        if ss > 0 and np.isfinite(h[k]) and h[k] >= tp_px: return ss*(tp_px/entry-1.0), True
                        if ss < 0 and np.isfinite(l[k]) and l[k] <= tp_px: return ss*(tp_px/entry-1.0), True
                    ce = c[exit_end]
                    return (ss*(ce/entry-1.0), False) if np.isfinite(ce) else (np.nan, False)

                # touch-fill outcome (from fill bucket fj)
                touch_pnl, tp_hit, delay = np.nan, False, -1
                if fj >= 0:
                    _fj_or_i = fj
                    touch_pnl, tp_hit = _exit_pnl(limit, side); delay = fj - i
                # close-fill (marketable) outcome: enter at the NEXT bucket close (1-bucket delay)
                close_pnl = np.nan
                if i + 1 <= b - 1 and np.isfinite(c[i+1]):
                    _fj_or_i = i + 1
                    close_pnl, _ = _exit_pnl(c[i+1], side)

                row = {"date": idx[i][0], "name": nm, "side": side, "resid_z": s,
                       "abs_z": abs(s), "filled": fj >= 0, "fill_delay": delay,
                       "touch_pnl": touch_pnl, "close_pnl": close_pnl, "tp_hit": tp_hit}
                for fn, fv in fcols.items():
                    row[fn] = fv[i]
                recs.append(row)
    return pd.DataFrame(recs)


def _scramble(sig, seed):
    """Shuffle the signal WITHIN each date across names (breaks feature<->name pairing)."""
    rng = np.random.default_rng(seed)
    out = sig.copy()
    for d, block in sig.groupby(level="date"):
        vals = block.to_numpy()
        flat = vals.ravel()
        perm = rng.permutation(flat.size).reshape(vals.shape)
        out.loc[block.index] = flat[perm % flat.size].reshape(vals.shape)
    return out


def simulate(sig, close, high, low, sigma, thr=2.5, offsets=(0.5, 1.0, 1.5), tp=2.0,
             window=3, penetration=0.0, time_stop=8, close_fill=False, placebo_seed=None,
             half_spread_bps=0.0, names=None) -> dict:
    """Simulate the vol-scaled limit grid + TP. Returns the triple-gate dict."""
    names = names if names is not None else [n for n in sig.columns if n in close.columns]
    pen_frac = penetration / 1e4
    pnl, n_sig, n_fill, n_tp = _run(sig, close, high, low, sigma, names, thr, offsets, tp,
                                    window, pen_frac, time_stop, close_fill)
    out = {"n_signals": n_sig, "n_fills": n_fill, "n_tp_hits": n_tp}
    if len(pnl) == 0:
        out.update({"gross_bps": float("nan"), "net_bps": float("nan"),
                    "cfill_bps": float("nan"), "placebo_bps": float("nan"), "se_bps": float("nan")})
        return out
    gross = float(pnl.mean()) * 1e4
    out["gross_bps"] = gross
    out["se_bps"] = float(pnl.std() / np.sqrt(len(pnl))) * 1e4
    out["net_bps"] = gross - 2.0 * half_spread_bps
    # close-fill stress (skip if THIS run already IS the close-fill leg)
    if not close_fill:
        cp, *_ = _run(sig, close, high, low, sigma, names, thr, offsets, tp, window, pen_frac,
                      time_stop, True)
        out["cfill_bps"] = float(cp.mean()) * 1e4 if len(cp) else float("nan")
    # placebo
    if placebo_seed is not None:
        pp, *_ = _run(_scramble(sig, placebo_seed), close, high, low, sigma, names, thr, offsets,
                      tp, window, pen_frac, time_stop, close_fill)
        out["placebo_bps"] = float(pp.mean()) * 1e4 if len(pp) else float("nan")
    return out

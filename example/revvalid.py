"""Dual-path factor-validation battery (from 因子验证四件套, 雪上加码).

The transferable lesson: a single validator is structurally blind. IC measures CONTINUOUS
magnitude prediction; PRF/event-study measures DISCRETE threshold events. A factor can FAIL one
and PASS the other (the article's ATR factor: IC 0.07 = dead, but Lift +5.4ppt and event T+10
+3.14% p<1e-37 = alive). We scored only the continuous path and have KILLED features on IC-type
reasoning — this adds the discrete/event lens. Complements revgate (SELECT) + revloop; does NOT
replace the untouched vault (the event curve is a cost-free UPPER bound, overlapping).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------- [A] ADF stationarity health-check ----------------
def adf_stationary(series, signif: float = 0.05) -> dict:
    """ADF test: rules out spurious correlation between drifting non-stationary series. Returns
    the statistic, p-value, and a stationary bool (p < signif). Short/degenerate -> not stationary."""
    from statsmodels.tsa.stattools import adfuller
    x = pd.Series(series).dropna().to_numpy()
    if len(x) < 20 or np.std(x) == 0 or np.unique(x).size < 3:
        return {"adf_stat": float("nan"), "pvalue": 1.0, "stationary": False}
    try:
        stat, p = adfuller(x, autolag="AIC")[:2]
    except (ValueError, np.linalg.LinAlgError):
        return {"adf_stat": float("nan"), "pvalue": 1.0, "stationary": False}
    return {"adf_stat": float(stat), "pvalue": float(p), "stationary": bool(p < signif)}


# ---------------- [C] discrete PRF / Lift ----------------
def discrete_prf(sig, fwd, up_thr: float = 0.0) -> dict:
    """Binary event test. sig>0 = the signal fired; up = fwd > up_thr. Precision = P(up | fire);
    baseline = unconditional P(up); LIFT = precision - baseline (the article's key metric — raw
    precision is meaningless against an 80%-up tape, Lift is the clean excess). Lift<=0 = dead."""
    s = np.asarray(sig, float).ravel(); f = np.asarray(fwd, float).ravel()
    ok = np.isfinite(s) & np.isfinite(f)
    s, f = s[ok], f[ok]
    fire = s > 0
    up = f > up_thr
    n_fire = int(fire.sum())
    baseline = float(up.mean()) if len(up) else float("nan")
    if n_fire == 0:
        return {"precision": float("nan"), "recall": 0.0, "f1": 0.0,
                "baseline": baseline, "lift": float("nan"), "n_fire": 0}
    tp = int((fire & up).sum())
    precision = tp / n_fire
    n_up = int(up.sum())
    recall = tp / n_up if n_up else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1),
            "baseline": baseline, "lift": float(precision - baseline), "n_fire": n_fire}


# ---------------- [D] event study (persistence shape) ----------------
def event_curve(sig_wide: pd.DataFrame, close_wide: pd.DataFrame, horizons=(1, 5, 10, 20)) -> dict:
    """Per-event cumulative forward return at each horizon from t0 = fire (sig>0). close_wide and
    sig_wide are date x name (single-level date index). Returns {h: {mean_ret, win_rate, t, n}}.
    A monotone-growing curve = a persistent multi-period effect (not one-bar noise); the SHAPE
    (snap vs gradual) informs execution. Cost-free UPPER bound — not tradable PnL."""
    close = close_wide.sort_index(); sig = sig_wide.reindex_like(close)
    out = {}
    for h in horizons:
        fwd = close.shift(-h) / close - 1.0                 # h-ahead return per name/date
        fire = sig.to_numpy() > 0
        fv = fwd.to_numpy()
        m = fire & np.isfinite(fv)
        rets = fv[m]
        if len(rets) < 2:
            out[h] = {"mean_ret": float("nan") if len(rets) == 0 else float(rets[0]),
                      "win_rate": float("nan"), "t": float("nan"), "n": int(len(rets))}
            continue
        mu = float(rets.mean()); sd = float(rets.std(ddof=1))
        t = mu / (sd / np.sqrt(len(rets))) if sd > 0 else float("nan")
        out[h] = {"mean_ret": mu, "win_rate": float((rets > 0).mean()), "t": float(t), "n": int(len(rets))}
    return out


# ---------------- [B'] regime disagreement (windowed-IC vs pooled-rho) ----------------
def regime_disagreement(fac: pd.DataFrame, fwd: pd.DataFrame) -> dict:
    """The sign-split DIAGNOSTIC. windowed_ic = mean per-date cross-name Spearman(fac, fwd);
    pooled_rho = Spearman over ALL points pooled. When windowed_ic > 0 but pooled_rho <= 0, the
    factor is REGIME/STATE-dependent (works in some states, inverts in others) — the article's
    'monthly IC positive, all-sample rho negative' Simpson signal. TRIAGE hint (try conditioning
    on state), NOT a survival gate. disagree = signs differ OR pooled collapses toward 0."""
    from scipy.stats import spearmanr
    f, y = fac.align(fwd, join="inner")
    ics = []
    for d in f.index.get_level_values("date").unique():
        fv = f.xs(d, level="date").to_numpy().ravel()
        yv = y.xs(d, level="date").to_numpy().ravel()
        ok = np.isfinite(fv) & np.isfinite(yv)
        if ok.sum() >= 3 and np.std(fv[ok]) > 0 and np.std(yv[ok]) > 0:
            ics.append(spearmanr(fv[ok], yv[ok]).correlation)
    windowed_ic = float(np.nanmean(ics)) if ics else float("nan")
    fv = f.to_numpy().ravel(); yv = y.to_numpy().ravel()
    ok = np.isfinite(fv) & np.isfinite(yv)
    pooled_rho = float(spearmanr(fv[ok], yv[ok]).correlation) if ok.sum() >= 3 else float("nan")
    disagree = bool(np.isfinite(windowed_ic) and np.isfinite(pooled_rho)
                    and (np.sign(windowed_ic) != np.sign(pooled_rho)
                         or abs(pooled_rho) < 0.5 * abs(windowed_ic)))
    return {"windowed_ic": windowed_ic, "pooled_rho": pooled_rho, "disagree": disagree}

"""The untouched-vault arbiter — CS ridge leave-one-out on DEV/GATE/VAULT.

Promoted from the r12 gate-hardness scratch harness (%TEMP%/cta_dig/cs_model.py), generalized
to any feature dict + horizon H. The gate (revgate) filters CANDIDATES; only this vault LOO
confirms a real EDGE and tests the gate for FALSE NEGATIVES (does it kill money-makers?).

Vault discipline (feedback_two_axis_oos_validation, LOCKED): touch once per leg; DEV-half
stability does NOT guarantee vault generalization.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV

import revcore as RC
from devtools import DEV_END, GATE_END

DEV_END = pd.Timestamp(DEV_END)
GATE_END = pd.Timestamp(GATE_END)
_MIN_NAMES = 20
_ALPHAS = np.logspace(-2, 4, 13)


def _windows(index: pd.DatetimeIndex):
    idx = pd.to_datetime(index)
    dev = idx[idx <= DEV_END]
    gate = idx[(idx > DEV_END) & (idx <= GATE_END)]
    vault = idx[idx > GATE_END]
    return dev, gate, vault


def _zscore_perdate(X: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Standardize each column WITHIN each date (cross-sectional) — no cross-date leakage."""
    out = X.copy()
    for u in np.unique(d):
        m = d == u
        sub = out[m]
        mu = sub.mean(0)
        sd = sub.std(0)
        sd[sd == 0] = 1.0
        out[m] = (sub - mu) / sd
    return out


def _stack(feats: dict, y: pd.DataFrame, names: list[str], dates) -> tuple:
    Xs, ys, ds = [], [], []
    for d in dates:
        if d not in y.index:
            continue
        cols = {f: feats[f].loc[d] for f in names if d in feats[f].index}
        if len(cols) < len(names):
            continue
        df = pd.DataFrame({**cols, "_y": y.loc[d]}).dropna()
        if len(df) >= _MIN_NAMES:
            Xs.append(df[names].to_numpy(float))
            ys.append(df["_y"].to_numpy(float))
            ds.append(np.repeat(str(d), len(df)))
    if not Xs:
        return None, None, None
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ds)


def _fit_predict(feats: dict, y: pd.DataFrame, names: list[str], windows: dict) -> dict:
    """Fit CS ridge on DEV; return per-window {date: forecast Series}."""
    Xd, yd, dd = _stack(feats, y, names, windows["dev"])
    m = RidgeCV(alphas=_ALPHAS)
    m.fit(_zscore_perdate(Xd, dd), yd)
    preds = {}
    for tag, dates in windows.items():
        pr = {}
        for d in dates:
            if d not in y.index:
                continue
            cols = {f: feats[f].loc[d] for f in names if d in feats[f].index}
            if len(cols) < len(names):
                continue
            df = pd.DataFrame(cols).dropna()
            if len(df) >= _MIN_NAMES:
                Xz = _zscore_perdate(df.to_numpy(float), np.repeat("d", len(df)))
                pr[d] = pd.Series(m.predict(Xz), index=df.index)
        preds[tag] = pr
    return preds, dict(zip(names, m.coef_))


def _ic_book(preds_window: dict, y: pd.DataFrame, raw_fwd: pd.DataFrame) -> tuple:
    """CS rank-IC (per-date mean) + market-neutral top/bottom-decile long-short return."""
    ics, rets = [], []
    for d, pr in preds_window.items():
        yy = y.loc[d].reindex(pr.index)
        rr = raw_fwd.loc[d].reindex(pr.index)
        ok = pr.notna() & yy.notna()
        if ok.sum() >= _MIN_NAMES and pr[ok].nunique() > 1:
            r = stats.spearmanr(pr[ok], yy[ok]).correlation
            if np.isfinite(r):
                ics.append(r)
            n = ok.sum()
            k = max(3, n // 10)
            top = pr[ok].nlargest(k).index
            bot = pr[ok].nsmallest(k).index
            rrb = rr.reindex(pr[ok].index)
            rets.append(float(rrb[top].mean() - rrb[bot].mean()))
    ics = np.array([x for x in ics if np.isfinite(x)])
    rets = np.array([x for x in rets if np.isfinite(x)])
    return (round(float(ics.mean()), 6) if len(ics) else float("nan"),
            round(float(rets.mean()), 6) if len(rets) else float("nan"),
            len(ics))


def vault_loo(features: dict, C: pd.DataFrame, S: pd.DataFrame, H: int) -> dict:
    """CS ridge fit on DEV, leave-one-out ablation, IC + market-neutral book on
    DEV/GATE/VAULT. Positive d_vault_ic = the feature HELPS the vault (dropping it hurts)."""
    y = RC.fwd_ret(C, S, H)                       # vol-unit forward return (the model target)
    raw_fwd = C.shift(-H) / C - 1.0               # raw forward return (for the book PnL)
    dev, gate, vault = _windows(y.index)
    windows = {"dev": dev, "gate": gate, "vault": vault}
    names = list(features)

    full_p, coef = _fit_predict(features, y, names, windows)
    full = {}
    for w in ("dev", "gate", "vault"):
        ic, book, n = _ic_book(full_p[w], y, raw_fwd)
        full[w] = {"ic": ic, "book": book, "n": n}

    loo = {}
    for f in names:
        sub = [x for x in names if x != f]
        if sub:
            p, _ = _fit_predict(features, y, sub, windows)
            wo = {w: _ic_book(p[w], y, raw_fwd) for w in ("gate", "vault")}
        else:
            wo = {"gate": (0.0, 0.0, 0), "vault": (0.0, 0.0, 0)}   # drop-only-feature = empty model
        loo[f] = {
            "coef": round(float(coef[f]), 6),
            "d_gate_ic": round(full["gate"]["ic"] - wo["gate"][0], 6),
            "d_vault_ic": round(full["vault"]["ic"] - wo["vault"][0], 6),
            "d_vault_book": round(full["vault"]["book"] - wo["vault"][1], 6),
        }

    n_vault = full["vault"]["n"]
    return {
        "full": full,
        "loo": loo,
        "vault_caveat": {"n_vault_dates": n_vault, "thin": bool(n_vault < 50)},
    }

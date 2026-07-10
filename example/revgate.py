"""The pre-registered cross-sectional reversal gate.

Promoted from the r11 scratch scorer so the SELECT rule is CODE fixed BEFORE any round —
the r11 mistake (feedback_two_axis_oos_validation, LOCKED) was discovering the DEV-half
stability rule mid-round, after 6/8 features "passed" a weaker rule.

SELECT = same_sign(dev,gate) AND devhalf_stable AND placebo_clean AND |gate_t| >= GATE_T.
Each leg catches an orthogonal failure; none is interchangeable (see revgate.key.md).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import revcore as RC
from devtools import DEV_END, GATE_END

DEV_END = pd.Timestamp(DEV_END)
GATE_END = pd.Timestamp(GATE_END)

GATE_T = 1.5            # magnitude floor on the overlap-correct HAC t (feedback_research_spawn_gate)
PLACEBO_T = 1.0         # |placebo gate HAC-t| < this = the scoring noise floor (clean)
_MIN_NAMES = 20         # a date needs this many finite names to yield a CS-IC


def cs_ic_series(feat: pd.DataFrame, y: pd.DataFrame, dates) -> pd.Series:
    """Per-date cross-sectional Spearman rank-IC of feat vs the forward return y."""
    ics, days = [], []
    for d in dates:
        if d not in feat.index or d not in y.index:
            continue
        f = feat.loc[d]
        yy = y.loc[d]
        ok = f.notna() & yy.notna()
        if ok.sum() >= _MIN_NAMES and f[ok].nunique() > 1:
            r = stats.spearmanr(f[ok], yy[ok]).correlation
            if np.isfinite(r):
                ics.append(r)
                days.append(d)
    # index kept only for ordering (hac_t is positional); RangeIndex is fine for tuple labels
    return pd.Series(ics)


def _window_masks(index):
    """Split an index into DEV/GATE/VAULT. Accepts a flat DatetimeIndex (daily) or a
    (date,bucket) MultiIndex (intraday) — in the latter case the split is on the date level,
    returning the full per-slot index labels that fall in each window."""
    if isinstance(index, pd.MultiIndex):
        dl = pd.to_datetime(index.get_level_values("date"))
        dev = index[dl <= DEV_END]
        gate = index[(dl > DEV_END) & (dl <= GATE_END)]
        vault = index[dl > GATE_END]
        return dev, gate, vault
    idx = pd.to_datetime(index)
    dev = idx[idx <= DEV_END]
    gate = idx[(idx > DEV_END) & (idx <= GATE_END)]
    vault = idx[idx > GATE_END]
    return dev, gate, vault


def select(row: dict) -> bool:
    """The pre-registered conjunction. Nothing else decides a candidate."""
    return bool(
        row.get("same_sign")
        and row.get("devhalf_stable")
        and row.get("placebo_clean")
        and np.isfinite(row.get("gate_t", float("nan")))
        and abs(row["gate_t"]) >= GATE_T
    )


def score_feature(feat: pd.DataFrame, C: pd.DataFrame, S: pd.DataFrame, H: int,
                  placebo_seeds: int = 10) -> dict:
    """Score one cross-sectional feature through the full pre-registered gate.

    feat: (dates x names) feature; C/S: close & shifted-sigma panels; H: forward horizon.
    Returns the verdict dict (see revgate.key.md). VAULT is scored for reporting only —
    it is NOT part of SELECT (the untouched arbiter is confirmed once, in revvault)."""
    y = RC.fwd_ret(C, S, H)
    return _score(feat, y, H, placebo_seeds)


def score_feature_intraday(feat: pd.DataFrame, ret_bkt: pd.DataFrame, H: int,
                           placebo_seeds: int = 10) -> dict:
    """Same pre-registered gate on a (date,bucket)-indexed intraday panel. `ret_bkt` is the
    bucket-to-bucket return panel (from volclock); the H-bucket forward target is derived
    from it (cumulative gross forward), so each slot is the cross-sectional scoring unit and
    windows split on the date level. HAC lag = H buckets."""
    P = (1.0 + ret_bkt).cumprod()
    y = P.shift(-H) / P - 1.0                      # forward H-bucket return (== bucket_fwd_ret)
    return _score(feat, y, H, placebo_seeds)


def _score(feat: pd.DataFrame, y: pd.DataFrame, H: int, placebo_seeds: int) -> dict:
    """Shared gate core: per-slot CS rank-IC of feat vs forward return y, HAC(lag=H) t,
    DEV-half stability, within-slot placebo. Works for both the daily (DatetimeIndex) and
    intraday (date,bucket MultiIndex) panels — each ROW of y is one cross-section."""
    feat = feat.reindex_like(y)
    dev, gate, vault = _window_masks(y.index)

    di = cs_ic_series(feat, y, dev)
    gi = cs_ic_series(feat, y, gate)
    vi = cs_ic_series(feat, y, vault)
    dev_ic, gate_ic = float(di.mean()) if len(di) else float("nan"), \
        float(gi.mean()) if len(gi) else float("nan")
    vault_ic = float(vi.mean()) if len(vi) else float("nan")
    dev_t = RC.hac_t(di, H)
    gate_t = RC.hac_t(gi, H)
    vault_t = RC.hac_t(vi, H)

    # DEV-half sign stability (chronological halves)
    half = len(dev) // 2
    ia = cs_ic_series(feat, y, dev[:half])
    ib = cs_ic_series(feat, y, dev[half:])
    a_ic = float(ia.mean()) if len(ia) else float("nan")
    b_ic = float(ib.mean()) if len(ib) else float("nan")
    devhalf_stable = bool(
        np.isfinite(a_ic) and np.isfinite(b_ic) and np.sign(a_ic) == np.sign(b_ic)
        and a_ic != 0.0 and b_ic != 0.0
    )

    same_sign = bool(np.isfinite(dev_ic) and np.isfinite(gate_ic)
                     and np.sign(dev_ic) == np.sign(gate_ic))

    # placebo: shuffle the feature WITHIN each date (GATE window), multi-seed -> the CS-IC
    # of a genuine signal collapses to the noise floor. Calibrates process integrity.
    pls = []
    gate_block = feat.reindex(gate)
    for seed in range(placebo_seeds):
        rng = np.random.default_rng(seed)
        shuffled = gate_block.apply(
            lambda r: pd.Series(rng.permutation(r.values), index=r.index), axis=1)
        pgi = cs_ic_series(shuffled, y, gate)
        pt = RC.hac_t(pgi, H)
        if np.isfinite(pt):
            pls.append(pt)
    placebo_t = float(np.mean(pls)) if pls else float("nan")
    placebo_clean = bool(np.isfinite(placebo_t) and abs(placebo_t) < PLACEBO_T)

    row = {
        "dev_ic": dev_ic, "dev_t": dev_t,
        "gate_ic": gate_ic, "gate_t": gate_t,
        "vault_ic": vault_ic, "vault_t": vault_t,
        "same_sign": same_sign,
        "devhalf_a_ic": a_ic, "devhalf_b_ic": b_ic, "devhalf_stable": devhalf_stable,
        "placebo_t": placebo_t, "placebo_clean": placebo_clean,
        "n_dev_dates": int(len(di)), "n_gate_dates": int(len(gi)),
        "n_vault_dates": int(len(vi)),
    }
    row["SELECT"] = select(row)
    return row

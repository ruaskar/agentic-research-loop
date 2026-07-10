#!/usr/bin/env python3
"""featgate — the systematic feature-admission harness (one ladder per research direction).

A DIRECTION hands in its config (admission bar, anchor pair, thresholds) and arrays; every NEW
candidate feature runs the same fixed ladder: SHAPE -> REDUNDANCY -> INCREMENT -> STABILITY,
each rung machine-verdicted. Generalizes the measured featdep-round pieces into loop
infrastructure. Admission is DEV-internal by protocol (the hold-out is never touched here).
"""
from __future__ import annotations

import numpy as np

DEFAULT_CFG = {"name": "unnamed", "bar": 0.0012, "q_tail": 0.90, "top_thr": 0.90,
               "anchor": None}          # anchor: {"a": name, "b": name, "lift": measured}


# ---------------- rung primitives ----------------

def tail_lift(x, y, q: float = 0.90) -> dict:
    """Upper-tail concordance: P(joint top-(1-q)) / (1-q)^2. 1.0 = independence."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    rx = np.argsort(np.argsort(x, kind="stable")) / (n - 1)
    ry = np.argsort(np.argsort(y, kind="stable")) / (n - 1)
    joint = float(np.mean((rx > q) & (ry > q)))
    return {"lift": round(joint / (1.0 - q) ** 2, 2), "n_joint": int(((rx > q) & (ry > q)).sum())}


def decile_shape(x, y, n_bins: int = 10) -> dict:
    """Rung 1: mean(y) per percentile-bin of x -> measured entry form."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    rx = np.argsort(np.argsort(x, kind="stable")) / (n - 1)
    means, ses = [], []
    for b in range(n_bins):
        m = (rx >= b / n_bins) & (rx < (b + 1) / n_bins) if b < n_bins - 1 else (rx >= b / n_bins)
        yb = y[m]
        means.append(float(yb.mean()) if len(yb) > 1 else np.nan)
        ses.append(float(yb.std(ddof=1) / np.sqrt(len(yb))) if len(yb) > 1 else np.nan)
    means = np.array(means)
    top, rest = means[-1], np.nanmean(means[:-1])
    top_se = ses[-1] if np.isfinite(ses[-1]) else np.inf
    lo, hi = np.nanmin(means), np.nanmax(means)
    spread_t = (hi - lo) / (np.nanmax(ses) if np.nanmax(ses) > 0 else np.inf)
    if abs(top - rest) > 2 * top_se:
        form = "threshold"
    elif spread_t > 3 and np.all(np.diff(means[~np.isnan(means)]) >= -2 * np.nanmax(ses)):
        form = "linear"
    else:
        form = "flat"
    return {"form": form, "top_decile_mean": round(float(top), 2),
            "rest_mean": round(float(rest), 2), "bins": [round(float(v), 2) for v in means]}


def _ols_oos(cols_tr, cols_te, ytr, yte) -> float:
    """OOS r2 vs the train-mean baseline (no features -> 0 by definition)."""
    ybar = float(ytr.mean())
    if not cols_tr:
        return 0.0
    Xtr = np.column_stack([np.ones(len(ytr))] + cols_tr)
    Xte = np.column_stack([np.ones(len(yte))] + cols_te)
    beta, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
    pred = Xte @ beta
    mse_m = float(np.mean((yte - pred) ** 2))
    mse_b = float(np.mean((yte - ybar) ** 2))
    return 1.0 - mse_m / mse_b if mse_b else np.nan


def oos_increment(base_cols, cand_cols, y, order, frac: float = 0.70) -> dict:
    """Rung 3: DEV-internal time split at `frac`; increment = r2(base+cand) - r2(base).
    cand_cols: one array or a list of arrays (e.g. [feature, feature*interaction])."""
    y = np.asarray(y, float)
    if not isinstance(cand_cols, (list, tuple)):
        cand_cols = [cand_cols]
    idx = np.argsort(np.asarray(order))
    cut = int(len(y) * frac)
    tr, te = idx[:cut], idx[cut:]
    b_tr = [np.asarray(c, float)[tr] for c in base_cols]
    b_te = [np.asarray(c, float)[te] for c in base_cols]
    c_tr = [np.asarray(c, float)[tr] for c in cand_cols]
    c_te = [np.asarray(c, float)[te] for c in cand_cols]
    r2_base = _ols_oos(b_tr, b_te, y[tr], y[te])
    r2_full = _ols_oos(b_tr + c_tr, b_te + c_te, y[tr], y[te])
    return {"frac": frac, "r2_base": round(r2_base, 4), "r2_full": round(r2_full, 4),
            "incr": round(r2_full - r2_base, 4), "n_tr": int(len(tr)), "n_te": int(len(te))}


# ---------------- the ladder ----------------

def evaluate_feature(cand, base: dict, y, order, cfg: dict = None) -> dict:
    """Run one candidate through SHAPE -> REDUNDANCY -> INCREMENT -> STABILITY.
    cand: 1-D array (causal/trailing, caller's responsibility). base: {name: array} the
    direction's incumbent features. y: target. order: sortable time key per row."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    out = {"direction": cfg["name"], "rungs": {}}
    cand = np.asarray(cand, float)
    ok = np.isfinite(cand) & np.isfinite(np.asarray(y, float))
    for v in base.values():
        ok &= np.isfinite(np.asarray(v, float))
    cand, y = cand[ok], np.asarray(y, float)[ok]
    order = np.asarray(order)[ok]
    base = {k: np.asarray(v, float)[ok] for k, v in base.items()}
    out["n"] = int(len(y))

    # rung 1 — shape (ADVISORY: it selects the entry form; a flat MARGINAL response does not
    # kill a candidate whose value is interaction-carried — the increment rung decides, noise
    # still dies there. Measured case: fade-conformity is marginal-flat yet cleared the bar
    # through its sector interaction.)
    shape = decile_shape(cand, y)
    out["rungs"]["shape"] = shape
    if shape["form"] == "flat":
        out["shape_flag"] = "MARGINAL-FLAT"       # advisory, not a verdict
    thr = cfg["top_thr"]
    n = len(cand)
    rc = np.argsort(np.argsort(cand, kind="stable")) / (n - 1)
    cand_entry = rc if shape["form"] == "linear" else (rc >= thr).astype(float)

    # rung 2 — redundancy vs each base feature, anchor-calibrated
    red = {}
    subsumed = None
    cut = (cfg["anchor"]["lift"] * 0.8) if cfg.get("anchor") else np.inf
    for name, b in base.items():
        tl = tail_lift(cand, b, cfg["q_tail"])
        red[name] = tl
        if tl["lift"] >= cut:
            subsumed = name
    out["rungs"]["redundancy"] = {"vs": red, "anchor": cfg.get("anchor"),
                                  "subsumption_cut": None if np.isinf(cut) else round(cut, 2)}
    if subsumed:
        out["verdict"] = "FAIL-REDUNDANT"
        out["subsumed_by"] = subsumed
        return out

    # rung 3 — DEV-internal increment. The candidate is tried in its own entry form AND as an
    # interaction with each near-binary base column (a marginal-flat feature can be interaction-
    # carried — the measured fade-conformity case). Best entry by increment wins, reported.
    base_cols = list(base.values())
    entries = {"solo": [cand_entry]}
    for name, b in base.items():
        u = np.unique(b)
        if len(u) <= 2:                            # a threshold/indicator base column
            entries[f"x_{name}"] = [cand_entry, cand_entry * b]
    best_name, best = None, None
    for ename, cols in entries.items():
        r = oos_increment(base_cols, cols, y, order, 0.70)
        if best is None or r["incr"] > best["incr"]:
            best_name, best = ename, r
    out["rungs"]["increment"] = {**best, "entry": best_name,
                                 "tried": {k: oos_increment(base_cols, v, y, order, 0.70)["incr"]
                                           for k, v in entries.items()}}
    if best["incr"] <= cfg["bar"]:
        out["verdict"] = "FAIL-INCREMENT"
        return out

    # rung 4 — sign stability of the WINNING entry across expanding sub-splits
    cols = entries[best_name]
    signs = []
    stab = []
    for frac in (0.50, 0.60, 0.70):
        r = oos_increment(base_cols, cols, y, order, frac)
        stab.append({"frac": frac, "incr": r["incr"]})
        signs.append(np.sign(r["incr"]))
    out["rungs"]["stability"] = stab
    agree = int(np.sum(np.array(signs) > 0))
    out["verdict"] = "ADMIT" if agree >= 2 else "PROVISIONAL"
    if best["r2_base"] < -0.02:
        out["base_flag"] = "BASE-UNSTABLE"        # the featdep-round caveat: increments on a
    return out                                     # negative base need the base fixed first


# ---------------- self-test ----------------

def _selftest() -> bool:
    rng = np.random.default_rng(5)
    n = 4000
    order = np.arange(n)
    b1 = rng.random(n)
    y = 12.0 * (b1 > 0.9) + rng.normal(0, 8, n)
    base = {"b1": b1}
    cfg = {"name": "selftest", "bar": 0.001, "anchor": {"a": "x", "b": "y", "lift": 4.75}}
    fails = []
    # 1. a planted independent threshold feature ADMITs
    f_good = rng.random(n)
    y_good = y + 10.0 * (f_good > 0.9)
    v = evaluate_feature(f_good, base, y_good, order, cfg)
    if v["verdict"] != "ADMIT":
        fails.append(f"planted feature should ADMIT, got {v['verdict']}")
    # 2. a clone of the base FAIL-REDUNDANTs (tail-lift vs b1 = 1/(1-q) >> cut)
    v = evaluate_feature(b1 + rng.normal(0, 1e-6, n), base, y, order, cfg)
    if v["verdict"] != "FAIL-REDUNDANT":
        fails.append(f"clone should FAIL-REDUNDANT, got {v['verdict']}")
    # 3. pure noise fails at the increment rung (shape is advisory now)
    v = evaluate_feature(rng.random(n), base, y, order, cfg)
    if v["verdict"] not in ("FAIL-INCREMENT", "PROVISIONAL"):
        fails.append(f"noise should fail increment, got {v['verdict']}")
    if v["verdict"] == "ADMIT":
        fails.append("noise must never ADMIT")
    # 4. rung arithmetic: tail_lift of identical arrays = 1/(1-q) x 1/(1-q) x (1-q) = 1/(1-q)
    tl = tail_lift(b1, b1, 0.9)
    if abs(tl["lift"] - 10.0) > 1.5:
        fails.append(f"identical tail-lift ~10 at q=.9, got {tl['lift']}")
    if fails:
        print("SELFTEST FAIL:\n  " + "\n  ".join(fails))
        return False
    print(f"SELFTEST PASS (planted ADMIT, clone FAIL-REDUNDANT, noise {v['verdict']}, self-lift {tl['lift']})")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if _selftest() else 1)

"""The agent's ENVIRONMENT for the tool-using research loop.

Lookahead-freedom is PHYSICAL: `build` writes temporally TRUNCATED copies of the three
opening_scalp parquets (dates <= DEV_END only) into a workspace dir. GATE/VAULT dates do
not exist in the agent's filesystem, so even raw pandas reads cannot look ahead. Every
tool below operates ONLY on that extract; exprc remains the code-safety boundary for any
formula string the agent supplies.

Windows (user policy 2026-07-02, 60/25/15 over 583 dates):
  DEV   .. 2025-07-23   (the agent's sandbox — iterate freely, it is burnable)
  GATE  .. 2026-02-20   (sealed; orchestrator-only scoring, 8-final budget/round)
  VAULT .. 2026-06-29   (untouched until periodic certification)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from costmodel import DEFAULT_CAPITAL, net_of_cost
from exprc import safe_feature

DEV_END = "2025-07-23"
GATE_END = "2026-02-20"
_BT = Path(__file__).resolve().parents[3] / "backtest"
_PANELS = ("opening_scalp_panel140.parquet", "opening_scalp_panel.parquet",
           "opening_scalp_horizon_window140.parquet")
_ALLOWED = ["gap_hat", "rho_5", "rho_15", "rho_30", "sigma_pm", "vol_pm_z", "pm_range",
            "pm_pos", "pm_vwap_dev", "pm_sess_ret", "spy_gap", "qqq_gap", "spy_rho15", "resid_gap"]
_PPY = 252


def build_dev_extract(workspace: str) -> dict:
    """Write dates<=DEV_END truncations of the 3 parquets into workspace/. Physical
    enforcement: the agent's world simply ends at DEV_END."""
    ws = Path(workspace); ws.mkdir(parents=True, exist_ok=True)
    cutoff = pd.Timestamp(DEV_END)
    manifest = {"dev_end": DEV_END, "gate_end": GATE_END, "files": {}}
    for name in _PANELS:
        df = pd.read_parquet(_BT / name)
        dcol = pd.to_datetime(df["date"])
        out = df[dcol <= cutoff].reset_index(drop=True)
        (ws / name).write_bytes(b"")  # ensure fresh
        out.to_parquet(ws / name, index=False)
        manifest["files"][name] = {"rows": int(len(out)),
                                   "max_date": str(pd.to_datetime(out["date"]).max().date())}
    (ws / "WINDOWS.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _load_dev(workspace: str):
    """Prep the dev extract through the real research pipeline (prep+merge+liquidity),
    entirely inside the workspace."""
    ws = Path(workspace)
    for p in (str(_BT.parents[1]), str(_BT.parent), str(_BT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from opening_scalp_optimized import _prep_masked, _merge_window
    sn = _prep_masked(str(ws / _PANELS[0]), str(ws / _PANELS[1]), "2024-03-01",
                      keep_stale=True, end=DEV_END)
    sn = _merge_window(sn, str(ws / _PANELS[2]))
    o = sn["px_0"].to_numpy(float); dv = sn["open_vol"].to_numpy(float) * o
    return sn[(o >= 20.0) & (dv >= 10.0 * 1e6)].reset_index(drop=True)


def _fields():
    from agenticresearch.strategies import get_strategy
    return {f.column: f for f in get_strategy("opening_scalp").dataset_spec().tables[0].fields}


def tool_schema() -> str:
    lines = ["PIT columns (all pre-open, known by 09:29):"]
    fs = _fields()
    desc = {"gap_hat": "overnight gap", "rho_5": "premkt drift 5m", "rho_15": "premkt drift 15m",
            "rho_30": "premkt drift 30m", "sigma_pm": "premkt realized vol",
            "vol_pm_z": "premkt volume z", "pm_range": "premkt high-low", "pm_pos": "pos in premkt range 0..1",
            "pm_vwap_dev": "dev from premkt vwap", "pm_sess_ret": "premkt session ret",
            "spy_gap": "SPY gap", "qqq_gap": "QQQ gap", "spy_rho15": "SPY premkt drift 15m",
            "resid_gap": "gap minus SPY"}
    for c in _ALLOWED:
        lines.append(f"  {c:12s} {desc.get(c,'')}")
    lines.append("grammar: + - * / abs log sqrt sign clip(x,lo,hi) minimum maximum zday(x) rankday(x)")
    lines.append("FORBIDDEN inputs: drift, P1, px_0, px_1 (realized outcome).")
    lines.append(f"dev window ends {DEV_END}; you cannot see beyond it (files truncated).")
    return "\n".join(lines)


def tool_stats(workspace: str, formula: str) -> str:
    sn = _load_dev(workspace)
    fn, sources, viol = safe_feature(formula, _fields(), _ALLOWED)
    if viol:
        return "REJECTED (leakage/PIT): " + "; ".join(viol)
    v = fn(sn)
    fin = np.isfinite(v)
    q = np.percentile(v[fin], [1, 25, 50, 75, 99]) if fin.any() else [np.nan] * 5
    return (f"sources={sorted(sources)} n={len(v)} nan%={100 * (1 - fin.mean()):.1f} "
            f"mean={np.nanmean(v):+.4g} sd={np.nanstd(v):.4g} "
            f"p1={q[0]:+.4g} p25={q[1]:+.4g} p50={q[2]:+.4g} p75={q[3]:+.4g} p99={q[4]:+.4g}")


def tool_corr(workspace: str, formula: str) -> str:
    sn = _load_dev(workspace)
    fn, sources, viol = safe_feature(formula, _fields(), _ALLOWED)
    if viol:
        return "REJECTED (leakage/PIT): " + "; ".join(viol)
    v = fn(sn)
    out = []
    for c in _ALLOWED:
        if c in sn.columns:
            x = sn[c].to_numpy(float)
            m = np.isfinite(v) & np.isfinite(x)
            if m.sum() > 50:
                out.append(f"{c}={np.corrcoef(v[m], x[m])[0, 1]:+.2f}")
    # dev outcome corr (dev is burnable; this is what dev data is FOR)
    o = sn["px_0"].to_numpy(float); p1 = sn["px_1"].to_numpy(float)
    outc = p1 / o - 1.0
    m = np.isfinite(v) & np.isfinite(outc)
    oc = np.corrcoef(v[m], outc[m])[0, 1] if m.sum() > 50 else np.nan
    return f"corr vs base features: {' '.join(out)}\ncorr vs DEV 1-min outcome: {oc:+.3f} (dev-only diagnostic)"


def tool_devscore(workspace: str, formula: str, h: int = 1, seeds=(0, 1),
                  capital: float = DEFAULT_CAPITAL) -> str:
    """The real gbt+harvest, run ENTIRELY inside DEV: internal 70/30 by date, net-of-cost,
    dSharpe vs the same-h dev baseline. The number the agent self-culls on."""
    sn = _load_dev(workspace)                     # sets up backtest sys.path first
    from opening_scalp_optimized import _harvest, ALL_FEATS
    fn, sources, viol = safe_feature(formula, _fields(), _ALLOWED)
    if viol:
        return "REJECTED (leakage/PIT): " + "; ".join(viol)
    order = np.argsort(sn["date"].to_numpy())
    test = np.zeros(len(sn), bool); test[order[int(len(sn) * 0.7):]] = True
    px = sn["px_0"].to_numpy(float)

    def sharpes(frame, feats):
        vals = []
        for s in seeds:
            gross, okm = _harvest(frame, feats, h, "quantile", 0.70, 0.0, s, test,
                                  side_mode="mu", return_rows=True)
            net = net_of_cost(gross, px, capital=capital)
            okm = np.asarray(okm, bool); m = okm & test & np.isfinite(net)
            d = pd.DataFrame({"date": pd.to_datetime(frame["date"].to_numpy()[m]), "ret": net[m]})
            dd = d.groupby(d["date"].dt.date)["ret"].mean().to_numpy()
            vals.append(0.0 if dd.size < 2 or dd.std(ddof=1) == 0 else
                        float(dd.mean() / dd.std(ddof=1) * np.sqrt(_PPY)))
        return vals

    base = sharpes(sn, list(ALL_FEATS))
    sn2 = sn.copy(); sn2["__cand__"] = fn(sn)
    cand = sharpes(sn2, list(ALL_FEATS) + ["__cand__"])
    dS = float(np.mean(cand) - np.mean(base))
    return (f"DEV h={h} baseline={np.mean(base):.3f}+/-{np.std(base):.3f} "
            f"candidate={np.mean(cand):.3f}+/-{np.std(cand):.3f} dSharpe={dS:+.3f} "
            f"(DEV-window number: burnable, NOT the sealed-gate verdict)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="devtools")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--workspace", required=True)
    sub.add_parser("schema")
    for name in ("stats", "corr", "devscore"):
        sp = sub.add_parser(name)
        sp.add_argument("--workspace", required=True)
        sp.add_argument("--formula", required=True)
        if name == "devscore":
            sp.add_argument("--h", type=int, default=1)
            sp.add_argument("--seeds", default="0,1")
    a = p.parse_args(argv)
    if a.cmd == "build":
        m = build_dev_extract(a.workspace)
        print(json.dumps(m, indent=1))
    elif a.cmd == "schema":
        print(tool_schema())
    elif a.cmd == "stats":
        print(tool_stats(a.workspace, a.formula))
    elif a.cmd == "corr":
        print(tool_corr(a.workspace, a.formula))
    elif a.cmd == "devscore":
        print(tool_devscore(a.workspace, a.formula, h=a.h,
                            seeds=tuple(int(x) for x in a.seeds.split(","))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

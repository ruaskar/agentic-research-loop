#!/usr/bin/env python3
"""LLM feature-proposer loop (Phase 2 creative core), FULLY LOCAL.

Each round: a real LLM PRE-REGISTERS a new feature (mechanism + rationale + expected effect
+ formula) BEFORE any test -> safe-expression + PIT gate (exprc) -> novelty dedup -> score
via the REAL spec-add instrument (add to the gbt feature set, retrain, seed-banded dSharpe
on the real ~9-Sharpe opening_scalp strategy) -> feed the outcome back into the next prompt.

No maximand: SELECT = mean dSharpe clears its own seed band. The LLM emits a FORMULA STRING
only; exprc is the hard boundary (no arbitrary code, no realized-outcome columns).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from exprc import safe_feature
from costmodel import DEFAULT_CAPITAL, net_of_cost

_PPY = 252
_BT = Path(__file__).resolve().parents[3] / "backtest"    # events-infra/backtest


# ---------------- LLM ----------------
def _provider(model, backend):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "parser-classifier"))
    if backend == "cli":
        from providers import ClaudeCliProvider   # routes through local claude CLI, no API tenant throttle
        return ClaudeCliProvider(model=model or None)
    from providers import AnthropicProvider
    return AnthropicProvider(model=model)


def _llm(system: str, user: str, prov, retries=8) -> str:
    for i in range(retries):
        try:
            return prov.complete(system, user, max_tokens=700, temperature=0.8)
        except Exception as e:
            if "rate" in str(e).lower() or "429" in str(e):
                time.sleep(min(5 * (i + 1), 40)); continue
            raise
    raise RuntimeError("LLM retries exhausted (rate limit)")


_SYS = (
    "You are a quant researcher improving a REAL intraday strategy. The strategy 'opening_scalp' "
    "enters at the 09:30 open, uses a gradient-boosted-tree model to predict direction + favorable "
    "excursion from PRE-OPEN features, and harvests the excursion with a take-profit. You propose a "
    "NEW input FEATURE for that model. It must be a point-in-time formula over PRE-OPEN columns only "
    "(known by 09:29). You MUST reason about the ECONOMIC MECHANISM first, then give the formula.\n"
    "Available PIT columns: gap_hat (overnight gap), rho_5/rho_15/rho_30 (premarket drift 5/15/30m), "
    "sigma_pm (premarket realized vol), vol_pm_z (premarket volume z), pm_range (premarket high-low), "
    "pm_pos (where price sits in the pm range), pm_vwap_dev (dev from pm vwap), pm_sess_ret (pm session "
    "return), spy_gap/qqq_gap (index gaps), spy_rho15 (SPY premarket drift), resid_gap (gap minus SPY).\n"
    "Formula grammar: arithmetic (+ - * /) and funcs abs, log, sqrt, sign, clip(x,lo,hi), minimum, "
    "maximum over those columns and numeric constants. NO other functions, NO realized-outcome/price "
    "columns (drift, P1, px_0, px_1 are FORBIDDEN — they are the outcome).\n"
    "Reply ONLY a JSON object: {\"name\": short_snake_case, \"mechanism\": one sentence, "
    "\"rationale\": why it should help the model predict direction/excursion, "
    "\"expected_effect\": what you expect, \"formula\": the expression string}."
)


def _user_prompt(history: list) -> str:
    if not history:
        return ("Propose your FIRST new feature. The model already uses the raw columns and simple "
                "ratios/interactions of them; aim for a mechanism those don't already capture.")
    lines = ["Prior proposals and their MEASURED result on the real strategy (dSharpe = Sharpe change "
             "when added to the model; baseline ~8.9):"]
    for h in history:
        v = h.get("verdict", "?")
        ds = h.get("dSharpe")
        lines.append(f"- {h['name']}: formula `{h['formula']}` -> {v}"
                     + (f" (dSharpe={ds:+.3f})" if isinstance(ds, (int, float)) else ""))
    lines.append("Propose a DIFFERENT feature with a distinct mechanism. Avoid ones already tried. "
                 "Learn from what added Sharpe vs what didn't.")
    return "\n".join(lines)


def _parse(reply: str) -> dict | None:
    # first balanced {...} that has the required keys
    for m in re.finditer(r"\{[^{}]*\}", reply, re.S):
        try:
            d = json.loads(m.group(0))
        except Exception:
            continue
        if isinstance(d, dict) and "formula" in d and "name" in d:
            d.setdefault("mechanism", ""); d.setdefault("rationale", ""); d.setdefault("expected_effect", "")
            return d
    return None


# ---------------- strategy eval (real gbt) ----------------
def _load(start, end, gate_mode=False, vault_mode=False):
    """Default: internal 70/30 by date over [start, end]. GATE MODE (the sealed gate of the
    three-tier environment): train = the DEV window, test = the GATE window, and the VAULT
    (dates > GATE_END) is EXCLUDED ENTIRELY — untouched until certification. VAULT MODE
    (one-shot certification, vaultcert.py): train = DEV+GATE, test = the VAULT window."""
    for p in (str(_BT.parents[1]), str(_BT.parent), str(_BT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from opening_scalp_optimized import _prep_masked, _merge_window, ALL_FEATS
    if gate_mode:
        from devtools import GATE_END
        end = GATE_END                                     # vault physically out of the frame
    sn = _prep_masked(str(_BT / "opening_scalp_panel140.parquet"),
                      str(_BT / "opening_scalp_panel.parquet"), start, keep_stale=True, end=end)
    sn = _merge_window(sn, str(_BT / "opening_scalp_horizon_window140.parquet"))
    o = sn["px_0"].to_numpy(float); dv = sn["open_vol"].to_numpy(float) * o
    sn = sn[(o >= 20.0) & (dv >= 10.0 * 1e6)].reset_index(drop=True)
    if vault_mode:
        from devtools import GATE_END
        test = (pd.to_datetime(sn["date"]) > pd.Timestamp(GATE_END)).to_numpy()
    elif gate_mode:
        from devtools import DEV_END
        test = (pd.to_datetime(sn["date"]) > pd.Timestamp(DEV_END)).to_numpy()
    else:
        order = np.argsort(sn["date"].to_numpy()); test = np.zeros(len(sn), bool)
        test[order[int(len(sn) * 0.7):]] = True
    return sn, test, list(ALL_FEATS)


def _sharpe(daily):
    if daily.size < 2:
        return 0.0
    sd = float(daily.std(ddof=1))
    return 0.0 if sd == 0 else float(daily.mean() / sd * np.sqrt(_PPY))


def _harvest_sharpes(sn, test, feats, seeds, knob=0.70, capital=DEFAULT_CAPITAL, h=1):
    from opening_scalp_optimized import _harvest
    px = sn["px_0"].to_numpy(float); out = []
    for s in seeds:
        gross, okm = _harvest(sn, feats, h, "quantile", knob, 0.0, s, test, side_mode="mu", return_rows=True)
        net = net_of_cost(gross, px, capital=capital)
        okm = np.asarray(okm, bool); m = okm & test & np.isfinite(net)
        d = pd.DataFrame({"date": pd.to_datetime(sn["date"].to_numpy()[m]), "ret": net[m]})
        out.append(_sharpe(d.groupby(d["date"].dt.date)["ret"].mean().to_numpy()))
    return out


def _equity(sn, test, feats, knob=0.70, capital=DEFAULT_CAPITAL, h=1):
    from opening_scalp_optimized import _harvest
    px = sn["px_0"].to_numpy(float)
    gross, okm = _harvest(sn, feats, h, "quantile", knob, 0.0, 0, test, side_mode="mu", return_rows=True)
    net = net_of_cost(gross, px, capital=capital)
    okm = np.asarray(okm, bool); m = okm & test & np.isfinite(net)
    d = pd.DataFrame({"date": pd.to_datetime(sn["date"].to_numpy()[m]), "ret": net[m]})
    daily = d.groupby(d["date"].dt.date)["ret"].mean()
    return [str(x) for x in daily.index], list(np.cumsum(daily.to_numpy(float)).round(6))


_ALLOWED = ["gap_hat", "rho_5", "rho_15", "rho_30", "sigma_pm", "vol_pm_z", "pm_range",
            "pm_pos", "pm_vwap_dev", "pm_sess_ret", "spy_gap", "qqq_gap", "spy_rho15", "resid_gap"]


def _gate_and_score(rec, sn, test, base_feats, base_means, by_col, seeds, seen, capital=DEFAULT_CAPITAL):
    """Gate one proposal (safety+PIT+novelty) then, if it survives, add it to the gbt,
    retrain, and record the seed-banded dSharpe. Mutates+returns rec."""
    name, formula = rec["name"], rec["formula"]
    try:
        fn, sources, viol = safe_feature(formula, by_col, _ALLOWED)
    except Exception as e:
        rec.update(verdict="rejected-unsafe", detail=str(e)); return rec
    if viol:
        rec.update(verdict="rejected-leakage", detail="; ".join(viol)); return rec
    h = int(rec.get("horizon", 1))
    if not (1 <= h <= 30):
        rec.update(verdict="rejected-bad-horizon", detail=f"horizon {h} outside [1,30]"); return rec
    key = re.sub(r"\s+", "", formula) + f"|h={h}"
    if key in seen:
        rec.update(verdict="rejected-duplicate"); return rec
    seen.add(key)
    # per-horizon baseline: a proposal at horizon h competes against the SAME-h baseline,
    # so a horizon change can't masquerade as feature uplift
    if h not in base_means:
        base_means[h] = float(np.mean(_harvest_sharpes(sn, test, base_feats, seeds, capital=capital, h=h)))
    base_mean = base_means[h]
    rec["baseline_at_h"] = round(base_mean, 4)
    sn2 = sn.copy(); sn2[name] = fn(sn)
    band = _harvest_sharpes(sn2, test, base_feats + [name], seeds, capital=capital, h=h)
    m = float(np.mean(band)); sd = float(np.std(band)); dS = m - base_mean
    selected = dS > sd and dS > 0
    rec.update(verdict="SELECTED" if selected else "measured", sources=sources,
               cand_sharpe_mean=round(m, 4), cand_band=round(sd, 4), dSharpe=round(dS, 4),
               selected=bool(selected))
    return rec


def run(rounds=5, seeds=(0, 1, 2), start="2024-10-01", end="2026-06-29",
        model="claude-sonnet-4-6", backend="anthropic", proposals_in=None, capital=DEFAULT_CAPITAL,
        gate=False, budget=8) -> dict:
    """If proposals_in is given (list of {name,formula,mechanism,rationale,expected_effect}),
    score those directly (skip the LLM) — used when a SESSION SUBAGENT is the proposer,
    bypassing external API throttles. Otherwise call the LLM `backend` per round."""
    prov = None if proposals_in is not None else _provider(model, backend)
    from agenticresearch.strategies import get_strategy
    by_col = {f.column: f for f in get_strategy("opening_scalp").dataset_spec().tables[0].fields}
    sn, test, base_feats = _load(start, end, gate_mode=gate)
    if gate and proposals_in is not None and len(proposals_in) > budget:
        raise SystemExit(f"sealed gate: {len(proposals_in)} finals exceeds the {budget}/round budget")
    trace = []; t0 = time.monotonic()
    base_band = _harvest_sharpes(sn, test, base_feats, seeds, capital=capital)
    base_mean = float(np.mean(base_band))
    base_means = {1: base_mean}
    trace.append({"step": f"baseline net_sharpe {base_mean:.3f} +/-{np.std(base_band):.3f}", "secs": round(time.monotonic()-t0, 1)})

    proposals = []; history = []; seen = set()
    if proposals_in is not None:
        for i, idea in enumerate(proposals_in):
            t0 = time.monotonic()
            rec = {"round": i + 1, "name": idea.get("name", f"feat_{i}"), "formula": idea.get("formula", ""),
                   "mechanism": idea.get("mechanism", ""), "rationale": idea.get("rationale", ""),
                   "expected_effect": idea.get("expected_effect", ""), "horizon": int(idea.get("horizon", 1))}
            _gate_and_score(rec, sn, test, base_feats, base_means, by_col, seeds, seen, capital=capital)
            proposals.append(rec); history.append({**rec})
            trace.append({"step": f"proposal {i+1} {rec['name']}: {rec['verdict']}"
                          + (f" dSharpe={rec['dSharpe']:+.3f}" if 'dSharpe' in rec else ""),
                          "secs": round(time.monotonic()-t0, 1)})
    else:
      for r in range(rounds):
        t0 = time.monotonic()
        try:
            reply = _llm(_SYS, _user_prompt(history), prov)
        except Exception as e:
            proposals.append({"round": r + 1, "verdict": "llm-error", "detail": str(e)[:200]})
            trace.append({"step": f"round {r+1}: LLM error ({type(e).__name__})", "secs": round(time.monotonic()-t0, 1)})
            continue
        idea = _parse(reply)
        if idea is None:
            proposals.append({"round": r + 1, "verdict": "unparseable", "raw": reply[:300]}); continue
        rec = {"round": r + 1, "name": idea["name"], "formula": idea["formula"], "mechanism": idea["mechanism"],
               "rationale": idea["rationale"], "expected_effect": idea["expected_effect"]}
        _gate_and_score(rec, sn, test, base_feats, base_means, by_col, seeds, seen, capital=capital)
        proposals.append(rec); history.append({**rec})
        trace.append({"step": f"round {r+1} {rec['name']}: {rec['verdict']}"
                      + (f" dSharpe={rec['dSharpe']:+.3f}" if 'dSharpe' in rec else ""),
                      "secs": round(time.monotonic()-t0, 1)})

    selected = [p["name"] for p in proposals if p.get("selected")]
    # combined equity curve = baseline horizon (h=1) selected features only; a feature
    # selected at another horizon can't coherently join an h=1 book (reported per-feature)
    sn3 = sn.copy(); ok = []
    for p in proposals:
        if p.get("selected") and int(p.get("horizon", 1)) == 1:
            fn, _, _ = safe_feature(p["formula"], by_col, _ALLOWED)
            sn3[p["name"]] = fn(sn3); ok.append(p["name"])
    b_dates, b_cum = _equity(sn, test, base_feats, capital=capital)
    if ok:
        c_dates, c_cum = _equity(sn3, test, base_feats + ok, capital=capital)
        comb = _harvest_sharpes(sn3, test, base_feats + ok, seeds, capital=capital)
    else:
        c_dates, c_cum, comb = b_dates, b_cum, base_band

    return {
        "config": {"instrument": "LLM proposer -> spec-add (feature into the real gbt)",
                   "model": ("session-subagent (pre-registered proposals; model = the spawning session's)"
                             if proposals_in is not None else f"{backend}:{model}"),
                   "start": start, "end": end, "rounds": rounds, "seeds": list(seeds),
                   "base_feature_count": len(base_feats), "capital_per_order": capital,
                   "window_mode": ("SEALED GATE: train=DEV, test=GATE, vault excluded" if gate else "internal 70/30"), "note": "proposer pre-registers mechanism+formula; gate+scored on the REAL gbt; no maximand"},
        "baseline": {"sharpe_mean": round(base_mean, 4), "sharpe_band": round(float(np.std(base_band)), 4),
                     "seeds": [round(x, 4) for x in base_band]},
        "proposals": proposals,
        "selected": selected,
        "combined": {"sharpe_mean": round(float(np.mean(comb)), 4), "sharpe_band": round(float(np.std(comb)), 4)},
        "baseline_equity": {"dates": b_dates, "cum": b_cum},
        "combined_equity": {"dates": c_dates, "cum": c_cum},
        "trace": trace,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="propose")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--capital", type=float, default=DEFAULT_CAPITAL)
    p.add_argument("--gate", action="store_true", help="sealed-gate mode: train=DEV, test=GATE, vault excluded; enforces the finals budget")
    p.add_argument("--budget", type=int, default=8)
    p.add_argument("--model", default="claude-sonnet-4-6")
    p.add_argument("--backend", default="anthropic", choices=["anthropic","cli"])
    p.add_argument("--proposals", default=None, help="json file of pre-supplied proposals (subagent proposer); skips the LLM")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "_runs" / "run_propose.json"))
    a = p.parse_args(argv)
    pin = json.loads(Path(a.proposals).read_text(encoding="utf-8")) if a.proposals else None
    res = run(rounds=a.rounds, seeds=tuple(int(x) for x in a.seeds.split(",")), model=a.model, backend=a.backend, proposals_in=pin, capital=a.capital, gate=a.gate, budget=a.budget)
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {a.out}")
    print(f"baseline {res['baseline']['sharpe_mean']}  selected {res['selected']}  combined {res['combined']['sharpe_mean']}")
    for p_ in res["proposals"]:
        print(f"  r{p_['round']} {p_.get('name','?'):18s} {p_['verdict']:18s} "
              f"{('dS='+format(p_['dSharpe'],'+.3f')) if isinstance(p_.get('dSharpe'),(int,float)) else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

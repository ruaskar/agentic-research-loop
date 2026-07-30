#!/usr/bin/env python3
"""LLM feature-proposer loop (Phase 2 creative core), FULLY LOCAL.

Each round: a real LLM PRE-REGISTERS a new feature (mechanism + rationale + expected effect
+ formula) BEFORE any test -> safe-expression + PIT gate (exprc) -> novelty dedup -> score
via the REAL spec-add instrument (add to the gbt feature set, retrain, seed-banded dSharpe
on the real ~9-Sharpe opening_scalp strategy) -> outcomes reach only the disclosure ledger
(blind mode default) or back into the next prompt (adaptive mode, explicit).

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
from target import get_target
from promptrender import render_system_prompt, render_user_prompt, history_hash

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


def _parse(reply: str) -> dict | None:
    # first balanced {...} that has the required keys
    for m in re.finditer(r"\{[^{}]*\}", reply, re.S):
        try:
            d = json.loads(m.group(0))
        except Exception:
            continue
        if isinstance(d, dict) and "formula" in d and "name" in d:
            d.setdefault("mechanism", ""); d.setdefault("rationale", ""); d.setdefault("expected_effect", "")
            d.setdefault("horizon", 1)
            return d
    return None


# Whitelisted funcs whose ARGS are order-irrelevant, so `minimum(a,b)` and `minimum(b,a)`
# are one feature. Order-sensitive (clip = clip(x,lo,hi)) and unary (abs/log/sqrt/sign)
# funcs are deliberately excluded. Kept in sync with exprc's `_FUNCS` by the selftest below.
_COMMUTATIVE_FUNCS = frozenset({"minimum", "maximum"})


def canonical_key(formula: str, horizon: int = 1) -> str:
    """AST-canonical dedup key: numeric constants -> 'C' placeholder, commutative operands
    AND commutative-function args sorted, whitespace irrelevant. clip(x,-3,3) and
    clip(x,-2.5,2.5) COLLIDE by design — the near-clone family a primed prompt manufactures
    is exactly what string keys miss. Falls back to the stripped string if the formula does
    not parse (it will be rejected by safe_feature anyway; the key only has to be stable)."""
    import ast
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError:
        return "RAW:" + re.sub(r"\s+", "", formula) + f"|h={horizon}"

    def canon(n):
        if isinstance(n, ast.Expression):
            return canon(n.body)
        if isinstance(n, ast.Constant):
            return "C"
        if isinstance(n, ast.Name):
            return n.id
        if isinstance(n, ast.BinOp):
            op = type(n.op).__name__
            l, r = canon(n.left), canon(n.right)
            if op in ("Add", "Mult"):                      # commutative: order-free
                l, r = sorted((l, r))
            return f"({l} {op} {r})"
        if isinstance(n, ast.UnaryOp):
            return f"({type(n.op).__name__} {canon(n.operand)})"
        if isinstance(n, ast.Call):
            fn = getattr(n.func, "id", "?")
            args = [canon(a) for a in n.args]
            if fn in _COMMUTATIVE_FUNCS:                    # minimum/maximum: arg order irrelevant
                args = sorted(args)
            return f"{fn}({','.join(args)})"
        return type(n).__name__
    return canon(tree) + f"|h={horizon}"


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


def _gate_and_score(rec, sn, test, base_feats, base_means, target, seeds, seen, capital=DEFAULT_CAPITAL):
    """Gate one proposal (safety+PIT+novelty) then, if it survives, add it to the gbt,
    retrain, and record the seed-banded dSharpe. Mutates+returns rec."""
    name, formula = rec["name"], rec["formula"]
    try:
        fn, sources, viol = safe_feature(formula, target.input_names(), target.outcome_names())
    except Exception as e:
        rec.update(verdict="rejected-unsafe", detail=str(e)); return rec
    if viol:
        rec.update(verdict="rejected-leakage", detail="; ".join(viol)); return rec
    try:
        h = int(rec.get("horizon", 1))
    except (TypeError, ValueError):
        # a schema-compliant reply may still send "5 periods" or 2.5 — reject, don't crash
        rec.update(verdict="rejected-bad-horizon", detail=f"horizon {rec.get('horizon')!r} not an integer")
        return rec
    rec["horizon"] = h                                   # normalize so downstream int()s are safe
    lo, hi = target.horizon_range or (1, 1)
    if not (lo <= h <= hi):
        rec.update(verdict="rejected-bad-horizon", detail=f"horizon {h} outside [{lo},{hi}]"); return rec
    key = canonical_key(formula, h)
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
        gate=False, budget=8, target_name="opening_scalp", mode="blind") -> dict:
    """proposals_in: score a frozen pre-registered list (session-subagent proposer).
    mode='blind' (default): the LLM proposer sees prior FORMULAS only — outcomes never
    enter generation. mode='adaptive': outcomes visible; the disclosure ledger then counts
    the whole adaptive path (its length is the honest N for any DSR downstream)."""
    if gate and proposals_in is None:
        raise SystemExit(
            "sealed gate refuses a live proposer loop: --gate requires --proposals "
            "(a frozen, pre-registered finals list). The GATE window is never inside "
            "a feedback cycle.")
    if gate and len(proposals_in) > budget:
        raise SystemExit(f"sealed gate: {len(proposals_in)} finals exceeds the {budget}/round budget")
    target = get_target(target_name)
    prov = None if proposals_in is not None else _provider(model, backend)
    sn, test, base_feats = _load(start, end, gate_mode=gate)
    trace = []; t0 = time.monotonic()
    base_band = _harvest_sharpes(sn, test, base_feats, seeds, capital=capital)
    base_mean = float(np.mean(base_band))
    base_means = {1: base_mean}
    trace.append({"step": f"baseline net_sharpe {base_mean:.3f} +/-{np.std(base_band):.3f}", "secs": round(time.monotonic()-t0, 1)})

    proposals = []; history = []; seen = set(); disclosure = []
    if proposals_in is not None:
        for i, idea in enumerate(proposals_in):
            t0 = time.monotonic()
            rec = {"round": i + 1, "name": idea.get("name", f"feat_{i}"), "formula": idea.get("formula", ""),
                   "mechanism": idea.get("mechanism", ""), "rationale": idea.get("rationale", ""),
                   "expected_effect": idea.get("expected_effect", ""), "horizon": idea.get("horizon", 1)}
            _gate_and_score(rec, sn, test, base_feats, base_means, target, seeds, seen, capital=capital)
            proposals.append(rec); history.append({**rec})
            disclosure.append({"round": rec["round"], "name": rec["name"], "formula": rec["formula"],
                               "history_hash": history_hash([]), "verdict": rec["verdict"],
                               "dSharpe": rec.get("dSharpe")})
            trace.append({"step": f"proposal {i+1} {rec['name']}: {rec['verdict']}"
                          + (f" dSharpe={rec['dSharpe']:+.3f}" if 'dSharpe' in rec else ""),
                          "secs": round(time.monotonic()-t0, 1)})
    else:
      for r in range(rounds):
        t0 = time.monotonic()
        shown = list(history)                      # what the proposer sees THIS round
        try:
            reply = _llm(render_system_prompt(target),
                         render_user_prompt(shown, mode=mode,
                                            outcomes=shown if mode == "adaptive" else None),
                         prov)
        except Exception as e:
            proposals.append({"round": r + 1, "verdict": "llm-error", "detail": str(e)[:200]})
            trace.append({"step": f"round {r+1}: LLM error ({type(e).__name__})", "secs": round(time.monotonic()-t0, 1)})
            continue
        idea = _parse(reply)
        if idea is None:
            proposals.append({"round": r + 1, "verdict": "unparseable", "raw": reply[:300]}); continue
        rec = {"round": r + 1, "name": idea["name"], "formula": idea["formula"], "mechanism": idea["mechanism"],
               "rationale": idea["rationale"], "expected_effect": idea["expected_effect"],
               "horizon": idea.get("horizon", 1)}
        _gate_and_score(rec, sn, test, base_feats, base_means, target, seeds, seen, capital=capital)
        proposals.append(rec); history.append({**rec})
        disclosure.append({"round": r + 1, "name": rec["name"], "formula": rec["formula"],
                           "history_hash": history_hash(shown), "verdict": rec["verdict"],
                           "dSharpe": rec.get("dSharpe")})
        trace.append({"step": f"round {r+1} {rec['name']}: {rec['verdict']}"
                      + (f" dSharpe={rec['dSharpe']:+.3f}" if 'dSharpe' in rec else ""),
                      "secs": round(time.monotonic()-t0, 1)})

    selected = [p["name"] for p in proposals if p.get("selected")]
    # combined equity curve = baseline horizon (h=1) selected features only; a feature
    # selected at another horizon can't coherently join an h=1 book (reported per-feature)
    sn3 = sn.copy(); ok = []
    for p in proposals:
        if p.get("selected") and int(p.get("horizon", 1)) == 1:
            fn, _, _ = safe_feature(p["formula"], target.input_names(), target.outcome_names())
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
                   "window_mode": ("SEALED GATE: train=DEV, test=GATE, vault excluded" if gate else "internal 70/30"),
                   "note": "proposer pre-registers mechanism+formula; gate+scored on the REAL gbt; no maximand",
                   "target": target_name,
                   "mode": ("pre-registered" if proposals_in is not None else mode)},
        "baseline": {"sharpe_mean": round(base_mean, 4), "sharpe_band": round(float(np.std(base_band)), 4),
                     "seeds": [round(x, 4) for x in base_band]},
        "proposals": proposals,
        "selected": selected,
        "combined": {"sharpe_mean": round(float(np.mean(comb)), 4), "sharpe_band": round(float(np.std(comb)), 4)},
        "baseline_equity": {"dates": b_dates, "cum": b_cum},
        "combined_equity": {"dates": c_dates, "cum": c_cum},
        "disclosure": disclosure,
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
    p.add_argument("--target", default="opening_scalp")
    p.add_argument("--mode", default="blind", choices=["blind", "adaptive"])
    a = p.parse_args(argv)
    pin = json.loads(Path(a.proposals).read_text(encoding="utf-8")) if a.proposals else None
    res = run(rounds=a.rounds, seeds=tuple(int(x) for x in a.seeds.split(",")), model=a.model, backend=a.backend, proposals_in=pin, capital=a.capital, gate=a.gate, budget=a.budget, target_name=a.target, mode=a.mode)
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

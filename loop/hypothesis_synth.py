#!/usr/bin/env python3
"""Hypothesis synthesis — the memory layer that makes the research loop COMPOUND.

Deterministically digests every prior run in _runs/ into one compact corpus of
verdicts-and-lessons (what was SELECTED, what was REJECTED with its numbers, the standing
validated NEGATIVES, and the PnL-decomposition facts). A synthesizer subagent then turns
that brief into a pre-registered hypothesis sheet for the next round — so the system learns
from its own history instead of re-deriving it. This module is pure file-read, no LLM.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

_RUNS = Path(__file__).resolve().parent / "_runs"


def _selkey(p):
    """Extract a compact record from a proposal dict across the run-schema variants."""
    name = p.get("name", "?")
    for k in ("gate_d_oos_r2", "dSharpe", "gate_dSharpe", "dev_dSharpe"):
        if k in p and isinstance(p[k], (int, float)):
            metric = f"{k}={p[k]:+.4f}"
            break
    else:
        metric = p.get("verdict", "?")
    extra = []
    for k in ("gate_dm_p", "gate_ic", "behav_corr_vs_base", "gate_behav_corr_vs_base", "cand_band"):
        if k in p and isinstance(p[k], (int, float)):
            extra.append(f"{k}={p[k]:.3f}")
    return {"name": name, "formula": p.get("formula") or p.get("label") or json.dumps(p.get("recipe", "")),
            "verdict": p.get("verdict", "?"), "selected": bool(p.get("selected")),
            "metric": metric, "extra": " ".join(extra)}


_FAMILY = {
    "run_propose": "feature (formula into gbt, scored dSharpe)",
    "run_modelpropose": "model-config / model-class (scored strategy Sharpe — SUPERSEDED as a category error)",
    "run_predpropose": "model-structure (scored predictive accuracy OOS R2/DM — the correct model objective)",
    "run_vaultcert": "VAULT one-shot economic certification",
}


def digest_runs(runs_dir: Path = _RUNS) -> dict:
    corpus = {"families": {}, "validated_negatives": [], "pnl_decomposition": [], "runs_seen": []}
    for f in sorted(runs_dir.glob("run_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        fam = next((v for k, v in _FAMILY.items() if f.name.startswith(k)), f.stem)
        corpus["runs_seen"].append(f.name)
        rec = corpus["families"].setdefault(fam, {"selected": [], "rejected": []})
        if "proposals" in d:
            extra_tokens = ""
            if isinstance(d.get("disclosure"), list) and d["disclosure"]:
                extra_tokens += f" n_trials={len(d['disclosure'])}"
                m = (d.get("config") or {}).get("mode")
                if m:
                    extra_tokens += f" mode={m}"
            for p in d["proposals"]:
                r = _selkey(p)
                entry = {"run": f.name, **r}
                if extra_tokens:
                    entry["extra"] = (entry.get("extra", "") + extra_tokens).strip()
                (rec["selected"] if r["selected"] else rec["rejected"]).append(entry)
        if "joint" in d:  # vaultcert
            j = d["joint"]
            rec["selected"].append({"run": f.name, "name": "JOINT 7-feature set",
                                    "verdict": "CERTIFIED" if j.get("certified") else "not-certified",
                                    "metric": f"vault dSharpe={j.get('dSharpe'):+.3f}", "extra": "", "formula": ""})
    # standing validated negatives (curated from the design docs — the most valuable memory)
    corpus["validated_negatives"] = [
        "ticker selection (concentration AND cull-losers) fails OOS — the edge is broad/diversified, not concentrated (COST_ANALYSIS.md)",
        "horizon>1 continuation fails vs same-h baselines (every h>1 feature + h>1 model config)",
        "feature-tilt vs a proxy book was the wrong instrument (superseded by spec-add)",
        "rankday-gates of noisy micro quantities (rankday(pm_range), rank spreads) are dev-fragile (both round-5 gate failures)",
        "MODEL SELECTION BY STRATEGY SHARPE is a category error (conflates model+harvest+sizing+one-path luck) — use predictive accuracy",
        "model-CLASS diversity (rf/extratrees/mlp/knn, ensembles) gives NO OOS edge — gbt is at the frontier; mlp -8.76/corr-0.006 = edge is local/threshold not smooth-global",
        "shrinkage helps the OVER-confident direction leg (_mu, mz 0.22) but HURTS the calibrated excursion leg (_up, mz~1.0)",
        "model-structure boosters (gbt+rf residual) on the excursion leg INVERT to significantly negative at the gate (DEV tail overfit)",
    ]
    corpus["pnl_decomposition"] = [
        "the edge is NOT price prediction (direction IC 0.064, return R2 negative)",
        "Grinold: 52.2% direction accuracy x ~40 trades/day breadth = the Sharpe (weak sign edge x breadth)",
        "convex harvest: TP-hit trades (30%) earn +97bps, misses -26bps — execution asymmetry, not forecasting",
        "counterfactual ladder: random-side+TP +1.9bps < real-side+hold +5.9bps < real-side+TP-harvest +11.2bps (synergy +3.5)",
        "confidence |pmu| sorts trade VALUE: top quintile +23bps vs bottom +5bps, while direction accuracy stays flat ~52%",
        "harvesteval measured: conf-sizing lifts E[harvest] 9.76->15.67 bps (+60%) but cuts daily Sharpe 9.2->7.9 (breadth tradeoff)",
    ]
    return corpus


def render_corpus(corpus: dict) -> str:
    L = ["# Research corpus digest — what prior rounds established (for the next hypothesis round)\n",
         f"_{len(corpus['runs_seen'])} runs digested: {', '.join(corpus['runs_seen'])}_\n",
         "## PnL decomposition — WHERE THE MONEY ACTUALLY COMES FROM (the objective the loop must optimize)"]
    for x in corpus["pnl_decomposition"]:
        L.append(f"- {x}")
    L.append("\n## VALIDATED NEGATIVES — do NOT re-propose these (they are proven dead ends)")
    for x in corpus["validated_negatives"]:
        L.append(f"- {x}")
    L.append("\n## Per-family verdicts (SELECTED = survived its gate; REJECTED = measured, did not)")
    for fam, rec in corpus["families"].items():
        L.append(f"\n### {fam}")
        if rec["selected"]:
            L.append("  SELECTED:")
            for s in rec["selected"][:12]:
                L.append(f"    + {s['name']}: {s['metric']} {s.get('extra','')}  [{s['run']}]  {s.get('formula','')[:80]}")
        if rec["rejected"]:
            L.append("  REJECTED (informative failures):")
            for s in rec["rejected"][:12]:
                L.append(f"    - {s['name']}: {s['metric']} {s.get('extra','')}  [{s['run']}]  {s.get('formula','')[:80]}")
    return "\n".join(L)


def render_bounded(runs_dir: Path = _RUNS) -> str:
    """The context-bounded brief: LEDGER entries (generalizer-gated, char-capped) for every
    run that has one, plus the standing negatives/decomposition. Raw run jsons are only
    digested for runs NOT yet in the ledger (so the brief stays flat as rounds accumulate)."""
    from ledger import load_ledger, render_ledger, LEDGER
    entries = load_ledger(LEDGER if runs_dir == _RUNS else runs_dir / "LEDGER.jsonl")
    covered = {e["run"] for e in entries}
    corpus = digest_runs(runs_dir)
    L = []
    if entries:
        L.append(render_ledger(entries))
    missing = [r for r in corpus["runs_seen"] if r not in covered]
    if missing:
        slim = {k: v for k, v in corpus.items()}
        slim["runs_seen"] = missing
        slim["families"] = {f: {"selected": [s for s in rec["selected"] if s["run"] in missing],
                                "rejected": [s for s in rec["rejected"] if s["run"] in missing]}
                            for f, rec in corpus["families"].items()}
        slim["families"] = {f: r for f, r in slim["families"].items() if r["selected"] or r["rejected"]}
        L.append("\n\n# Runs NOT yet ledgered (raw digest — generalize these next)\n")
        L.append(render_corpus(slim))
    else:
        L.append("\n\n## Standing negatives + PnL decomposition (from the digest)\n")
        L += [f"- {x}" for x in corpus["validated_negatives"]]
        L.append("")
        L += [f"- {x}" for x in corpus["pnl_decomposition"]]
    return "\n".join(L)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="hypothesis_synth")
    sub = p.add_subparsers(dest="command", required=True)
    dg = sub.add_parser("digest")
    dg.add_argument("--runs", default=str(_RUNS))
    dg.add_argument("--out", default=str(_RUNS / "_corpus_digest.json"))
    dg.add_argument("--bounded", action="store_true",
                    help="prefer the generalizer-gated LEDGER (flat-size brief); raw digest only for unledgered runs")
    a = p.parse_args(argv)
    if a.bounded:
        print(render_bounded(Path(a.runs)))
        return 0
    corpus = digest_runs(Path(a.runs))
    Path(a.out).write_text(json.dumps(corpus, indent=2), encoding="utf-8")
    print(render_corpus(corpus))
    print(f"\n[wrote corpus to {a.out}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

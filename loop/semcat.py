"""Semantic PRE-CLASSIFIER for the novelty pass.

Measured motivation (embbench.py + reference_osq_semantic_distance_quality): text-cosine confuses
VOCABULARY with MEANING — EVERY embedder scores opposite-bet / shared-jargon pairs (revert vs
trend on volume-clock buckets = 0.90) HIGHER than same-meaning / different-words pairs, and bigger
models are worse. The fix is not a better encoder but a PARTITION: classify each proposal into a
concept category, compare it ONLY within its own partition — where cosine actually tracks behavior
(~0.61 within-family vs ~0.07 global). Pure keyword logic, deterministic; an LLM fallback slot
exists but is off by default (the direction/type keywords ARE the discriminating features).
"""
from __future__ import annotations
import re

DIRECTIONS = ("revert", "trend", "carry", "neutral")
OBJECT_TYPES = ("strategy", "feature", "transformation", "model", "execution", "validation", "universe")

# --- direction cues (the load-bearing axis: revert vs trend must never share a partition) ---
_REVERT = ["revert", "reversion", "reversal", "mean-revert", "mean revert", "fade", "faded", "fading",
           "contrarian", "oversold", "overbought", "overshoot", "snap back", "snap-back", "bounce",
           "buy the dip", "dip", "against the", "counter-trend", "pull back", "pullback", "dislocation"]
_TREND = ["trend", "trending", "trend-follow", "trend follow", "momentum", "breakout", "break out",
          "continuation", "continue", "continued", "follow the", "ride the", "with the", "accelerat",
          "drift", "expecting momentum", "expecting continued", "keeps falling", "keep falling"]
_CARRY = ["carry", "premium", "roll ", "rollover", "harvest the spread", "term premium"]

# --- object-type cues ---
_OBJ = {
    "validation": ["validation", "placebo", "backtest gate", "walk-forward", "out-of-sample", "holdout",
                   "vault", "adversarial", "verify", "verification", "significance", "t-stat"],
    "execution": ["execution", "limit order", "marketable", "take-profit", "take profit", "fill",
                  "slippage", "spread", "maker", "taker", "participation", "grid", "sizing", "queue"],
    "model": ["gbt", "model recipe", "learner", "stack", "ridge", "regression", "gradient boost",
              "neural", "ensemble model", "predict", "gu-kelly", "shrinkage", "recipe"],
    "transformation": ["transformation", "transform", "rank of", "z-score of", "cross-sectional rank",
                       "rankday", "zday", "normalize", "standardize", "winsor", "clip", "residualize"],
    "universe": ["universe", "ticker selection", "name selection", "etf member", "market cap", "tier",
                 "liquidity filter", "sector", "sub-sector", "screen"],
    "strategy": ["strategy", "book", "market-neutral", "long-short", "long/short", "spread", "portfolio",
                 "trade the", "entry", "position", "alpha"],
    "feature": ["feature", "signal", "factor", "predictor", "z-score", "indicator", "column"],
}

# --- horizon / operand (display tags; not part of the partition key to keep cells populated) ---
_HORIZON = [("intraday-bucket", ["bucket", "intraday", "minute", "5-minute", "volume-clock", "open window"]),
            ("multi-day", ["5-day", "5 day", "multi-day", "20-day", "60-day", "weekly", "swing"]),
            ("daily", ["daily", "day", "close-to-close", "overnight"])]
_OPERAND = [("residual", ["residual", "idiosyncratic", "resid"]),
            ("cross-sectional-rank", ["cross-sectional", "relative", "rank", "peer", "loser", "winner"]),
            ("volume", ["volume", "participation", "turnover", "flow"]),
            ("volatility", ["volatility", "vol ", "atr", "variance", "stdev", "dispersion"]),
            ("raw-price", ["price", "close", "return", "gap", "drawdown"])]


def _score(text_l, cues):
    return sum(1 for c in cues if c in text_l)


def _pick(text_l, table, default):
    best, bn = default, 0
    for label, cues in table:
        n = _score(text_l, cues)
        if n > bn:
            best, bn = label, n
    return best


def classify(text: str) -> dict:
    """Deterministic keyword classification. Direction is decided by which cue-family scores higher
    (revert vs trend vs carry); ties / no cues -> neutral. object_type by max keyword hits."""
    t = " " + re.sub(r"\s+", " ", (text or "").lower()) + " "
    dscore = {"revert": _score(t, _REVERT), "trend": _score(t, _TREND), "carry": _score(t, _CARRY)}
    top = max(dscore, key=dscore.get)
    direction = top if dscore[top] > 0 and list(dscore.values()).count(dscore[top]) == 1 else "neutral"
    # object type: max hits across families; feature is the fallback (most docs are signals)
    obj, on = "feature", 0
    for label in OBJECT_TYPES:
        n = _score(t, _OBJ.get(label, []))
        if n > on:
            obj, on = label, n
    horizon = _pick(t, _HORIZON, "unknown")
    operand = _pick(t, _OPERAND, "unknown")
    return {"object_type": obj, "direction": direction, "horizon": horizon,
            "operand": operand, "tags": f"{obj}/{direction}/{horizon}/{operand}"}


def partition_key(cat: dict) -> str:
    """The HARD partition: object_type x direction. Deliberately excludes horizon/operand so cells
    stay populated (those two axes carry little separation and would create singletons)."""
    return f"{cat['object_type']}|{cat['direction']}"


def comparable(a: dict, b: dict) -> bool:
    """Two ideas are cosine-comparable ONLY within the same object_type AND a compatible direction
    (identical, or one side is neutral = soft membership). Opposite directions (revert vs trend)
    are NEVER comparable — that is the measured failure-mode-2 fix, by construction."""
    if a["object_type"] != b["object_type"]:
        return False
    da, db = a["direction"], b["direction"]
    return da == db or da == "neutral" or db == "neutral"

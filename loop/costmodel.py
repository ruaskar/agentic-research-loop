"""Capital-based commission cost model for the opening_scalp harvest.

Real books size by CAPITAL per order, not a fixed share count. At capital C and price p:
  shares       = floor(C / p)            (0 if p > C -> UNAFFORDABLE, dropped)
  commission   = max(shares * per_share, min_order)   ($ per order)
  RT drag      = 2 * commission / (shares * p)         (round-trip, return terms)

At our size the min_order ($0.35/order) floor BINDS (shares < min_order/per_share = 100),
and the drag is then ~= 2*min_order / C bps — ticker-invariant (the floor taxes every
affordable name the same). So the lever is CAPITAL, not ticker selection. This module is the
one place that math lives; specadd/propose subtract `rt_drag` from the GROSS harvest returns.
"""
from __future__ import annotations

import numpy as np

DEFAULT_CAPITAL = 5000.0     # $/order — near-full edge (~+7.9 Sharpe) at a modest account size
PER_SHARE = 0.0035           # IBKR-style per-share commission
MIN_ORDER = 0.35             # per-order commission floor (the binding term at our size)


def rt_drag_and_feasible(price, capital=DEFAULT_CAPITAL, per_share=PER_SHARE, min_order=MIN_ORDER):
    """Return (rt_drag, feasible) arrays for a price vector.

    rt_drag[i] = round-trip commission as a fraction of notional for name i at `capital`.
    feasible[i] = False when price > capital (can't buy even 1 share) -> caller drops it.
    Unaffordable rows get rt_drag = inf (so any accidental inclusion is obviously wrong).
    """
    p = np.asarray(price, float)
    shares = np.floor(capital / p)
    feasible = shares >= 1
    safe = np.where(feasible, shares, 1.0)                 # avoid div0 on infeasible rows
    commission = np.maximum(safe * per_share, min_order)   # $ per order
    drag = 2.0 * commission / (safe * p)                   # round-trip, return terms
    drag = np.where(feasible, drag, np.inf)
    return drag, feasible


def net_of_cost(gross, price, capital=DEFAULT_CAPITAL, per_share=PER_SHARE, min_order=MIN_ORDER):
    """gross per-trade returns -> net after the capital-based RT commission. Infeasible
    (price>capital) rows become NaN so downstream finite-masks drop them."""
    drag, feasible = rt_drag_and_feasible(price, capital, per_share, min_order)
    net = np.asarray(gross, float) - drag
    return np.where(feasible, net, np.nan)

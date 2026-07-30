"""ResearchTarget — the machine contract a strategy hands the proposer loop.

WHY: propose.py's _SYS hand-transcribed the column universe, forbidden list, grammar and
reply schema into prose. Five copies of one contract (prompt columns / prompt grammar /
prompt schema / _ALLOWED / check_pit grandfathers) drifted independently; the LLM could
only see the stalest one. This module is the ONE source: the prompt is rendered FROM it
(promptrender.py), the safety gate reads it (exprc via propose), and the scorer's reply
schema IS it. A new strategy = register a new target; zero prompt authoring.

Self-test: python loop/target.py
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ColumnSpec:
    """One column of the target's PIT dictionary.
    role: 'input' = proposable (known before the decision time);
          'outcome' = realized/forward — FORBIDDEN in formulas and named as such."""
    name: str
    description: str
    role: str = "input"

    def __post_init__(self):
        if self.role not in ("input", "outcome"):
            raise ValueError(f"role {self.role!r} must be input|outcome")


@dataclass(frozen=True)
class ResearchTarget:
    """Everything the proposer loop needs to know about ONE strategy/instrument."""
    name: str
    framing: str                                # strategy context prose (the ONLY free text)
    columns: tuple[ColumnSpec, ...]
    output_schema: dict[str, str]               # reply-JSON key -> meaning (rendered verbatim)
    horizon_range: tuple[int, int] | None = None

    def __post_init__(self):
        if self.horizon_range is not None and "horizon" not in self.output_schema:
            raise ValueError("horizon_range set but 'horizon' missing from output_schema")
        names = [c.name for c in self.columns]
        if len(names) != len(set(names)):
            raise ValueError("duplicate column names in target")

    def input_names(self) -> list[str]:
        return [c.name for c in self.columns if c.role == "input"]

    def outcome_names(self) -> list[str]:
        return [c.name for c in self.columns if c.role == "outcome"]


_REGISTRY: dict[str, ResearchTarget] = {}


def register_target(t: ResearchTarget) -> ResearchTarget:
    if t.name in _REGISTRY:
        raise ValueError(f"target {t.name!r} already registered")
    _REGISTRY[t.name] = t
    return t


def get_target(name: str) -> ResearchTarget:
    if name not in _REGISTRY:
        raise KeyError(f"unknown target {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


# ---------------------------------------------------------------------------
# opening_scalp — the first registered target. This is the SINGLE transcription
# of the contract that _SYS/_ALLOWED/check_pit used to hand-copy.
# ---------------------------------------------------------------------------
OPENING_SCALP = register_target(ResearchTarget(
    name="opening_scalp",
    framing=(
        "The strategy 'opening_scalp' enters at the 09:30 open, uses a gradient-boosted-tree "
        "model to predict direction + favorable excursion from PRE-OPEN features, and harvests "
        "the excursion with a take-profit. You propose a NEW input FEATURE for that model: a "
        "point-in-time formula over pre-open columns only (known by 09:29)."
    ),
    columns=(
        ColumnSpec("gap_hat",    "overnight gap"),
        ColumnSpec("rho_5",      "premarket drift, last 5 minutes"),
        ColumnSpec("rho_15",     "premarket drift, last 15 minutes"),
        ColumnSpec("rho_30",     "premarket drift, last 30 minutes"),
        ColumnSpec("sigma_pm",   "premarket realized vol"),
        ColumnSpec("vol_pm_z",   "premarket volume z-score"),
        ColumnSpec("pm_range",   "premarket high-low range"),
        ColumnSpec("pm_pos",     "where price sits in the premarket range"),
        ColumnSpec("pm_vwap_dev","deviation from premarket vwap"),
        ColumnSpec("pm_sess_ret","premarket session return"),
        ColumnSpec("spy_gap",    "SPY index gap"),
        ColumnSpec("qqq_gap",    "QQQ index gap"),
        ColumnSpec("spy_rho15",  "SPY premarket drift, 15 minutes"),
        ColumnSpec("resid_gap",  "gap minus SPY (idiosyncratic gap)"),
        ColumnSpec("drift",      "realized post-open drift — the outcome", role="outcome"),
        ColumnSpec("P1",         "realized next-period price — the outcome", role="outcome"),
        ColumnSpec("px_0",       "open price — outcome-adjacent, forbidden", role="outcome"),
        ColumnSpec("px_1",       "next price — the outcome", role="outcome"),
    ),
    output_schema={
        "name": "short_snake_case",
        "mechanism": "one sentence: the economic mechanism",
        "rationale": "why it should help the model predict direction/excursion",
        "expected_effect": "what you expect to happen",
        "formula": "the expression string",
        "horizon": "integer holding horizon in periods (optional, default 1)",
    },
    horizon_range=(1, 30),
))


def _selftest() -> int:
    t = get_target("opening_scalp")
    assert len(t.input_names()) == 14 and len(t.outcome_names()) == 4
    assert t.input_names()[0] == "gap_hat"
    # role validation
    try:
        ColumnSpec("x", "d", role="banana"); raise AssertionError("bad role must raise")
    except ValueError:
        pass
    # horizon/schema coherence validation
    try:
        ResearchTarget("t", "f", (ColumnSpec("a", "d"),), {"name": "n", "formula": "f"},
                       horizon_range=(1, 5))
        raise AssertionError("horizon without schema key must raise")
    except ValueError:
        pass
    # duplicate-column validation
    try:
        ResearchTarget("t", "f", (ColumnSpec("a", "d"), ColumnSpec("a", "d2")),
                       {"name": "n", "formula": "f"})
        raise AssertionError("duplicate column names must raise")
    except ValueError:
        pass
    print("target selftest: ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())

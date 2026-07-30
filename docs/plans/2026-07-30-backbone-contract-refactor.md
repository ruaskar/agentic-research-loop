# Backbone Contract Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `agentic-research-loop` the strategy-agnostic backbone its README claims, by (1) rendering the proposer prompt from machine contracts instead of hand-written prose, (2) making cross-round generation BLIND to outcomes (novelty channel only), and (3) hard-sealing the GATE window against any feedback loop — with a multiplicity disclosure ledger as the only outcome-accounting path.

**Architecture:** A new `ResearchTarget` protocol (dataclass-based, self-contained in this repo) carries everything the loop needs from a strategy: column contract (PIT dictionary), grammar hook, scoring instrument, and framing prose. A new `promptrender.py` renders the proposer system prompt FROM the target at run time — the prompt is a view, never a source. `propose.py` shrinks to orchestration: render → collect → AST-canonical dedup → gate → score → disclose. History flows to generation as formulas-only (tried-set); outcomes flow only to the disclosure ledger, which is the DSR-N input. The existing opening_scalp path becomes the first registered target, proving the seam with zero behavior change on the scoring side.

**Tech Stack:** Python 3.11+, stdlib `ast`/`dataclasses`/`json`, numpy/pandas. No new dependencies.

## Global Constraints

- **The prompt is a RENDER, never a source.** No column name, function name, forbidden-column name, or output-schema key may appear as a hand-written literal in any prompt string OR any agent-facing tool schema. Every such token must be computed from the target's contract or exprc's exported grammar.

  **Measured hand-copy inventory (grep-verified 2026-07-30) — NINE copies of one contract across two files, all die:**

  | # | copy | location |
  |---|---|---|
  | 1 | prompt column list + descriptions | `propose.py:58-61` (`_SYS`) |
  | 2 | prompt grammar | `propose.py:62-64` (`_SYS`) |
  | 3 | prompt reply schema | `propose.py:65-67` (`_SYS`) |
  | 4 | `_ALLOWED` column list | `propose.py:160-161` |
  | 5 | `check_pit` grandfather list | `exprc.py:168-169` |
  | 6 | `_ALLOWED` column list (**second copy**) | `devtools.py:32-33` |
  | 7 | tool-schema description dict (**descriptions re-typed**) | `devtools.py:78-83` |
  | 8 | tool-schema grammar line | `devtools.py:86` |
  | 9 | tool-schema FORBIDDEN line | `devtools.py:87` |

  Copies 6–9 are `devtools.tool_schema()` — a **second agent-facing prompt** of the same contract, for the tool-using (DEV-sandbox) agent. Same disease, second surface; the original analysis undercounted it.
- **Blind by default.** The proposer's user prompt in `mode="blind"` contains ONLY: name + formula + mechanism of prior tried proposals. NO verdicts, NO dSharpe, NO baseline number, NO "learn from what worked" instruction. `mode="adaptive"` is explicit opt-in and REQUIRES the disclosure ledger.
- **GATE never inside a loop.** `--gate` without `--proposals` raises `SystemExit` before any data is loaded. The finals budget is enforced at `run()` entry for every path that can reach gate scoring.
- **Every trial is disclosed.** Every proposal that reaches scoring appends one disclosure record `{round, name, formula, history_hash, verdict, dSharpe}`. `len(disclosure)` is the honest N for any downstream DSR.
- **No behavior change to scoring math.** `_harvest_sharpes`, `_load`, seed-banding, per-horizon baselines, cost model are untouched. Only prompt assembly, dedup, history channel, gate guard, and module boundaries change.
- **Self-test before any real number**: every new/modified module has `python loop/<mod>.py` self-test that exits nonzero on failure; no module emits numbers until its self-test passes (repo invariant).
- **Windows bash**: run with `PYTHONUTF8=1`; forward slashes.
- **The scored-run JSON schema keys consumed downstream (`proposals[].name/verdict/selected/dSharpe`, `baseline.sharpe_mean`, `selected`, `combined`) must remain present** — `ledger.machine_metrics` and `hypothesis_synth._selkey` read them. New keys (`disclosure`, `config.mode`) are additive.
- Commits: conventional style, one per task, no pushes to main without user ask.

## Non-goals (explicitly out of scope)

- Porting novelty-foundation's full `StrategySkeleton` registry / `FieldSpec` schema (this repo gets a minimal self-contained protocol; the external repo can adapt to it later).
- Extending exprc's grammar (rolling/lag ops). The renderer makes any future extension propagate automatically; adding ops is a separate task.
- Touching `example/` strategy modules or the 11 ledgered runs (they are the historical record).
- Semantic (embedding) dedup inside propose.py — `novelty_gate` already owns semantic novelty at the loop front; propose owns only exact/AST-canonical dedup of formulas.

## File Structure

```
loop/
  target.py        NEW — ResearchTarget protocol + ColumnSpec + registry + opening_scalp target
  promptrender.py  NEW — render_system_prompt(target), render_user_prompt(tried, mode, outcomes),
                          render_tool_schema(target)  [the devtools surface]
  exprc.py         MOD — export grammar_spec(); check_pit drops the grandfather list;
                          safe_feature(formula, allowed, forbidden) signature change
  propose.py       MOD — orchestration only: uses target+renderer, AST dedup, blind history,
                          gate guard, disclosure ledger
  devtools.py      MOD — tool_schema() becomes render_tool_schema(target); _ALLOWED/_fields/desc die;
                          3 safe_feature call sites migrate to the new signature
  ledger.py        MOD — machine_metrics surfaces n_trials/mode; NEW `selftest` subcommand
  hypothesis_synth.py MOD — per-run digest carries n_trials/mode
  tests/
    test_target.py       NEW
    test_promptrender.py NEW — bidirectional prompt<->exprc contract test (both surfaces)
    test_propose_loop.py NEW — dedup, blindness, gate guard, disclosure (no market data needed)
docs/
  plans/2026-07-30-backbone-contract-refactor.md  (this file)
README.md          MOD — document the render-not-prose invariant + blind/adaptive modes
```

**Test convention (verified):** the repo has no `loop/tests/` and **`exprc.py` has no `__main__` block at all** (`grep -c "__main__" loop/exprc.py` → 0), so Task 2 CREATES exprc's self-test rather than extending one. `ledger.py`'s `__main__` is a `main(argv)` with required subparsers (`metrics|append|render`) and **no selftest path** — Task 5 adds a `selftest` subcommand. Module self-tests (`python loop/x.py`) remain the convention; `loop/tests/` is added for cross-module contract tests that belong to no single module. Zero test deps — plain `python`, no pytest.

**Blast radius (grep-verified, not assumed):** `safe_feature` has **5 call sites in 2 files** — `propose.py:169,253` and `devtools.py:94,107,132`. Changing its signature (Task 2) therefore breaks `devtools.py` too, which is why Task 4b exists. `example/ctaclass.py:165,361` calls `compile_expr` directly with its own `SIG_PRIMS` set — **unaffected** by the `safe_feature`/`check_pit` change (`compile_expr`'s signature is untouched), and out of scope per Non-goals.

---

### Task 1: `loop/target.py` — ResearchTarget protocol + opening_scalp target

**Files:**
- Create: `loop/target.py`
- Create: `loop/tests/__init__.py` (empty)
- Create: `loop/tests/test_target.py`

**Interfaces:**
- Produces: `ColumnSpec` (frozen dataclass: `name, description, role`), `ResearchTarget` (frozen dataclass, fields below), `register_target(t)`, `get_target(name) -> ResearchTarget`, `OPENING_SCALP` (the registered instance).
- `ResearchTarget` fields:
  - `name: str`
  - `framing: str` — 2–4 sentences of strategy context (entry time, model form, prediction objective). The ONLY free prose a target carries.
  - `columns: tuple[ColumnSpec, ...]` — full PIT dictionary; `role ∈ {"input", "outcome"}`. Inputs are proposable; outcomes are forbidden AND named to the LLM as forbidden.
  - `output_schema: dict[str, str]` — reply-JSON key → one-line meaning. MUST include `horizon` if the instrument scores horizons.
  - `horizon_range: tuple[int, int] | None` — e.g. `(1, 30)`; `None` = horizon not a knob.
  - methods: `input_names() -> list[str]`, `outcome_names() -> list[str]`.
- Consumed by: Task 2 (renderer), Task 3 (renderer), Task 4a (propose), Task 4b (devtools).

**Design constraint baked in:** the opening_scalp target's `columns` is the ONE place the column contract lives in this repo. It replaces `_ALLOWED` (propose.py:160), the `_SYS` prose list, the `check_pit` grandfather list, and the forbidden-prose — four of the five hand copies. (The fifth, grammar prose, dies in Task 2 via exprc's export.) The 14 input columns and their descriptions are transcribed ONCE, here, from the current `_SYS` text — after this task that prose is dead.

- [ ] **Step 1: Write the failing test**

```python
# loop/tests/test_target.py
"""Contract tests for target.py. Run: PYTHONUTF8=1 python loop/tests/test_target.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from target import ColumnSpec, ResearchTarget, get_target, register_target

def main() -> int:
    t = get_target("opening_scalp")

    # 1. exactly the 14 known inputs, as a set (order-independent)
    expect_inputs = {"gap_hat", "rho_5", "rho_15", "rho_30", "sigma_pm", "vol_pm_z",
                     "pm_range", "pm_pos", "pm_vwap_dev", "pm_sess_ret", "spy_gap",
                     "qqq_gap", "spy_rho15", "resid_gap"}
    assert set(t.input_names()) == expect_inputs, set(t.input_names()) ^ expect_inputs

    # 2. the outcome columns are present with role=outcome (they feed BOTH the
    #    forbidden-prose render and check_pit — one source)
    assert {"drift", "P1", "px_0", "px_1"} <= set(t.outcome_names())

    # 3. every column has a nonempty description (the render depends on it)
    assert all(c.description.strip() for c in t.columns)

    # 4. output schema includes horizon iff horizon_range is set
    assert t.horizon_range == (1, 30)
    assert "horizon" in t.output_schema
    for k in ("name", "mechanism", "rationale", "expected_effect", "formula"):
        assert k in t.output_schema, k

    # 5. registry: duplicate registration is an error; unknown name is an error
    try:
        register_target(t); raise AssertionError("dup register must raise")
    except ValueError:
        pass
    try:
        get_target("nope"); raise AssertionError("unknown target must raise")
    except KeyError:
        pass

    # 6. frozen: mutating raises
    try:
        t.name = "x"; raise AssertionError("target must be frozen")
    except Exception:
        pass

    print("test_target: ALL PASS")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /c/Users/wfl15/agentic-research-loop && PYTHONUTF8=1 python loop/tests/test_target.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'target'`

- [ ] **Step 3: Write the implementation**

```python
# loop/target.py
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

from dataclasses import dataclass, field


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
    print("target selftest: ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONUTF8=1 python loop/target.py && PYTHONUTF8=1 python loop/tests/test_target.py`
Expected: `target selftest: ALL PASS` then `test_target: ALL PASS`

- [ ] **Step 5: Create empty `loop/tests/__init__.py` and commit**

```bash
touch loop/tests/__init__.py
git add loop/target.py loop/tests/__init__.py loop/tests/test_target.py
git commit -m "feat(loop): ResearchTarget protocol — the ONE machine source of the strategy contract"
```

---

### Task 2: `loop/exprc.py` — export `grammar_spec()`; contract-driven `check_pit`

**Files:**
- Modify: `loop/exprc.py` (add `grammar_spec()`; change `check_pit` signature semantics; extend module self-test)

**Interfaces:**
- Produces: `grammar_spec() -> dict` with keys:
  - `operators: list[str]` — `["+", "-", "*", "/"]` plus unary minus
  - `functions: dict[str, str]` — name → human meaning, derived from `_FUNCS` keys (meanings are a small static map keyed off the same names — a test asserts the key sets are identical, so adding a func without a meaning fails loudly)
  - `xs_functions: dict[str, str]` — same for `_XS_FUNCS`
  - `constants: str` — "numeric constants only"
- Modifies: `check_pit(sources, allowed, forbidden)` — NEW semantics: `allowed` = set of proposable names (from `target.input_names()`), `forbidden` = set of outcome names (from `target.outcome_names()`). The `by_col` FieldSpec probing and the grandfathered hardcoded list (`rho_30, pm_range, ...`) are REMOVED — the target contract is total, so grandfathering is dead weight and hand-copy #5.
- Consumed by: Task 3 (renderer asserts prompt == grammar_spec), Task 4a (propose) and Task 4b (devtools) call safe_feature with target-derived sets.

**Back-compat note (grep-verified):** `safe_feature(formula, by_col, allowed_cols, outcome_cols=...)` is the only consumer of `check_pit`, and `safe_feature` itself has **5 call sites across 2 files**: `propose.py:169,253` and `devtools.py:94,107,132`. We change the signature to `safe_feature(formula, allowed, forbidden)` here and migrate propose.py in Task 4a and devtools.py in Task 4b. Between Task 2 and Task 4b **both** propose.py and devtools.py are broken — acceptable on a branch, and Task 4b's step-4 gate is what restores them. `example/ctaclass.py` uses `compile_expr` directly (unchanged signature) and is unaffected.

- [ ] **Step 1: CREATE exprc's self-test (failing first)**

`loop/exprc.py` has **no `__main__` block today** (verified: `grep -c "__main__" loop/exprc.py` → 0). Append this new block at end of file:

```python
if __name__ == "__main__":
    # --- compile_expr smoke ---
    fn, src = compile_expr("clip(gap_hat/sigma_pm,-3,3)", {"gap_hat", "sigma_pm"})
    assert src == {"gap_hat", "sigma_pm"}
    for bad in ("__import__('os')", "gap_hat.real", "gap_hat[0]", "foo(gap_hat)", "lambda x: x"):
        try:
            compile_expr(bad, {"gap_hat"}); raise AssertionError(f"{bad} must be rejected")
        except ExprError:
            pass
    print("compile_expr safety: PASS")


```python
    # --- grammar_spec contract (Task 2) ---
    gs = grammar_spec()
    assert set(gs["functions"]) == set(_FUNCS), (set(gs["functions"]) ^ set(_FUNCS))
    assert set(gs["xs_functions"]) == set(_XS_FUNCS)
    assert gs["operators"] == ["+", "-", "*", "/", "unary -"]
    assert all(v.strip() for v in gs["functions"].values())
    # --- check_pit new semantics: contract-driven, no grandfathering ---
    assert check_pit({"gap_hat"}, {"gap_hat"}, {"drift"}) == []
    v = check_pit({"drift"}, {"gap_hat"}, {"drift"})
    assert v and "outcome" in v[0]
    v = check_pit({"mystery"}, {"gap_hat"}, {"drift"})
    assert v and "not in" in v[0]
    print("grammar_spec + check_pit contract: PASS")
    raise SystemExit(0)
```

(The `# --- grammar_spec contract ---` and `# --- check_pit new semantics ---` lines above go inside the same new `__main__` block, after the compile_expr smoke.)

- [ ] **Step 2: Run to verify it fails**

Run: `PYTHONUTF8=1 python loop/exprc.py`
Expected: FAIL with `NameError: name 'grammar_spec' is not defined` (the compile_expr smoke passes first, then the grammar block raises)

- [ ] **Step 3: Implement in `loop/exprc.py`**

Add after the `_FUNCS`/`_XS_FUNCS` definitions:

```python
# Human meanings for the whitelisted funcs — keyed off the SAME names as _FUNCS/_XS_FUNCS;
# grammar_spec() asserts the key sets match, so a func added without a meaning fails loudly.
_FUNC_MEANINGS = {
    "abs": "absolute value", "log": "log of abs value (safe at 0)",
    "sqrt": "sqrt of abs value", "sign": "sign (-1/0/+1)",
    "clip": "clip(x, lo, hi)", "minimum": "elementwise min of two args",
    "maximum": "elementwise max of two args",
}
_XS_MEANINGS = {
    "zday": "same-day cross-sectional z-score (PIT-safe: that day's pre-open values only)",
    "rankday": "same-day cross-sectional pct-rank, centered",
}


def grammar_spec() -> dict:
    """The formula grammar as data — the renderer's source of truth. Derived from the
    ACTUAL whitelists, so prompt and enforcement cannot diverge."""
    if set(_FUNC_MEANINGS) != set(_FUNCS):
        raise RuntimeError(f"grammar meanings drifted: {set(_FUNC_MEANINGS) ^ set(_FUNCS)}")
    if set(_XS_MEANINGS) != set(_XS_FUNCS):
        raise RuntimeError(f"xs meanings drifted: {set(_XS_MEANINGS) ^ set(_XS_FUNCS)}")
    return {
        "operators": ["+", "-", "*", "/", "unary -"],
        "functions": dict(_FUNC_MEANINGS),
        "xs_functions": dict(_XS_MEANINGS),
        "constants": "numeric constants only",
    }
```

Replace `check_pit` and `safe_feature`:

```python
def check_pit(sources, allowed, forbidden) -> list[str]:
    """Contract-driven PIT check. allowed/forbidden come from the ResearchTarget —
    the contract is total, so there is no grandfather list. Unknown = reject."""
    allowed, forbidden = set(allowed), set(forbidden)
    viol = []
    for c in sorted(sources):
        if c in forbidden:
            viol.append(f"{c} is a realized outcome column")
        elif c not in allowed:
            viol.append(f"{c} not in the target's input contract")
    return viol


def safe_feature(formula: str, allowed, forbidden):
    """compile + PIT-check against the target contract.
    Returns (fn, sources, violations). violations empty => safe."""
    fn, sources = compile_expr(formula, set(allowed))
    violations = check_pit(sources, allowed, forbidden)
    return fn, sorted(sources), violations
```

(`compile_expr` already rejects unknown names at parse time; `check_pit` re-states outcome/unknown as PIT violations for the record — both layers stay, defense in depth.)

- [ ] **Step 4: Run to verify pass**

Run: `PYTHONUTF8=1 python loop/exprc.py`
Expected: all existing self-test lines + `grammar_spec + check_pit contract: PASS`

- [ ] **Step 5: Commit**

```bash
git add loop/exprc.py
git commit -m "feat(loop): exprc.grammar_spec() export + contract-driven check_pit (kills the grandfather hand-copy)"
```

---

### Task 3: `loop/promptrender.py` — the prompt as a render, with the bidirectional contract test

**Files:**
- Create: `loop/promptrender.py`
- Create: `loop/tests/test_promptrender.py`

**Interfaces:**
- Produces:
  - `render_system_prompt(target: ResearchTarget) -> str` — assembles: framing → input columns (name + description, one per line) → forbidden columns (names + "they are the outcome") → grammar (from `exprc.grammar_spec()`) → horizon clause (iff `horizon_range`) → reply-schema JSON line (keys + meanings from `target.output_schema`, rendered as a JSON template).
  - `render_user_prompt(tried: list[dict], mode: str = "blind", outcomes: list[dict] | None = None) -> str`
    - `mode="blind"`: tried-set only — each line `- {name}: `{formula}` ({mechanism})`. NO verdicts/metrics/baseline. Closing instruction: "Propose a feature with a mechanism DISTINCT from all of the above." First round (empty tried): "Propose your FIRST feature; aim for a mechanism the raw columns and their simple ratios don't already capture."
    - `mode="adaptive"`: blind content PLUS per-item verdict/dSharpe from `outcomes` and the learn-from instruction. Raises `ValueError` if `outcomes is None` (adaptive without accounting data is a bug).
  - `history_hash(tried) -> str` — sha256 (12 hex) of the canonical tried-set JSON; the disclosure ledger stores it so "what did the proposer see" is reconstructable.
  - `render_tool_schema(target, window_note="") -> str` — **the second agent-facing surface** (replaces `devtools.tool_schema()`, hand-copies #6–9). Same contract, tool-agent framing: aligned column table, grammar line, FORBIDDEN line, plus the caller-supplied `window_note` (devtools passes its `f"dev window ends {DEV_END}; you cannot see beyond it (files truncated)."` — window discipline stays devtools' concern, the contract does not).
- Consumes: Task 1 `ResearchTarget`, Task 2 `grammar_spec`.
- Consumed by: Task 4a (propose), Task 4b (devtools).

**The load-bearing test is bidirectional prompt↔enforcement equality, run over BOTH agent-facing surfaces** (system prompt and tool schema — a fix verified on one instance of a surface is not verified on the surface, per `feedback_enumerate_every_instance_of_a_surface`):
1. every input column named in the rendered text compiles through `compile_expr`;
2. every name `compile_expr` would accept appears in the rendered text;
3. every whitelisted function name appears in the rendered text;
4. no forbidden column appears anywhere in the rendered text's ALLOWED section;
5. blind user prompt contains no digit-bearing performance token (regex guard for `dSharpe|Sharpe|baseline|SELECTED|rejected`).

Items 1–4 are written as a helper `_assert_surface(text, t)` and called on `render_system_prompt(t)` AND `render_tool_schema(t)`, so a future third surface costs one line.

- [ ] **Step 1: Write the failing test**

```python
# loop/tests/test_promptrender.py
"""Bidirectional prompt<->enforcement contract. Run: PYTHONUTF8=1 python loop/tests/test_promptrender.py"""
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exprc import compile_expr, grammar_spec, ExprError
from promptrender import (history_hash, render_system_prompt, render_tool_schema,
                          render_user_prompt)
from target import get_target

def _assert_surface(text, t, label):
    """Bidirectional contract check, run on EVERY agent-facing surface."""
    # 1+2. surface inputs == exprc-accepted names, both directions
    for c in t.input_names():
        assert c in text, f"[{label}] input {c} missing"
        fn, src = compile_expr(c, set(t.input_names()))     # accepted by the compiler
        assert src == {c}
    # a name NOT in the contract must be rejected by the compiler (enforcement side)
    try:
        compile_expr("not_a_column", set(t.input_names())); raise AssertionError
    except ExprError:
        pass
    # 3. every grammar function name appears
    gs = grammar_spec()
    for f in list(gs["functions"]) + list(gs["xs_functions"]):
        assert f in text, f"[{label}] grammar fn {f} missing"
    # 4. forbidden names appear ONLY in the forbidden section
    allowed_section = text.split("FORBIDDEN")[0]
    for c in t.outcome_names():
        assert c not in allowed_section, f"[{label}] outcome {c} leaked into allowed section"
        assert c in text, f"[{label}] outcome {c} not named as forbidden"


def main() -> int:
    t = get_target("opening_scalp")
    sysp = render_system_prompt(t)

    # BOTH agent-facing surfaces get the identical contract check
    _assert_surface(sysp, t, "system_prompt")
    _assert_surface(render_tool_schema(t, window_note="dev window ends 2025-07-23"), t, "tool_schema")

    # 5. schema keys all present (incl. horizon, since horizon_range is set) — system prompt only
    for k in t.output_schema:
        assert f'"{k}"' in sysp, f"schema key {k} missing"

    # tool schema carries the caller's window note verbatim and does NOT invent one
    ts = render_tool_schema(t, window_note="WINDOW-SENTINEL")
    assert "WINDOW-SENTINEL" in ts
    assert "2025-07-23" not in render_tool_schema(t), "renderer must not hardcode a window"

    # --- user prompt: blind mode ---
    tried = [{"name": "a", "formula": "gap_hat/sigma_pm", "mechanism": "gap in vol units",
              "verdict": "SELECTED", "dSharpe": 0.31},
             {"name": "b", "formula": "sign(rho_15)", "mechanism": "drift sign",
              "verdict": "measured", "dSharpe": -0.02}]
    up = render_user_prompt(tried, mode="blind")
    assert "gap_hat/sigma_pm" in up and "sign(rho_15)" in up
    assert not re.search(r"dSharpe|Sharpe|baseline|SELECTED|rejected|verdict", up, re.I), \
        "blind prompt leaks outcomes"
    assert "DISTINCT" in up
    # first round
    up0 = render_user_prompt([], mode="blind")
    assert "FIRST" in up0

    # adaptive requires outcomes
    try:
        render_user_prompt(tried, mode="adaptive"); raise AssertionError
    except ValueError:
        pass
    upa = render_user_prompt(tried, mode="adaptive", outcomes=tried)
    assert "dSharpe=+0.310" in upa or "+0.31" in upa

    # history hash: deterministic, order-sensitive content hash
    h1, h2 = history_hash(tried), history_hash(list(tried))
    assert h1 == h2 and len(h1) == 12
    assert history_hash(tried[:1]) != h1

    print("test_promptrender: ALL PASS")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Run to verify it fails**

Run: `PYTHONUTF8=1 python loop/tests/test_promptrender.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'promptrender'`

- [ ] **Step 3: Implement**

```python
# loop/promptrender.py
"""Proposer prompts RENDERED from the machine contract — never hand-written.

The system prompt is a VIEW over (target.columns, exprc.grammar_spec(), target.output_schema).
The user prompt carries history through the NOVELTY channel only in blind mode (formulas +
mechanisms, no outcomes); adaptive mode (outcomes visible) is explicit and requires the
disclosure data so the multiplicity ledger can count the whole adaptive path.

Self-test: python loop/promptrender.py
"""
from __future__ import annotations

import hashlib
import json

from exprc import grammar_spec
from target import ResearchTarget


def render_system_prompt(t: ResearchTarget) -> str:
    gs = grammar_spec()
    cols = "\n".join(f"  {c.name}: {c.description}" for c in t.columns if c.role == "input")
    forb = ", ".join(t.outcome_names())
    funcs = ", ".join(f"{k} ({v})" for k, v in gs["functions"].items())
    xs = ", ".join(f"{k} ({v})" for k, v in gs["xs_functions"].items())
    schema = json.dumps({k: f"<{v}>" for k, v in t.output_schema.items()})
    horizon = ""
    if t.horizon_range:
        lo, hi = t.horizon_range
        horizon = (f"\nYou may set an integer holding horizon between {lo} and {hi} periods "
                   f"(default 1); it is scored against a same-horizon baseline.")
    return (
        f"You are a quant researcher improving a REAL strategy. {t.framing}\n"
        f"You MUST reason about the ECONOMIC MECHANISM first, then give the formula.\n"
        f"Available point-in-time columns:\n{cols}\n"
        f"Formula grammar: arithmetic ({', '.join(gs['operators'])}); functions: {funcs}; "
        f"cross-sectional per-day ops: {xs}; {gs['constants']}. NO other functions.\n"
        f"FORBIDDEN columns (they are the realized outcome): {forb}.{horizon}\n"
        f"Reply ONLY a JSON object exactly of this shape: {schema}"
    )


def render_tool_schema(t: ResearchTarget, window_note: str = "") -> str:
    """The TOOL-AGENT surface (devtools.tool_schema). Same contract, different framing.
    window_note is the CALLER's (devtools owns window discipline; the contract does not)."""
    gs = grammar_spec()
    w = max(len(c) for c in t.input_names())
    lines = ["PIT columns (proposable inputs):"]
    lines += [f"  {c.name:{w}s}  {c.description}" for c in t.columns if c.role == "input"]
    lines.append("grammar: " + " ".join(gs["operators"]) + " "
                 + " ".join(sorted(gs["functions"])) + " "
                 + " ".join(f"{k}(x)" for k in sorted(gs["xs_functions"])))
    lines.append(f"FORBIDDEN inputs: {', '.join(t.outcome_names())} (realized outcome).")
    if window_note:
        lines.append(window_note)
    return "\n".join(lines)


def render_user_prompt(tried: list[dict], mode: str = "blind",
                       outcomes: list[dict] | None = None) -> str:
    if mode not in ("blind", "adaptive"):
        raise ValueError(f"mode {mode!r} must be blind|adaptive")
    if mode == "adaptive" and outcomes is None:
        raise ValueError("adaptive mode requires the outcomes list (disclosure accounting)")
    if not tried:
        return ("Propose your FIRST feature. The model already uses the raw columns and their "
                "simple ratios/interactions; aim for a mechanism those don't already capture.")
    if mode == "blind":
        lines = ["Already-tried features (do NOT repeat these or near-variants of them):"]
        lines += [f"- {h['name']}: `{h['formula']}` ({h.get('mechanism', '')})" for h in tried]
        lines.append("Propose a feature with a mechanism DISTINCT from all of the above.")
        return "\n".join(lines)
    lines = ["Prior proposals and their MEASURED results:"]
    for h in outcomes:
        ds = h.get("dSharpe")
        lines.append(f"- {h['name']}: `{h['formula']}` -> {h.get('verdict', '?')}"
                     + (f" (dSharpe={ds:+.3f})" if isinstance(ds, (int, float)) else ""))
    lines.append("Propose a DIFFERENT feature; learn from what added Sharpe vs what didn't.")
    return "\n".join(lines)


def history_hash(tried: list[dict]) -> str:
    """12-hex content hash of what the proposer was shown — stored per disclosure record."""
    canon = json.dumps([{"name": h.get("name"), "formula": h.get("formula"),
                         "mechanism": h.get("mechanism", "")} for h in tried],
                       sort_keys=True)
    return hashlib.sha256(canon.encode()).hexdigest()[:12]


def _selftest() -> int:
    from target import get_target
    t = get_target("opening_scalp")
    sysp = render_system_prompt(t)
    assert "gap_hat" in sysp and "FORBIDDEN" in sysp and '"formula"' in sysp
    ts = render_tool_schema(t, window_note="W")
    assert "gap_hat" in ts and "FORBIDDEN" in ts and ts.endswith("W")
    assert render_user_prompt([], "blind").startswith("Propose your FIRST")
    print("promptrender selftest: ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
```

- [ ] **Step 4: Run tests**

Run: `PYTHONUTF8=1 python loop/promptrender.py && PYTHONUTF8=1 python loop/tests/test_promptrender.py`
Expected: both `ALL PASS`

- [ ] **Step 5: Commit**

```bash
git add loop/promptrender.py loop/tests/test_promptrender.py
git commit -m "feat(loop): promptrender — proposer prompt as a render of the machine contract, bidirectionally tested"
```

---

### Task 4a: `loop/propose.py` — orchestration: blind history, AST-canonical dedup, gate guard, disclosure ledger

**Files:**
- Modify: `loop/propose.py`
- Create: `loop/tests/test_propose_loop.py`

**Interfaces:**
- Consumes: `get_target`, `render_system_prompt`, `render_user_prompt`, `history_hash`, new `safe_feature(formula, allowed, forbidden)`.
- Produces (changed/added in the run-JSON): `config.mode` (`"blind"|"adaptive"|"pre-registered"`), `disclosure: list[{round, name, formula, history_hash, verdict, dSharpe}]`. All existing keys preserved (Global Constraint).
- New pure function: `canonical_key(formula: str, horizon: int) -> str` — AST-canonical dedup key.

**Sub-changes, each with its own test in `test_propose_loop.py`:**

**(i) Delete `_SYS`, `_user_prompt`, `_ALLOWED`.** Replace with target+renderer. `run()` gains `target_name="opening_scalp"` and `mode="blind"` params; `main()` gains `--target` and `--mode` flags (`choices=["blind","adaptive"]`, default blind).

**(ii) AST-canonical dedup.** Replace `key = re.sub(r"\s+", "", formula) + f"|h={h}"` with:

```python
def canonical_key(formula: str, horizon: int = 1) -> str:
    """AST-canonical dedup key: numeric constants -> 'C' placeholder, commutative operands
    sorted, whitespace irrelevant. clip(x,-3,3) and clip(x,-2.5,2.5) COLLIDE by design —
    the near-clone family a primed prompt manufactures is exactly what string keys miss.
    Falls back to the stripped string if the formula does not parse (it will be rejected
    by safe_feature anyway; the key only has to be stable)."""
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
            return f"{fn}({','.join(canon(a) for a in n.args)})"
        return type(n).__name__
    return canon(tree) + f"|h={horizon}"
```

**(iii) Gate guard at `run()` entry** (before any data load):

```python
    if gate and proposals_in is None:
        raise SystemExit(
            "sealed gate refuses a live proposer loop: --gate requires --proposals "
            "(a frozen, pre-registered finals list). The GATE window is never inside "
            "a feedback cycle.")
    if gate and len(proposals_in) > budget:
        raise SystemExit(f"sealed gate: {len(proposals_in)} finals exceeds the {budget}/round budget")
```

(The old `len>budget` check inside the `proposals_in` branch moves up here; delete the old one.)

**(iv) Disclosure ledger.** In both scoring paths (pre-registered and LLM-loop), after `_gate_and_score`, append:

```python
            disclosure.append({
                "round": rec["round"], "name": rec["name"], "formula": rec["formula"],
                "history_hash": history_hash(shown),
                "verdict": rec["verdict"], "dSharpe": rec.get("dSharpe"),
            })
```

where `shown` is the round's snapshot of the tried-list *as the proposer saw it* (see (v)); on the pre-registered path there is no LLM, so the hash is `history_hash([])` — the proposer saw nothing from this run. Add `"disclosure": disclosure` to the return dict and `"mode": mode` (or `"pre-registered"`) into `config`.

**(v) LLM loop wiring.** Each round snapshots `shown = list(history)` — the tried-set as of that round — and calls `_llm(render_system_prompt(target), render_user_prompt(shown, mode=mode, outcomes=shown if mode=="adaptive" else None), prov)`. `history` remains the accumulating internal record (it carries verdicts for the run-JSON), but in blind mode the renderer strips outcomes by construction (Task 3's test guarantees it). The same `shown` is what `history_hash(shown)` records in the disclosure entry, so "what the proposer saw at round r" is exactly reconstructable. Full code in Step 3's LLM branch. `_parse` gains `horizon` passthrough: `d.setdefault("horizon", 1)`.

**(vi) `_gate_and_score` signature**: replace `by_col` param with `target`; the safe_feature call becomes `safe_feature(formula, target.input_names(), target.outcome_names())`. Delete the `from agenticresearch.strategies import get_strategy` / `by_col` construction in `run()` (the external-repo dependency for the CONTRACT is gone — the contract now lives in `target.py`; the data/backtest deps at `_BT` remain, unchanged, per Non-goals).

- [ ] **Step 1: Write the failing tests**

```python
# loop/tests/test_propose_loop.py
"""propose.py orchestration invariants — NO market data needed (pure-logic paths only).
Run: PYTHONUTF8=1 python loop/tests/test_propose_loop.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import propose
from propose import canonical_key


def test_canonical_dedup():
    # near-clone constants collide
    assert canonical_key("clip(gap_hat/sigma_pm,-3,3)") == canonical_key("clip(gap_hat/sigma_pm, -2.5, 2.5)")
    # commutativity collides
    assert canonical_key("gap_hat*sigma_pm") == canonical_key("sigma_pm * gap_hat")
    assert canonical_key("gap_hat+rho_5") == canonical_key("rho_5+gap_hat")
    # NON-commutative order matters
    assert canonical_key("gap_hat/sigma_pm") != canonical_key("sigma_pm/gap_hat")
    assert canonical_key("gap_hat-rho_5") != canonical_key("rho_5-gap_hat")
    # different structure differs; horizon distinguishes
    assert canonical_key("abs(gap_hat)") != canonical_key("sign(gap_hat)")
    assert canonical_key("gap_hat", 1) != canonical_key("gap_hat", 5)
    # unparseable falls back stably
    assert canonical_key(")(") == canonical_key(") (")


def test_gate_guard():
    try:
        propose.run(gate=True, proposals_in=None)
        raise AssertionError("gate without proposals must refuse")
    except SystemExit as e:
        assert "frozen" in str(e) or "pre-registered" in str(e)
    try:
        propose.run(gate=True, proposals_in=[{"name": f"f{i}", "formula": "gap_hat"} for i in range(9)],
                    budget=8)
        raise AssertionError("budget must bind before any data load")
    except SystemExit as e:
        assert "budget" in str(e)


def test_prompt_channel_blind():
    # the system prompt propose builds must be the rendered one; the blind user prompt
    # must not leak outcomes even when history has them
    from promptrender import render_user_prompt
    hist = [{"name": "a", "formula": "gap_hat", "mechanism": "m", "verdict": "SELECTED",
             "dSharpe": 0.4}]
    up = render_user_prompt(hist, mode="blind")
    assert "SELECTED" not in up and "0.4" not in up
    # and propose must not define its own prompt literals anymore
    src = Path(propose.__file__).read_text(encoding="utf-8")
    assert "_SYS" not in src, "hand-written system prompt still present"
    assert "Learn from what added Sharpe" not in src


def main() -> int:
    test_canonical_dedup()
    test_gate_guard()
    test_prompt_channel_blind()
    print("test_propose_loop: ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Note: `test_gate_guard` relies on the guard firing BEFORE `_load` (no data on this machine) — that IS the requirement; if the test can't run without data, the guard is in the wrong place.

- [ ] **Step 2: Run to verify failure**

Run: `PYTHONUTF8=1 python loop/tests/test_propose_loop.py`
Expected: FAIL with `ImportError: cannot import name 'canonical_key'`

- [ ] **Step 3: Implement all of 4a–4f in `loop/propose.py`**

The full changed regions (everything else in the file stays byte-identical):

Imports section — delete the `_SYS`/`_user_prompt`/`_ALLOWED` blocks and add:

```python
from exprc import safe_feature
from costmodel import DEFAULT_CAPITAL, net_of_cost
from target import get_target
from promptrender import render_system_prompt, render_user_prompt, history_hash
```

Add `canonical_key` (code in sub-change (ii) above) after `_parse`.

`_parse` — add `horizon` default:

```python
        if isinstance(d, dict) and "formula" in d and "name" in d:
            d.setdefault("mechanism", ""); d.setdefault("rationale", ""); d.setdefault("expected_effect", "")
            d.setdefault("horizon", 1)
            return d
```

`_gate_and_score` — signature and gate change:

```python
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
    h = int(rec.get("horizon", 1))
    lo, hi = target.horizon_range or (1, 1)
    if not (lo <= h <= hi):
        rec.update(verdict="rejected-bad-horizon", detail=f"horizon {h} outside [{lo},{hi}]"); return rec
    key = canonical_key(formula, h)
    if key in seen:
        rec.update(verdict="rejected-duplicate"); return rec
    seen.add(key)
    ...  # remainder unchanged
```

`run()` — signature, guard, target, disclosure:

```python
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
    ...
    proposals = []; history = []; seen = set(); disclosure = []
```

Pre-registered branch: `_gate_and_score(rec, sn, test, base_feats, base_means, target, seeds, seen, capital=capital)` then

```python
            disclosure.append({"round": rec["round"], "name": rec["name"], "formula": rec["formula"],
                               "history_hash": history_hash([]), "verdict": rec["verdict"],
                               "dSharpe": rec.get("dSharpe")})
```

LLM branch:

```python
        shown = list(history)                      # what the proposer sees THIS round
        try:
            reply = _llm(render_system_prompt(target),
                         render_user_prompt(shown, mode=mode,
                                            outcomes=shown if mode == "adaptive" else None),
                         prov)
        ...
        _gate_and_score(rec, sn, test, base_feats, base_means, target, seeds, seen, capital=capital)
        proposals.append(rec); history.append({**rec})
        disclosure.append({"round": r + 1, "name": rec["name"], "formula": rec["formula"],
                           "history_hash": history_hash(shown), "verdict": rec["verdict"],
                           "dSharpe": rec.get("dSharpe")})
```

Return dict — `config` gains `"target": target_name, "mode": ("pre-registered" if proposals_in is not None else mode)`; top level gains `"disclosure": disclosure`. The combined-equity block's `safe_feature` call becomes `safe_feature(p["formula"], target.input_names(), target.outcome_names())`.

`main()` — add flags:

```python
    p.add_argument("--target", default="opening_scalp")
    p.add_argument("--mode", default="blind", choices=["blind", "adaptive"])
```

and pass `target_name=a.target, mode=a.mode` into `run`.

- [ ] **Step 4: Run all tests**

Run: `PYTHONUTF8=1 python loop/tests/test_propose_loop.py && PYTHONUTF8=1 python loop/tests/test_promptrender.py && PYTHONUTF8=1 python loop/tests/test_target.py && PYTHONUTF8=1 python loop/exprc.py`
Expected: 4× ALL PASS

- [ ] **Step 5: Byte-diff audit of the scoring math (no-behavior-change constraint)**

Run: `git diff loop/propose.py | grep -E "^[-+].*(_harvest_sharpes|_sharpe|_equity|_load|base_means|dS > sd)" | grep -vE "target|by_col"`
Expected: EMPTY (no scoring-math line changed except the `by_col`→`target` threading).

- [ ] **Step 6: Commit**

```bash
git add loop/propose.py loop/tests/test_propose_loop.py
git commit -m "feat(loop): propose.py = orchestration — blind history channel, AST-canonical dedup, sealed-gate guard, disclosure ledger"
```

---

### Task 4b: `loop/devtools.py` — the SECOND agent surface renders from the same contract

**Files:**
- Modify: `loop/devtools.py`
- Modify: `loop/tests/test_promptrender.py` (append the devtools-surface assertions)

**Why this task exists:** `devtools.tool_schema()` is a second agent-facing prompt of the identical contract (hand-copies #6–9), and `devtools` holds **3 of the 5** `safe_feature` call sites broken by Task 2's signature change. Fixing only `propose.py` would leave the tool-using DEV-sandbox agent reading a stale contract AND leave the module import-broken — the exact "verified on ONE instance of a surface" trap (`feedback_enumerate_every_instance_of_a_surface`).

**Interfaces:**
- Consumes: `target.get_target`, `promptrender.render_tool_schema`, new `safe_feature(formula, allowed, forbidden)`.
- Produces: `tool_schema()` keeps its NAME and zero-arg signature (agent protocol docs reference it) but its body becomes a delegation. `_ALLOWED`, `_fields()`, and the inline `desc` dict are DELETED.

**Changes:**

1. Imports: add `from target import get_target` and `from promptrender import render_tool_schema`.
2. Delete `_ALLOWED` (devtools.py:32-33), `_fields()` (devtools.py:70-72), and the `desc` dict inside `tool_schema` (devtools.py:78-83).
3. Replace the `tool_schema()` body:

```python
def tool_schema() -> str:
    """The tool-agent's view of the contract — RENDERED from the target (never re-typed).
    The window note is devtools' concern (window discipline), not the contract's."""
    return render_tool_schema(
        get_target("opening_scalp"),
        window_note=f"dev window ends {DEV_END}; you cannot see beyond it (files truncated).")
```

4. All three `safe_feature` call sites (`tool_stats:94`, `tool_corr:107`, `tool_devscore:132`) become:

```python
    _t = get_target("opening_scalp")
    fn, sources, viol = safe_feature(formula, _t.input_names(), _t.outcome_names())
```

5. `tool_corr`'s `for c in _ALLOWED:` loop becomes `for c in get_target("opening_scalp").input_names():`.

**Note on the deleted `_fields()`:** it was the ONLY consumer of `from agenticresearch.strategies import get_strategy` inside devtools, and `propose.py:204` was the only other one. Deleting both removes this repo's last CONTRACT-level dependency on the external novelty-foundation package (the `_BT` backtest/data path deps remain, per Non-goals) — a real decoupling win, and the reason `target.py` had to be self-contained.

- [ ] **Step 1: Write the failing test — append inside `loop/tests/test_promptrender.py`'s `main()`, before the final print**

```python
    # --- devtools surface delegates to the renderer (no second contract copy) ---
    import devtools
    src = Path(devtools.__file__).read_text(encoding="utf-8")
    assert "_ALLOWED" not in src, "devtools still holds its own column list"
    assert "premkt drift 5m" not in src, "devtools still re-types column descriptions"
    assert "FORBIDDEN inputs:" not in src, "devtools still hand-writes the forbidden line"
    assert "render_tool_schema" in src, "devtools does not delegate to the renderer"
    ts_dev = devtools.tool_schema()
    _assert_surface(ts_dev, t, "devtools.tool_schema")
    assert "dev window ends" in ts_dev, "devtools lost its window note"
```

(`devtools` imports numpy/pandas at module level — available — and touches NO data at import time: `_load_dev` is called only inside the tool functions. Verified before writing this test.)

- [ ] **Step 2: Run to verify failure**

Run: `PYTHONUTF8=1 python loop/tests/test_promptrender.py`
Expected: FAIL on `devtools still holds its own column list`

- [ ] **Step 3: Apply changes 1–5**

- [ ] **Step 4: Verify the test AND import health of every module Task 2 broke**

```bash
PYTHONUTF8=1 python loop/tests/test_promptrender.py && \
PYTHONUTF8=1 python -c "import sys; sys.path.insert(0,'loop'); import devtools, propose; print('imports OK:', devtools.tool_schema().splitlines()[0])"
```

Expected: `test_promptrender: ALL PASS` then `imports OK: PIT columns (proposable inputs):` — this is the gate that closes the Task-2→4b broken window.

- [ ] **Step 5: Canonical check that the contract-level decoupling actually happened**

```bash
grep -rn "agenticresearch.strategies" --include="*.py" loop/ | grep -v __pycache__
```

Expected: EMPTY. (Before this task: `devtools.py:71` and `propose.py:204` — grep-verified 2026-07-30.)

- [ ] **Step 6: Commit**

```bash
git add loop/devtools.py loop/tests/test_promptrender.py
git commit -m "feat(loop): devtools tool-schema renders from the target — second agent surface, one contract"
```

---

### Task 5: run-schema consumers — `disclosure` reaches the memory layer

**Files:**
- Modify: `loop/ledger.py` (`machine_metrics` only)
- Modify: `loop/hypothesis_synth.py` (one line in the per-run digest)

**Interfaces:**
- Consumes: the new `disclosure` + `config.mode` keys (additive; absent in the 11 historical run JSONs → both changes must be `.get()`-guarded and produce identical output for legacy runs).
- Produces: `machine_metrics` string gains `n_trials=<len(disclosure)> mode=<mode>` when present — so the digit-guard admits the honest N into ledger lessons, and future DSR reads N from the ledger instead of guessing (the exact failure `feedback_selection_correction_inputs_measured` locks against).

- [ ] **Step 1: Failing test — ADD a `selftest` subcommand to `ledger.py`**

`ledger.py:161` is `main(argv)` with `required=True` subparsers (`metrics|append|render`) and **no self-test path** (verified 2026-07-30). Add the subparser registration beside the others:

```python
    sub.add_parser("selftest")
```

and the dispatch branch before the final `render` fallthrough:

```python
    if a.command == "selftest":
        # disclosure surfaces in machine metrics (additive; legacy runs unaffected)
        mm = machine_metrics({"proposals": [{"name": "a", "verdict": "measured", "selected": False}],
                              "disclosure": [1, 2, 3], "config": {"mode": "blind"}})
        assert "n_trials=3" in mm and "mode=blind" in mm, mm
        legacy = machine_metrics({"proposals": [{"name": "a", "verdict": "measured", "selected": False}]})
        assert "n_trials" not in legacy, legacy
        print("machine_metrics disclosure: PASS")
        return 0
```

- [ ] **Step 2: Run to verify failure**

Run: `PYTHONUTF8=1 python loop/ledger.py selftest`
Expected: `AssertionError` whose message is the metrics string WITHOUT `n_trials=3` (the subcommand exists; the feature doesn't yet)

- [ ] **Step 3: Implement**

In `machine_metrics`, after the `proposals` block:

```python
    if isinstance(run_json.get("disclosure"), list) and run_json["disclosure"]:
        parts.append(f"n_trials={len(run_json['disclosure'])}")
        m = (run_json.get("config") or {}).get("mode")
        if m:
            parts.append(f"mode={m}")
```

In `hypothesis_synth.py`, where the per-run digest is assembled (the `if "proposals" in d:` block), add the same two tokens to that run's summary line, `.get()`-guarded identically.

- [ ] **Step 4: Verify pass + legacy invariance**

Run: `PYTHONUTF8=1 python loop/ledger.py selftest`
Then legacy invariance (canonical check — the 11 historical runs must digest identically):

```bash
python - <<'EOF'
import json, sys
sys.path.insert(0, "loop")
from ledger import machine_metrics
from pathlib import Path
for p in sorted(Path("example/runs").glob("run_*.json")):
    mm = machine_metrics(json.loads(p.read_text(encoding="utf-8")), p.name)
    assert "n_trials" not in mm, p.name   # no legacy run has disclosure
print("legacy machine_metrics invariant: PASS")
EOF
```

Expected: both PASS.

- [ ] **Step 5: Commit**

```bash
git add loop/ledger.py loop/hypothesis_synth.py
git commit -m "feat(loop): disclosure count (honest DSR N) flows into machine metrics + synth digest"
```

---

### Task 6: README — document the invariants the refactor makes true

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add two rows to the "Discipline invariants" table**

```markdown
| Prompt = render of the contract | `promptrender` builds the proposer prompt FROM the target's column contract + exprc's exported grammar; a bidirectional test (`loop/tests/test_promptrender.py`) fails if prompt and enforcement diverge |
| Blind cross-round generation | proposer sees prior FORMULAS only (novelty channel); outcomes reach generation only in explicit `--mode adaptive`, and every scored trial lands in a `disclosure` ledger whose length is the honest N for selection-corrected inference |
```

- [ ] **Step 2: Update the Layout section's `loop/` line**

Append to the loop/ description: `target (the machine strategy-contract + registry), promptrender (prompt-as-render)`.

- [ ] **Step 3: Update the diagram's SEALED HARNESS box**

Change the `SEALED HARNESS (propose.py)` line to `SEALED HARNESS (propose.py: blind proposer -> AST dedup -> exprc gate -> score -> disclosure)`.

- [ ] **Step 4: Add a "New strategy in ~30 lines" subsection after Layout**

```markdown
## Adding a strategy

Register a `ResearchTarget` (loop/target.py): name, 3-sentence framing, the PIT column
dictionary (`role="input"|"outcome"`), the reply schema, and an optional horizon range.
The proposer prompt, forbidden-column list, safety gate, and dedup all derive from it —
there is no prompt to write. `propose.py --target <name>` runs the loop against it.
```

- [ ] **Step 5: Commit**

```bash
git add README.md
git commit -m "docs: render-not-prose + blind-generation invariants; adding-a-strategy guide"
```

---

### Task 7: Full-suite verification + adversarial review round

- [ ] **Step 1: Run every self-test and contract test**

```bash
cd /c/Users/wfl15/agentic-research-loop
PYTHONUTF8=1 python loop/target.py && \
PYTHONUTF8=1 python loop/promptrender.py && \
PYTHONUTF8=1 python loop/exprc.py && \
PYTHONUTF8=1 python loop/tests/test_target.py && \
PYTHONUTF8=1 python loop/tests/test_promptrender.py && \
PYTHONUTF8=1 python loop/tests/test_propose_loop.py && \
PYTHONUTF8=1 python loop/ledger.py selftest && \
PYTHONUTF8=1 python -c "import sys; sys.path.insert(0,'loop'); import devtools, propose, hypothesis_synth, novelty_gate, postrun; print('all loop modules import: OK')" && \
PYTHONUTF8=1 python loop/postrun.py check
```

Expected: all PASS; the import line covers every module the signature change could have broken (not just the ones with tests). `postrun check` must be **unchanged from pre-refactor** — capture its output BEFORE Task 1 begins (`python loop/postrun.py check > /tmp/postrun_before.txt`) and diff at this step; this refactor must not create ledger debt.

- [ ] **Step 2: End-to-end smoke of the pre-registered path WITHOUT market data**

The `_load` path needs the opening_scalp parquets (absent on this machine). The smoke therefore verifies everything UP TO the data boundary: gate guard fires pre-data (already tested), and the renderer + parse + dedup chain works on a real reply shape:

```bash
python - <<'EOF'
import sys; sys.path.insert(0, "loop")
from target import get_target
from promptrender import render_system_prompt
from propose import _parse, canonical_key
t = get_target("opening_scalp")
sysp = render_system_prompt(t)
assert len(sysp) < 4000, "prompt render exploded"
reply = '{"name":"gap_vol_ratio","mechanism":"m","rationale":"r","expected_effect":"e","formula":"clip(gap_hat/sigma_pm,-3,3)","horizon":2}'
d = _parse(reply)
assert d["horizon"] == 2
assert canonical_key(d["formula"], d["horizon"]) == canonical_key("clip(gap_hat/sigma_pm,-4,4)", 2)
print("e2e-to-data-boundary smoke: PASS")
EOF
```

(The full scored path re-verifies next time the loop runs on the data host — note this explicitly in the final report; per Factual Verification, do NOT claim "scoring verified" from this smoke.)

- [ ] **Step 3: Adversarial review — round 1 (two opposed skeptics, per Adversarial Review in Rounds)**

Dispatch two subagents (opus-4-8 floor, per `feedback_research_spawn_gate`):
- Skeptic A brief: "Assume the blind channel LEAKS. Find any path by which outcome information from prior rounds reaches the proposer's context in mode=blind: through the tried-set fields, the mechanism text, ordering, the history_hash, _parse defaults, or the run-JSON round-trip when a session-subagent is the proposer. Prove it with the code."
- Skeptic B brief: "Assume the dedup/dedup-key is WRONG. Find formulas that should collide but don't (associativity: `(a+b)+c` vs `a+(b+c)`; sign tricks: `a-b` vs `a+(-b)`; xs-op nesting) and formulas that must NOT collide but do. Also attack the gate guard: find any call path reaching gate-mode scoring that bypasses the run() entry guard."

Reproduce every finding yourself before fixing (Factual Verification); fix TDD; then run round 2 with a fresh skeptic primed with round-1 findings, hunting elsewhere (the round-2 brief lists round-1's findings verbatim).

Known-accepted limitation to hand skeptic B up front (not a finding): `canonical_key` does not canonicalize associativity chains (`(a+b)+c` ≠ `a+(b+c)` under pairwise-sorted canon) — if the skeptic confirms it, the fix is flatten-then-sort n-ary Add/Mult chains in `canon()`; implement only if confirmed.

- [ ] **Step 4: Commit fixes, then final whole-branch review**

Generate the branch diff package and dispatch the final reviewer (most capable model) per subagent-driven-development; fix Critical/Important; commit.

---

### Task 8: Memory graduation + downstream sync note

- [ ] **Step 1: Update `_project/project_autoresearch_feature_eval.md`** — add to Open items resolution: the disclosure ledger is the concrete answer to "wire disclosure()'s true search breadth as the DSR N" for THIS repo's loop; note the novelty-foundation loop still needs the same wiring (its `RESEARCHER_PROTOCOL` proposer is session-subagent-based, so its N lives in run JSONs, not a prompt loop).

- [ ] **Step 2: Graduate one `_feedback` memory** (4-step protocol: SCAN → VERIFY UPSTREAM → WRITE+WIRE → INDEX): `feedback_prompt_is_render_of_contract.md` — "an LLM component's prompt that RESTATES a machine-enforced contract (columns, grammar, schema) is a hand-copy that WILL drift; render it from the contract and pin prompt↔enforcement equality with a bidirectional test. Case: propose.py carried 5 copies (prompt columns/grammar/schema, _ALLOWED, check_pit grandfathers); the LLM could only see the stalest. Resonates: feedback_filter_as_flag_single_source (same single-source principle), the renderbrief fix (hand-maintained artifact where a rendered view belonged)."

- [ ] **Step 3: Check `react-infra-inspect` for the same disease**: `grep -rn "Available PIT columns\|_ALLOWED" src/agenticresearch/` — the ported loop modules may carry the same hand-copied prompt. If found, file it in the project memory's Open list (fixing it there is a separate task, not this plan).

- [ ] **Step 4: Commit any repo-side doc touches; report the full verification transcript to the user.**

---

## Verification (plan-level)

| claim | canonical check |
|---|---|
| prompt ⊇ and ⊆ enforcement, on **every** surface | `_assert_surface` runs on `render_system_prompt` AND `render_tool_schema` AND the live `devtools.tool_schema()` |
| zero hand-copies remain | source-scans: `_SYS`/`_ALLOWED` absent from propose.py; `_ALLOWED`/`premkt drift 5m`/`FORBIDDEN inputs:` absent from devtools.py |
| blind mode leaks no outcomes | regex guard in test_promptrender + source-scan for `Learn from what added Sharpe` in test_propose_loop |
| near-clone dedup works | `canonical_key` collision assertions (constants, commutativity) + non-collision assertions (`/`, `-`, horizon) |
| gate unreachable from a live loop | `test_gate_guard` passes with NO market data present (proves the guard fires pre-`_load`) |
| honest N recorded | `disclosure` length in run JSON; `n_trials=` in machine_metrics |
| zero scoring drift | Task 4a Step 5 byte-diff audit empty |
| nothing left import-broken | Task 7 Step 1 imports every loop module in one process |
| contract decoupled from external repo | `grep -rn "agenticresearch.strategies" loop/` → EMPTY (was 2 hits) |
| legacy memory unaffected | Task 5 Step 4 sweep over the 11 historical runs; `postrun check` diff vs pre-refactor capture |
| README claims = code | Task 6 rows cite the test files that enforce them |

## Do-not (carried from CLAUDE.md + this arc)

- Do not touch `example/` runs, LEDGER.jsonl, or ARCHIVE.jsonl — historical record.
- Do not "improve" scoring math, cost model, or window logic while in propose.py — surgical changes only.
- Do not transcribe any number into a persistent artifact before its producing run exits 0 and is read.
- Do not claim the scored path works end-to-end from this machine (no market data here) — the data-boundary smoke is the honest ceiling; say so in the report.
- Do not skip the second adversarial round — round 1's findings are its priming, not its replacement.

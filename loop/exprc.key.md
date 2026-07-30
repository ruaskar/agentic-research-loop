# exprc.py — safe-expression compiler

## Purpose
Compile an LLM-proposed feature FORMULA STRING into a numpy column using stdlib `ast` only
(never eval/exec). Enforces a hard PIT/leakage boundary. The safety contract of the research loop.

## Public API

### `compile_expr(formula: str, allowed_cols) -> (fn, sources: set)`
Parse and validate a formula against a set of allowed column names. Returns a callable
`fn(df) -> np.ndarray` and the set of column names the formula references. Raises `ExprError`
on any unsafe construct (attribute access, subscript, unknown name/func, import, lambda, etc.).

### `grammar_spec() -> dict`
Returns the formula grammar as data — derived from the ACTUAL whitelists `_FUNCS`/`_XS_FUNCS`,
so the LLM-facing prompt and the enforcement layer cannot silently diverge. Keys:
- `operators`: list[str] — `["+", "-", "*", "/", "unary -"]`
- `functions`: dict[str, str] — name → human meaning (from `_FUNC_MEANINGS`, keyed identically to `_FUNCS`)
- `xs_functions`: dict[str, str] — name → human meaning (from `_XS_MEANINGS`, keyed identically to `_XS_FUNCS`)
- `constants`: str — "numeric constants only"
Runtime consistency check: raises `RuntimeError` if meanings dict drifts from whitelists.

### `check_pit(sources, allowed, forbidden) -> list[str]`
Contract-driven PIT check. `allowed` = set of proposable names (from `ResearchTarget.input_names()`),
`forbidden` = set of outcome names (from `ResearchTarget.outcome_names()`). The contract is total —
no grandfather list. Unknown columns → reject. Returns list of violation strings (empty = clean).

### `safe_feature(formula: str, allowed, forbidden) -> (fn, sources: list, violations: list)`
Convenience: compile + PIT-check in one call. `violations` empty means safe to use.

## Internal whitelists
- `_FUNCS`: elementwise numpy funcs — abs, log, sqrt, sign, clip, minimum, maximum
- `_XS_FUNCS`: cross-sectional per-day ops — zday (z-score), rankday (pct-rank centered)
- `_FUNC_MEANINGS` / `_XS_MEANINGS`: human descriptions; must stay keyed identically to above

## Breaking-change note (Task 2)
`safe_feature` and `check_pit` signatures changed in Task 2 (feat/backbone-contract-refactor):
old `(formula, by_col, allowed_cols, outcome_cols=...)` / `(sources, by_col, outcome_cols=...)` —
grandfathered columns and FieldSpec probing removed. Call sites in `propose.py` and `devtools.py`
are intentionally broken pending Task 4a/4b migration. `compile_expr` signature is unchanged.

## Self-test
`PYTHONUTF8=1 python loop/exprc.py` — prints both PASS lines and exits 0.

## Consumers (Task 3+)
`promptrender.py` calls `grammar_spec()` to render both agent-facing surfaces from the actual whitelists.

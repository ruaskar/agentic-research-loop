"""Safe-expression compiler: an LLM-proposed feature FORMULA STRING -> a numpy column,
with a hard safety + leakage boundary. Uses stdlib `ast` only — NEVER eval/exec of
arbitrary code. The LLM may compose ARITHMETIC over KNOWN PIT columns and a small
whitelist of numeric funcs; anything else (attribute, subscript, import, lambda, unknown
name/func, the realized outcome) raises. Leakage-checkable by construction.
"""
from __future__ import annotations

import ast

import numpy as np


class ExprError(ValueError):
    pass


# whitelisted numpy funcs the formula may call (name -> callable), all elementwise/safe
_FUNCS = {
    "abs": np.abs, "log": lambda x: np.log(np.abs(x) + 1e-12), "sqrt": lambda x: np.sqrt(np.abs(x)),
    "sign": np.sign, "clip": lambda x, lo, hi: np.clip(x, lo, hi),
    "minimum": np.minimum, "maximum": np.maximum,
}
# CROSS-SECTIONAL per-day ops: operate on the SAME-DAY cross-section of a sub-expression
# (grouped by the df's date column). PIT-safe by construction: uses only that day's
# pre-open values across names, never another day's data. Evaluated in _walk with the
# day-group index supplied by fn(df).
_XS_FUNCS = ("zday", "rankday")
_BINOPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide}
_UNARY = {ast.UAdd: lambda x: x, ast.USub: np.negative}


def _xs_apply(name: str, values: np.ndarray, day_codes: np.ndarray) -> np.ndarray:
    """Apply a cross-sectional per-day op. day_codes = integer group id per row (same day
    = same code). zday = (x - day_mean)/day_std (0 on degenerate days); rankday = per-day
    pct-rank centered to (-0.5, 0.5]."""
    import pandas as pd
    s = pd.Series(values)
    g = s.groupby(day_codes)
    if name == "zday":
        mu = g.transform("mean")
        sd = g.transform(lambda x: x.std(ddof=0))
        out = (s - mu) / sd.replace(0.0, np.nan)
        return out.fillna(0.0).to_numpy(float)
    if name == "rankday":
        return (g.rank(pct=True) - 0.5).fillna(0.0).to_numpy(float)
    raise ExprError(f"unknown cross-sectional op {name!r}")


def _walk(node, cols: set, df, sources: set, day_codes=None):
    if isinstance(node, ast.Expression):
        return _walk(node.body, cols, df, sources, day_codes)
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ExprError(f"only numeric constants allowed, got {node.value!r}")
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in cols:
            raise ExprError(f"unknown/forbidden column {node.id!r}")
        sources.add(node.id)
        return df[node.id].to_numpy(float)
    if isinstance(node, ast.BinOp):
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise ExprError(f"operator {type(node.op).__name__} not allowed (only + - * /)")
        left = _walk(node.left, cols, df, sources, day_codes)
        right = _walk(node.right, cols, df, sources, day_codes)
        if op is np.divide:
            right = np.where(np.abs(right) < 1e-12, np.nan, right)
        return op(left, right)
    if isinstance(node, ast.UnaryOp):
        op = _UNARY.get(type(node.op))
        if op is None:
            raise ExprError(f"unary {type(node.op).__name__} not allowed")
        return op(_walk(node.operand, cols, df, sources, day_codes))
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _XS_FUNCS:
            if node.keywords or len(node.args) != 1:
                raise ExprError(f"{node.func.id} takes exactly one positional argument")
            if day_codes is None:
                raise ExprError(f"{node.func.id} requires a date column in the frame")
            inner = _walk(node.args[0], cols, df, sources, day_codes)
            inner = np.broadcast_to(np.asarray(inner, float), (len(df),)).copy() \
                if np.ndim(inner) == 0 else np.asarray(inner, float)
            return _xs_apply(node.func.id, inner, day_codes)
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            fn = getattr(node.func, "id", "?")
            raise ExprError(f"function {fn!r} not allowed (whitelist: {sorted(_FUNCS) + list(_XS_FUNCS)})")
        if node.keywords:
            raise ExprError("keyword args not allowed in a feature expression")
        args = [_walk(a, cols, df, sources, day_codes) for a in node.args]
        return _FUNCS[node.func.id](*args)
    raise ExprError(f"syntax element {type(node).__name__} not allowed in a feature expression")


def compile_expr(formula: str, allowed_cols):
    """Return (fn(df)->np.ndarray, sources:set). Raises ExprError on anything unsafe.
    Structure + names are validated against the AST up front (no data); fn re-walks the
    same tree to evaluate on a given df."""
    cols = set(allowed_cols)
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as e:
        raise ExprError(f"cannot parse expression: {e}")
    sources: set = set()
    _validate(tree, cols, sources)          # legality + source collection, raises on unsafe

    def fn(df):
        day_codes = None
        if "date" in df.columns:
            import pandas as pd
            d = pd.to_datetime(df["date"]).dt.date
            if "bucket" in df.columns:
                # intraday panel: the PIT cross-section is (date, bucket) — grouping by
                # date alone would normalize against the SAME DAY's FUTURE buckets
                day_codes = pd.factorize(pd.Series(zip(d, df["bucket"])))[0]
            else:
                day_codes = pd.factorize(d)[0]
        return np.asarray(_walk(tree, cols, df, set(), day_codes), float)
    return fn, sources


def _validate(node, cols: set, sources: set):
    """Walk purely for legality + source collection (no data)."""
    if isinstance(node, ast.Expression):
        return _validate(node.body, cols, sources)
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ExprError(f"only numeric constants allowed, got {node.value!r}")
        return
    if isinstance(node, ast.Name):
        if node.id not in cols:
            raise ExprError(f"unknown/forbidden column {node.id!r}")
        sources.add(node.id); return
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BINOPS:
            raise ExprError(f"operator {type(node.op).__name__} not allowed (only + - * /)")
        _validate(node.left, cols, sources); _validate(node.right, cols, sources); return
    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _UNARY:
            raise ExprError(f"unary {type(node.op).__name__} not allowed")
        _validate(node.operand, cols, sources); return
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _XS_FUNCS:
            if node.keywords or len(node.args) != 1:
                raise ExprError(f"{node.func.id} takes exactly one positional argument")
            _validate(node.args[0], cols, sources)
            return
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            fn = getattr(node.func, "id", "?")
            raise ExprError(f"function {fn!r} not allowed (whitelist: {sorted(_FUNCS) + list(_XS_FUNCS)})")
        if node.keywords:
            raise ExprError("keyword args not allowed in a feature expression")
        for a in node.args:
            _validate(a, cols, sources)
        return
    raise ExprError(f"syntax element {type(node).__name__} not allowed in a feature expression")


def check_pit(sources, by_col, outcome_cols=("drift", "P1", "px_1")) -> list[str]:
    """Reject if any source is a forward/label/outcome column (or unknown, unless a
    grandfathered backward premarket col like rho_30 absent from the trimmed dict)."""
    viol = []
    for c in sources:
        if c in outcome_cols:
            viol.append(f"{c} is the realized outcome"); continue
        fs = by_col.get(c)
        if fs is None and c not in ("rho_30", "pm_range", "pm_pos", "pm_vwap_dev", "pm_sess_ret",
                                    "qqq_gap", "spy_rho15", "resid_gap"):
            viol.append(f"{c} not in PIT dictionary")
        elif fs is not None and getattr(fs, "direction", None) == "forward":
            viol.append(f"{c} is forward-looking")
        elif fs is not None and getattr(fs, "semantic_type", None) == "label":
            viol.append(f"{c} is a label")
    return viol


def safe_feature(formula: str, by_col, allowed_cols, outcome_cols=("drift", "P1", "px_1")):
    """compile + PIT-check. Returns (fn, sources, violations). violations empty => safe."""
    fn, sources = compile_expr(formula, allowed_cols)
    violations = check_pit(sources, by_col, outcome_cols)
    return fn, sorted(sources), violations

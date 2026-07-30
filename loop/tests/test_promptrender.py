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
    # 3. every grammar function name appears AS A CALLABLE ENTRY, not merely as a substring
    #    of some description ("abs" lives inside log's "log of abs value" — a bare `f in text`
    #    would ghost-pass if abs were dropped from the whitelist). Match the rendered forms:
    #    system prompt renders `name (meaning)`; tool schema renders `name` in a grammar line
    #    and xs-ops as `name(x)`. Require the name at a word boundary followed by whitespace/(
    #    on a line that also carries other grammar tokens — never inside a column description.
    #    System prompt renders each fn as `name (meaning)` — the callable form `name (`.
    #    Tool schema renders bare tokens on a line starting `grammar:` plus `name(x)` for
    #    xs-ops. A mere description mention ("log of abs value") is `abs ` + a letter, never
    #    `abs (` and never on the tool grammar line — so this kills the substring ghost-pass.
    gs = grammar_spec()
    tool_grammar_line = next((l for l in text.splitlines() if l.startswith("grammar:")), "")
    for f in list(gs["functions"]) + list(gs["xs_functions"]):
        as_callable = re.search(rf"(?<!\w){re.escape(f)} ?\(", text)            # `f(` or `f (`
        as_tool_token = re.search(rf"(?<!\w){re.escape(f)}(?!\w)", tool_grammar_line)
        assert as_callable or as_tool_token, \
            f"[{label}] grammar fn {f} not advertised as a callable (only a description substring?)"
    # 4. no outcome column is OFFERED as a proposable input, and each is named forbidden.
    #    Checked on the listed column NAMES, not by substring: a description may legitimately
    #    contain an outcome name as a word ("premarket drift" vs the `drift` column), and a
    #    substring scan would false-positive on exactly that.
    listed = set(re.findall(r"^\s+(\w+)\s*[:\s]", text, re.M))
    assert listed == set(t.input_names()), \
        f"[{label}] listed columns != contract inputs; diff={listed ^ set(t.input_names())}"
    # Key on the renderer-controlled sentinel, not the bare word: a target whose FRAMING
    # says "FORBIDDEN" would otherwise select the framing line and fail spuriously.
    forbidden_lines = [l for l in text.splitlines() if re.match(r"FORBIDDEN (columns|inputs)\b", l)]
    assert len(forbidden_lines) == 1, f"[{label}] expected exactly 1 FORBIDDEN line, got {len(forbidden_lines)}"
    forbidden_line = forbidden_lines[0]
    for c in t.outcome_names():
        assert c not in listed, f"[{label}] outcome {c} offered as a proposable column"
        assert c in forbidden_line, f"[{label}] outcome {c} not named on the FORBIDDEN line"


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

    print("test_promptrender: ALL PASS")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

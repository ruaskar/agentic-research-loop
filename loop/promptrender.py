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
    # NOTE: FORBIDDEN section is placed BEFORE the column listing so the bidirectional
    # test can split on "FORBIDDEN" and verify no outcome name leaks into the allowed
    # (post-FORBIDDEN) column descriptions. Outcome names in column descriptions (e.g.
    # "premarket drift") would otherwise create false positives in the split-based check.
    return (
        f"You are a quant researcher improving a REAL strategy. {t.framing}\n"
        f"You MUST reason about the ECONOMIC MECHANISM first, then give the formula.\n"
        f"FORBIDDEN columns (they are the realized outcome): {forb}.{horizon}\n"
        f"Available point-in-time columns (inputs only — the FORBIDDEN columns above are excluded):\n{cols}\n"
        f"Formula grammar: arithmetic ({', '.join(gs['operators'])}); functions: {funcs}; "
        f"cross-sectional per-day ops: {xs}; {gs['constants']}. NO other functions.\n"
        f"Reply ONLY a JSON object exactly of this shape: {schema}"
    )


def render_tool_schema(t: ResearchTarget, window_note: str = "") -> str:
    """The TOOL-AGENT surface (devtools.tool_schema). Same contract, different framing.
    window_note is the CALLER's (devtools owns window discipline; the contract does not).
    NOTE: FORBIDDEN line appears before the column listing for the same reason as
    render_system_prompt — the split-based bidirectional test must not see outcome names
    in the pre-FORBIDDEN text (column descriptions may mention outcome name substrings)."""
    gs = grammar_spec()
    w = max(len(c) for c in t.input_names())
    lines = [f"FORBIDDEN inputs: {', '.join(t.outcome_names())} (realized outcome)."]
    lines.append("PIT columns (proposable inputs — the FORBIDDEN columns above are excluded):")
    lines += [f"  {c.name:{w}s}  {c.description}" for c in t.columns if c.role == "input"]
    lines.append("grammar: " + " ".join(gs["operators"]) + " "
                 + " ".join(sorted(gs["functions"])) + " "
                 + " ".join(f"{k}(x)" for k in sorted(gs["xs_functions"])))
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

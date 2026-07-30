# loop/tests/test_propose_loop.py
"""propose.py orchestration invariants — NO market data needed (pure-logic paths only).
Run: PYTHONUTF8=1 python loop/tests/test_propose_loop.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import propose
from propose import canonical_key, _COMMUTATIVE_FUNCS


def test_commutative_funcs_in_grammar():
    # the commutative-func set must be a subset of exprc's real whitelist, or a grammar
    # rename silently makes canonical_key stop de-duping a func it no longer recognizes.
    from exprc import grammar_spec
    whitelist = set(grammar_spec()["functions"])
    assert _COMMUTATIVE_FUNCS <= whitelist, f"stale commutative set: {_COMMUTATIVE_FUNCS - whitelist}"


def test_canonical_dedup():
    # near-clone constants collide
    assert canonical_key("clip(gap_hat/sigma_pm,-3,3)") == canonical_key("clip(gap_hat/sigma_pm, -2.5, 2.5)")
    # commutativity collides
    assert canonical_key("gap_hat*sigma_pm") == canonical_key("sigma_pm * gap_hat")
    assert canonical_key("gap_hat+rho_5") == canonical_key("rho_5+gap_hat")
    # commutative FUNCTIONS collide on arg order (minimum/maximum) — adversarial round 1
    assert canonical_key("minimum(gap_hat,rho_5)") == canonical_key("minimum(rho_5,gap_hat)")
    assert canonical_key("maximum(gap_hat,rho_5)") == canonical_key("maximum(rho_5,gap_hat)")
    # ... but NON-commutative calls keep arg order (clip(x,lo,hi) != clip(lo,x,hi))
    assert canonical_key("clip(gap_hat,-3,3)") != canonical_key("clip(-3,gap_hat,3)")
    # ... and a commutative func over genuinely different args does NOT collide
    assert canonical_key("minimum(gap_hat,rho_5)") != canonical_key("minimum(gap_hat,sigma_pm)")
    # NON-commutative operators keep order
    assert canonical_key("gap_hat/sigma_pm") != canonical_key("sigma_pm/gap_hat")
    assert canonical_key("gap_hat-rho_5") != canonical_key("rho_5-gap_hat")
    # different structure differs; horizon distinguishes
    assert canonical_key("abs(gap_hat)") != canonical_key("sign(gap_hat)")
    assert canonical_key("gap_hat", 1) != canonical_key("gap_hat", 5)
    # unparseable falls back stably
    assert canonical_key(")(") == canonical_key(") (")


def test_bad_horizon_rejected_not_crashed():
    # a schema-compliant reply may send horizon="5 periods" or 2.5 — _gate_and_score must
    # verdict it rejected-bad-horizon, never raise (adversarial round 2). No market data:
    # safe_feature/horizon checks run before any _harvest, so a rejected rec returns early.
    from target import get_target
    t = get_target("opening_scalp")
    # non-integer strings/floats that int() would reject, AND an out-of-range integer:
    # all must verdict rejected-bad-horizon BEFORE any scoring (so None sn/test is safe —
    # the reject returns before _harvest is reached).
    for bad in ("5 periods", "abc", "2.5", 999):
        rec = {"round": 1, "name": "f", "formula": "gap_hat", "horizon": bad}
        out = propose._gate_and_score(rec, None, None, [], {}, t, (0,), set())
        assert out["verdict"] == "rejected-bad-horizon", f"horizon {bad!r} -> {out['verdict']}"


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
    test_commutative_funcs_in_grammar()
    test_bad_horizon_rejected_not_crashed()
    test_gate_guard()
    test_prompt_channel_blind()
    print("test_propose_loop: ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

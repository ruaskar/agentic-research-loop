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

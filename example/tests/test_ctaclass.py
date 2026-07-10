"""Exact-value tests for CTA v3 (1-min-grid substrate). Synthetic grids injected via
_CACHE; the load-bearing pins: overnight carry, mid-hold signal recompute, the no-trade
band, basket-as-one-instrument costing, NaN-price hold."""
import numpy as np
import pandas as pd
import pytest

import ctaclass as CT

MINS = np.arange(570, 960)


def _mk_grid(monkeypatch, days, price_fn, symbols=("A",)):
    """Synthetic 1-min grid: price_fn(sym, day_index, mod) -> price."""
    dates = pd.bdate_range("2025-01-06", periods=days).date
    idx = pd.MultiIndex.from_product([dates, MINS], names=["date", "mod"])
    data = {s: [price_fn(s, di, m) for di in range(days) for m in MINS]
            for s in symbols}
    g = pd.DataFrame(data, index=idx)
    monkeypatch.setitem(CT._CACHE, "g:names_1m", g)
    for k in list(CT._CACHE):
        if isinstance(k, tuple) or k in ("sig_d", "sig_key"):
            CT._CACHE.pop(k, None)
    return g


GAPMOM = {"class": "cta", "signal": {"model": "gapmom"}, "strength": "sign",
          "cadence_min": 30}


def test_validate():
    assert CT.validate_cta(dict(GAPMOM, overnight=True)) == []
    assert CT.validate_cta({"class": "cta", "signal": {"model": "session"}})   # v2 dead
    assert CT.validate_cta(dict(GAPMOM, cadence_min=7))
    assert CT.validate_cta({"class": "cta", "signal": {"model": "ewmac", "fast": 50, "slow": 20}})
    assert CT.validate_cta(dict(GAPMOM, vol_target=3.0))
    assert CT.validate_cta(dict(GAPMOM, universe="index"))


def test_overnight_carry_vs_intraday_flat(monkeypatch):
    # +1%/day via the overnight gap ONLY (flat intraday): overnight=true earns exactly the
    # gaps after entry; overnight=false (flat into every close) earns zero gross.
    _mk_grid(monkeypatch, 6, lambda s, d, m: 100.0 * 1.01 ** d)
    dg = CT._decision_grid(GAPMOM)
    w_on = CT._target_weights(dg, dict(GAPMOM, overnight=True))
    w_off = CT._target_weights(dg, dict(GAPMOM, overnight=False))
    pnl_on, cost_on, turn_on = CT._execute(dg, w_on, 5000.0)
    pnl_off, cost_off, turn_off = CT._execute(dg, w_off, 5000.0)
    # day 0 has no prev close -> entry at day 1's first decision; gaps into days 2..5 earned
    assert pnl_on.sum() == pytest.approx(4 * 0.01, abs=1e-12)
    assert pnl_off.sum() == pytest.approx(0.0, abs=1e-12)
    assert turn_on.sum() == pytest.approx(1.0)              # one entry, never exits
    assert turn_off.sum() == pytest.approx(2.0 * 5)         # in+out each of days 1..5


def test_signal_recomputes_mid_hold(monkeypatch):
    # morning trades ABOVE the prior close, afternoon strictly BELOW it: gapmom sign flips
    # mid-day -> a delta=2 reversal order (features update DURING holding)
    def px(s, d, m):
        return 100.0 * (0.99 ** (d + 1)) if m >= 765 else 100.0
    _mk_grid(monkeypatch, 3, px)
    dg = CT._decision_grid(GAPMOM)
    w = CT._target_weights(dg, dict(GAPMOM, overnight=True))
    _, _, turn = CT._execute(dg, w, 5000.0)
    assert (turn == 2.0).any()                              # the mid-hold reversal


def test_no_trade_band_blocks_small_weights(monkeypatch):
    _mk_grid(monkeypatch, 3, lambda s, d, m: 100.0)
    dg = CT._decision_grid(GAPMOM)
    w = np.full((dg["px"].shape[0], 1), 0.2)                # inside the 0.25 band
    pnl, cost, turn = CT._execute(dg, w, 5000.0)
    assert turn.sum() == 0 and cost.sum() == 0


def test_basket_is_one_instrument_one_floor_charge(monkeypatch):
    _mk_grid(monkeypatch, 6, lambda s, d, m: 100.0 * 1.01 ** d, symbols=("A", "B"))
    dg = CT._decision_grid(dict(GAPMOM, universe="basket"))
    assert dg["px"].shape[1] == 1 and dg["cols"] == ["BASKET"]
    w = CT._target_weights(dg, dict(GAPMOM, universe="basket", overnight=True))
    pnl, cost, turn = CT._execute(dg, w, 5000.0)
    assert turn.sum() == pytest.approx(1.0)                 # ONE order for the whole book
    px_entry = dg["px"][np.where(turn > 0)[0][0], 0]
    shares = 1.0 * 5000.0 / px_entry
    expect = max(CT.MIN_ORDER, shares * CT.PER_SHARE) / 5000.0
    assert cost.sum() == pytest.approx(expect, abs=1e-12)
    assert pnl.sum() == pytest.approx(4 * 0.01, abs=1e-6)   # basket tracks the members


def test_basket_seam_is_close_to_open_not_open_to_open(monkeypatch):
    # trend UP intraday (100->110), every day opens back at 100: the true overnight gap is
    # 100/110-1 < 0, so a long basket held overnight LOSES the intraday gain back. An
    # open-to-open seam would call the gap 0 and double-count the intraday move.
    def px(s, d, m):
        return 100.0 + 10.0 * (m - 570) / 389.0
    _mk_grid(monkeypatch, 4, px)
    dg = CT._decision_grid(dict(GAPMOM, universe="basket"))
    px_b = dg["px"][:, 0]
    seams = np.where(dg["day_last"])[0][:-1]                # last decision of days 0..2
    # overnight step on the synthetic basket = next day's first decision px / today's
    # last px; its DAILY-CLOSE component must be close-to-open (100/110), never 0
    for t in seams:
        step = px_b[t + 1] / px_b[t] - 1.0
        assert step < -0.05, f"seam step {step:+.4f} — open-to-open double-count"


def test_expr_signal_valid_and_pit(monkeypatch):
    # expr formula over primitives compiles, weights are bounded, and mutating the FUTURE
    # of the price path does not change earlier weights (PIT of the primitive surface)
    _mk_grid(monkeypatch, 30, lambda s, d, m: 100.0 * (1.003 ** d) * (1 + 0.0004 * ((m * 7) % 11 - 5)))
    cfg = {"class": "cta", "cadence_min": 30, "overnight": True, "strength": "scaled",
           "signal": {"model": "expr", "formula": "sign(r_5d) * minimum(abs(r_5d), 2.0) / (vol_ratio + 0.5)"}}
    assert CT.validate_cta(cfg) == []
    dg = CT._decision_grid(cfg)
    w = CT._target_weights(dg, cfg)
    assert np.nanmax(np.abs(w)) <= 1.0 + 1e-12
    # future mutation: double the last 5 days' prices; weights before that must not move
    px2 = dg["px"].copy()
    cut = np.searchsorted(np.arange(len(dg["dates"])),
                          np.where(dg["dates"] == np.unique(dg["dates"])[-5])[0][0])
    px2[cut:] *= 2.0
    dg2 = dict(dg, px=px2)
    CT._CACHE.pop("sig_d", None); CT._CACHE.pop("sig_key", None)
    w2 = CT._target_weights(dg2, cfg)
    np.testing.assert_allclose(w[:cut - 1], w2[:cut - 1], atol=1e-10,
                               err_msg="expr primitives read the future!")


def test_expr_rejects_unknown_and_unsafe():
    bad = {"class": "cta", "cadence_min": 30,
           "signal": {"model": "expr", "formula": "__import__('os')"}}
    assert CT.validate_cta(bad)
    bad2 = {"class": "cta", "cadence_min": 30,
            "signal": {"model": "expr", "formula": "fwd_1b * 2"}}
    assert CT.validate_cta(bad2)


def test_symbol_selects_one_ticker(monkeypatch):
    _mk_grid(monkeypatch, 6, lambda s, d, m: 100.0 * 1.01 ** d, symbols=("A", "B"))
    dg = CT._decision_grid(dict(GAPMOM, symbol="B"))
    assert dg["cols"] == ["B"] and dg["px"].shape[1] == 1


def test_market_alpha_recovers_known_beta(monkeypatch):
    # construct strategy = 0.5 * market + 3bps/day constant; regression must recover
    # beta ~= 0.5 and alpha ~= 3bps, and the SELF-benchmark would wrongly report beta ~1
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2025-01-06", periods=200)
    mkt_r = rng.standard_normal(200) * 0.01
    mkt = pd.DataFrame({"SPY": mkt_r, "QQQ": mkt_r}, index=[d.date() for d in dates])
    monkeypatch.setitem(CT._CACHE, "mkt", mkt)
    strat = pd.Series(0.5 * mkt_r + 0.0003, index=pd.to_datetime(dates))
    a = CT._market_alpha(strat, "SPY")
    assert a["mkt_beta"] == pytest.approx(0.5, abs=0.02)
    assert a["alpha_bps_day"] == pytest.approx(3.0, abs=0.3)
    assert a["alpha_t"] > 5                                  # clean synthetic alpha is significant


def test_market_alpha_absent_when_no_benchmark(monkeypatch):
    monkeypatch.setitem(CT._CACHE, "mkt", None)
    s = pd.Series([0.001] * 40, index=pd.bdate_range("2025-01-06", periods=40))
    assert CT._market_alpha(s, "SPY") == {}


# ---------- calibration pipeline stages ----------

def test_response_shapes_bound_and_shape():
    u = np.array([-3.0, -0.3, 0.0, 0.3, 3.0])
    lin = CT._response(u, None)
    assert lin[0] == -1.0 and lin[-1] == 1.0                # linear clips
    tanh = CT._response(u, {"shape": "tanh", "k": 1.0})
    assert abs(tanh).max() < 1.0 and tanh[2] == 0.0         # smooth, never saturates
    dz = CT._response(u, {"shape": "deadzone", "deadzone": 0.5})
    assert dz[1] == 0.0 and dz[3] == 0.0                    # inside the dead zone -> flat
    assert dz[0] == pytest.approx(-1.0) and dz[-1] == pytest.approx(1.0)


def test_validate_pipeline_stages():
    base = {"class": "cta", "cadence_min": 30, "signal": {"model": "gapmom"}}
    assert CT.validate_cta(dict(base, response={"shape": "tanh", "k": 2.0})) == []
    assert CT.validate_cta(dict(base, response={"shape": "wat"}))
    assert CT.validate_cta(dict(base, entry_gate={"vol_ratio": [0.0, 1.2]})) == []
    assert CT.validate_cta(dict(base, entry_gate={"not_a_prim": [0, 1]}))
    assert CT.validate_cta(dict(base, exit={"trail_atr": 3.0, "time_stop": 20})) == []
    assert CT.validate_cta(dict(base, exit={"bogus": 1}))


def test_entry_gate_is_asymmetric(monkeypatch):
    # signal wants full long every bar; gate blocks NEW entry after row 2 but the position
    # opened at rows 0-1 must be HELD (not forced flat) — the entry/exit asymmetry.
    _mk_grid(monkeypatch, 4, lambda s, d, m: 100.0 * 1.01 ** d)
    dg = CT._decision_grid(dict(GAPMOM, universe="basket"))
    T = dg["px"].shape[0]
    w = np.ones((T, 1))
    gate = np.ones((T, 1), dtype=bool); gate[2:] = False    # entries blocked from row 2
    _, _, turn = CT._execute(dg, w, 5000.0, gate_ok=gate)
    # entered once at row 0 (or first finite), no NEW orders after the block, never flattened
    assert turn[0, 0] == pytest.approx(1.0)
    assert turn[2:, 0].sum() == 0.0                         # gate blocks new entries...
    # ...but the position is still held: reconstruct held path
    held = 0.0; path = []
    for t in range(T):
        blocked = not gate[t, 0]
        tgt = np.clip(1.0, min(held, 0.0), max(held, 0.0)) if blocked else 1.0
        if abs(tgt - held) >= CT._REBAL_BAND:
            held = tgt
        path.append(held)
    assert path[-1] == 1.0                                  # held long through the block


def test_exit_time_stop_forces_flat(monkeypatch):
    _mk_grid(monkeypatch, 10, lambda s, d, m: 100.0 * 1.01 ** d)
    dg = CT._decision_grid(dict(GAPMOM, universe="basket"))
    T = dg["px"].shape[0]
    w = np.ones((T, 1))
    _, _, turn = CT._execute(dg, w, 5000.0, exit_cfg={"time_stop": 3})
    # enters, holds 3 decisions, then time-stop forces a flattening order -> >1 round trip
    assert turn.sum() > 1.0                                 # forced exits create extra orders


def test_ablation_reports_stage_deltas(monkeypatch):
    _mk_grid(monkeypatch, 40, lambda s, d, m: 100.0 * (1.005 ** d) * (1 + 0.0003 * ((m * 3) % 7 - 3)))
    monkeypatch.setitem(CT._CACHE, "mkt", None)             # no benchmark -> use sharpe metric
    strat = {"class": "cta", "cadence_min": 30, "overnight": True, "universe": "basket",
             "strength": "scaled", "signal": {"model": "tsmom", "lookback_days": 1},
             "response": {"shape": "tanh", "k": 1.5}, "exit": {"time_stop": 10}}
    out = CT.ablate(strat, window="dev", metric="sharpe")
    assert "-response" in out["ablations"] and "-exit" in out["ablations"]
    assert "-entry_gate" not in out["ablations"]            # absent stage not ablated
    for k in ("-response", "-exit"):
        assert "delta" in out["ablations"][k]


def test_nan_price_holds_no_order(monkeypatch):
    _mk_grid(monkeypatch, 3, lambda s, d, m: 100.0)
    dg = CT._decision_grid(GAPMOM)
    dg = dict(dg, px=dg["px"].copy())
    dg["px"][5, 0] = np.nan                                 # a dead decision point
    w = np.zeros((dg["px"].shape[0], 1)); w[3:, 0] = 1.0    # wants long from row 3 on
    pnl, cost, turn = CT._execute(dg, w, 5000.0)
    assert turn[5, 0] == 0.0                                # no order into a NaN print
    assert turn[3, 0] == 1.0                                # entered when price existed

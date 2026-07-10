"""Pins for revexec.py — vol-scaled limit grid + TP touch-fill + the TRIPLE GATE."""
import numpy as np
import pandas as pd
import pytest

import revexec as RX


def _bars(rows):
    """rows: list of (date, bucket, close, high, low). Single name 'X'. Returns dict of frames."""
    idx = pd.MultiIndex.from_tuples([(d, b) for d, b, *_ in rows], names=["date", "bucket"])
    close = pd.DataFrame({"X": [r[2] for r in rows]}, index=idx)
    high = pd.DataFrame({"X": [r[3] for r in rows]}, index=idx)
    low = pd.DataFrame({"X": [r[4] for r in rows]}, index=idx)
    return close, high, low


def test_long_grid_fills_on_subsequent_low_and_tp_on_high():
    # signal at bucket0 (oversold). close=100, sigma=0.01 -> long limit at 100*(1-1*.01)=99.
    # bucket1 low=98.5 (<99) fills; bucket2 high=101 hits TP at 99*(1+2*.01)=100.98.
    close, high, low = _bars([
        ("d", 0, 100.0, 100.0, 100.0),
        ("d", 1, 99.5, 100.0, 98.5),
        ("d", 2, 100.5, 101.0, 99.0),
    ])
    sigma = pd.DataFrame({"X": [0.01, 0.01, 0.01]}, index=close.index)
    sig = pd.DataFrame({"X": [3.0, 0.0, 0.0]}, index=close.index)   # long trigger at bucket0
    r = RX.simulate(sig, close, high, low, sigma, thr=2.5,
                    offsets=(1.0,), tp=2.0, window=3, penetration=0.0, time_stop=3)
    assert r["n_fills"] == 1
    assert r["n_tp_hits"] == 1
    # PnL ~ tp*sigma = 2*0.01 = ~200 bps on the filled leg (minus nothing, gross)
    assert r["gross_bps"] > 150


def test_close_fill_stress_is_a_different_lower_path():
    # a case where entering at the touched level profits but entering at close does not
    close, high, low = _bars([
        ("d", 0, 100.0, 100.0, 100.0),
        ("d", 1, 100.0, 100.2, 99.0),   # dips to 99 (fills limit) then closes back at 100
        ("d", 2, 100.1, 100.3, 99.9),
    ])
    sigma = pd.DataFrame({"X": [0.01]*3}, index=close.index)
    sig = pd.DataFrame({"X": [3.0, 0.0, 0.0]}, index=close.index)
    touch = RX.simulate(sig, close, high, low, sigma, thr=2.5, offsets=(1.0,), tp=2.0,
                        window=3, penetration=0.0, time_stop=3)
    cfill = RX.simulate(sig, close, high, low, sigma, thr=2.5, offsets=(1.0,), tp=2.0,
                        window=3, penetration=0.0, time_stop=3, close_fill=True)
    # touch-fill enters at 99, close-fill enters at the confirming bucket close (100) -> worse entry
    assert touch["gross_bps"] != cfill["gross_bps"]
    assert cfill["gross_bps"] < touch["gross_bps"]


def test_penetration_blocks_a_graze():
    close, high, low = _bars([
        ("d", 0, 100.0, 100.0, 100.0),
        ("d", 1, 99.6, 100.0, 99.0),    # limit at 99.0 exactly; low==99.0 = graze
        ("d", 2, 100.0, 100.5, 99.5),
    ])
    sigma = pd.DataFrame({"X": [0.01]*3}, index=close.index)
    sig = pd.DataFrame({"X": [3.0, 0.0, 0.0]}, index=close.index)
    # limit = 100*(1-1*.01)=99.0. penetration 5bps requires low <= 99.0*(1-.0005)=98.95 -> graze blocked
    grazed = RX.simulate(sig, close, high, low, sigma, thr=2.5, offsets=(1.0,), tp=2.0,
                         window=3, penetration=5.0, time_stop=3)
    assert grazed["n_fills"] == 0
    # with no penetration requirement it fills
    filled = RX.simulate(sig, close, high, low, sigma, thr=2.5, offsets=(1.0,), tp=2.0,
                         window=3, penetration=0.0, time_stop=3)
    assert filled["n_fills"] == 1


def test_no_lookahead_only_future_buckets_fill():
    # the signal bucket's OWN low must NOT fill the entry (entry starts next bucket)
    close, high, low = _bars([
        ("d", 0, 100.0, 100.0, 98.0),   # big low in the SIGNAL bucket — must be ignored
        ("d", 1, 100.0, 100.0, 100.0),
        ("d", 2, 100.0, 100.0, 100.0),
    ])
    sigma = pd.DataFrame({"X": [0.01]*3}, index=close.index)
    sig = pd.DataFrame({"X": [3.0, 0.0, 0.0]}, index=close.index)
    r = RX.simulate(sig, close, high, low, sigma, thr=2.5, offsets=(1.0,), tp=2.0,
                    window=3, penetration=0.0, time_stop=3)
    assert r["n_fills"] == 0   # the 98 low was in the signal bucket, not tradeable post-signal


def test_records_emit_features_and_both_outcomes():
    # one long signal that fills at 99 (bucket1 low 98.5) and TPs; record must carry both
    # touch-fill and close-fill PnL + a feature column + fill flag.
    close, high, low = _bars([
        ("d", 0, 100.0, 100.0, 100.0),
        ("d", 1, 99.5, 100.0, 98.5),
        ("d", 2, 101.0, 101.5, 99.0),
    ])
    sigma = pd.DataFrame({"X": [0.01]*3}, index=close.index)
    sig = pd.DataFrame({"X": [3.0, 0.0, 0.0]}, index=close.index)
    feat = pd.DataFrame({"X": [0.7, 0.0, 0.0]}, index=close.index)   # a feature at the signal bucket
    recs = RX.simulate_records(sig, close, high, low, sigma, thr=2.5, offset=1.0, tp=2.0,
                               window=3, penetration=0.0, time_stop=3, features={"myfeat": feat})
    assert len(recs) == 1
    r = recs.iloc[0]
    assert r["side"] == 1 and r["filled"] == True
    assert abs(r["myfeat"] - 0.7) < 1e-9              # feature captured at signal bucket
    assert "touch_pnl" in recs and "close_pnl" in recs and "resid_z" in recs
    assert r["touch_pnl"] > r["close_pnl"] or r["close_pnl"] <= r["touch_pnl"]  # both present, comparable


def test_records_unfilled_signal_still_recorded():
    # a signal whose limit never fills must appear with filled=False (so the agent sees
    # non-fill rate per feature bucket, not just filled trades).
    close, high, low = _bars([
        ("d", 0, 100.0, 100.0, 100.0),
        ("d", 1, 100.0, 100.5, 99.9),   # never reaches 99.0 limit
        ("d", 2, 100.0, 100.2, 99.95),
    ])
    sigma = pd.DataFrame({"X": [0.01]*3}, index=close.index)
    sig = pd.DataFrame({"X": [3.0, 0.0, 0.0]}, index=close.index)
    recs = RX.simulate_records(sig, close, high, low, sigma, thr=2.5, offset=1.0, tp=2.0,
                               window=3, penetration=0.0, time_stop=3, features={})
    assert len(recs) == 1 and recs.iloc[0]["filled"] == False
    assert np.isnan(recs.iloc[0]["touch_pnl"])       # no fill -> no touch PnL
    assert np.isfinite(recs.iloc[0]["close_pnl"])    # close-fill (marketable) always available


def test_placebo_scramble_is_reported():
    # deterministic: real signal fires on a name that reverts; scramble breaks the pairing
    close, high, low = _bars([
        ("d", 0, 100.0, 100.0, 100.0),
        ("d", 1, 99.5, 100.0, 98.5),
        ("d", 2, 101.0, 101.5, 99.0),
    ])
    sigma = pd.DataFrame({"X": [0.01]*3}, index=close.index)
    sig = pd.DataFrame({"X": [3.0, 0.0, 0.0]}, index=close.index)
    r = RX.simulate(sig, close, high, low, sigma, thr=2.5, offsets=(1.0,), tp=2.0,
                    window=3, penetration=0.0, time_stop=3, placebo_seed=0)
    assert "placebo_bps" in r and "gross_bps" in r

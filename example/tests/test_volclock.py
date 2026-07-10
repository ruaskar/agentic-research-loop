"""Pins the volume-clock substrate. Synthetic OHLCV built inline (no real store).

The load-bearing seam is CAUSALITY: the bucket-size threshold V for day d must come from
day d-1's opening volume (never day d's own outcome). Boundary PLACEMENT uses day d's
volume as it accumulates (causal — cumulative-so-far is known at each minute); only the
THRESHOLD provenance is the lookahead risk, so that is what the seam guard pins.
"""
import numpy as np
import pandas as pd
import pytest

import volclock as VC


def _agg_from(spec: dict) -> pd.Series:
    """spec: {date: {mod: agg_volume}} -> Series indexed (date, mod)."""
    rows, vals = [], []
    for d, mm in spec.items():
        for m, v in mm.items():
            rows.append((pd.Timestamp(d).date(), m))
            vals.append(float(v))
    idx = pd.MultiIndex.from_tuples(rows, names=["date", "mod"])
    return pd.Series(vals, index=idx).sort_index()


def test_threshold_from_prior_session_and_edge_positions():
    # D1 first-5 (mods 570..574) agg sum = 100 -> V[D2] = 0.2*100 = 20
    # D2 agg = 10 per mod over 570..575 -> cumulative 10,20*,30,40*,50,60* -> bounds 571,573,575
    agg = _agg_from({
        "2025-01-06": {570: 20, 571: 20, 572: 20, 573: 20, 574: 20, 575: 5},   # first-5 sum=100
        "2025-01-07": {570: 10, 571: 10, 572: 10, 573: 10, 574: 10, 575: 10},
    })
    edges = VC.bucket_edges(agg, first_n=5)
    d2 = pd.Timestamp("2025-01-07").date()
    assert abs(edges[d2]["threshold"] - 20.0) < 1e-9
    assert edges[d2]["bounds"] == [571, 573, 575]
    # D1 has no prior session -> warmup, dropped
    assert pd.Timestamp("2025-01-06").date() not in edges


def test_common_clock_is_universe_not_per_name():
    # bucket_edges consumes the AGGREGATE volume -> one boundary set per date by construction.
    agg = _agg_from({
        "2025-01-06": {570: 25, 571: 25, 572: 25, 573: 25, 574: 25},   # first-5 sum=125 -> V=25
        "2025-01-07": {570: 25, 571: 25, 572: 25, 573: 25, 574: 25},
    })
    edges = VC.bucket_edges(agg, first_n=5)
    d2 = pd.Timestamp("2025-01-07").date()
    # boundaries are mods (shared across all names) — a single list, not per-symbol
    assert isinstance(edges[d2]["bounds"], list)
    assert all(isinstance(m, (int, np.integer)) for m in edges[d2]["bounds"])


def test_causal_seam_threshold_unchanged_when_day_d_volume_scaled():
    base = {
        "2025-01-06": {570: 20, 571: 20, 572: 20, 573: 20, 574: 20, 575: 5},
        "2025-01-07": {570: 10, 571: 10, 572: 10, 573: 10, 574: 10, 575: 10},
    }
    agg = _agg_from(base)
    d2 = pd.Timestamp("2025-01-07").date()
    v_before = VC.bucket_edges(agg, first_n=5)[d2]["threshold"]
    # scale ONLY day d's own volume 10x -> threshold (from prior day) must NOT change
    scaled = {k: (v if k != "2025-01-07" else {m: x * 10 for m, x in v.items()})
              for k, v in base.items()}
    v_after = VC.bucket_edges(_agg_from(scaled), first_n=5)[d2]["threshold"]
    assert abs(v_before - v_after) < 1e-9         # threshold provenance is prior-day -> causal


def test_build_bucket_panel_close_volume_and_no_seam():
    # 2 names over D1(prior)+D2; constant-price name B -> zero bucket return
    mods = [570, 571, 572, 573, 574, 575]
    rows = []
    for d in ("2025-01-06", "2025-01-07"):
        for m in mods:
            rows.append((pd.Timestamp(d).date(), m))
    idx = pd.MultiIndex.from_tuples(rows, names=["date", "mod"])
    # A ramps, B constant
    close = pd.DataFrame({"A": np.linspace(100, 111, len(idx)), "B": 50.0}, index=idx)
    vol = pd.DataFrame({"A": 5.0, "B": 5.0}, index=idx)      # agg = 10/mod
    agg = vol.sum(axis=1)
    edges = VC.bucket_edges(agg, first_n=5)                  # V[D2]=0.2*(5*2*... ) see below
    panel = VC.build_bucket_panel(close, vol, edges)
    # constant-price B has zero bucket return everywhere (no seam manufacturing)
    assert np.allclose(panel["ret"]["B"].dropna().to_numpy(), 0.0)
    # bucket volume is a positive sum; close is a real price
    assert (panel["volume"]["A"].dropna() > 0).all()
    assert (panel["close"]["A"].dropna() > 0).all()
    # panel index is (date, bucket) and only the clocked (non-warmup) day survives
    assert set(panel["close"].index.get_level_values("date").unique()) == {
        pd.Timestamp("2025-01-07").date()}

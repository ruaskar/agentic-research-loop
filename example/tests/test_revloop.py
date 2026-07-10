"""Tests for revloop — research-loop validity & budget primitives (the structural upgrades
after the reversal arc). Each is a known-answer test: the enslab fiasco was a SCRATCH harness
shipping a fake number, so these primitives must themselves be proven."""
import numpy as np
import pandas as pd
import pytest

from revloop import (
    dispersion_ok, placebo_scramble, behavioral_corr, walk_forward_folds,
)


def _panel(vals):
    """(date,bucket) x name panel from a 2D array; 3 names, index = 2 dates x rows."""
    n_rows = vals.shape[0]
    idx = pd.MultiIndex.from_arrays(
        [np.repeat(["d1", "d2"], n_rows // 2), np.arange(n_rows)], names=["date", "bucket"])
    return pd.DataFrame(vals, index=idx, columns=["A", "B", "C"])


# ---------------- degeneracy guard (the enslab +5.62 bug) ----------------
def test_dispersion_ok_flags_collapsed_panel():
    # a near-zero panel (row-std ~3e-4, like the fitted-NNLS fair price) is degenerate
    collapsed = _panel(np.full((4, 3), 1.0) + np.random.default_rng(0).normal(0, 3e-4, (4, 3)))
    assert dispersion_ok(collapsed, min_row_std=1e-2) is False


def test_dispersion_ok_passes_real_panel():
    real = _panel(np.array([[1.0, -1.0, 3.0], [2.0, -2.0, 0.5],
                            [0.3, 4.0, -1.0], [-2.0, 1.0, 2.0]]))
    assert dispersion_ok(real, min_row_std=1e-2) is True


# ---------------- matched placebo BY CONSTRUCTION ----------------
def test_placebo_unknown_kind_raises():
    sig = _panel(np.arange(12.0).reshape(4, 3))
    with pytest.raises(ValueError):
        placebo_scramble(sig, kind="whatever")          # must NAME the artifact class


def test_placebo_shuffles_within_date_preserving_values():
    sig = _panel(np.arange(12.0).reshape(4, 3))
    sc = placebo_scramble(sig, kind="scoring", seed=1)
    # each date's multiset of values is preserved; ordering changed
    for d in ("d1", "d2"):
        a = np.sort(sig.xs(d, level="date").to_numpy().ravel())
        b = np.sort(sc.xs(d, level="date").to_numpy().ravel())
        assert np.allclose(a, b)
    assert not sc.equals(sig)                            # actually scrambled


def test_placebo_does_not_leak_across_dates():
    # d1 all 0, d2 all 100 -> after within-date shuffle each date keeps its own values
    vals = np.vstack([np.zeros((2, 3)), np.full((2, 3), 100.0)])
    sc = placebo_scramble(_panel(vals), kind="conditioning", seed=2)
    assert (sc.xs("d1", level="date").to_numpy() == 0).all()
    assert (sc.xs("d2", level="date").to_numpy() == 100).all()


# ---------------- behavioral novelty (outcome-space, not text) ----------------
def test_behavioral_corr_detects_clone_and_orthogonal():
    base = _panel(np.array([[1.0, 2, 3], [4, 5, 6], [1, 3, 2], [6, 4, 5]]))
    clone = base * 2.0                                   # monotone -> |spearman| ~ 1
    orth = _panel(np.array([[3.0, 1, 2], [5, 6, 4], [2, 1, 3], [4, 5, 6]]))
    per, mx = behavioral_corr(base, {"clone": clone, "orth": orth})
    assert per["clone"] > 0.9
    assert per["orth"] < per["clone"]
    assert mx == pytest.approx(max(per.values()))


# ---------------- walk-forward vault budget (disjoint blocks on fixed data) ----------------
def test_walk_forward_disjoint_blocks_and_embargo():
    dates = [f"2025-{m:02d}-01" for m in range(1, 13)]   # 12 sessions
    folds = walk_forward_folds(dates, n_folds=3, embargo=1)
    assert len(folds) == 3
    test_blocks = [t for _, t in folds]
    # disjoint test blocks
    seen = set()
    for tb in test_blocks:
        assert not (set(tb) & seen)
        seen |= set(tb)
    # every train ends at least `embargo` before its test starts (no adjacency leak)
    for train, test in folds:
        if train:
            assert train[-1] < test[0]
            gap = dates.index(test[0]) - dates.index(train[-1])
            assert gap >= 1 + 1                          # embargo(1) + the boundary step
    # expanding train
    assert len(folds[0][0]) < len(folds[2][0])


def test_walk_forward_covers_tail():
    dates = list(range(20))
    folds = walk_forward_folds(dates, n_folds=4, embargo=0)
    assert folds[-1][1][-1] == 19                        # last fold reaches the final date

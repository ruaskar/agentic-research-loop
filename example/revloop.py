"""Research-loop validity & budget primitives (the structural upgrades after the reversal arc).

These exist because the loop killed bad ideas well but shipped PROCESS failures: a scratch
harness faked a number (enslab +5.62 from rescaling a collapsed panel), placebos were run by
hand and mismatched the artifact, novelty was judged on text not behavior, and the vault was
spent with no budget. Each primitive is small and known-answer tested (test_revloop.py) so a
harness bug cannot reach a research number silently. See reference_osq_research_loop_synthesis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------- degeneracy guard (the enslab +5.62 bug class) ----------------
def dispersion_ok(panel: pd.DataFrame, min_row_std: float = 1e-2) -> bool:
    """True iff the panel has real cross-name dispersion. A fitted/composite signal whose
    weights collapsed to ~0 is a near-constant panel; a per-row z-scorer then rescales that
    noise into a spurious 'beat'. Guard: the MEDIAN per-row (per date,bucket) cross-name std
    must exceed min_row_std. Call before scoring any fitted/composite signal."""
    row_std = panel.std(axis=1)
    med = float(np.nanmedian(row_std.to_numpy()))
    return bool(np.isfinite(med) and med > min_row_std)


# ---------------- matched placebo BY CONSTRUCTION ----------------
_PLACEBO_KINDS = {"scoring", "conditioning", "forecast"}


def placebo_scramble(sig: pd.DataFrame, kind: str, seed: int = 0) -> pd.DataFrame:
    """Return a within-date scrambled copy of `sig`. `kind` MUST name the artifact feared so
    the placebo matches it (feedback_placebo_must_match_artifact):
      - "scoring"/"conditioning": shuffle values within each date across names -> catches
        IC/scoring-noise and feature-conditioning artifacts.
      - "forecast": the WRONG-FORECAST placebo (same mechanic here — within-date value shuffle
        breaks the signal->outcome link) for level/execution 'edges'.
    Unknown kind raises: you cannot score without declaring the fear. Each date keeps its own
    value multiset (no cross-date leakage)."""
    if kind not in _PLACEBO_KINDS:
        raise ValueError(f"placebo kind must name the artifact class {sorted(_PLACEBO_KINDS)}, got {kind!r}")
    rng = np.random.default_rng(seed)
    out = sig.copy()
    for _, blk in sig.groupby(level="date"):
        v = blk.to_numpy()
        flat = v.ravel().copy()
        rng.shuffle(flat)
        out.loc[blk.index] = flat.reshape(v.shape)
    return out


# ---------------- behavioral novelty (outcome space, not text) ----------------
def behavioral_corr(base: pd.DataFrame, cand: dict[str, pd.DataFrame]):
    """Behavioral novelty in OUTCOME space: for each candidate, the mean over dates of the
    |cross-name Spearman rank correlation| vs `base`. Clone ~1, orthogonal ~0. This is the
    novelty signal to feed the proposer — text-embedding distance (~0.07) is on the floor and
    misses that fz1~relloser behaves 0.93-identically. Returns (per_name dict, max)."""
    per = {}
    for name, c in cand.items():
        b, x = base.align(c, join="inner")
        # rank across NAMES within each row (date,bucket) — that is how these signals tilt the
        # cross-section; then Spearman over the pooled row-ranks measures behavioral overlap.
        br = b.rank(axis=1).to_numpy().ravel()
        xr = x.rank(axis=1).to_numpy().ravel()
        ok = np.isfinite(br) & np.isfinite(xr)
        if ok.sum() >= 3 and np.std(br[ok]) > 0 and np.std(xr[ok]) > 0:
            per[name] = float(abs(np.corrcoef(br[ok], xr[ok])[0, 1]))
        else:
            per[name] = float("nan")
    mx = max((v for v in per.values() if np.isfinite(v)), default=float("nan"))
    return per, mx


# ---------------- walk-forward vault budget (disjoint blocks on fixed data) ----------------
def walk_forward_folds(dates, n_folds: int, embargo: int = 0):
    """Expanding-train / disjoint-test blocks over an ordered `dates` list — multiple
    confirmation surfaces without new data (the vault-budget fix; the concentrated vault was
    spent in 2 touches). The last n_folds*block dates are cut into n_folds contiguous test
    blocks; each fold trains on everything up to `embargo` sessions BEFORE its test block (no
    train row adjacent to a test row = no overlap-return leak). Returns [(train, test)]."""
    dates = list(dates)
    n = len(dates)
    if n_folds < 1 or n_folds > n:
        raise ValueError(f"n_folds {n_folds} out of range for {n} dates")
    block = n // (n_folds + 1)                       # reserve ~1 block worth for the first train
    if block < 1:
        raise ValueError(f"too few dates ({n}) for {n_folds} folds")
    start = n - n_folds * block                      # first test index; tail fully covered
    folds = []
    for i in range(n_folds):
        t0 = start + i * block
        t1 = n if i == n_folds - 1 else t0 + block   # last fold absorbs the remainder -> tail
        test = dates[t0:t1]
        train_end = t0 - embargo                      # embargo gap before the test block
        train = dates[:max(0, train_end)]
        folds.append((train, test))
    return folds

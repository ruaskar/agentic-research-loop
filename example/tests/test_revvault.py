"""Pins for revvault.vault_loo (promoted r12 gate-hardness harness)."""
import numpy as np
import pandas as pd
import pytest

import revcore as RC
import revvault as RV
from devtools import DEV_END, GATE_END

DEV_END = pd.Timestamp(DEV_END)
GATE_END = pd.Timestamp(GATE_END)
N_NAMES = 40


def _panel(seed=0, n=520):
    # span DEV(<=2025-07-23) + GATE(<=2026-02-20) + VAULT(>2026-02-20)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-06-03", periods=n)
    cols = [f"n{i:02d}" for i in range(N_NAMES)]
    ret = pd.DataFrame(rng.standard_normal((n, N_NAMES)) * 0.02, index=dates, columns=cols)
    C = 100.0 * (1.0 + ret).cumprod()
    S = pd.DataFrame(1.0, index=C.index, columns=C.columns)
    return C, S, rng, dates, cols


def test_noise_feature_has_near_zero_vault_loo_delta():
    C, S, rng, dates, cols = _panel(0)
    H = 1
    y = RC.fwd_ret(C, S, H)
    real = y + 0.01 * pd.DataFrame(rng.standard_normal(y.shape), index=y.index, columns=cols)
    noise = pd.DataFrame(rng.standard_normal(y.shape), index=y.index, columns=cols)
    out = RV.vault_loo({"real": real, "noise": noise}, C, S, H)
    # dropping the pure-noise feature barely changes vault IC
    d_noise = out["loo"]["noise"]["d_vault_ic"]
    d_real = out["loo"]["real"]["d_vault_ic"]
    assert abs(d_noise) < 0.02
    # dropping the real feature hurts vault more than dropping noise
    assert d_real > d_noise


def test_real_feature_positive_vault_and_helps():
    C, S, rng, dates, cols = _panel(1)
    H = 1
    y = RC.fwd_ret(C, S, H)
    real = y + 0.01 * pd.DataFrame(rng.standard_normal(y.shape), index=y.index, columns=cols)
    out = RV.vault_loo({"real": real}, C, S, H)
    assert out["full"]["vault"]["ic"] > 0
    assert out["loo"]["real"]["d_vault_ic"] > 0     # dropping the only real feature hurts


def test_deterministic():
    C, S, rng, dates, cols = _panel(2)
    H = 1
    y = RC.fwd_ret(C, S, H)
    f = y + 0.01 * pd.DataFrame(rng.standard_normal(y.shape), index=y.index, columns=cols)
    a = RV.vault_loo({"f": f}, C, S, H)
    b = RV.vault_loo({"f": f}, C, S, H)
    assert a["full"]["vault"]["ic"] == b["full"]["vault"]["ic"]

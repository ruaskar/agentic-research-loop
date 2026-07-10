# The mean-reversion arc — findings & results

**11 machine-gated rounds · 37 proposals · 11 selections (30%) · every number below is quoted
from `runs/LEDGER.jsonl` / the run JSONs — the ledger's digit-guard rejects any number an
agent did not machine-extract from a completed run.**

The arc's shape is the loop's pitch: two full rounds of zero survivors, one artifact caught by
a control round, then a skeleton that certified on the untouched hold-out and compounded
through four refinement rounds — with the execution layer refuted twice by placebo along the way.

---

## The funnel

| # | round | proposals → selected | verdict (from the gated lesson) |
|---|-------|---------------------|--------------------------------|
| 1 | `rev_daily_r1` | 7 → **0** | ALL sign-flip DEV→GATE (gate_ic −0.018 to −0.038). Single-sector daily panel is regime-dominated; neither trend nor reversal holds sign. |
| 2 | `rev_intraday_r1` | 7 → **0** | All die the skip-bucket control (stripped gate_ic ~0.001). The "signal" was a **price-construction artifact**: close-to-close positive, VWAP-executed flips negative. |
| 3 | `rev_intraday_microcontrol` | control round | Confirmed it: `-rank(br_1)` SELECTs at gate_ic 0.046, then skip-bucket AND lagged-feature both collapse it to 0.002. KILLED. |
| 4 | `rev_skeleton` | 1 → **1** | The pivot: single-instrument **residual** mean-reversion — fade idiosyncratic overshoot after removing QQQ/SPY/sector beta. Registered rich to the semantic archive. |
| 5 | `rev_pipeline_vault` | 2 → **2** | First clean OOS edge, params frozen before the read: **+6.788 bps** gross close-fill (concentrated mid-tier non-ETF), **+7.902 bps** (semi-equipment). Net-positive at 1 bp spread. |
| 6 | `rev_integrated` | 1 → **1** | Sign-confirmed fade + thin participation, longer horizon: vault **+10.89 bps** gross close-fill. ETF-exclude beat include at every liquidity tier. |
| 7 | `exec_research` | 2 → 1 | Passive-fill "+5 bps lift" **FAILED the wrong-forecast placebo** (scrambled lift ≥ real) — mechanical level-to-close offset, not alpha. The taker baseline IS the edge. |
| 8 | `rev_featgen` | 3 → **1** | Blind feature-gen winner: **`relloser_fade`** — fade only cross-sectional relative losers. GATE **+13.925 bps** close-fill, ~2× incumbent, placebo-clean, orthogonal. |
| 9 | `rev_ensemble` | 3 → 1 | **Equal-weight beats fitted**: NNLS/ridge collapse at the noise floor; binary beats conviction weighting. |
| 10 | `rev_pca` | 5 → **2** | Don't fight collinearity — model it: PC1 = consensus fade; the gain is the **orthogonal axis** (relloser residualized on PC1); PC1+orth beats equal-weight every walk-forward fold. |
| 11 | `exec_conditional` | 3 → 1 | Conditional execution loses to take-once-hold. KEY: a scale-in that beat baseline **and passed a path-shuffle placebo** was still a fill artifact (below-close entry capture). |

## What the agents actually generated (the feature record)

Round 1 — daily cross-sectional (all rejected, sign-flip):
`-rankday(r_5d)` · `-rankday(r_1d)` · `-rankday(chan_20d)` · `-rankday(r_5d)*rankday(r_60d)` ·
`-rankday(max(dd_hi20,−3))` · `-rankday(ma_gap_20)` · `-rankday(ma_gap_20)*clip(vol_ratio,.5,2)`

Round 2 — intraday volume-clock (all rejected, construction artifact):
`-rankday(bchan_12)` · `-zday(bmagap_12)` · `-zday(bdd_hi24/max(bvol_ratio,.5))` ·
`-zday(bmagap_24)*clip(1−tod,0,1)` · `-zday(br_6−br_1)` · channel⋀magap confirm · dd12-thin reload

The survivors:
- **skeleton**: `-zscore_own(trailing_K_residual_cum)`, residual = ret − β·[QQQ, SPY, sector]
- **integrated**: `fade_z_1 where sign(fz1)==sign(fz2) and participation<1.0`, z≥2.5, H=8 volume buckets
- **relloser_fade**: `fade_z_1.where(xrank_resid < −0.2, 0)` — peers anchor fair value
- **relloser_orth / PC1+orth**: the relative-loser axis residualized on the consensus-fade PC1

Universe: **81 names, liquidity tiers T3–7, ETF-members excluded** (index-arb kills idio overshoot).

## The headline numbers (all close-fill, gross; net-positive at 1 bp spread)

| stage | window | bps/trade |
|---|---|---|
| skeleton, concentrated | untouched vault (one-shot OOS) | **+6.788** |
| skeleton, semi-equipment | vault | **+7.902** |
| integrated recipe | vault | **+10.89** |
| relloser_fade | sealed GATE | **+13.925** |

Honestly not claimed: capacity / bps-per-day (trade frequency was not a certified quantity in
these rounds), and anything past the vault read — the vault is touched once, then re-sealed.

## What the discipline caught (the part worth interviewing on)

1. **Two placebo kills in execution** — including one (round 11) that *passed* a path-shuffle
   placebo and was still exposed as a fill artifact by decomposing the lift into below-close
   entry capture. A placebo must match the artifact's geometry, not just exist.
2. **A control round (3) purpose-built to kill round 2's survivor** — and it did, two ways.
3. **Fitted weights lost to equal-weight** at this n (round 9) — the honest ensemble answer.
4. **Every dead end is in the ledger** with its refuting number, so no later round re-derives
   it: the semantic novelty gate checks each new proposal against exactly this record.

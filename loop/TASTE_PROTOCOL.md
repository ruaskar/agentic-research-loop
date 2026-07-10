# TASTE_PROTOCOL — pre-registered suspicion for proposer and controller

The loop's history shows that ideas rarely die from being *wrong*; they die from a small set of
recurring verification holes. A researcher's "taste" is pattern-matching against those holes
*before* spending a run. This protocol makes taste executable: every proposal must clear the
three contracts below, and the controller adjudicates against the failure-pattern library.

## Contract 1 — Effect-size-first triage (arithmetic before code)

Every proposal MUST open with a back-of-envelope block, each factor cited or marked ESTIMATE:

```
edge_ceiling_bps:   <the most the effect can pay, from the corpus or a calibration>
event_frequency:    <qualifying events per week/month, from the gate's base rate>
cost_floor_bps:     <spread + fees + slippage floor for the intended fills>
survival_check:     edge_ceiling > 2 x cost_floor ?   (if not: dead on arithmetic, no run)
capacity_note:      <who is on the other side, and why do they keep paying?>
```

A proposal whose survival_check fails is rejected without a harness run. A proposal without a
capacity_note (an economic mechanism naming the counterparty) is flagged STATISTICAL-UNTIL-
EXPLAINED and deprioritized against mechanism-backed peers.

## Contract 2 — Falsification-first ("what would make this wrong?")

Every proposal MUST name, before the harness runs:
1. its OWN strongest refutation (the single most likely reason the result is fake), and
2. the cheapest test that would expose it.

Proposals without this section are bounced by the gate. History: the flagged-risk sections of
past proposals were where the real findings lived — one flagged lookahead proved benign, one
flagged composition died on adverse selection; both were resolved in a single controller pass
because the proposal had already localized the doubt.

## Contract 3 — Distribution, not point (regime humility)

Any headline metric MUST ship with its distribution across sub-windows (rolling/expanding
splits), not a single split. A single-split success may be regime luck; the loop has measured a
model whose single-split OOS r² was positive while its internal-split r² was negative. Report
median + IQR across windows; a metric whose sub-window median disagrees in sign with its
headline is INCONCLUSIVE, not confirmed.

## The failure-pattern library (controller adjudication checklist)

Before adopting any agent claim, the controller matches it against these named patterns —
each one has killed at least one plausible-looking result in this loop's history:

| # | pattern | the tell | the test |
|---|---------|----------|----------|
| P1 | MEAN-MEDIAN DIVERGENCE | mean >> median; a few events carry the average | report median beside mean, always; top-k-trim |
| P2 | HINDSIGHT MAX | any per-event max/argmax statistic (peak, best exit) | sign/direction placebo: randomize direction, re-take the max — E[max] > 0 for pure noise |
| P3 | PLACEBO-MECHANICS | raw improvement > 0, but a scrambled-signal control matches it | the placebo must share the artifact's geometry (same grid, same days) |
| P4 | CALIBRATION ≠ P&L | quoting a measurement (impact, response) as a trade result | re-derive as the actual trade with entry/exit/cost |
| P5 | SELECTION-ANCHORED FORECAST | a conditional forecast anchored on the statistic that defined the selection | the gate guarantees a large anchor, not a large target; score on the gated population |
| P6 | LOOKAHEAD IN THE GATE | any trailing threshold whose basis could include the future | future-perturbation self-test: perturb a future value, assert today's decision unchanged |
| P7 | FLOOR-ONLY REASONING | "unfilled = baseline, so it can't lose" | the FILLED branch needs its own adverse-selection test; the floor protects only one branch |
| P8 | CROSS-GATE TRANSFER | composing numbers measured under different gates | re-measure the composition under the single gate it will trade |
| P9 | UNMEASURED RESIDUAL | routing events to a variant measured only on an overlapping superset | measure the residual stratum itself before shipping it |
| P10 | NEUTRALIZATION MIRAGE | a cross-sectional story whose return dies when factor-neutralized | build the neutral book beside the raw one; directional ≠ cross-sectional |
| P11 | SNAPSHOT BACKPROJECTION | a current snapshot of a time-varying quantity used as a historical series | point-in-time provenance for every input: when was each value knowable? |
| P12 | IN-SAMPLE MIRROR | "reverse of a loser = winner" on a selected universe | broad OOS; a mirror inherits the selection |
| P13 | LINEAR ENTRY OF A THRESHOLD EFFECT | fitting w·x when the response is flat-then-spike | bin the response first; enter features in their measured shape |
| P14 | GATE REUSE | testing candidates serially against the hold-out | admission is in-sample-internal; the hold-out is touched once, jointly |
| P15 | EFFECTIVE-N ILLUSION | many trades clustering into few independent bets | cluster t-stats by day (or the true independence unit) |

Rule of use: the controller states WHICH patterns it checked and what each test showed. A claim
adopted without naming its checked patterns is a protocol violation. New kills that don't match
an existing pattern get a new row — the library grows only from measured failures, never from
speculation.

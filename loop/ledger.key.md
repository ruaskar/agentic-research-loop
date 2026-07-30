# ledger.py — bounded research ledger + generalizer gate

## Purpose
Core ledger system: schema-enforced entries for research runs, with deterministic machine metrics extraction, integrity gates (no fabricated digits), and char-cap autofit. The LEDGER.jsonl is the single source of truth for prior run summaries fed to the synthesizer.

## Key functions
- **machine_metrics(run_json, fname)**: deterministic metric string (counts + headline numbers). Extracts:
  - proposals: selected count, per-proposal name:metric + extra fields
  - disclosure: `n_trials=<len(disclosure)>` (DSR honest N) + `mode=<config.mode>` when present (additive, legacy-safe via .get())
  - joint/baseline/books/stats: dSharpe, sharpe, nav metrics
  - Returns pipe-separated string or "(no extractable metrics)"
- **validate_entry(entry, metrics)**: generalizer GATE — checks field presence, char caps (lesson/untested/dead-ends), NO FABRICATED DIGITS (every 2+ digit or decimal in prose must appear literally in metrics)
- **fit_entry(entry)**: auto-trim to caps at whitespace boundaries (preserves integrity, never mid-token)
- **load_ledger()**: parse LEDGER.jsonl (idempotent, last entry per run wins)
- **append_entry()**: gate + append to LEDGER.jsonl
- **render_ledger()**: bounded brief (ledger entries grouped by family)
- **main(argv)**: CLI subcommands: metrics/append/render/selftest

## Schema (LEDGER.jsonl)
Each line: `{"run": "run_*.json", "family": "...", "lesson": "...", "untested": "...", "dead_ends": [...], "metrics": "..."}`
- metrics: auto-inserted from machine_metrics() at append time (self-contained, reproducible)

## Caps
- lesson: 280 chars
- untested: 200 chars  
- dead_ends: list, <=4 items, each <=120 chars

## Tests
- **selftest subcommand**: assertion that disclosure list + config.mode flow into machine_metrics output (TDD)
- **legacy invariance**: 11 historical run JSONs (no disclosure key) must produce identical output (no n_trials regression)

## Changed 2026-07-30
- Added selftest subcommand + disclosure tokens (n_trials, mode) to machine_metrics()

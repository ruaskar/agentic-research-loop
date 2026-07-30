# hypothesis_synth.py — memory layer digest for research loop

## Purpose
Deterministically compiles prior run history into a bounded memory corpus (what was SELECTED, what was REJECTED, standing negatives, PnL decomposition). A synthesizer subagent then turns this digest into the next hypothesis sheet — so the loop compounds knowledge instead of re-deriving.

## Key functions
- **_selkey(p)**: extract compact record from a proposal dict (name, formula/label, verdict, selected flag, metric, extra fields)
- **digest_runs(runs_dir)**: read all run_*.json files and build corpus dict:
  - families: per-category verdicts (selected/rejected lists)
  - validated_negatives: curated dead-end learnings
  - pnl_decomposition: structural PnL insights
  - runs_seen: list of processed run filenames
  - Per-run disclosure/mode tokens: `n_trials=<count> mode=<config.mode>` appended to each proposal's "extra" field when present (additive, .get()-guarded for legacy runs)
- **render_corpus(corpus)**: markdown brief of families, per-family verdicts, standing negatives
- **render_bounded(runs_dir)**: ledger-prioritized brief (LEDGER entries first, raw digest only for unledgered runs) — keeps memory flat as rounds accumulate
- **main(argv)**: CLI subcommands: digest/--bounded

## Schema usage
- Reads run_*.json from _runs/ (or custom runs_dir)
- Consumes optional "disclosure" list and "config.mode" from run json
- Produces corpus dict (used by render_corpus/render_bounded)

## Changed 2026-07-30
- Added disclosure/mode token flow to per-run digest (in if "proposals" block)
- Tokens appended to proposal "extra" field when disclosure list present

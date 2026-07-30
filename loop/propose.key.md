# propose.key.md

**Purpose:** LLM feature-proposer loop — orchestrates the creative core (Phase 2). Each round a real LLM pre-registers a new feature formula → safe-expression + PIT gate (`exprc`) → AST-canonical novelty dedup → seed-banded dSharpe score on the real opening_scalp gbt. Supports pre-registered (subagent) proposals and blind/adaptive modes.

**Key public surface:**
- `run(rounds, seeds, start, end, model, backend, proposals_in, capital, gate, budget, target_name, mode) -> dict` — main entry point.
- `canonical_key(formula, horizon) -> str` — AST-canonical dedup key (constants → 'C', commutative operands sorted).
- `main(argv)` — CLI entry with `--target`, `--mode`, `--gate`, `--proposals`, etc.

**Structural invariants (Task 4a):**
- Prompt rendered from `render_system_prompt(target)` / `render_user_prompt(shown, mode, outcomes)` — no hand-written `_SYS` / `_user_prompt` / `_ALLOWED`.
- Gate guard fires BEFORE `_load`: `--gate` without `--proposals` → `SystemExit`.
- `disclosure` ledger: one record per proposal **that reaches scoring** — its length is the honest trial count N for downstream Deflated-Sharpe. `llm-error` / `unparseable` rounds land in `proposals` but get NO disclosure record (by design: they never reached scoring, so they must not inflate N). Consequence: `len(disclosure) ≤ len(proposals)`; join the two by `round`+`name`, never positionally. `config.mode` is `"blind"` | `"adaptive"` | `"pre-registered"`.
- Scoring math (`_harvest_sharpes`, `_sharpe`, `_equity`, `_load`, `base_means`, cost model) byte-identical to pre-task except `by_col` → `target` threading.

**Output JSON keys (downstream consumers):** `proposals[].name/verdict/selected/dSharpe`, `baseline.sharpe_mean`, `selected`, `combined`, `disclosure`, `config.mode` — all present.

**Dependencies:** `exprc.safe_feature`, `costmodel.net_of_cost`, `target.get_target`, `promptrender.render_system_prompt/render_user_prompt/history_hash`.
**Data deps (gbt scoring):** `opening_scalp_panel140.parquet`, `opening_scalp_panel.parquet`, `opening_scalp_horizon_window140.parquet` under `_BT` — not present on this machine; gate guard + pure-logic tests run without them.

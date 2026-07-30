# devtools.py — key

**Role:** The tool-using DEV-sandbox agent's environment. Provides physical lookahead-freedom by writing temporally-truncated parquet copies (dates <= DEV_END) into a workspace dir. Exposes four CLI/function tools: `build_dev_extract`, `tool_stats`, `tool_corr`, `tool_devscore`.

**Contract surface:** `tool_schema()` — the tool-agent's view of the input contract. Rendered from `render_tool_schema(get_target("opening_scalp"), window_note=...)`. No hand-copied column list; no inline descriptions; no second copy of the grammar or FORBIDDEN line. Window note is devtools' concern (window discipline belongs here, not in the contract renderer).

**Safe-feature calls:** all three tool functions (`tool_stats`, `tool_corr`, `tool_devscore`) call `safe_feature(formula, _t.input_names(), _t.outcome_names())` where `_t = get_target("opening_scalp")`. No `_ALLOWED` list, no `_fields()` shim.

**Windows (user policy 2026-07-02, 60/25/15 over 583 dates):**
- DEV   .. 2025-07-23   (agent sandbox, burnable)
- GATE  .. 2026-02-20   (sealed; orchestrator-only)
- VAULT .. 2026-06-29   (untouched until certification)

**Key dependencies:** `target.get_target`, `promptrender.render_tool_schema`, `exprc.safe_feature`, `costmodel.net_of_cost`. No dependency on `agenticresearch.strategies` (removed Task 4b).

**Last updated:** 2026-07-30 (Task 4b: second-surface migration + broken safe_feature call sites fixed)

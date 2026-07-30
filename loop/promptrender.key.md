# promptrender.py

**Purpose:** Renders the LLM proposer's system prompt and the dev-sandbox tool-schema FROM the machine contract (`ResearchTarget` + `grammar_spec()`). Eliminates hand-transcribed prose that drifts across files; a new strategy = register a target, no prompt authoring.

**Exports:**
- `render_system_prompt(target)` → str — proposer system prompt: framing, input columns, grammar, forbidden columns, reply schema JSON template.
- `render_tool_schema(target, window_note="")` → str — tool-agent schema surface (same contract, tool framing). `window_note` is caller-supplied (devtools owns window discipline).
- `render_user_prompt(tried, mode, outcomes)` → str — blind mode: formulas+mechanisms only, no outcomes; adaptive mode: outcomes visible (raises ValueError if outcomes is None).
- `history_hash(tried)` → 12-hex str — sha256 of canonical tried-set, stored per disclosure record for reproducibility.

**Contract guarantee:** Both `render_system_prompt` and `render_tool_schema` pass the bidirectional `_assert_surface` check: every input column compiles through `compile_expr`, every accepted name appears in text, all grammar functions appear, forbidden columns appear only in the FORBIDDEN section.

**Self-test:** `PYTHONUTF8=1 python loop/promptrender.py` prints `promptrender selftest: ALL PASS`.

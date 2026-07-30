# test_promptrender.py

**Purpose:** Bidirectional prompt↔enforcement contract test for `promptrender.py`. Verifies that every input column named in a rendered surface compiles through `compile_expr`, every accepted name appears in the surface, every grammar function appears, forbidden columns appear only in the FORBIDDEN section, and blind mode emits no outcome tokens.

**Surfaces tested:** `render_system_prompt` AND `render_tool_schema` — both checked via shared `_assert_surface()` helper so neither surface can drift independently.

**Key assertions:**
- `_assert_surface(text, t, label)` — bidirectional check on any rendered surface
- blind mode regex: no `dSharpe|Sharpe|baseline|SELECTED|rejected|verdict` tokens
- `render_user_prompt([], "blind")` → "FIRST" in output (first-round path)
- adaptive without outcomes raises `ValueError`
- `history_hash` is deterministic, 12-hex, order-sensitive

**Run:** `PYTHONUTF8=1 python loop/tests/test_promptrender.py` prints `test_promptrender: ALL PASS`.

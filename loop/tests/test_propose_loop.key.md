# test_propose_loop.key.md

**Purpose:** Pure-logic tests for `propose.py` orchestration invariants — no market data required.

**Tests:**
- `test_canonical_dedup`: verifies AST-canonical dedup key collapses constant variants and commutative operands, separates non-commutative ops, horizon-distinguishes, and falls back stably on unparseable input.
- `test_gate_guard`: verifies the sealed-gate guard fires (before `_load`) when `--gate` is passed without `--proposals`, and when finals count exceeds budget.
- `test_prompt_channel_blind`: verifies the blind user prompt never leaks outcomes, and that `propose.py` no longer contains `_SYS` / "Learn from what added Sharpe".

**Run:** `PYTHONUTF8=1 python loop/tests/test_propose_loop.py`
**Expected output:** `test_propose_loop: ALL PASS`

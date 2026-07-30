# loop/target.py — Key File

## Purpose
Machine-readable contract for research strategies. Single source of truth for column universe, forbidden lists, grammar, and reply schemas. Replaces NINE hand-copies (grep-verified 2026-07-30) across propose.py (4), exprc.py (1), devtools.py (4) that drifted independently.

## Core Classes

### ColumnSpec (frozen dataclass)
- `name: str` — column identifier
- `description: str` — one-line meaning (required for renders)
- `role: str` — 'input' (proposable, known pre-decision) or 'outcome' (forbidden, realized/forward)
- `__post_init__`: validates role ∈ {input, outcome}

### ResearchTarget (frozen dataclass)
- `name: str` — target identifier
- `framing: str` — 2–4 sentences of strategy context (the ONLY free prose)
- `columns: tuple[ColumnSpec, ...]` — full PIT dictionary
- `output_schema: dict[str, str]` — reply-JSON key → one-line meaning
- `horizon_range: tuple[int, int] | None` — e.g. (1, 30) or None if horizon not a knob
- Methods:
  - `input_names() → list[str]`: columns with role='input'
  - `outcome_names() → list[str]`: columns with role='outcome'
- `__post_init__`: validates horizon_range requires 'horizon' in schema; no duplicate names

## Module Functions
- `register_target(t: ResearchTarget) → ResearchTarget`: adds to _REGISTRY; raises ValueError if duplicate
- `get_target(name: str) → ResearchTarget`: retrieves from _REGISTRY; raises KeyError if missing

## Instances
- `OPENING_SCALP`: first registered target (14 inputs, 4 outcomes) — the complete, single source for column contracts that _SYS/_ALLOWED/check_pit previously hand-copied

## Self-test
`python loop/target.py` → runs _selftest(): cardinality (14 inputs / 4 outcomes), role validation, horizon/schema coherence, duplicate-column guard

## Consumed by
Task 2 (exprc grammar export), Task 3 (prompt rendering), Task 4a (propose.py migration), Task 4b (devtools.py migration)

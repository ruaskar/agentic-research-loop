#!/usr/bin/env python3
"""Bounded research ledger + the generalizer gate.

One compact, schema-enforced entry per run so accumulated history can never overload the
synthesizer's context. Numbers are MACHINE-extracted (the agent never transcribes digits —
validate_entry rejects any number in the prose that isn't in the machine metrics). Raw run
jsons stay on disk for drill-down but are never fed to an agent again once their ledger
entry exists.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

_RUNS = Path(__file__).resolve().parent / "_runs"
LEDGER = _RUNS / "LEDGER.jsonl"

LESSON_CAP, UNTESTED_CAP, DEADEND_CAP, DEADENDS_MAX = 280, 200, 120, 4


# ---------------- machine metrics (deterministic; the ONLY source of numbers) ----------------
def machine_metrics(run_json: dict, fname: str = "") -> str:
    """Compact deterministic metric string for a run json (counts + headline numbers)."""
    from hypothesis_synth import _selkey
    parts = []
    if "proposals" in run_json:
        recs = [_selkey(p) for p in run_json["proposals"]]
        sel = [r for r in recs if r["selected"]]
        parts.append(f"{len(sel)}/{len(recs)} selected")
        for r in recs:
            parts.append(f"{r['name']}:{r['metric']}" + (f" {r['extra']}" if r["extra"] else ""))
    if isinstance(run_json.get("disclosure"), list) and run_json["disclosure"]:
        parts.append(f"n_trials={len(run_json['disclosure'])}")
        m = (run_json.get("config") or {}).get("mode")
        if m:
            parts.append(f"mode={m}")
    if "joint" in run_json:
        j = run_json["joint"]
        parts.append(f"JOINT dSharpe={j.get('dSharpe'):+.3f} certified={j.get('certified')}")
    if "baseline" in run_json and isinstance(run_json["baseline"], dict):
        b = run_json["baseline"]
        if "sharpe_mean" in b:
            parts.append(f"baseline_sharpe={b['sharpe_mean']}")
    if "books" in run_json:  # acctopt
        for k, v in run_json["books"].items():
            parts.append(f"{k}:final_nav={v.get('final_nav_mean')} sharpe={v.get('sharpe_mean')}")
    if "stats" in run_json:  # ens2026
        for k, v in run_json["stats"].items():
            if isinstance(v, (int, float)):
                parts.append(f"{k}={v}")
    return " | ".join(parts) if parts else "(no extractable metrics)"


_NUM = re.compile(r"\d+\.\d+|\d{2,}")


def validate_entry(entry: dict, metrics: str) -> list[str]:
    """The generalizer GATE. All fields present, caps respected, and NO FABRICATED DIGITS:
    every 2+-digit or decimal number in the prose must literally occur in the machine
    metrics string (agents summarize; they do not transcribe numbers)."""
    v = []
    for k in ("run", "family", "lesson", "untested", "dead_ends"):
        if k not in entry or not entry[k]:
            v.append(f"missing field {k!r}")
    if v:
        return v
    if len(entry["lesson"]) > LESSON_CAP:
        v.append(f"lesson {len(entry['lesson'])} chars > {LESSON_CAP} cap")
    if len(entry["untested"]) > UNTESTED_CAP:
        v.append(f"untested {len(entry['untested'])} chars > {UNTESTED_CAP} cap")
    de = entry["dead_ends"]
    if not isinstance(de, list) or len(de) > DEADENDS_MAX:
        v.append(f"dead_ends must be a list of <= {DEADENDS_MAX}")
    else:
        for i, d in enumerate(de):
            if len(d) > DEADEND_CAP:
                v.append(f"dead_ends[{i}] {len(d)} chars > {DEADEND_CAP} cap")
    prose = " ".join([entry["lesson"], entry["untested"]] + list(de))
    for num in _NUM.findall(prose):
        if num not in metrics:
            v.append(f"fabricated-or-transcribed number {num!r} not in machine metrics")
    return v


# ---------------- autofit (length only; integrity guards untouched) ----------------
def _trim_to_cap(text: str, cap: int) -> str:
    """Trim to <= cap at a WHITESPACE boundary (never mid-token, so a number is kept whole
    or dropped entirely — auto-fitting length must not manufacture a fabrication-guard dodge)."""
    if len(text) <= cap:
        return text
    cut = text[:cap]
    sp = cut.rfind(" ")
    return (cut[:sp] if sp > 0 else cut).rstrip()


def fit_entry(entry: dict):
    """Auto-fit ONLY the mechanical length bounds (the char caps + dead-end count), returning
    (fitted_entry, trims). This kills the manual re-trim loop while PRESERVING the cap as the
    real context-overload guard. It does NOT touch the fabrication check — that is an integrity
    gate, not a length one, and auto-stripping a number would be exactly the wrong move."""
    fitted = dict(entry)
    trims = []
    for field, cap in (("lesson", LESSON_CAP), ("untested", UNTESTED_CAP)):
        val = fitted.get(field)
        if isinstance(val, str) and len(val) > cap:
            fitted[field] = _trim_to_cap(val, cap)
            trims.append(f"{field}: {len(val)}->{len(fitted[field])} chars (cap {cap})")
    de = fitted.get("dead_ends")
    if isinstance(de, list):
        new_de = [_trim_to_cap(d, DEADEND_CAP) if isinstance(d, str) else d for d in de]
        for i, (old, new) in enumerate(zip(de, new_de)):
            if isinstance(old, str) and len(old) > DEADEND_CAP:
                trims.append(f"dead_ends[{i}]: {len(old)}->{len(new)} chars (cap {DEADEND_CAP})")
        if len(new_de) > DEADENDS_MAX:
            trims.append(f"dead_ends: dropped {len(new_de) - DEADENDS_MAX} beyond {DEADENDS_MAX}")
            new_de = new_de[:DEADENDS_MAX]
        fitted["dead_ends"] = new_de
    return fitted, trims


# ---------------- ledger IO ----------------
def load_ledger(path: Path = LEDGER) -> list[dict]:
    if not path.exists():
        return []
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            out[e["run"]] = e                       # idempotent: last entry per run wins
    return list(out.values())


def append_entry(entry: dict, metrics: str, path: Path = LEDGER, autofit: bool = False) -> list[str]:
    """Gate then append. Returns violations (empty = accepted). metrics is stored WITH the
    entry so the ledger is self-contained. autofit=True first trims the mechanical length
    bounds (caps + dead-end count) so the caller stops fighting the char limit by hand; the
    fabrication check is never auto-fixed (integrity, not length)."""
    if autofit:
        entry, _ = fit_entry(entry)
    v = validate_entry(entry, metrics)
    if v:
        return v
    entry = {**entry, "metrics": metrics}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return []


def render_ledger(entries: list[dict]) -> str:
    """The BOUNDED brief for the synthesizer — replaces feeding raw runs."""
    L = [f"# Research ledger — {len(entries)} runs, generalizer-gated (bounded memory)\n"]
    for fam in sorted({e["family"] for e in entries}):
        L.append(f"\n## {fam}")
        for e in [x for x in entries if x["family"] == fam]:
            L.append(f"### {e['run']}")
            L.append(f"  metrics: {e['metrics'][:400]}")
            L.append(f"  LESSON: {e['lesson']}")
            L.append(f"  UNTESTED: {e['untested']}")
            for d in e["dead_ends"]:
                L.append(f"  DEAD-END: {d}")
    return "\n".join(L)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ledger")
    sub = p.add_subparsers(dest="command", required=True)
    mm = sub.add_parser("metrics"); mm.add_argument("--run", required=True)
    ap = sub.add_parser("append"); ap.add_argument("--entry", required=True, help="json file or inline json")
    sub.add_parser("render")
    sub.add_parser("selftest")
    a = p.parse_args(argv)
    if a.command == "selftest":
        # disclosure surfaces in machine metrics (additive; legacy runs unaffected)
        mm = machine_metrics({"proposals": [{"name": "a", "verdict": "measured", "selected": False}],
                              "disclosure": [1, 2, 3], "config": {"mode": "blind"}})
        assert "n_trials=3" in mm and "mode=blind" in mm, mm
        legacy = machine_metrics({"proposals": [{"name": "a", "verdict": "measured", "selected": False}]})
        assert "n_trials" not in legacy, legacy
        print("machine_metrics disclosure: PASS")
        return 0
    if a.command == "metrics":
        d = json.loads((_RUNS / a.run).read_text(encoding="utf-8"))
        print(machine_metrics(d, a.run))
        return 0
    if a.command == "append":
        raw = Path(a.entry).read_text(encoding="utf-8") if Path(a.entry).exists() else a.entry
        entry = json.loads(raw)
        metrics = machine_metrics(json.loads((_RUNS / entry["run"]).read_text(encoding="utf-8")), entry["run"])
        _, trims = fit_entry(entry)                       # report length trims autofit will apply
        for t in trims:
            print(f"TRIMMED: {t}")
        v = append_entry(entry, metrics, autofit=True)
        if not v:
            print("ACCEPTED")
            return 0
        print("REJECTED:\n  " + "\n  ".join(v))
        if any("fabricated" in x for x in v):            # show metrics so the exact token is copy-able
            print(f"  (machine metrics — numbers must come from here: {metrics})")
        return 1
    print(render_ledger(load_ledger()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""End-of-run pipeline + loop enforcement.

`process` composes the memory write-path for one finished run (archive full reasoning +
gate-checked ledger entry). `check` mechanically lists runs missing from either layer and
exits nonzero — the orchestrator runs it BEFORE any new round, so the generalizing pass
cannot be silently skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import ledger as L
from archive import ArchiveStore, extract_docs

_RUNS = Path(__file__).resolve().parent / "_runs"


def process(run_file: str, entry: dict) -> list[str]:
    """Archive the run's full reasoning, then gate+append the generalizer's ledger entry.
    Returns violations (empty = fully processed)."""
    run_path = _RUNS / run_file
    d = json.loads(run_path.read_text(encoding="utf-8"))
    ArchiveStore().write(extract_docs(d, run_file))            # depth layer first (never gated)
    metrics = L.machine_metrics(d, run_file)
    return L.append_entry({**entry, "run": run_file}, metrics)  # gated primary memory


def check() -> tuple[list[str], list[str]]:
    """Runs missing from the LEDGER / the ARCHIVE."""
    runs = sorted(f.name for f in _RUNS.glob("run_*.json"))
    ledgered = {e["run"] for e in L.load_ledger()}
    store = ArchiveStore()
    docs, _ = store._load_local()
    archived = {x["run"] for x in docs}
    return [r for r in runs if r not in ledgered], [r for r in runs if r not in archived]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="postrun")
    sub = p.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("process")
    pr.add_argument("--run", required=True)
    pr.add_argument("--entry", required=True, help="json file or inline json (lesson/untested/dead_ends/family/date)")
    sub.add_parser("check")
    a = p.parse_args(argv)
    if a.command == "process":
        raw = Path(a.entry).read_text(encoding="utf-8") if Path(a.entry).exists() else a.entry
        v = process(a.run, json.loads(raw))
        print("PROCESSED (archive + ledger)" if not v else "LEDGER GATE REJECTED:\n  " + "\n  ".join(v))
        return 0 if not v else 1
    miss_l, miss_a = check()
    if not miss_l and not miss_a:
        print("CLEAN: every run is ledgered + archived; next round may start")
        return 0
    if miss_l:
        print("MISSING FROM LEDGER (generalize these before the next round):")
        for r in miss_l:
            print(f"  - {r}")
    if miss_a:
        print("MISSING FROM ARCHIVE:")
        for r in miss_a:
            print(f"  - {r}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

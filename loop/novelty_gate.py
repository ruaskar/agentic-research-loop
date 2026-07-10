#!/usr/bin/env python3
"""The NOVELTY stage of the agentic research loop — wires the archive/semantic layer in.

Scores how NOVEL a proposed idea is versus everything the system has already tried (the
archive of prior deliberation + proposals). Novelty is the FRONT of the loop: it decides
what deserves an (expensive) idea-test, and it stops the loop from re-mining its own history.
Distance = 1 - max cosine similarity to any prior NON-superseded archive doc.
"""
from __future__ import annotations

import argparse
import json

from archive import ArchiveStore

NOVEL, ADJACENT = 0.55, 0.35


def novelty_score(text: str, store: ArchiveStore | None = None, partitioned: bool = True) -> dict:
    """Partitioned by default (semcat object_type x direction): cosine compared ONLY within the
    query's concept partition — the measured fix for vocabulary-vs-meaning confusion (an opposite-
    bet/shared-jargon prior at cosine 0.90 can no longer mark a novel idea REDUNDANT, and a
    same-partition clone can no longer hide behind global dilution). An EMPTY partition is the
    strongest NOVEL signal we have (a genuinely new concept cell)."""
    store = store or ArchiveStore()
    part = None
    if partitioned:
        import semcat
        part = semcat.partition_key(semcat.classify(text))
    hits = store.query(text, k=1, include_superseded=False, partition=part)
    if not hits:
        return {"novelty": 1.0, "partition": part, "nearest_run": None, "nearest_kind": None,
                "nearest_status": None, "nearest_snippet": ""}
    top = hits[0]
    return {"novelty": round(1.0 - top["score"], 4), "partition": part,
            "nearest_run": top["run"], "nearest_kind": top["kind"],
            "nearest_status": top["verdict_status"], "nearest_snippet": top["content"][:160]}


def verdict(nov: float, nearest_status: str | None) -> str:
    if nov >= NOVEL:
        return "NOVEL"
    if nov >= ADJACENT:
        # adjacent to prior work: legitimate ONLY if the neighbor FAILED (new attack on a
        # dead vein) — near a SELECTED result it's redundant.
        return "ADJACENT-retest" if nearest_status == "rejected" else "ADJACENT-redundant"
    return "REDUNDANT"


def rank_by_novelty(ideas: list[dict], store: ArchiveStore | None = None) -> list[dict]:
    """ideas = [{name, text, ...}]. Returns them scored + sorted most-novel-first."""
    store = store or ArchiveStore()
    out = []
    for idea in ideas:
        s = novelty_score(idea.get("text") or idea.get("name", ""), store)
        out.append({**idea, **s, "novelty_verdict": verdict(s["novelty"], s.get("nearest_status"))})
    return sorted(out, key=lambda x: -x["novelty"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="novelty_gate")
    p.add_argument("--text", required=True)
    a = p.parse_args(argv)
    s = novelty_score(a.text)
    print(json.dumps({**s, "verdict": verdict(s["novelty"], s.get("nearest_status"))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

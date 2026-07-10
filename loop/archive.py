#!/usr/bin/env python3
"""Run archive — the drill-down memory layer (secondary to the LEDGER).

Full run reasoning (deliberation threads, proposal rationales) embedded for targeted
semantic retrieval. Local backend (jsonl + npy embeddings) works with no infra; a pgvector
backend (research.run_archive) activates when AGENTICRESEARCH_PG_DSN is set. Every doc
carries verdict_status; SUPERSEDED docs (e.g. the Sharpe-scored model rounds) are excluded
from retrieval by default so refuted reasoning cannot re-enter agent context.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

_RUNS = Path(__file__).resolve().parent / "_runs"
_DOCS = _RUNS / "ARCHIVE.jsonl"
_EMB = _RUNS / "ARCHIVE_emb.npy"
_DIM = 384

# family-level supersession: these runs' REASONING was refuted wholesale (category error)
_SUPERSEDED_RUNS = {"run_modelpropose_r1.json", "run_modelpropose_r2.json"}


def _embedder():
    from fastembed import TextEmbedding
    return TextEmbedding("BAAI/bge-small-en-v1.5")


def extract_docs(run_json: dict, run_name: str) -> list[dict]:
    """Deterministic doc extraction: deliberation threads + proposals + a config summary. Each doc
    is tagged with a semcat category + partition so retrieval can compare WITHIN a concept partition
    (the measured fix for text-cosine's vocabulary-vs-meaning confusion — see semcat.py)."""
    import semcat
    docs = []
    sup = run_name in _SUPERSEDED_RUNS

    def status(selected):
        if sup:
            return "superseded"
        return "selected" if selected else "rejected"

    def tag(d):
        cat = semcat.classify(d["content"])
        d["partition"] = semcat.partition_key(cat)
        d["category"] = cat["tags"]
        return d

    for th in run_json.get("deliberation", []) or []:
        steps = " ".join(f"[{s.get('kind','?')}] {s.get('text','')}" for s in th.get("steps", []))
        docs.append(tag({"run": run_name, "kind": "deliberation",
                     "verdict_status": status(th.get("outcome") == "proposed"),
                     "content": f"THREAD {th.get('topic','?')} (outcome {th.get('outcome','?')}): {steps}"[:4000]}))
    for p in run_json.get("proposals", []) or []:
        body = " | ".join(str(p.get(k, "")) for k in
                          ("name", "formula", "label", "mechanism", "rationale",
                           "structure_rationale", "verdict") if p.get(k))
        docs.append(tag({"run": run_name, "kind": "proposal",
                     "verdict_status": status(bool(p.get("selected"))),
                     "content": body[:4000]}))
    cfg = run_json.get("config", {})
    if cfg:
        docs.append(tag({"run": run_name, "kind": "config", "verdict_status": "superseded" if sup else "selected",
                     "content": f"RUN {run_name} config: {json.dumps(cfg)[:1500]}"}))
    return docs


class ArchiveStore:
    """Local jsonl+npy store; PG backend when AGENTICRESEARCH_PG_DSN is set."""

    def __init__(self, docs_path: Path = _DOCS, emb_path: Path = _EMB):
        self.docs_path, self.emb_path = docs_path, emb_path
        self.pg = bool(os.environ.get("AGENTICRESEARCH_PG_DSN"))

    # ---------- local backend ----------
    def _load_local(self):
        docs = []
        if self.docs_path.exists():
            docs = [json.loads(x) for x in self.docs_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        emb = np.load(self.emb_path) if self.emb_path.exists() else np.zeros((0, _DIM))
        return docs, emb

    def write(self, docs: list[dict]) -> int:
        if not docs:
            return 0
        model = _embedder()
        new_emb = np.array(list(model.embed([d["content"] for d in docs])))
        new_emb = new_emb / (np.linalg.norm(new_emb, axis=1, keepdims=True) + 1e-12)
        if self.pg:
            self._write_pg(docs, new_emb)
        old_docs, old_emb = self._load_local()
        # idempotent per run: drop existing docs of the runs being written
        runs = {d["run"] for d in docs}
        keep = [i for i, d in enumerate(old_docs) if d["run"] not in runs]
        all_docs = [old_docs[i] for i in keep] + docs
        all_emb = np.vstack([old_emb[keep], new_emb]) if len(keep) else new_emb
        with self.docs_path.open("w", encoding="utf-8") as f:
            for d in all_docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        np.save(self.emb_path, all_emb)
        return len(docs)

    def query(self, text: str, k: int = 5, include_superseded: bool = False,
              partition: str = None) -> list[dict]:
        """Cosine top-k. When `partition` is given, restrict candidates to docs in that concept
        partition (semcat) — the fix for cross-category cosine noise; docs written before the
        partition field are treated as partitionless and skipped under a partition filter."""
        docs, emb = self._load_local()
        if not docs:
            return []
        model = _embedder()
        q = np.array(list(model.embed([text])))[0]
        q = q / (np.linalg.norm(q) + 1e-12)
        sims = emb @ q
        order = np.argsort(-sims)
        out = []
        for i in order:
            d = docs[int(i)]
            if not include_superseded and d["verdict_status"] == "superseded":
                continue
            if partition is not None and d.get("partition") != partition:
                continue
            out.append({**d, "score": round(float(sims[int(i)]), 4)})
            if len(out) >= k:
                break
        return out

    # QUERY-to-doc thresholds — calibrated 2026-07-05 on KNOWN cases (a fresh idea description
    # vs the 287-doc corpus, NOT doc-to-doc which runs ~0.06 higher): an EXACT re-derivation of
    # a prior config lands ~0.80-0.81, an exact selected-clone ~0.86, a paraphrased dead-end
    # ~0.71, a genuinely-new idea ~0.74. Text-embedding relevance is WEAK (~0.07 vs behavior),
    # so these are ADVISORY TRIAGE bands, never an auto-reject — the value is the verdict-tagged
    # neighbor list the proposer must READ, not the status label.
    RE_DERIVED = 0.80         # near-identical to a prior run — READ its verdict before proposing
    ADJACENT = 0.72           # a close neighbor exists — surface it for informed refinement

    def explored(self, text: str, k: int = 6, partitioned: bool = True) -> dict:
        """'What has been explored' — the mandatory pre-proposal check. Returns the nearest prior
        explorations WITH THEIR VERDICTS + a verdict-aware flag. This SURFACES history (text
        relevance is weak ~0.07 GLOBAL vs behavior — it TRIAGES, does NOT auto-reject).

        partitioned=True (default): classify the query (semcat) and compare ONLY within its concept
        partition, where cosine tracks behavior ~0.61 (the measured fix — opposite-bet/shared-jargon
        neighbors from other partitions can no longer masquerade as clones). If the query's partition
        has NO prior docs, that is the strongest NOVEL signal we have (a genuinely new concept cell),
        reported as NOVEL_PARTITION — cheaper + more reliable than any cosine band."""
        part = None
        if partitioned:
            import semcat
            cat = semcat.classify(text)
            part = semcat.partition_key(cat)
            hits = self.query(text, k=k, include_superseded=False, partition=part)
            if not hits:
                # nothing in this concept partition at all
                any_docs, _ = self._load_local()
                if not any_docs:
                    return {"status": "EMPTY_ARCHIVE", "partition": part, "neighbors": []}
                return {"status": "NOVEL_PARTITION", "partition": part, "category": cat["tags"],
                        "top_score": None, "n_dead_neighbors": 0, "n_selected_clones": 0,
                        "neighbors": []}
        else:
            hits = self.query(text, k=k, include_superseded=False)
            if not hits:
                return {"status": "EMPTY_ARCHIVE", "neighbors": []}
        top = hits[0]["score"]
        # a re-derivation of a REJECTED/DEAD neighbor is the expensive mistake to catch
        dead_near = [h for h in hits if h["score"] >= self.ADJACENT
                     and h["verdict_status"] == "rejected"]
        sel_near = [h for h in hits if h["score"] >= self.RE_DERIVED
                    and h["verdict_status"] == "selected"]
        if top >= self.RE_DERIVED:
            status = "RE_DERIVATION"          # near-identical to a prior run — read its verdict first
        elif top >= self.ADJACENT:
            status = "ADJACENT"               # a close neighbor exists — informed refinement
        else:
            status = "NOVEL"                  # nothing close — genuinely new ground
        return {"status": status, "top_score": round(float(top), 3), "partition": part,
                "n_dead_neighbors": len(dead_near), "n_selected_clones": len(sel_near),
                "neighbors": [{"score": h["score"], "run": h["run"],
                               "verdict": h["verdict_status"], "kind": h["kind"],
                               "content": h["content"][:200]} for h in hits]}

    # ---------- pg backend (activates with DSN; same docs also kept locally) ----------
    _DDL = """CREATE SCHEMA IF NOT EXISTS research;
CREATE TABLE IF NOT EXISTS research.run_archive (
  id bigserial PRIMARY KEY, run text NOT NULL, kind text NOT NULL,
  verdict_status text NOT NULL, content text NOT NULL, embedding vector(384));
CREATE INDEX IF NOT EXISTS run_archive_run_idx ON research.run_archive (run);"""

    def _write_pg(self, docs, emb):
        import psycopg
        with psycopg.connect(os.environ["AGENTICRESEARCH_PG_DSN"]) as conn, conn.cursor() as cur:
            cur.execute(self._DDL)
            runs = sorted({d["run"] for d in docs})
            cur.execute("DELETE FROM research.run_archive WHERE run = ANY(%s)", (runs,))
            for d, e in zip(docs, emb):
                cur.execute("INSERT INTO research.run_archive (run,kind,verdict_status,content,embedding) "
                            "VALUES (%s,%s,%s,%s,%s)",
                            (d["run"], d["kind"], d["verdict_status"], d["content"], list(map(float, e))))
            conn.commit()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="archive")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("backfill")
    q = sub.add_parser("query"); q.add_argument("--text", required=True); q.add_argument("-k", type=int, default=5)
    e = sub.add_parser("explored"); e.add_argument("--text", required=True); e.add_argument("-k", type=int, default=6)
    sub.add_parser("stats")
    a = p.parse_args(argv)
    store = ArchiveStore()
    if a.command == "backfill":
        n = 0
        for f in sorted(_RUNS.glob("run_*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            n += store.write(extract_docs(d, f.name))
        print(f"archived {n} docs (backend: {'pg+local' if store.pg else 'local'})")
        return 0
    if a.command == "query":
        for r in store.query(a.text, k=a.k):
            print(f"[{r['score']:.3f}] ({r['run']} {r['kind']} {r['verdict_status']}) {r['content'][:180]}")
        return 0
    if a.command == "explored":
        res = store.explored(a.text, k=a.k)
        print(f"STATUS: {res['status']}  partition={res.get('partition')}  top_score={res.get('top_score')}  "
              f"dead_neighbors={res.get('n_dead_neighbors')}  selected_clones={res.get('n_selected_clones')}")
        for h in res.get("neighbors", []):
            print(f"  [{h['score']:.3f}] ({h['run']} {h['verdict']}) {h['content'][:160]}")
        return 0
    docs, emb = store._load_local()
    from collections import Counter
    print(f"{len(docs)} docs, emb {emb.shape}; by status: {dict(Counter(d['verdict_status'] for d in docs))}")
    parts = Counter(d.get("partition", "(untagged)") for d in docs)
    print(f"by partition: {dict(parts.most_common())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

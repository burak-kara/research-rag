"""Hybrid BM25 + vector search with reciprocal rank fusion."""

import re
from dataclasses import dataclass

import numpy as np

from research_rag.citation import format_citation
from research_rag.embed import Embedder, format_query
from research_rag.store import Store

RRF_K = 60
TOP_N = 50

_EDGE_PUNCT = re.compile(r"^[^\w\-.]+|[^\w\-.]+$")
_RUNS = re.compile(r"[A-Za-z0-9]+")


def build_fts_query(q: str) -> str | None:
    """Literal FTS5 query: every token is quoted, so operators and punctuation never parse."""
    terms = []
    for token in q.split():
        runs = _RUNS.findall(_EDGE_PUNCT.sub("", token))
        if runs:
            terms.append('"' + " ".join(runs) + '"')
    return " OR ".join(terms) or None


@dataclass
class Hit:
    chunk_id: int
    doc_id: str
    cite_as: str
    doc_type: str
    section: str | None
    heading_path: list[str]
    text: str
    citation: str
    score: float
    page: int | None
    path: str


class Searcher:
    EMPTY_INDEX_MSG = "Index is empty — run: research-rag index"

    def __init__(self, store: Store, embedder: Embedder):
        self._store = store
        self._embedder = embedder
        self._generation: int | None = None
        self._matrix = np.empty((0, 0), dtype=np.float32)
        self._ids = np.empty(0, dtype=np.int64)

    def _vectors(self) -> tuple[np.ndarray, np.ndarray]:
        """Unfiltered vector matrix, reloaded when the store generation changes."""
        gen = self._store.generation()
        if gen != self._generation:
            self._matrix, self._ids = self._store.all_vectors(None, None)
            self._generation = gen
        return self._matrix, self._ids

    def is_empty(self) -> bool:
        return len(self._vectors()[1]) == 0

    def search(self, query: str, k: int = 8, doc_ids: list[str] | None = None,
               doc_types: list[str] | None = None) -> list[Hit]:
        if not query.strip():
            return []
        qvec, _ = self._embedder.embed(format_query(query))
        if doc_ids is None and doc_types is None:
            matrix, ids = self._vectors()
        else:
            matrix, ids = self._store.all_vectors(doc_ids, doc_types)
        if len(ids) == 0:
            return []

        scores = matrix @ qvec
        order = np.lexsort((ids, -scores))[:TOP_N]  # best first, ties by chunk id
        vector_ids = [int(ids[i]) for i in order]
        match = build_fts_query(query)
        fts_ids = [cid for cid, _ in self._store.fts_search(match, TOP_N, doc_ids, doc_types)] if match else []

        fused: dict[int, float] = {}
        for ranking in (fts_ids, vector_ids):
            for rank, cid in enumerate(ranking, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        fts_rank = {cid: r for r, cid in enumerate(fts_ids)}
        ranked = sorted(fused, key=lambda c: (-fused[c], fts_rank.get(c, len(fts_ids)), c))
        return self._hits(ranked[:k], fused)

    def _hits(self, chunk_ids: list[int], fused: dict[int, float]) -> list[Hit]:
        docs, hits = {}, []
        for cid in chunk_ids:
            ch = self._store.chunk(cid)
            if ch is None:
                continue
            if ch.doc_id not in docs:
                docs[ch.doc_id] = self._store.doc(ch.doc_id)
            doc = docs[ch.doc_id]
            if doc is None:
                continue
            hits.append(Hit(chunk_id=cid, doc_id=doc.id, cite_as=doc.cite_as, doc_type=doc.type,
                            section=ch.section, heading_path=ch.heading_path, text=ch.text,
                            citation=format_citation(doc, ch), score=fused[cid], page=ch.page_start,
                            path=doc.path))
        return hits

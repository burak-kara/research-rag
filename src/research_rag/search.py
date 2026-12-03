"""Hybrid BM25 + vector search with reciprocal rank fusion."""

import re
from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np

from research_rag.citation import format_citation
from research_rag.config import Config
from research_rag.embed import Embedder, EmbedError, format_query
from research_rag.manifest import Manifest, superseded_ids
from research_rag.rerank import RERANK_N, Reranker, RerankError, rerank_order
from research_rag.store import Store

RRF_K = 60
VEC_N = 50  # chunks the vector ranker contributes to fusion
FTS_N = 50  # chunks the full-text ranker contributes to fusion
MAX_K = 50  # largest k a search returns
OTHER_SOURCES_N = 10  # documents listed in other_sources
# Index metadata the query path depends on (the chunker version and doc prefix do not affect it).
QUERY_META_KEYS = ("model", "model_digest", "dims", "query_prefix")

_EDGE_PUNCT = re.compile(r"^[^\w\-.]+|[^\w\-.]+$")
_RUNS = re.compile(r"[^\W_]+")


def build_fts_query(q: str) -> str | None:
    """Literal FTS5 query: every token is quoted, so operators and punctuation never parse."""
    terms = []
    for token in q.split():
        runs = _RUNS.findall(_EDGE_PUNCT.sub("", token))
        if runs:
            terms.append('"' + " ".join(runs) + '"')
    return " OR ".join(terms) or None


def hidden_editions(cfg: Config | None, store: Store) -> frozenset[str]:
    """Superseded editions that default search hides, read from the manifest on every call so an edit
    applies without a restart. Without a config nothing is hidden."""
    if cfg is None:
        return frozenset()
    return superseded_ids(Manifest.load(cfg).entries, store.indexed_ids())


class IndexMismatch(EmbedError):
    """The index was built with an embedding config the query path cannot use."""


@dataclass
class Hit:
    chunk_id: int
    doc_id: str
    title: str
    cite_as: str
    doc_type: str
    section: str | None
    heading_path: list[str]
    text: str
    citation: str
    score: float
    page: int | None
    path: str
    sections: list[str] = field(default_factory=list)
    rerank_score: float | None = None  # cross-encoder score when reranking is on; `score` stays the RRF score


@dataclass
class SourceHint:
    """A document that matched the query below the returned hits."""
    doc_id: str
    cite_as: str
    best_rank: int  # 1-based position of the document's best chunk in the fused list
    chunks: int  # how many of its chunks are in the fused list


@dataclass
class SearchResult:
    hits: list[Hit]
    other_sources: list[SourceHint]


class Searcher:
    EMPTY_INDEX_MSG = "Index is empty — run: research-rag index"

    def __init__(self, store: Store, embedder: Embedder, reranker: Reranker | None = None, fts_n: int = FTS_N):
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        self._fts_n = fts_n
        # Set when the reranker failed; reranking then stays off and search returns the fused order.
        self.rerank_error: str | None = None
        # (generation, matrix, ids, doc ids), swapped in one assignment so readers never see a mix
        self._cache: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._checked_generation: int | None = None  # generation whose metadata matched

    def _vectors(self, exclude_ids: Collection[str] = ()) -> tuple[np.ndarray, np.ndarray]:
        """Unfiltered vector matrix, reloaded when the store generation changes, minus excluded documents."""
        gen = self._store.generation()
        cache = self._cache
        if cache is None or cache[0] != gen:
            cache = (gen, *self._store.all_vectors_with_docs(None, None))
            self._cache = cache
        if not exclude_ids:
            return cache[1], cache[2]
        keep = ~np.isin(cache[3], list(exclude_ids))
        return cache[1][keep], cache[2][keep]

    def _check_config(self) -> None:
        """Raise IndexMismatch if the index was embedded with a config the query path cannot use.

        Checked on the first search and again whenever the store generation changes.
        """
        gen = self._store.generation()
        if gen == self._checked_generation:
            return
        current = self._embedder.fingerprint()
        stored = self._store.get_meta()
        diffs = [f"{k}: {stored[k]} ≠ {current.get(k)}" for k in QUERY_META_KEYS
                 if k in stored and stored[k] != current.get(k)]
        if diffs:
            raise IndexMismatch(f"Index built with a different embedding config ({'; '.join(diffs)}) "
                                "— run: research-rag index")
        self._checked_generation = gen

    @property
    def store(self) -> Store:
        return self._store

    def is_empty(self) -> bool:
        return len(self._vectors()[1]) == 0

    def search(self, query: str, k: int = 8, doc_ids: list[str] | None = None,
               doc_types: list[str] | None = None, exclude_ids: Collection[str] = ()) -> list[Hit]:
        return self.search_with_sources(query, k, doc_ids, doc_types, exclude_ids).hits

    def search_with_sources(self, query: str, k: int = 8, doc_ids: list[str] | None = None,
                            doc_types: list[str] | None = None, exclude_ids: Collection[str] = ()) -> SearchResult:
        """Top-k hits, plus the documents that matched below them (`other_sources`).

        `exclude_ids` documents are dropped inside each ranker, before its depth cut. Explicit `doc_ids` win:
        when they are given, nothing is excluded.
        """
        if not query.strip():
            return SearchResult([], [])
        k = max(1, min(k, MAX_K))
        exclude = () if doc_ids is not None else exclude_ids
        self._check_config()
        qvec, _ = self._embedder.embed(format_query(query))
        if doc_ids is None and doc_types is None:
            matrix, ids = self._vectors(exclude)
        else:
            matrix, ids = self._store.all_vectors(doc_ids, doc_types, exclude)
        if len(ids) == 0:
            return SearchResult([], [])

        scores = matrix @ qvec
        order = np.lexsort((ids, -scores))[:VEC_N]  # best first, ties by chunk id
        vector_ids = [int(ids[i]) for i in order]
        match = build_fts_query(query)
        fts_ids = [cid for cid, _ in self._store.fts_search(match, self._fts_n, doc_ids, doc_types, exclude)] if match else []

        fused: dict[int, float] = {}
        for ranking in (fts_ids, vector_ids):
            for rank, cid in enumerate(ranking, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        fts_rank = {cid: r for r, cid in enumerate(fts_ids)}
        ranked = sorted(fused, key=lambda c: (-fused[c], fts_rank.get(c, len(fts_ids)), c))
        if self._reranker is None:
            hits = self._hits(ranked[:k], fused)
        else:
            hits = self._rerank(query, self._hits(ranked[:max(k, RERANK_N)], fused), k)
        return SearchResult(hits, self._other_sources(ranked, {h.doc_id for h in hits}))

    def _other_sources(self, ranked: list[int], hit_docs: set[str]) -> list[SourceHint]:
        """Documents with a chunk in the fused list and none in the hits, by their best fused rank."""
        doc_of = self._store.chunk_docs(ranked)
        best: dict[str, int] = {}
        count: dict[str, int] = {}
        for rank, cid in enumerate(ranked, start=1):
            d = doc_of.get(cid)
            if d is None or d in hit_docs:
                continue
            best.setdefault(d, rank)
            count[d] = count.get(d, 0) + 1
        out = []
        for d in sorted(best, key=best.get)[:OTHER_SOURCES_N]:
            doc = self._store.doc(d)
            if doc is not None:
                out.append(SourceHint(doc_id=d, cite_as=doc.cite_as, best_rank=best[d], chunks=count[d]))
        return out

    def _rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        try:
            scores = self._reranker.score(query, [h.text for h in hits])
        except RerankError as exc:
            self.rerank_error, self._reranker = str(exc), None
            return hits[:k]
        for h, sc in zip(hits, scores, strict=True):
            h.rerank_score = sc
        return [hits[i] for i in rerank_order(scores)][:k]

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
            hits.append(Hit(chunk_id=cid, doc_id=doc.id, title=doc.title, cite_as=doc.cite_as, doc_type=doc.type,
                            section=ch.section, heading_path=ch.heading_path, text=ch.text,
                            citation=format_citation(doc, ch), score=fused[cid], page=ch.page_start,
                            path=doc.path, sections=ch.sections))
        return hits

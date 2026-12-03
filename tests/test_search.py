import pytest
from conftest import RRF_QUERY, chunk, chunk_id_at, doc_rec, rrf_chunk_id, unit_vec

from research_rag.embed import format_query
from research_rag.search import Searcher, build_fts_query
from research_rag.store import Store


@pytest.mark.parametrize("q", ['"tfdt', "a AND NOT b", "x* (y)", "NEAR(a b)", "col:val", "---", ""])
def test_fts_query_is_literal(q, indexed_store, fake_embedder):
    Searcher(indexed_store, fake_embedder).search(q)  # must not raise


def test_identifier_phrase_match(indexed_store, fake_embedder):
    hits = Searcher(indexed_store, fake_embedder).search("EXT-X-PART")
    assert "EXT-X-PART" in hits[0].text  # beats a chunk containing only "part"


def test_build_fts_query():
    assert build_fts_query("EXT-X-PART tfdt") == '"EXT X PART" OR "tfdt"'
    assert build_fts_query("--- ***") is None
    assert build_fts_query("a AND NOT b") == '"a" OR "AND" OR "NOT" OR "b"'
    assert build_fts_query('"tfdt') == '"tfdt"'
    assert build_fts_query("naïve") == '"naïve"'
    assert build_fts_query("col:val") == '"col val"'


def test_search_empty_index(tmp_path, fake_embedder):
    s = Searcher(Store(tmp_path / "e.sqlite"), fake_embedder)
    assert s.is_empty() and s.search("anything") == []


def test_blank_query_skips_embedder(indexed_store, fake_embedder):
    s = Searcher(indexed_store, fake_embedder)
    assert s.search("") == [] and s.search("   \n") == []
    assert fake_embedder.inputs == []


def test_embed_error_propagates(indexed_store):
    from conftest import DownEmbedder
    from research_rag.embed import EmbedError

    with pytest.raises(EmbedError):
        Searcher(indexed_store, DownEmbedder()).search("tfdt")


def test_rrf_combines_both_rankers(indexed_store, fake_embedder):
    # A: FTS rank 1, vector rank 6; B: vector rank 1, no FTS match; C: rank 2 in both -> C first
    hits = Searcher(indexed_store, fake_embedder).search(RRF_QUERY)
    assert hits[0].chunk_id == rrf_chunk_id(indexed_store, "C")
    assert hits[1].chunk_id == rrf_chunk_id(indexed_store, "A")
    assert hits[0].score == pytest.approx(2 / 62)


def test_hit_fields_and_citation(indexed_store, fake_embedder):
    h = Searcher(indexed_store, fake_embedder).search("tfdt")[0]
    assert (h.doc_id, h.cite_as, h.doc_type, h.section) == ("iso", "ISO/IEC 14496-12:2022", "spec-pdf", "8.8.12")
    assert h.heading_path == ["Boxes", "tfdt"] and h.page == 14 and h.path == "/lib/iso.pdf"
    assert h.citation == "ISO/IEC 14496-12:2022, §8.8.12, p. 12"


def test_filters_and_k(indexed_store, fake_embedder):
    s = Searcher(indexed_store, fake_embedder)
    assert {h.doc_id for h in s.search("chunk", k=3, doc_ids=["seq"])} == {"seq"}
    assert len(s.search("chunk", k=3)) == 3
    assert {h.doc_type for h in s.search("part", doc_types=["spec-html"])} == {"spec-html"}


def test_matrix_reloads_after_reindex(indexed_store, fake_embedder):
    # Vector side must be decisive: the query text matches nothing in FTS.
    fake_embedder.vectors[format_query("qqvec")] = unit_vec(7)
    s = Searcher(indexed_store, fake_embedder)
    s.search("qqvec")  # loads the matrix cache
    indexed_store.replace_document(doc_rec("new"), [(chunk(0, "brand new zzqx"), unit_vec(7), 5)])
    old_id = chunk_id_at(indexed_store, "new", 0)
    assert s.search("qqvec", k=1)[0].doc_id == "new"
    assert [h.doc_id for h in s.search("qqvec", k=1, doc_ids=["new"])] == ["new"]

    indexed_store.replace_document(doc_rec("new"), [(chunk(0, "replacement text"), unit_vec(8), 5)])
    assert old_id not in {h.chunk_id for h in s.search("qqvec", k=50)}
    assert not s.is_empty()


def test_non_ascii_query_matches_via_fts(indexed_store, fake_embedder):
    indexed_store.replace_document(doc_rec("nv"), [(chunk(0, "a naive approach"), unit_vec(9), 5)])
    # FTS only: the random query vector cannot be what ranks this chunk first (phrase match gives 1/61 + vector).
    assert "nv" in {h.doc_id for h in Searcher(indexed_store, fake_embedder).search("naïve", k=1)}


class CountingEmbedder:
    """FakeEmbedder wrapper that counts fingerprint() calls."""

    def __init__(self, inner, fingerprint=None):
        self.inner, self.calls, self._fp = inner, 0, fingerprint

    def embed(self, text):
        return self.inner.embed(text)

    def fingerprint(self):
        self.calls += 1
        return self._fp or self.inner.fingerprint()


def test_search_rejects_index_built_with_other_embedding_config(indexed_store, fake_embedder):
    from research_rag.search import IndexMismatch

    indexed_store.set_meta({**fake_embedder.fingerprint(), "model": "other-model", "chunker_version": "1"})
    s = Searcher(indexed_store, fake_embedder)
    with pytest.raises(IndexMismatch) as exc:
        s.search("tfdt")
    assert str(exc.value) == ("Index built with a different embedding config "
                              "(model: other-model ≠ fake) — run: research-rag index")
    with pytest.raises(IndexMismatch):  # filtered path is guarded too
        s.search("tfdt", doc_ids=["iso"])


def test_search_config_check_ignores_chunker_version_and_runs_once_per_generation(indexed_store, fake_embedder):
    indexed_store.set_meta({**fake_embedder.fingerprint(), "chunker_version": "old"})
    emb = CountingEmbedder(fake_embedder)
    s = Searcher(indexed_store, emb)
    assert s.search("tfdt") and s.search("tfdt", doc_types=["spec-pdf"])
    assert emb.calls == 1
    indexed_store.replace_document(doc_rec("new"), [(chunk(0, "brand new"), unit_vec(7), 5)])
    s.search("tfdt")
    assert emb.calls == 2


def test_failed_fingerprint_is_not_cached(indexed_store, fake_embedder):
    from conftest import DownEmbedder
    from research_rag.embed import EmbedError

    indexed_store.set_meta(fake_embedder.fingerprint())
    s = Searcher(indexed_store, DownEmbedder())
    with pytest.raises(EmbedError):
        s.search("tfdt")
    s._embedder = fake_embedder
    assert s.search("tfdt")


@pytest.mark.parametrize("k,n", [(-1, 1), (0, 1), (1, 1), (1000, 50)])
def test_k_is_clamped(tmp_path, fake_embedder, k, n):
    # 60 FTS matches + 60 vectors fuse to 60 candidates; k is clamped to 1..50
    store = Store(tmp_path / "k.sqlite")
    store.replace_document(doc_rec("many"), [(chunk(i, f"zzk item {i}"), unit_vec(i), 5) for i in range(60)])
    assert len(Searcher(store, fake_embedder).search("zzk", k=k)) == n


def test_hit_carries_document_title(indexed_store, fake_embedder):
    indexed_store.replace_document(doc_rec("t", title="A Titled Paper"), [(chunk(0, "zzqtitle"), unit_vec(9), 5)])
    h = Searcher(indexed_store, fake_embedder).search("zzqtitle")[0]
    assert (h.doc_id, h.title) == ("t", "A Titled Paper")


# --- other_sources ------------------------------------------------------------------------

def test_other_sources_list_docs_below_top_k(indexed_store, fake_embedder):
    res = Searcher(indexed_store, fake_embedder).search_with_sources(RRF_QUERY, k=2)
    assert {h.doc_id for h in res.hits} == {"rrf"}
    assert {s.doc_id for s in res.other_sources} == {"iso", "seq", "hls"}
    assert [s.best_rank for s in res.other_sources] == sorted(s.best_rank for s in res.other_sources)
    assert all(s.best_rank > 2 for s in res.other_sources)
    seq = next(s for s in res.other_sources if s.doc_id == "seq")
    assert seq.chunks == 5 and seq.cite_as == "Seq 2024"


def test_other_sources_empty_when_filtered_to_one_doc(indexed_store, fake_embedder):
    res = Searcher(indexed_store, fake_embedder).search_with_sources(RRF_QUERY, k=2, doc_ids=["rrf"])
    assert res.other_sources == []


def test_other_sources_capped(indexed_store, fake_embedder, monkeypatch):
    monkeypatch.setattr("research_rag.search.OTHER_SOURCES_N", 2)
    res = Searcher(indexed_store, fake_embedder).search_with_sources(RRF_QUERY, k=2)
    assert len(res.other_sources) == 2


def test_other_sources_exclude_reranked_hits(indexed_store, fake_embedder):
    from test_rerank import FakeReranker
    rr = FakeReranker(lambda t: 1.0 if "tfdt" in t else 0.0)  # lifts an iso chunk into the top 2
    res = Searcher(indexed_store, fake_embedder, rr).search_with_sources(RRF_QUERY, k=2)
    assert "iso" in {h.doc_id for h in res.hits}
    assert not {s.doc_id for s in res.other_sources} & {h.doc_id for h in res.hits}


def test_search_still_returns_hits(indexed_store, fake_embedder):
    s = Searcher(indexed_store, fake_embedder)
    assert [h.chunk_id for h in s.search(RRF_QUERY, k=3)] == \
           [h.chunk_id for h in s.search_with_sources(RRF_QUERY, k=3).hits]


def test_fts_depth_limits_full_text_ranker(indexed_store, fake_embedder, monkeypatch):
    calls = []
    real = indexed_store.fts_search
    monkeypatch.setattr(indexed_store, "fts_search", lambda m, k, d, t, *rest: calls.append(k) or real(m, k, d, t, *rest))
    Searcher(indexed_store, fake_embedder, fts_n=200).search(RRF_QUERY)
    Searcher(indexed_store, fake_embedder).search(RRF_QUERY)
    assert calls == [200, 50]


def test_max_k_is_independent_of_fts_depth():
    from research_rag import search
    assert search.MAX_K == 50 and search.FTS_N == 50 and search.VEC_N == 50 and not hasattr(search, "TOP_N")


def test_blank_query_has_no_sources(indexed_store, fake_embedder):
    res = Searcher(indexed_store, fake_embedder).search_with_sources("  ", k=2)
    assert res.hits == [] and res.other_sources == []


def test_exclude_ids_removes_document(indexed_store, fake_embedder):
    hits = Searcher(indexed_store, fake_embedder).search("tfdt", exclude_ids={"iso"})
    assert hits and all(h.doc_id != "iso" for h in hits)


def _deep_store(tmp_path, fake_embedder):
    """Doc 'old' has 60 chunks that beat all 3 chunks of doc 'new' in both rankers."""
    from conftest import near_query
    fake_embedder.vectors[format_query("zzdeep")] = near_query(1.0, 1)
    store = Store(tmp_path / "deep.sqlite")
    store.replace_document(doc_rec("old"), [(chunk(i, "zzdeep zzdeep zzdeep"), near_query(0.9, 10 + i), 3)
                                            for i in range(60)])
    store.replace_document(doc_rec("new"), [(chunk(i, "zzdeep and many other padding words here"),
                                             near_query(0.5, 100 + i), 8) for i in range(3)])
    return store


def test_exclude_happens_before_depth_cut(tmp_path, fake_embedder):
    store = _deep_store(tmp_path, fake_embedder)
    s = Searcher(store, fake_embedder)
    assert [h.doc_id for h in s.search("zzdeep", k=8, exclude_ids={"old"})] == ["new"] * 3
    assert [h.doc_id for h in s.search("zzdeep", k=8, doc_types=["paper"], exclude_ids={"old"})] == ["new"] * 3


def test_doc_ids_beats_exclude_ids(indexed_store, fake_embedder):
    hits = Searcher(indexed_store, fake_embedder).search("tfdt", doc_ids=["iso"], exclude_ids={"iso"})
    assert hits and {h.doc_id for h in hits} == {"iso"}


def test_other_sources_never_lists_excluded(indexed_store, fake_embedder):
    res = Searcher(indexed_store, fake_embedder).search_with_sources(RRF_QUERY, k=1, exclude_ids={"iso", "seq"})
    assert not {s.doc_id for s in res.other_sources} & {"iso", "seq"}
    assert not {h.doc_id for h in res.hits} & {"iso", "seq"}


def test_no_exclusion_equals_today(indexed_store, fake_embedder):
    s = Searcher(indexed_store, fake_embedder)
    for q in (RRF_QUERY, "tfdt"):
        a, b = s.search(q), s.search(q, exclude_ids=())
        assert [(h.chunk_id, h.score) for h in a] == [(h.chunk_id, h.score) for h in b]


def test_cached_vectors_masked_not_reloaded(indexed_store, fake_embedder, monkeypatch):
    calls = []
    real = indexed_store.all_vectors_with_docs
    monkeypatch.setattr(indexed_store, "all_vectors_with_docs", lambda *a, **kw: calls.append(a) or real(*a, **kw))
    s = Searcher(indexed_store, fake_embedder)
    s.search("tfdt", exclude_ids={"iso"})
    s.search(RRF_QUERY, exclude_ids={"seq"})
    assert len(calls) == 1

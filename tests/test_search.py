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

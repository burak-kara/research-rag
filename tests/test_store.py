import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pytest

from conftest import chunk, chunk_id_at, doc_rec, unit_vec
from research_rag.indexer import doc_record
from research_rag.manifest import Entry
from research_rag.store import Store


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "idx" / "i.sqlite")
    yield s
    s.close()


def test_replace_document_roundtrip(store):
    store.replace_document(doc_rec("d1"), [(chunk(0, "tfdt carries baseMediaDecodeTime"), unit_vec(0), 9)])
    hits = store.fts_search('"tfdt"', 5, None, None)
    assert len(hits) == 1 and store.chunk(hits[0][0]).token_count == 9
    vecs, ids = store.all_vectors(None, None)
    assert vecs.shape == (1, 768) and vecs.dtype == np.float32
    assert ids.tolist() == [hits[0][0]]
    np.testing.assert_allclose(vecs[0], unit_vec(0))


def test_chunk_fields_roundtrip(store):
    c = chunk(3, "body", heading_path=["A", "B"], section="1.2", page_start=4, page_end=5,
              page_label_start="iv", page_label_end="v", anchor="sec-1-2")
    store.replace_document(doc_rec("d1"), [(c, unit_vec(1), 7)])
    rec = store.chunk(chunk_id_at(store, "d1", 3))
    assert (rec.doc_id, rec.ord, rec.text, rec.heading_path, rec.section) == ("d1", 3, "body", ["A", "B"], "1.2")
    assert (rec.page_start, rec.page_end, rec.page_label_start, rec.page_label_end, rec.anchor) == (4, 5, "iv", "v", "sec-1-2")
    assert store.chunk(99999) is None


def test_doc_name_matchable_via_heading(store):
    store.replace_document(doc_rec("iso", cite_as="14496-12"), [(chunk(0, "plain words", heading_path=["Boxes"]), unit_vec(0), 1)])
    assert len(store.fts_search('"14496"', 5, None, None)) == 1
    assert len(store.fts_search('"boxes"', 5, None, None)) == 1


def test_replace_document_replaces_not_appends(store):
    for _ in range(2):
        store.replace_document(doc_rec("d1"), [(chunk(0, "alpha"), unit_vec(0), 1), (chunk(1, "beta"), unit_vec(1), 1)])
    assert store.doc("d1").n_chunks == 2 and store.all_vectors(None, None)[0].shape[0] == 2
    assert len(store.fts_search('"alpha"', 10, None, None)) == 1


def test_replace_removes_old_fts_rows(store):
    store.replace_document(doc_rec("d1"), [(chunk(0, "alpha"), unit_vec(0), 1)])
    store.replace_document(doc_rec("d1"), [(chunk(0, "gamma"), unit_vec(0), 1)])
    assert store.fts_search('"alpha"', 10, None, None) == []
    assert len(store.fts_search('"gamma"', 10, None, None)) == 1


def test_replace_is_atomic_on_failure(store):
    store.replace_document(doc_rec("d1"), [(chunk(0, "alpha"), unit_vec(0), 1)])
    g = store.generation()
    bad = [(chunk(0, "new"), unit_vec(0), 1), (chunk(1, "bad"), None, 1)]
    with pytest.raises(Exception):
        store.replace_document(doc_rec("d1"), bad)
    assert len(store.fts_search('"alpha"', 10, None, None)) == 1
    assert store.fts_search('"new"', 10, None, None) == []
    assert store.generation() == g


def test_generation_increments(store):
    g = store.generation()
    store.replace_document(doc_rec("d1"), [])
    assert store.generation() == g + 1
    store.delete_document("d1")
    assert store.generation() == g + 2
    store.clear()
    assert store.generation() == g + 3


def test_generation_visible_to_other_instance(tmp_path):
    path = tmp_path / "i.sqlite"
    a, b = Store(path), Store(path)
    try:
        g = b.generation()
        a.replace_document(doc_rec("d1"), [])
        assert b.generation() == g + 1
    finally:
        a.close()
        b.close()


def test_filters_and_neighbours(store):
    store.replace_document(doc_rec("p", type="paper"), [(chunk(i, f"x{i} shared"), unit_vec(i), 1) for i in range(5)])
    store.replace_document(doc_rec("s", type="spec-pdf"), [(chunk(0, "x0 shared"), unit_vec(0), 1)])
    assert store.all_vectors(None, ["spec-pdf"])[0].shape[0] == 1
    assert store.all_vectors(["p"], None)[0].shape[0] == 5
    assert store.all_vectors(["p"], ["spec-pdf"])[0].shape[0] == 0
    assert len(store.fts_search('"shared"', 50, None, None)) == 6
    assert len(store.fts_search('"shared"', 50, None, ["spec-pdf"])) == 1
    assert len(store.fts_search('"shared"', 50, ["p"], None)) == 5
    assert len(store.fts_search('"shared"', 2, None, None)) == 2
    cid = chunk_id_at(store, "p", ord=2)
    assert [c.ord for c in store.neighbours(cid, 1, 1)] == [1, 2, 3]
    assert [c.ord for c in store.neighbours(cid, 0, 0)] == [2]
    assert [c.ord for c in store.neighbours(chunk_id_at(store, "p", 0), 2, 1)] == [0, 1]


def test_fts_scores_best_first(store):
    store.replace_document(doc_rec("d"), [(chunk(0, "tfdt"), unit_vec(0), 1),
                                          (chunk(1, "tfdt tfdt tfdt other words here and there"), unit_vec(1), 1)])
    hits = store.fts_search('"tfdt"', 5, None, None)
    assert [h[1] for h in hits] == sorted(h[1] for h in hits)  # bm25: lower is better


def test_all_vectors_empty(store):
    vecs, ids = store.all_vectors(None, None)
    assert vecs.shape == (0, 768) and vecs.dtype == np.float32 and len(ids) == 0


def test_mark_failed_records_entry_fields(store):
    e = Entry(id="x", path="papers/x.pdf", sha256="abc", title="T", cite_as="C", type="paper",
              edition="2", origin=None, added="2026-01-01")
    store.replace_document(doc_rec("x"), [(chunk(0, "old"), unit_vec(0), 1)])
    store.mark_failed(doc_record(e, "/abs/x.pdf", error="boom"))
    d = store.doc("x")
    assert (d.status, d.error, d.sha256, d.cite_as, d.title, d.edition, d.type, d.path) == \
        ("failed", "boom", "abc", "C", "T", "2", "paper", "/abs/x.pdf")
    assert (d.n_chunks, d.chunker_version, d.scanned) == (0, "", False)
    assert store.fts_search('"old"', 5, None, None) == []
    assert store.all_vectors(None, None)[0].shape[0] == 0


def test_writes_stamp_indexed_at_in_utc(store, monkeypatch):
    store.replace_document(doc_rec("a"), [(chunk(0, "alpha"), unit_vec(0), 1)])
    stamp = datetime.fromisoformat(store.doc("a").indexed_at)
    assert stamp.utcoffset() == timedelta(0) and abs(datetime.now(stamp.tzinfo) - stamp) < timedelta(minutes=1)
    monkeypatch.setattr("research_rag.store._now", lambda: "2099-01-01T00:00:00+00:00")
    e = Entry(id="b", path="papers/b.pdf", sha256="s", title="B", cite_as="B", type="paper",
              edition=None, origin=None, added="2026-01-01")
    store.mark_failed(doc_record(e, "/abs/b.pdf", error="boom"))
    assert store.doc("b").indexed_at == "2099-01-01T00:00:00+00:00"
    assert store.last_indexed_at() == "2099-01-01T00:00:00+00:00"


def test_last_indexed_at_empty_index(store):
    assert store.last_indexed_at() is None


def test_index_without_indexed_at_column_is_migrated(tmp_path):
    """An index built before indexed_at existed opens, and its documents report no time."""
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE documents (
            id TEXT PRIMARY KEY, sha256 TEXT NOT NULL, cite_as TEXT NOT NULL, title TEXT NOT NULL,
            edition TEXT, type TEXT NOT NULL, path TEXT NOT NULL, origin TEXT,
            status TEXT NOT NULL, error TEXT, chunker_version TEXT NOT NULL,
            scanned INTEGER NOT NULL, n_chunks INTEGER NOT NULL);
        INSERT INTO documents VALUES ('old', 'sha', 'Old', 'Old', NULL, 'paper', '/lib/old.pdf', NULL,
                                      'indexed', NULL, '2', 0, 1);""")
    conn.close()
    s = Store(path)
    try:
        assert s.doc("old").indexed_at is None and s.last_indexed_at() is None
        s.replace_document(doc_rec("new"), [(chunk(0, "x"), unit_vec(0), 1)])
        assert s.doc("new").indexed_at is not None
    finally:
        s.close()


def test_delete_and_clear_keep_meta(store):
    store.set_meta({"model": "m"})
    store.replace_document(doc_rec("a"), [(chunk(0, "alpha"), unit_vec(0), 1)])
    store.replace_document(doc_rec("b"), [(chunk(0, "beta"), unit_vec(1), 1)])
    store.delete_document("a")
    assert store.doc("a") is None and store.fts_search('"alpha"', 5, None, None) == []
    assert [d.id for d in store.docs()] == ["b"]
    store.clear()
    assert store.docs() == [] and store.all_vectors(None, None)[0].shape[0] == 0
    assert store.fts_search('"beta"', 5, None, None) == []
    assert store.get_meta()["model"] == "m"


def test_meta_roundtrip_excludes_generation(store):
    store.set_meta({"a": "1"})
    store.set_meta({"a": "2", "b": "3"})
    assert store.get_meta() == {"a": "2", "b": "3"}


def test_doc_fields_roundtrip(store):
    store.replace_document(doc_rec("d", scanned=True, edition="3", origin="http://x", chunker_version="9"), [])
    d = store.doc("d")
    assert d.scanned is True and d.edition == "3" and d.origin == "http://x" and d.chunker_version == "9"
    assert store.doc("nope") is None


def test_wal_mode_and_parent_dir(tmp_path):
    s = Store(tmp_path / "a" / "b" / "i.sqlite")
    try:
        assert s._conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        s.close()


def test_filter_values_are_not_interpolated(store):
    store.replace_document(doc_rec("p"), [(chunk(0, "x"), unit_vec(0), 1)])
    assert store.all_vectors(["p' OR '1'='1"], None)[0].shape[0] == 0
    assert store.fts_search('"x"', 5, None, ["paper') OR 1=1 --"]) == []


def test_chunk_docs_maps_ids_to_documents(indexed_store):
    ids = [chunk_id_at(indexed_store, "seq", 1), chunk_id_at(indexed_store, "iso", 0)]
    assert indexed_store.chunk_docs([*ids, 999999]) == {ids[0]: "seq", ids[1]: "iso"}
    assert indexed_store.chunk_docs([]) == {}


def test_exclude_ids_filters_both_rankers(store):
    store.replace_document(doc_rec("p", type="paper"), [(chunk(i, f"x{i} shared"), unit_vec(i), 1) for i in range(5)])
    store.replace_document(doc_rec("s", type="spec-pdf"), [(chunk(0, "x0 shared"), unit_vec(0), 1)])
    assert store.all_vectors(None, None, exclude_ids={"p"})[0].shape[0] == 1
    assert len(store.fts_search('"shared"', 50, None, None, exclude_ids={"p"})) == 1
    assert store.all_vectors(["p"], None, exclude_ids={"s"})[0].shape[0] == 5
    _, ids, docs = store.all_vectors_with_docs(None, None)
    assert len(ids) == len(docs) == 6 and sorted(set(docs)) == ["p", "s"]

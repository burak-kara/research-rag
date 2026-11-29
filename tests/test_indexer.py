import json
import pytest

from conftest import DownEmbedder, FakeEmbedder
from research_rag import cli
from research_rag.blocks import Block, ParsedDoc
from research_rag.indexer import run_index, status_rows
from research_rag.manifest import Manifest, add
from research_rag.store import Store


def _doc(n_sections=2, paragraph="Alpha beta gamma. "):
    blocks = []
    for i in range(n_sections):
        blocks.append(Block("heading", f"Section {i}", section=str(i + 1), level=1))
        blocks.append(Block("text", paragraph * 20))
    return ParsedDoc(blocks)


def fake_parser(path):
    return _doc()


def boom(path):
    raise ValueError("bad pdf")


def long_doc_parser(path):
    return ParsedDoc([Block("heading", "Big", section="1", level=1), Block("text", "word " * 400)])


FAKE_PARSERS = dict.fromkeys(["paper", "spec-pdf", "spec-html", "ietf-draft"], fake_parser)


@pytest.fixture
def store(cfg):
    s = Store(cfg.index_path)
    yield s
    s.close()


@pytest.fixture
def two_docs(cfg) -> list[str]:
    ids = []
    for name, cite in (("a.pdf", "Paper A 2020"), ("b.html", "Spec B 2021")):
        src = cfg.home / "incoming" / name
        src.parent.mkdir(exist_ok=True)
        src.write_bytes(name.encode())
        entry, _ = add(cfg, str(src), into="papers", cite_as=cite)
        ids.append(entry.id)
    return sorted(ids)


def _all_chunks(store):
    return [store.chunk(r[0]) for r in store._conn.execute("SELECT id FROM chunks ORDER BY id")]


def _edit_manifest(cfg, fn):
    f = cfg.library_dir / "manifest.json"
    data = json.loads(f.read_text())
    data["entries"] = fn(data["entries"])
    f.write_text(json.dumps(data))


def test_index_then_skip_unchanged(cfg, store, fake_embedder, two_docs):
    r1 = run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    r2 = run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    assert sorted(r1.indexed) == two_docs and sorted(r2.skipped) == two_docs
    assert r2.indexed == []


def test_metadata_fields_do_not_trigger_reindex(cfg, store, fake_embedder, two_docs):
    run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    _edit_manifest(cfg, lambda es: [{**e, "doi": "10.1/x", "authors": ["A, B"], "year": "2020", "bibkey": "a2020"}
                                    for e in es])
    r = run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    assert r.indexed == [] and sorted(r.skipped) == two_docs


def test_skipped_documents_keep_their_indexed_at(cfg, store, fake_embedder, two_docs, monkeypatch):
    monkeypatch.setattr("research_rag.store._now", lambda: "2026-11-28T08:00:00+00:00")
    run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    monkeypatch.setattr("research_rag.store._now", lambda: "2026-11-29T08:00:00+00:00")
    _edit_manifest(cfg, lambda es: [{**e, "cite_as": "Changed 2026"} if e["id"] == two_docs[1] else e for e in es])
    run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    assert store.doc(two_docs[0]).indexed_at == "2026-11-28T08:00:00+00:00"
    assert store.doc(two_docs[1]).indexed_at == "2026-11-29T08:00:00+00:00"


def test_parse_failure_recorded_and_run_continues(cfg, store, fake_embedder, two_docs):
    r = run_index(cfg, store, fake_embedder, parsers={**FAKE_PARSERS, "paper": boom})
    assert list(r.failed) == [two_docs[0]] and "ValueError: bad pdf" in r.failed[two_docs[0]]
    assert store.doc(two_docs[0]).status == "failed"
    assert r.indexed == [two_docs[1]]


def test_fingerprint_change_forces_full_rebuild(cfg, store, fake_embedder, two_docs):
    run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    r = run_index(cfg, store, FakeEmbedder(dims_tag="512"), parsers=FAKE_PARSERS)
    assert "dims" in r.full_rebuild_reason and sorted(r.indexed) == two_docs


def test_only_with_changed_fingerprint_rebuilds_everything(cfg, store, fake_embedder, two_docs):
    run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    r = run_index(cfg, store, FakeEmbedder(dims_tag="512"), only=two_docs[1], parsers=FAKE_PARSERS)
    assert "dims" in r.full_rebuild_reason and sorted(r.indexed) == two_docs
    assert store.get_meta()["dims"] == "512"


def test_chunker_version_change_forces_rebuild_once(cfg, store, fake_embedder, two_docs, monkeypatch):
    run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    monkeypatch.setattr("research_rag.indexer.CHUNKER_VERSION", "999")
    r = run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    assert "chunker_version" in r.full_rebuild_reason and sorted(r.indexed) == two_docs
    again = run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    assert again.full_rebuild_reason is None and sorted(again.skipped) == two_docs and again.indexed == []


def test_over_cap_chunk_is_resplit(cfg, store, two_docs):
    emb = FakeEmbedder(token_count=lambda text: 2000 if len(text) > 400 else 100)
    run_index(cfg, store, emb, parsers=dict.fromkeys(["paper", "spec-pdf", "spec-html", "ietf-draft"], long_doc_parser))
    chunks = _all_chunks(store)
    assert len(chunks) > 2 and all(c.token_count <= 1024 for c in chunks)
    for doc_id in two_docs:
        assert [c.ord for c in chunks if c.doc_id == doc_id] == list(range(store.doc(doc_id).n_chunks))


def test_never_fitting_chunk_fails_document_after_bounded_resplit(cfg, store, two_docs):
    emb = FakeEmbedder(token_count=lambda text: 2000)
    r = run_index(cfg, store, emb, parsers=dict.fromkeys(["paper", "spec-pdf", "spec-html", "ietf-draft"], long_doc_parser))
    assert set(r.failed) == set(two_docs)
    assert all(e == "chunk exceeds token cap after re-splitting" for e in r.failed.values())
    assert store.doc(two_docs[0]).status == "failed" and _all_chunks(store) == []


def test_removed_from_manifest_is_deleted(cfg, store, fake_embedder, two_docs):
    run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    _edit_manifest(cfg, lambda es: [e for e in es if e["id"] != two_docs[0]])
    assert run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS).removed == [two_docs[0]]
    assert store.doc(two_docs[0]) is None


def test_manifest_metadata_change_reindexes(cfg, store, fake_embedder, two_docs):
    run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)

    def edit(es):
        for e in es:
            if e["id"] == two_docs[0]:
                e["cite_as"] = "Corrected 2024"
        return es

    _edit_manifest(cfg, edit)
    r = run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    assert r.indexed == [two_docs[0]] and store.doc(two_docs[0]).cite_as == "Corrected 2024"


def test_embedded_title_starts_with_cite_as(cfg, store, two_docs):
    emb = FakeEmbedder()
    run_index(cfg, store, emb, parsers=FAKE_PARSERS)
    entry = Manifest.load(cfg).by_id(two_docs[0])
    assert any(t.startswith(f"title: {entry.cite_as} › ") for t in emb.inputs)


def test_missing_file_is_a_document_failure(cfg, store, fake_embedder, two_docs):
    (cfg.library_dir / Manifest.load(cfg).by_id(two_docs[0]).path).unlink()
    r = run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    assert "FileNotFoundError" in r.failed[two_docs[0]] and two_docs[1] in r.indexed


def test_full_reindexes_everything_and_only_limits(cfg, store, fake_embedder, two_docs):
    run_index(cfg, store, fake_embedder, parsers=FAKE_PARSERS)
    assert sorted(run_index(cfg, store, fake_embedder, full=True, parsers=FAKE_PARSERS).indexed) == two_docs
    r = run_index(cfg, store, fake_embedder, only=two_docs[1], parsers=FAKE_PARSERS)
    assert r.skipped == [two_docs[1]] and r.indexed == []


def test_embed_error_aborts_run(cfg, store, two_docs):
    from research_rag.embed import EmbedError
    emb = FakeEmbedder()
    emb.embed = lambda text: (_ for _ in ()).throw(EmbedError("down"))
    with pytest.raises(EmbedError):
        run_index(cfg, store, emb, parsers=FAKE_PARSERS)
    assert [d for d in store.docs() if d.status == "failed"] == []


def test_status_rows(cfg, store, fake_embedder, two_docs, monkeypatch):
    assert {r[2:] for r in status_rows(cfg, store)} == {("pending", 0, "", "not indexed")}
    monkeypatch.setattr("research_rag.store._now", lambda: "2026-11-28T08:00:00+00:00")
    run_index(cfg, store, fake_embedder, parsers={**FAKE_PARSERS, "paper": boom})
    rows = {r[0]: r for r in status_rows(cfg, store)}
    assert rows[two_docs[0]][2] == "failed" and "bad pdf" in rows[two_docs[0]][5]
    assert rows[two_docs[1]][2] == "indexed" and rows[two_docs[1]][3] > 0
    assert {r[4] for r in rows.values()} == {"2026-11-28T08:00:00+00:00"}


def test_cli_index_ollama_down_exits_1(cfg, monkeypatch, capsys):
    monkeypatch.setattr(cli, "make_embedder", lambda cfg: DownEmbedder())
    assert cli.main(["index"]) == 1 and "ollama serve" in capsys.readouterr().err


def test_cli_index_and_status(cfg, monkeypatch, capsys, two_docs):
    monkeypatch.setattr(cli, "make_embedder", lambda cfg: FakeEmbedder())
    monkeypatch.setattr("research_rag.indexer.DEFAULT_PARSERS", FAKE_PARSERS)
    monkeypatch.setattr("research_rag.store._now", lambda: "2026-11-28T08:00:00+00:00")
    assert cli.main(["index"]) == 0
    out = capsys.readouterr().out
    assert f"indexed {two_docs[0]} (" in out and "indexed: 2" in out
    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert f"{two_docs[0]}\tpaper\tindexed" in out[0] and "\t2026-11-28T08:00:00+00:00" in out[0]
    assert out[-1] == "last indexed: 2026-11-28T08:00:00+00:00"


class _PartialConverter:
    """Docling stand-in whose conversion only partly succeeds."""

    def convert(self, path):
        from types import SimpleNamespace

        from docling.datamodel.base_models import ConversionStatus

        errors = [SimpleNamespace(error_message="page 2: layout model failed"),
                  SimpleNamespace(error_message="page 3: table\nstructure failed")]
        return SimpleNamespace(status=ConversionStatus.PARTIAL_SUCCESS, errors=errors, document=None)


def test_docling_partial_success_fails_document_with_reason(cfg, store, fake_embedder, monkeypatch):
    from fixtures.make_pdf import make_spec_pdf

    import research_rag.parse_html
    import research_rag.parse_pdf

    monkeypatch.setattr(research_rag.parse_pdf, "get_converter", _PartialConverter)
    monkeypatch.setattr(research_rag.parse_html, "get_converter", _PartialConverter)
    src = cfg.home / "incoming"
    src.mkdir()
    make_spec_pdf(src / "spec.pdf")
    (src / "page.html").write_text("<html><body><h1>T</h1><p>text</p></body></html>")
    pdf, _ = add(cfg, str(src / "spec.pdf"), into="papers", cite_as="Spec PDF")
    html, _ = add(cfg, str(src / "page.html"), into="specs", cite_as="Spec HTML")
    r = run_index(cfg, store, fake_embedder)
    for id in (pdf.id, html.id):
        error = store.doc(id).error
        assert store.doc(id).status == "failed" and r.failed[id] == error
        assert "partial_success" in error and "page 2: layout model failed" in error
        assert "page 3: table structure failed" in error and "\n" not in error


def test_zero_chunk_document_is_failed(cfg, store, fake_embedder, two_docs):
    r = run_index(cfg, store, fake_embedder, parsers={**FAKE_PARSERS, "paper": lambda path: ParsedDoc([])})
    assert r.failed == {two_docs[0]: "no extractable text"}
    assert store.doc(two_docs[0]).status == "failed" and store.doc(two_docs[0]).error == "no extractable text"
    assert r.indexed == [two_docs[1]]


def test_unknown_only_id_is_rejected(cfg, store, fake_embedder, two_docs):
    with pytest.raises(ValueError, match="unknown document id: nope"):
        run_index(cfg, store, fake_embedder, only="nope", parsers=FAKE_PARSERS)


def test_progress_reports_indexed_and_failed(cfg, store, fake_embedder, two_docs):
    lines = []
    parsers = {**FAKE_PARSERS, "spec-html": boom}
    run_index(cfg, store, fake_embedder, parsers=parsers, progress=lines.append)
    assert sorted(lines) == sorted([f"indexed {two_docs[0]} (1 chunks)", f"failed {two_docs[1]}: ValueError: bad pdf"])

import asyncio
import subprocess
import sys

from conftest import DownEmbedder, doc_rec, middle_chunk_id
from research_rag.search import Searcher
from research_rag.server import build_server, tool_expand, tool_list_documents, tool_search
from research_rag.store import Store


def test_search_tool_returns_citations(indexed_store, fake_embedder):
    out = tool_search(Searcher(indexed_store, fake_embedder), "tfdt")
    assert out["note"] is None and out["results"][0]["citation"].startswith("ISO/IEC 14496-12:2022, §")


def test_search_tool_reports_ollama_down(indexed_store):
    out = tool_search(Searcher(indexed_store, DownEmbedder()), "tfdt")
    assert out["results"] == [] and "ollama serve" in out["note"]


def test_search_tool_empty_index(tmp_path, fake_embedder):
    out = tool_search(Searcher(Store(tmp_path / "e.sqlite"), fake_embedder), "x")
    assert out == {"results": [], "note": Searcher.EMPTY_INDEX_MSG}


def test_expand_returns_neighbours_in_order(indexed_store):
    out = tool_expand(indexed_store, middle_chunk_id(indexed_store), 1, 1)
    assert [c["ord"] for c in out["chunks"]] == [1, 2, 3]
    assert all(c["citation"].startswith("Seq 2024") for c in out["chunks"])


def test_expand_unknown_chunk_is_a_note(indexed_store):
    assert tool_expand(indexed_store, 999999) == {"chunks": [], "note": "Unknown chunk id 999999"}


def _write_manifest(cfg, entries):
    import json
    rows = [{"id": id, "path": f"papers/{id}.pdf", "sha256": "sha", "title": id, "cite_as": cite,
             "type": type, "edition": None, "origin": None, "added": "2026-11-27"}
            for id, type, cite in entries]
    (cfg.library_dir / "manifest.json").write_text(json.dumps({"entries": rows}))


def test_list_documents_shows_indexed_and_failed(cfg, indexed_store):
    indexed_store.replace_document(doc_rec("bad", type="paper", status="failed", error="boom"), [])
    indexed_store.replace_document(doc_rec("scan", type="paper", scanned=True, n_chunks=0), [])
    _write_manifest(cfg, [("iso", "spec-pdf", "ISO/IEC 14496-12:2022"), ("hls", "spec-html", "RFC 8216bis-15"),
                          ("bad", "paper", "bad"), ("scan", "paper", "scan")])
    docs = {d["id"]: d for d in tool_list_documents(cfg, indexed_store)["documents"]}
    assert docs["bad"]["status"] == "failed" and docs["bad"]["note"] == "boom"
    assert docs["scan"]["note"] == "scanned (OCR)"
    assert docs["iso"]["note"] is None and docs["iso"]["cite_as"] == "ISO/IEC 14496-12:2022"
    assert docs["iso"]["indexed_at"] == indexed_store.doc("iso").indexed_at is not None
    assert set(docs["iso"]) == {"id", "cite_as", "type", "edition", "status", "n_chunks", "indexed_at", "note"}
    assert "seq" not in docs  # in the store but not the manifest: removed on the next index
    only = tool_list_documents(cfg, indexed_store, "spec-html")["documents"]
    assert [d["id"] for d in only] == ["hls"]


def test_list_documents_shows_unindexed_manifest_entry_as_pending(cfg, indexed_store):
    _write_manifest(cfg, [("iso", "spec-pdf", "ISO/IEC 14496-12:2022"), ("new-paper", "paper", "New Paper 2026")])
    docs = {d["id"]: d for d in tool_list_documents(cfg, indexed_store)["documents"]}
    assert docs["new-paper"] == {"id": "new-paper", "cite_as": "New Paper 2026", "type": "paper", "edition": None,
                                 "status": "pending", "n_chunks": 0, "indexed_at": None,
                                 "note": "not indexed"}
    assert docs["iso"]["status"] == "indexed"


def test_search_tool_rejects_unknown_doc_types(indexed_store, fake_embedder):
    out = tool_search(Searcher(indexed_store, fake_embedder), "tfdt", doc_types=["spec-pdf", "rfc"])
    assert out == {"results": [], "note": "Unknown doc_types: rfc — valid types: paper, spec-pdf, spec-html, ietf-draft"}
    assert fake_embedder.inputs == []


def test_server_import_does_not_load_docling():
    code = "import sys, research_rag.server; print('docling' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_server_registers_three_tools(cfg, indexed_store, fake_embedder):
    srv = build_server(cfg, indexed_store, fake_embedder)
    assert {t.name for t in asyncio.run(srv.list_tools())} == {"search", "expand", "list_documents"}


def test_search_tool_reports_embedding_config_mismatch(indexed_store, fake_embedder):
    indexed_store.set_meta({**fake_embedder.fingerprint(), "dims": "512"})
    out = tool_search(Searcher(indexed_store, fake_embedder), "tfdt")
    assert out == {"results": [], "note": "Index built with a different embedding config "
                                          "(dims: 512 ≠ 768) — run: research-rag index"}

import asyncio
import subprocess
import sys

from conftest import DownEmbedder, doc_rec, middle_chunk_id, put
from research_rag.search import Searcher
from research_rag.server import build_server, tool_bibtex, tool_expand, tool_list_documents, tool_search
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
    assert set(docs["iso"]) == {"id", "cite_as", "type", "edition", "doi", "year", "bibkey", "superseded_by",
                                "status", "n_chunks", "indexed_at", "note"}
    assert "seq" not in docs  # in the store but not the manifest: removed on the next index
    only = tool_list_documents(cfg, indexed_store, "spec-html")["documents"]
    assert [d["id"] for d in only] == ["hls"]


def test_list_documents_shows_unindexed_manifest_entry_as_pending(cfg, indexed_store):
    _write_manifest(cfg, [("iso", "spec-pdf", "ISO/IEC 14496-12:2022"), ("new-paper", "paper", "New Paper 2026")])
    docs = {d["id"]: d for d in tool_list_documents(cfg, indexed_store)["documents"]}
    assert docs["new-paper"] == {"id": "new-paper", "cite_as": "New Paper 2026", "type": "paper", "edition": None,
                                 "doi": None, "year": None, "bibkey": None, "superseded_by": None, "status": "pending", "n_chunks": 0, "indexed_at": None,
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


def test_server_registers_five_tools(cfg, indexed_store, fake_embedder):
    srv = build_server(cfg, indexed_store, fake_embedder)
    tools = {t.name for t in asyncio.run(srv.list_tools())}
    assert tools == {"search", "expand", "list_documents", "bibtex", "verify_quote"}


def test_instructions_mention_verify_quote():
    from research_rag.server import INSTRUCTIONS
    assert "`verify_quote`" in INSTRUCTIONS


def test_search_tool_reports_embedding_config_mismatch(indexed_store, fake_embedder):
    indexed_store.set_meta({**fake_embedder.fingerprint(), "dims": "512"})
    out = tool_search(Searcher(indexed_store, fake_embedder), "tfdt")
    assert out == {"results": [], "note": "Index built with a different embedding config "
                                          "(dims: 512 ≠ 768) — run: research-rag index"}


BIB = b"""@misc{iso14496,
    title = {{ISO/IEC} 14496-12:2022 ISO base media file format},
    year  = 2022
}
@inproceedings{mao2017pensieve,
    author = {Mao, Hongzi and Netravali, Ravi},
    doi    = {10.1145/3098822.3098843},
    title  = {Neural Adaptive Video Streaming with {Pensieve}},
    year   = {2017}
}
"""


def _link(cfg, links):
    import json
    _write_manifest(cfg, [(id, t, c) for id, t, c, _ in links])
    f = cfg.library_dir / "manifest.json"
    data = json.loads(f.read_text())
    for row, (*_, key) in zip(data["entries"], links):
        if key:
            row["bibkey"] = key
    f.write_text(json.dumps(data))


def test_search_attaches_bibkey_and_each_entry_once(cfg, indexed_store, fake_embedder):
    put(cfg, "references.bib", BIB)
    _link(cfg, [("iso", "spec-pdf", "ISO/IEC 14496-12:2022", "iso14496"), ("hls", "spec-html", "RFC 8216bis-15", None)])
    out = tool_search(Searcher(indexed_store, fake_embedder), "box sample tag", k=8, cfg=cfg)
    by_doc = {r["doc_id"]: r["bibkey"] for r in out["results"]}
    assert by_doc["iso"] == "iso14496" and by_doc.get("hls", None) is None
    assert sum(r["doc_id"] == "iso" for r in out["results"]) == 2  # two iso hits ...
    assert list(out["bibtex"]) == ["iso14496"]                     # ... one entry
    assert out["bibtex"]["iso14496"].startswith("@misc{iso14496,")


def test_bibtex_tool_lookups(cfg):
    put(cfg, "references.bib", BIB)
    _link(cfg, [("pensieve", "paper", "Mao et al. 2017", "mao2017pensieve")])
    by_key = tool_bibtex(cfg, keys=["mao2017pensieve", "nope"])
    assert [e["key"] for e in by_key["entries"]] == ["mao2017pensieve"] and by_key["note"] == "Not found: nope"
    assert by_key["entries"][0]["doc_id"] == "pensieve"
    assert tool_bibtex(cfg, doi="https://doi.org/10.1145/3098822.3098843")["entries"][0]["key"] == "mao2017pensieve"
    no_file = tool_bibtex(cfg, query="base media file format")["entries"]
    assert [(e["key"], e["doc_id"]) for e in no_file] == [("iso14496", None)]
    assert tool_bibtex(cfg) == {"entries": [], "note": "Give keys, doi or query"}
    assert tool_bibtex(cfg, query="zzz") == {"entries": [], "note": "No matching entry"}


def test_instructions_cover_multi_source_answers():
    from research_rag.server import INSTRUCTIONS
    assert "filtered search for each candidate document" in INSTRUCTIONS
    assert "primary report" in INSTRUCTIONS


def _supersede(cfg, links):
    """Manifest with iso, hls and seq; `links` maps an id to its superseded_by."""
    import json
    _write_manifest(cfg, [("iso", "spec-pdf", "ISO/IEC 14496-12:2022"), ("hls", "spec-html", "RFC 8216bis-15"),
                          ("seq", "paper", "Seq 2024")])
    f = cfg.library_dir / "manifest.json"
    data = json.loads(f.read_text())
    for row in data["entries"]:
        if row["id"] in links:
            row["superseded_by"] = links[row["id"]]
    f.write_text(json.dumps(data))


def test_search_hides_superseded(cfg, indexed_store, fake_embedder):
    _supersede(cfg, {"iso": "hls"})
    out = tool_search(Searcher(indexed_store, fake_embedder), "tfdt", cfg=cfg)
    assert out["results"] and "iso" not in {r["doc_id"] for r in out["results"]}


def test_search_all_editions_returns_old(cfg, indexed_store, fake_embedder):
    _supersede(cfg, {"iso": "hls"})
    out = tool_search(Searcher(indexed_store, fake_embedder), "tfdt", cfg=cfg, all_editions=True)
    assert out["results"][0]["doc_id"] == "iso"


def test_search_doc_ids_reaches_old(cfg, indexed_store, fake_embedder):
    _supersede(cfg, {"iso": "hls"})
    out = tool_search(Searcher(indexed_store, fake_embedder), "tfdt", doc_ids=["iso"], cfg=cfg)
    assert out["results"] and {r["doc_id"] for r in out["results"]} == {"iso"}


def test_search_keeps_old_when_successor_failed(cfg, indexed_store, fake_embedder):
    indexed_store.replace_document(doc_rec("hls", status="failed", error="boom"), [])
    _supersede(cfg, {"iso": "hls"})
    out = tool_search(Searcher(indexed_store, fake_embedder), "tfdt", cfg=cfg)
    assert out["results"][0]["doc_id"] == "iso"


def test_list_documents_shows_superseded_by(cfg, indexed_store):
    _supersede(cfg, {"iso": "hls"})
    docs = {d["id"]: d for d in tool_list_documents(cfg, indexed_store)["documents"]}
    assert docs["iso"]["superseded_by"] == "hls" and docs["hls"]["superseded_by"] is None


def test_expand_and_verify_quote_work_on_hidden_doc(cfg, indexed_store):
    from conftest import chunk_id_at
    from research_rag.quote import tool_verify_quote
    _supersede(cfg, {"iso": "hls"})
    assert tool_expand(indexed_store, chunk_id_at(indexed_store, "iso", 0))["chunks"]
    assert tool_verify_quote(indexed_store, "iso", "The tfdt box carries the base media decode time.")["found"]


def test_instructions_and_docstring_describe_editions(cfg, indexed_store, fake_embedder):
    from research_rag.server import INSTRUCTIONS
    assert "only the latest edition" in INSTRUCTIONS and "all_editions" in INSTRUCTIONS
    assert "Several editions of a spec may appear" not in INSTRUCTIONS
    tools = asyncio.run(build_server(cfg, indexed_store, fake_embedder).list_tools())
    search = next(t for t in tools if t.name == "search")
    assert "all_editions" in search.input_schema["properties"] and "Older editions are hidden" in search.description

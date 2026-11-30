"""MCP stdio server exposing search, expand and list_documents.

stdout is the protocol channel: nothing here may print to it.
"""

import sys
from dataclasses import asdict
from typing import get_args

from mcp.server.mcpserver import MCPServer

from research_rag.bib import load_bib
from research_rag.citation import format_citation
from research_rag.config import Config, ConfigError, load_config, load_env_file
from research_rag.embed import Embedder, EmbedError, make_embedder
from research_rag.manifest import DocType, Manifest
from research_rag.quote import tool_verify_quote
from research_rag.rerank import make_reranker
from research_rag.search import Searcher
from research_rag.store import Store

INSTRUCTIONS = """\
research-rag searches the user's local library of research documents (papers, PDF and HTML specs, Internet-Drafts).
When answering from it:
- Base every claim on returned passages and cite each with the passage's `citation` string.
- If the passages do not cover the question, say plainly that the library does not cover it; do not fill the gap from general knowledge without labelling it as such.
- Use `expand` to read surrounding context instead of guessing what a passage implies.
- An answer can span several documents: a protocol spec and the base spec it references, specs for two protocols, or reports from different years. Search once without filters, then run one `doc_ids`-filtered search for each candidate document that `list_documents` shows, and say which documents you checked.
- `other_sources` lists documents that matched below the top k. When the answer may span documents, run a `doc_ids` search on the ones that fit the question before saying the library does not cover a part.
- For a statistic, cite the primary report rather than a paper that quotes it. Give the year the data describes, what was measured (for example downstream volume, fixed or mobile networks), and whether the figure is a forecast. Do not join figures measured in different ways into one trend, and check that a percentage is the share asked for: the share held by a group of companies is not the share held by one category of traffic.
- Several editions of a spec may appear; name the edition and point out where editions differ.
- Before quoting a normative sentence (MUST, SHOULD) or a figure, call `verify_quote` with the document and the exact text. If it is not found, do not present it as a quote.
- Prefer exact identifiers from the question (box names, tags, syntax elements) in the query.
- When the user asks for a reference or BibTeX, return the entry from `bibtex` verbatim; never compose one.
  Search results carry each document's `bibkey`; the `bibtex` tool also finds works the library has no file for.
"""


def _attach_bibtex(cfg: Config, out: dict) -> dict:
    """Add each hit's `bibkey` and one top-level `bibtex` map with the entries those keys name."""
    hit_ids = {r["doc_id"] for r in out["results"]}
    keys = {e.id: e.bibkey for e in Manifest.load(cfg).entries if e.id in hit_ids}
    bib = load_bib(cfg.library_dir)
    for r in out["results"]:
        r["bibkey"] = keys.get(r["doc_id"])
    out["bibtex"] = {k: e.text for k in sorted({k for k in keys.values() if k}) if (e := bib.get(k))}
    return out


def tool_search(searcher: Searcher, query: str, k: int = 8, doc_ids: list[str] | None = None,
                doc_types: list[str] | None = None, cfg: Config | None = None) -> dict:
    valid = get_args(DocType)
    if unknown := [t for t in doc_types or [] if t not in valid]:
        return {"results": [], "other_sources": [],
                "note": f"Unknown doc_types: {', '.join(unknown)} — valid types: {', '.join(valid)}"}
    try:
        if searcher.is_empty():
            return {"results": [], "other_sources": [], "note": Searcher.EMPTY_INDEX_MSG}
        res = searcher.search_with_sources(query, k, doc_ids, doc_types)
    except EmbedError as e:
        return {"results": [], "other_sources": [], "note": str(e)}
    note = f"Reranking is off for this session: {searcher.rerank_error}" if searcher.rerank_error else None
    out = {"results": [asdict(h) for h in res.hits], "other_sources": [asdict(s) for s in res.other_sources],
           "note": note}
    return _attach_bibtex(cfg, out) if cfg is not None else out


def tool_bibtex(cfg: Config, keys: list[str] | None = None, doi: str | None = None, query: str | None = None,
                k: int = 5) -> dict:
    """BibTeX entries by key, DOI or title/author words, with the library document each one has (if any)."""
    if not (keys or doi or query):
        return {"entries": [], "note": "Give keys, doi or query"}
    bib = load_bib(cfg.library_dir)
    doc_of = {e.bibkey: e.id for e in Manifest.load(cfg).entries if e.bibkey}
    found, missing = [], []
    for key in keys or []:
        (found.append(e) if (e := bib.get(key)) else missing.append(key))
    if doi:
        (found.append(e) if (e := bib.by_doi(doi)) else missing.append(doi))
    if query:
        found.extend(bib.search(query, max(1, min(k, 50))))
    seen, entries = set(), []
    for e in found:
        if e.key not in seen:
            seen.add(e.key)
            entries.append({"key": e.key, "doc_id": doc_of.get(e.key), "source": e.source, "bibtex": e.text})
    note = f"Not found: {', '.join(missing)}" if missing else (None if entries else "No matching entry")
    return {"entries": entries, "note": note}


def tool_expand(store: Store, chunk_id: int, before: int = 1, after: int = 1) -> dict:
    ch = store.chunk(chunk_id)
    if ch is None:
        return {"chunks": [], "note": f"Unknown chunk id {chunk_id}"}
    doc = store.doc(ch.doc_id)
    return {"chunks": [{"chunk_id": c.id, "ord": c.ord, "text": c.text, "citation": format_citation(doc, c)}
                       for c in store.neighbours(chunk_id, max(before, 0), max(after, 0))]}


def tool_list_documents(cfg: Config, store: Store, doc_type: str | None = None) -> dict:
    """The manifest's documents with their index status; entries not yet indexed are "pending"."""
    docs = []
    for e in Manifest.load(cfg).entries:
        if doc_type is not None and e.type != doc_type:
            continue
        rec = store.doc(e.id)
        if rec is None:
            status, n_chunks, indexed_at, note = "pending", 0, None, "not indexed"
        else:
            status, n_chunks, indexed_at = rec.status, rec.n_chunks, rec.indexed_at
            note = rec.error if rec.status == "failed" else "scanned (OCR)" if rec.scanned else None
        docs.append({"id": e.id, "cite_as": e.cite_as, "type": e.type, "edition": e.edition,
                     "doi": e.doi, "year": e.year, "bibkey": e.bibkey,
                     "status": status, "n_chunks": n_chunks, "indexed_at": indexed_at, "note": note})
    return {"documents": docs}


def build_server(cfg: Config, store: Store | None = None, embedder: Embedder | None = None) -> MCPServer:
    store = store or Store(cfg.index_path)
    searcher = Searcher(store, embedder or make_embedder(cfg), make_reranker())
    server = MCPServer("research-rag", instructions=INSTRUCTIONS)

    @server.tool()
    def search(query: str, k: int = 8, doc_ids: list[str] | None = None,
               doc_types: list[str] | None = None) -> dict:
        """Hybrid keyword + semantic search over the library. Returns passages with citations,
        each hit's `bibkey`, a `bibtex` map with those entries, and `other_sources`: documents that
        matched below the top k (search them with `doc_ids`)."""
        return tool_search(searcher, query, k, doc_ids, doc_types, cfg)

    @server.tool()
    def bibtex(keys: list[str] | None = None, doi: str | None = None, query: str | None = None, k: int = 5) -> dict:
        """Look up BibTeX entries by key, DOI, or title/author words, including works with no file in the
        library. Each entry says which library document it belongs to (`doc_id`, or null)."""
        return tool_bibtex(cfg, keys, doi, query, k)

    @server.tool()
    def expand(chunk_id: int, before: int = 1, after: int = 1) -> dict:
        """Return the chunks around a search result (by chunk_id), in document order."""
        return tool_expand(store, chunk_id, before, after)

    @server.tool()
    def list_documents(doc_type: str | None = None) -> dict:
        """List the library's documents with their index status, optionally filtered by type."""
        return tool_list_documents(cfg, store, doc_type)

    @server.tool()
    def verify_quote(doc_id: str, quote: str) -> dict:
        """Check that a quoted sentence appears in a document's indexed text; returns the chunks that hold it."""
        return tool_verify_quote(store, doc_id, quote)

    return server


def main() -> None:
    try:
        load_env_file()
        cfg = load_config()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
    build_server(cfg).run()

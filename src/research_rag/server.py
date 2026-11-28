"""MCP stdio server exposing search, expand and list_documents.

stdout is the protocol channel: nothing here may print to it.
"""

import sys
from dataclasses import asdict
from typing import get_args

from mcp.server.mcpserver import MCPServer

from research_rag.citation import format_citation
from research_rag.config import Config, ConfigError, load_config
from research_rag.embed import Embedder, EmbedError, make_embedder
from research_rag.manifest import DocType, Manifest
from research_rag.search import Searcher
from research_rag.store import Store

INSTRUCTIONS = """\
research-rag searches the user's local library of research documents (papers, PDF and HTML specs, Internet-Drafts).
When answering from it:
- Base every claim on returned passages and cite each with the passage's `citation` string.
- If the passages do not cover the question, say plainly that the library does not cover it; do not fill the gap from general knowledge without labelling it as such.
- Use `expand` to read surrounding context instead of guessing what a passage implies.
- Several editions of a spec may appear; name the edition and point out where editions differ.
- Prefer exact identifiers from the question (box names, tags, syntax elements) in the query.
"""


def tool_search(searcher: Searcher, query: str, k: int = 8, doc_ids: list[str] | None = None,
                doc_types: list[str] | None = None) -> dict:
    valid = get_args(DocType)
    if unknown := [t for t in doc_types or [] if t not in valid]:
        return {"results": [], "note": f"Unknown doc_types: {', '.join(unknown)} — valid types: {', '.join(valid)}"}
    try:
        if searcher.is_empty():
            return {"results": [], "note": Searcher.EMPTY_INDEX_MSG}
        hits = searcher.search(query, k, doc_ids, doc_types)
    except EmbedError as e:
        return {"results": [], "note": str(e)}
    return {"results": [asdict(h) for h in hits], "note": None}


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
                     "status": status, "n_chunks": n_chunks, "indexed_at": indexed_at, "note": note})
    return {"documents": docs}


def build_server(cfg: Config, store: Store | None = None, embedder: Embedder | None = None) -> MCPServer:
    store = store or Store(cfg.index_path)
    searcher = Searcher(store, embedder or make_embedder(cfg))
    server = MCPServer("research-rag", instructions=INSTRUCTIONS)

    @server.tool()
    def search(query: str, k: int = 8, doc_ids: list[str] | None = None,
               doc_types: list[str] | None = None) -> dict:
        """Hybrid keyword + semantic search over the library. Returns passages with citations."""
        return tool_search(searcher, query, k, doc_ids, doc_types)

    @server.tool()
    def expand(chunk_id: int, before: int = 1, after: int = 1) -> dict:
        """Return the chunks around a search result (by chunk_id), in document order."""
        return tool_expand(store, chunk_id, before, after)

    @server.tool()
    def list_documents(doc_type: str | None = None) -> dict:
        """List the library's documents with their index status, optionally filtered by type."""
        return tool_list_documents(cfg, store, doc_type)

    return server


def main() -> None:
    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
    build_server(cfg).run()

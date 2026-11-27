"""MCP stdio server exposing search, expand and list_documents.

stdout is the protocol channel: nothing here may print to it.
"""

from dataclasses import asdict

from mcp.server.mcpserver import MCPServer

from research_rag.citation import format_citation
from research_rag.config import Config, load_config
from research_rag.embed import Embedder, EmbedError, make_embedder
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


def tool_list_documents(store: Store, doc_type: str | None = None) -> dict:
    def note(d):
        return d.error if d.status == "failed" else "scanned (OCR)" if d.scanned else None

    return {"documents": [{"id": d.id, "cite_as": d.cite_as, "type": d.type, "edition": d.edition,
                           "status": d.status, "n_chunks": d.n_chunks, "note": note(d)}
                          for d in store.docs() if doc_type is None or d.type == doc_type]}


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
        """List indexed and failed documents, optionally filtered by type."""
        return tool_list_documents(store, doc_type)

    return server


def main() -> None:
    build_server(load_config()).run()

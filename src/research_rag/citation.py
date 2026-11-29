"""Citation strings for chunks."""

from research_rag.store import ChunkRecord, DocRecord

_PAGED_TYPES = {"paper", "spec-pdf", "ietf-draft"}


def _top_sections(sections: list[str]) -> list[str]:
    """Drop sections nested in an earlier one: [7.6, 7.6.1, 7.7] -> [7.6, 7.7]."""
    out: list[str] = []
    for s in sections:
        if not any(s.startswith(t + ".") for t in out):
            out.append(s)
    return out


def _section_part(ch: ChunkRecord) -> str | None:
    tops = _top_sections(ch.sections)
    if len(tops) > 1:
        return f"§{tops[0]}–{tops[-1]}"
    if ch.section:
        return f"§{ch.section}"
    if ch.heading_path:
        return f"“{ch.heading_path[-1]}”"
    return None


def _page_part(ch: ChunkRecord) -> str | None:
    start = ch.page_label_start or (str(ch.page_start) if ch.page_start is not None else None)
    if start is None:
        return None
    end = ch.page_label_end or (str(ch.page_end) if ch.page_end is not None else None)
    return f"p. {start}–{end}" if end and end != start else f"p. {start}"


def _link_part(doc: DocRecord, ch: ChunkRecord) -> str:
    base = doc.origin if doc.origin and doc.origin.startswith("http") else doc.path
    return f"{base}#{ch.anchor}" if ch.anchor else base


def format_citation(doc: DocRecord, ch: ChunkRecord) -> str:
    location = _page_part(ch) if doc.type in _PAGED_TYPES else _link_part(doc, ch)
    return ", ".join(p for p in (doc.cite_as, _section_part(ch), location) if p)

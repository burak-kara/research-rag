"""HTML parsing: Docling for structure, BeautifulSoup for heading anchors."""
from dataclasses import replace
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from research_rag.blocks import Block, ParsedDoc, docling_items_to_blocks
from research_rag.docling_converter import checked_document, get_converter


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


def _heading_id(h: Tag) -> str | None:
    if h.get("id"):
        return h["id"]
    section = h.find_parent("section", id=True)
    if section:
        return section["id"]
    a = h.find("a", id=True) or h.find("a", attrs={"name": True})
    if a:
        return a.get("id") or a.get("name")
    return None


def _heading_anchors(path: Path) -> list[tuple[str, str | None]]:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    return [(_norm(h.get_text(" ")), _heading_id(h)) for h in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"])]


def _assign_anchors(blocks: list[Block], headings: list[tuple[str, str | None]]) -> list[Block]:
    out: list[Block] = []
    pos = 0
    current: str | None = None
    for b in blocks:
        if b.kind == "heading":
            norm = _norm(b.text)
            current = None
            for i in range(pos, len(headings)):
                if headings[i][0] == norm:
                    current, pos = headings[i][1], i + 1
                    break
        out.append(replace(b, anchor=current))
    return out


def parse_html(path: Path) -> ParsedDoc:
    doc = checked_document(get_converter().convert(path))
    blocks = _assign_anchors(docling_items_to_blocks(doc), _heading_anchors(path))
    return ParsedDoc(blocks=blocks)

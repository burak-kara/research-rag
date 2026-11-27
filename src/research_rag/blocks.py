"""Structural block model shared by all parsers."""
import re
from dataclasses import dataclass
from typing import Literal

Kind = Literal["heading", "text", "table", "list"]


@dataclass(frozen=True)
class Block:
    kind: Kind
    text: str  # tables as Markdown
    page: int | None = None  # 1-based physical page
    anchor: str | None = None
    section: str | None = None  # headings only
    level: int = 0  # headings: depth >= 1; other kinds 0


@dataclass
class ParsedDoc:
    blocks: list[Block]
    page_labels: list[str] | None = None  # index = physical page - 1
    scanned: bool = False


_NUMERIC = r"\d+(?:\.\d+)*"
_ANNEX = r"(?:Annex|Appendix) [A-Z]"
_LETTERED = r"[A-Z](?:\.\d+)+"
_BARE_ANNEX = r"[A-Z](?=\.\s)"
_SECTION_RE = re.compile(
    rf"^(?:(?P<num>{_NUMERIC})|(?P<annex>{_ANNEX})|(?P<let>{_LETTERED})|(?P<bare>{_BARE_ANNEX}))"
    r"(?P<dot>\.?)(?=\s)(?P<rest>\s*\S?)"
)


def parse_section_number(heading: str) -> tuple[str | None, int | None]:
    """Return the leading section number and its depth, or (None, None)."""
    m = _SECTION_RE.match(heading)
    if not m:
        return None, None
    if m["annex"]:
        return m["annex"], 1
    if m["bare"]:
        return m["bare"], 1
    if m["num"]:
        single = "." not in m["num"] and not m["dot"]
        if single and m["rest"].strip().islower():  # "2 seconds of video"
            return None, None
        return m["num"], m["num"].count(".") + 1
    return m["let"], m["let"].count(".") + 1


def classify_heading(text: str, last_numbered: int) -> tuple[str | None, int, int]:
    """Return (section, level, new last_numbered_depth) for a heading.

    Numbered headings take their section depth; unnumbered ones sit one level
    below the last numbered heading (1 if none) and leave that depth unchanged.
    """
    section, depth = parse_section_number(text)
    if depth:
        return section, depth, depth
    return None, last_numbered + 1, last_numbered


_FURNITURE_RES = [
    re.compile(r"^©\s*(ISO/IEC|ISO|IEC|ITU)", re.IGNORECASE),
    re.compile(r"All rights reserved\.?$", re.IGNORECASE),
    re.compile(r"^\s*([ivxlc]+|\d+)\s*$", re.IGNORECASE),
]


def is_furniture(text: str) -> bool:
    """Backstop for running headers/footers and lone page numbers."""
    return any(r.search(text) for r in _FURNITURE_RES)


def docling_items_to_blocks(doc) -> list[Block]:
    """Map a DoclingDocument body to Blocks (headings, text, tables, merged lists)."""
    from docling_core.types.doc import ListItem, SectionHeaderItem, TableItem, TextItem, TitleItem

    blocks: list[Block] = []
    list_lines: list[str] = []
    list_page: int | None = None
    last_numbered = 0

    def flush_list() -> None:
        nonlocal list_lines
        if list_lines:
            blocks.append(Block("list", "\n".join(list_lines), page=list_page))
            list_lines = []

    for item, _ in doc.iterate_items():
        page = item.prov[0].page_no if getattr(item, "prov", None) else None
        if isinstance(item, ListItem):
            text = item.text.strip()
            if text and not is_furniture(text):
                if not list_lines:
                    list_page = page
                list_lines.append(f"- {text}")
            continue
        flush_list()
        if isinstance(item, TableItem):
            md = item.export_to_markdown(doc).strip()
            if md:
                blocks.append(Block("table", md, page=page))
        elif isinstance(item, TextItem):
            text = item.text.strip()
            if not text or is_furniture(text):
                continue
            if isinstance(item, (SectionHeaderItem, TitleItem)):
                section, level, last_numbered = classify_heading(text, last_numbered)
                blocks.append(Block("heading", text, page=page, section=section, level=level))
            else:
                blocks.append(Block("text", text, page=page))
    flush_list()
    return blocks

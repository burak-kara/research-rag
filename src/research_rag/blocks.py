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
_ROMAN = r"[IVXLC]+(?=\.\s)"
_BARE_ANNEX = r"[A-Z](?=\.\s)"
_SECTION_RE = re.compile(
    rf"^(?:(?P<num>{_NUMERIC})|(?P<annex>{_ANNEX})|(?P<let>{_LETTERED})|(?P<roman>{_ROMAN})|(?P<bare>{_BARE_ANNEX}))"
    r"(?P<dot>\.?)(?=\s)(?P<rest>\s*\S?)"
)


def parse_section_number(heading: str) -> tuple[str | None, int | None]:
    """Return the leading section number and its depth, or (None, None)."""
    m = _SECTION_RE.match(heading)
    if not m:
        return None, None
    if m["annex"]:
        return m["annex"], 1
    if m["roman"]:
        return m["roman"], 1
    if m["bare"]:
        return m["bare"], 1
    if m["num"]:
        single = "." not in m["num"] and not m["dot"]
        if single and m["rest"].strip().islower():  # "2 seconds of video"
            return None, None
        return m["num"], m["num"].count(".") + 1
    return m["let"], m["let"].count(".") + 1


_ROMAN_SECTION_RE = re.compile(r"[IVXLC]+")


@dataclass(frozen=True)
class HeadingState:
    last_numbered: int = 0  # depth of the last numbered heading
    roman: str | None = None  # last depth-1 heading if roman ("II"), else None
    letter: str | None = None  # last subsection letter under that roman section
    annex: str | None = None  # last bare annex letter ("B"), while no roman section is active


def _is_subsection_letter(section: str, state: HeadingState) -> bool:
    """Is a bare depth-1 `section` a lettered subsection of the active roman section?"""
    if not state.roman or not re.fullmatch(r"[A-Z]", section):
        return False
    if not _ROMAN_SECTION_RE.fullmatch(section):
        return True
    # I, V, X, L, C are ambiguous: a subsection only when it is the next letter.
    expected = "A" if state.letter is None else chr(ord(state.letter) + 1)
    return section == expected


def classify_heading(text: str, state: HeadingState) -> tuple[str | None, int, HeadingState]:
    """Return (section, level, new state) for a heading.

    Numbered headings take their section depth; unnumbered ones sit one level
    below the last numbered heading (1 if none) and leave the state unchanged.
    A bare letter ("A. Streaming") is a subsection of the active roman section
    ("II" -> "II.A"), otherwise an annex-style top-level section; a roman-looking
    letter that is next after the previous bare annex ("B" -> "C") stays an annex.
    """
    section, depth = parse_section_number(text)
    if not depth:
        return None, state.last_numbered + 1, state
    if depth == 1:
        if _is_subsection_letter(section, state):
            return f"{state.roman}.{section}", 2, HeadingState(2, state.roman, section)
        next_annex = state.roman is None and state.annex is not None and section == chr(ord(state.annex) + 1)
        roman = section if _ROMAN_SECTION_RE.fullmatch(section) and not next_annex else None
        annex = section if roman is None and re.fullmatch(r"[A-Z]", section) else None
        return section, 1, HeadingState(1, roman, annex=annex)
    return section, depth, HeadingState(depth, state.roman, state.letter, state.annex)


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
    state = HeadingState()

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
                if list_lines and page is not None and page != list_page:
                    flush_list()  # a block has one page: keep citations on the page the item is on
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
                section, level, state = classify_heading(text, state)
                blocks.append(Block("heading", text, page=page, section=section, level=level))
            else:
                blocks.append(Block("text", text, page=page))
    flush_list()
    return blocks

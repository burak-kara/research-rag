"""Plain-text Internet-Draft parser (RFC text format, form-feed paged).

Text without form feeds or `[Page N]` footers (RFCs published since 2020) has no
pages, so its blocks carry `page=None` rather than an invented page 1.
"""
import re
import textwrap
from pathlib import Path

from research_rag.blocks import Block, ParsedDoc, parse_section_number

_FOOTER_RE = re.compile(r"\[Page (\d+)\]\s*$")
_HEADER_RE = re.compile(r"^(Internet-Draft|RFC \d+)\s{2,}\S.*\s{2,}\S")
_NUMBERED_RE = re.compile(r"^((\d+\.)+|Appendix [A-Z]\.|[A-Z]\.(\d+\.)*)\s+\S")
_SENTENCE_END_RE = re.compile(r"[.!?:;]\s*$")
_LIST_ITEM_RE = re.compile(r"^\s+(?:[-*o]|\d+\.|\[\d+\])\s")
_BOILERPLATE = {"status of this memo", "copyright notice", "table of contents"}
_MAX_UNNUMBERED = 70

Line = tuple[str, int | None]  # (text, page)


def _split_pages(text: str) -> list[list[str]]:
    if "\f" in text:
        return [p.split("\n") for p in text.split("\f")]
    pages: list[list[str]] = [[]]
    for line in text.split("\n"):
        pages[-1].append(line)
        if _FOOTER_RE.search(line):
            pages.append([])
    return pages


def _strip_furniture(pages: list[list[str]]) -> list[tuple[int, list[str]]]:
    """Return (page number, content lines) per page, without footer, header, edge blanks."""
    out: list[tuple[int, list[str]]] = []
    number = 0
    for idx, lines in enumerate(pages):
        footer = next((m for m in map(_FOOTER_RE.search, reversed(lines)) if m), None)
        number = int(footer[1]) if footer else number + 1
        kept = [ln for ln in lines if not _FOOTER_RE.search(ln)]
        if idx > 0:
            first = next((i for i, ln in enumerate(kept) if ln.strip()), None)
            if first is not None and _HEADER_RE.match(kept[first]):
                del kept[first]
        while kept and not kept[0].strip():
            kept.pop(0)
        while kept and not kept[-1].strip():
            kept.pop()
        if kept:
            out.append((number, kept))
    return out


def _join_pages(pages: list[tuple[int, list[str]]]) -> list[Line]:
    """Concatenate pages; a paragraph cut mid-sentence by a page break stays whole.

    Page padding hides whether a paragraph break fell on the boundary, so a break
    is kept when either boundary line is at column 0 (a heading), the page ends
    on sentence-final punctuation, or the next page starts with a list item.
    """
    lines: list[Line] = []
    for number, content in pages:
        if lines:
            prev, nxt = lines[-1][0], content[0]
            if (not (prev[:1].isspace() and nxt[:1].isspace()) or _SENTENCE_END_RE.search(prev)
                    or _LIST_ITEM_RE.match(nxt)):
                lines.append(("", number))
        lines.extend((ln.rstrip(), number) for ln in content)
    return lines


def _is_heading(lines: list[Line], i: int) -> bool:
    text = lines[i][0]
    if not text or text[0].isspace():
        return False
    if _NUMBERED_RE.match(text):
        return parse_section_number(text)[0] is not None
    prev_blank = i == 0 or not lines[i - 1][0]
    next_blank = i + 1 >= len(lines) or not lines[i + 1][0]
    return len(text) <= _MAX_UNNUMBERED and prev_blank and next_blank and "  " not in text


def _paragraph(lines: list[Line]) -> Block:
    text = textwrap.dedent("\n".join(t for t, _ in lines)).strip("\n")
    return Block("text", text, page=lines[0][1])


def parse_ietf(path: Path) -> ParsedDoc:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = _join_pages(_strip_furniture(_split_pages(text)))
    if "\f" not in text and not any(_FOOTER_RE.search(ln) for ln in text.split("\n")):
        lines = [(t, None) for t, _ in lines]

    blocks: list[Block] = []
    start = next((i for i, (t, _) in enumerate(lines) if t == "Abstract" and _is_heading(lines, i)), 0)
    if any(t.strip() for t, _ in lines[:start]):
        blocks.append(_paragraph(lines[:start]))

    para: list[Line] = []
    skipping = False  # inside boilerplate: drop heading and body

    def flush() -> None:
        nonlocal para
        if para and not skipping:
            blocks.append(_paragraph(para))
        para = []

    i = start
    while i < len(lines):
        line, page = lines[i]
        if _is_heading(lines, i):
            flush()
            title = line
            while i + 1 < len(lines) and lines[i + 1][0][:1].isspace() and lines[i + 1][0].strip():
                i += 1
                title += " " + " ".join(lines[i][0].split())
            skipping = title.lower() in _BOILERPLATE
            if not skipping:
                section, level = parse_section_number(title)
                blocks.append(Block("heading", title, page=page, section=section, level=level or 1))
        elif line:
            para.append((line, page))
        else:
            flush()
        i += 1
    flush()
    return ParsedDoc(blocks=blocks)

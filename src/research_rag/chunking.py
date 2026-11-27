"""Structure-aware chunking: section units merged up to a target size, oversize units split."""
import math
import re
from collections import deque
from dataclasses import dataclass, replace

from research_rag.blocks import ParsedDoc

CHUNKER_VERSION = "2"

_CHARS_PER_TOKEN = 3.5
_PREFIX_RESERVE = 64  # tokens left for the embedding prefix
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_HEADING_LINE_RE = re.compile(r"#{1,6} [^\n]*")
_TABLE_SEPARATOR_RE = re.compile(r"[|\s:-]*-[|\s:-]*")
_GRID_BORDER_RE = re.compile(r"\s*\+[-=+]*\+\s*")  # RFC table border: +----+ or +====+
_PARA_SEP = "\n\n"


@dataclass
class Chunk:
    ord: int
    text: str
    heading_path: list[str]
    section: str | None
    page_start: int | None
    page_end: int | None
    page_label_start: str | None
    page_label_end: str | None
    anchor: str | None


def estimate_tokens(text: str) -> int:
    """Conservative token estimate for technical English; Ollama has the final say."""
    return math.ceil(len(text) / _CHARS_PER_TOKEN)


def _max_chars(tokens: int) -> int:
    """Largest length whose estimate is still <= tokens."""
    return max(1, int(tokens * _CHARS_PER_TOKEN))


@dataclass
class _Para:
    text: str
    page: int | None
    heading: bool = False


@dataclass
class _Unit:
    heading_path: list[str]
    section: str | None
    anchor: str | None
    paras: list[_Para]

    @property
    def text(self) -> str:
        return _PARA_SEP.join(p.text for p in self.paras)


def _windows(text: str, limit: int) -> list[str]:
    """Cut `text` into pieces <= limit, at whitespace when one is available."""
    out = []
    while len(text) > limit:
        cut = max((m.start() for m in re.finditer(r"\s", text[: limit + 1])), default=0)
        cut = cut if cut > 0 else limit
        out.append(text[:cut])
        text = text[cut:].lstrip()
    if text:
        out.append(text)
    return out


def _split_text(text: str, limit: int) -> list[str]:
    pieces: list[str] = []
    cur = ""
    for sentence in _SENTENCE_RE.split(text):
        for part in _windows(sentence, limit):
            if cur and len(cur) + 1 + len(part) <= limit:
                cur += " " + part
            else:
                if cur:
                    pieces.append(cur)
                cur = part
    if cur:
        pieces.append(cur)
    return pieces


def _pack_lines(lines: list[str], limit: int, header: list[str]) -> list[str]:
    """Group lines into pieces <= limit, repeating `header` atop each piece."""
    head = "\n".join(header)
    room = limit - (len(head) + 1 if head else 0)
    groups: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for line in lines:
        for part in _windows(line, room):
            add = len(part) + (1 if cur else 0)
            if cur and size + add > room:
                groups.append(cur)
                cur, add = [], len(part)
                size = 0
            cur.append(part)
            size += add
    if cur:
        groups.append(cur)
    return ["\n".join(([head] if head else []) + g) for g in groups]


def _is_table(lines: list[str]) -> bool:
    return len(lines) >= 2 and lines[0].startswith("|") and bool(_TABLE_SEPARATOR_RE.fullmatch(lines[1]))


def _grid_rows(lines: list[str]) -> tuple[list[str], list[str]]:
    """Split an RFC grid table into its header lines and its body rows (each row ends at a border)."""
    end = next((i for i, l in enumerate(lines) if i > 0 and "=" in l and _GRID_BORDER_RE.fullmatch(l)), None)
    header = lines[: end + 1] if end is not None else []
    rows: list[str] = []
    cur: list[str] = []
    for line in lines[len(header):]:
        cur.append(line)
        if _GRID_BORDER_RE.fullmatch(line):
            rows.append("\n".join(cur))
            cur = []
    if cur:
        rows.append("\n".join(cur))
    return header, rows


def _fits_header(header: list[str], limit: int) -> bool:
    """A repeated header may use at most half a piece, else it would crowd out the rows."""
    return len("\n".join(header)) + 1 <= limit // 2


def _split_body(text: str, limit: int) -> list[str]:
    """Split one oversize block into pieces <= limit: table rows, lines, or sentences."""
    lines = text.split("\n")
    if _is_table(lines):
        header = lines[:2]
        if _fits_header(header, limit):
            return _pack_lines(lines[2:], limit, header)
        return _pack_lines(lines, limit, [])
    if _GRID_BORDER_RE.fullmatch(lines[0]):
        header, rows = _grid_rows(lines)
        if header and _fits_header(header, limit):
            return _pack_lines(rows, limit, header)
        return _pack_lines(lines[: len(header)] + rows, limit, [])
    if len(lines) > 1:  # lists, preformatted text, artwork: keep line breaks
        return _pack_lines(lines, limit, [])
    return _split_text(text, limit)


def _pack(paras: list[_Para], limit: int) -> list[tuple[str, list[_Para]]]:
    """Pack paragraphs into pieces of <= limit chars, each led by its governing heading."""
    queue = deque(paras)
    pieces: list[tuple[str, list[_Para]]] = []
    cur: list[_Para] = []
    prefix = ""
    heading = ""  # the latest heading line seen

    def render() -> str:
        return _PARA_SEP.join(([prefix] if prefix else []) + [p.text for p in cur])

    def flush() -> None:
        pieces.append((render(), cur[:]))
        cur.clear()

    while queue:
        p = queue.popleft()
        pre = "" if p.heading or len(heading) + len(_PARA_SEP) > limit // 2 else heading
        room = limit - (len(pre) + len(_PARA_SEP) if pre else 0)
        if len(p.text) > room:
            if p.heading:
                heading = ""
            queue.extendleft(_Para(s, p.page) for s in reversed(_split_body(p.text, room)))
            continue
        if not cur:
            cur.append(p)
            prefix = pre
        else:
            cur.append(p)
            if len(render()) > limit:
                cur.pop()
                # never strand a heading at the end of a piece
                carry = cur.pop() if len(cur) > 1 and cur[-1].heading else None
                flush()
                if carry:
                    cur.append(carry)
                    prefix = ""
                queue.appendleft(p)
                continue
        if p.heading:
            heading = p.text
    if cur:
        flush()
    return pieces


def _units(doc: ParsedDoc) -> list[_Unit]:
    """A unit is a heading plus the blocks up to the next heading; blocks before the first heading form their own."""
    units: list[_Unit] = []
    stack: list[tuple[int, str]] = []
    cur: _Unit | None = None
    for b in doc.blocks:
        if not b.text.strip():
            continue
        if b.kind == "heading":
            level = max(b.level, 1)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, b.text))
            cur = _Unit([t for _, t in stack], b.section, b.anchor, [_Para(f"{'#' * level} {b.text}", b.page, True)])
            units.append(cur)
            continue
        if cur is None:
            cur = _Unit([], None, b.anchor, [])
            units.append(cur)
        cur.paras.append(_Para(b.text, b.page))
    return units


def _label(page: int | None, labels: list[str] | None) -> str | None:
    if page is None:
        return None
    return labels[page - 1] if labels and 1 <= page <= len(labels) else str(page)


def chunk_document(doc: ParsedDoc, target: int = 500, cap: int = 1024) -> list[Chunk]:
    chunks: list[Chunk] = []

    def emit(text: str, first: _Unit, paras: list[_Para]) -> None:
        pages = [p.page for p in paras if p.page is not None]
        start, end = (min(pages), max(pages)) if pages else (None, None)
        chunks.append(
            Chunk(
                ord=len(chunks),
                text=text,
                heading_path=list(first.heading_path),
                section=first.section,
                page_start=start,
                page_end=end,
                page_label_start=_label(start, doc.page_labels),
                page_label_end=_label(end, doc.page_labels),
                anchor=first.anchor,
            )
        )

    pending: list[_Unit] = []

    def flush() -> None:
        if pending:
            emit(_PARA_SEP.join(u.text for u in pending), pending[0], [p for u in pending for p in u.paras])
            pending.clear()

    budget = cap - _PREFIX_RESERVE
    for unit in _units(doc):
        if estimate_tokens(unit.text) > budget:
            flush()
            for text, paras in _pack(unit.paras, _max_chars(budget)):
                emit(text, unit, paras)
            continue
        if pending and estimate_tokens(_PARA_SEP.join([*(u.text for u in pending), unit.text])) > target:
            flush()
        pending.append(unit)
    flush()
    return chunks


def split_chunk(chunk: Chunk, max_tokens: int) -> list[Chunk]:
    """Re-split a built chunk into pieces <= max_tokens (estimated), by the same rules.

    Pieces inherit the chunk's metadata, including its `ord`; the caller renumbers.
    """
    if estimate_tokens(chunk.text) <= max_tokens:
        return [chunk]
    paras = [
        _Para(t, None, bool(_HEADING_LINE_RE.fullmatch(t))) for t in chunk.text.split(_PARA_SEP) if t.strip()
    ]
    return [replace(chunk, text=text) for text, _ in _pack(paras, _max_chars(max_tokens))]

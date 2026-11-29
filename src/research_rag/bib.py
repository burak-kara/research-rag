"""BibTeX store: every entry of the `.bib` files under `library/`, parsed on demand.

`library/references.bib` is primary. Any other `.bib` file (for example a thesis's own
references) only adds entries whose key, DOI and normalised title are all new, so an
uncleaned copy can never revive an alias key that the primary merged away.
"""

from __future__ import annotations

import os
import re
import tempfile
import unicodedata
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import bibtexparser
from bibtexparser.model import DuplicateBlockKeyBlock, Entry
from pylatexenc.latex2text import LatexNodes2Text

PRIMARY = "references.bib"
SKIPPED_TYPES = {"ieeetranbstctl"}  # style-control pseudo-entries, not works

_LATEX = LatexNodes2Text()
_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>{}]+", re.IGNORECASE)
_ARXIV_RE = re.compile(r"arxiv[^0-9]{0,12}(\d{4}\.\d{4,5})", re.IGNORECASE)


def plain(value: str) -> str:
    """LaTeX field value as plain Unicode text."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            text = _LATEX.latex_to_text(value)
        except Exception:  # noqa: BLE001 - pylatexenc rejects some malformed input; fall back to stripping braces
            text = value.replace("{", "").replace("}", "")
    return " ".join(text.split())


def norm_title(text: str) -> str:
    """Lowercase ASCII alphanumerics separated by single spaces: the title comparison key."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text.lower()))


def norm_doi(value: str | None) -> str | None:
    if not value:
        return None
    m = _DOI_RE.search(value)
    return m.group(0).rstrip(".,;)").lower() if m else None


def _split_top(text: str, sep: re.Pattern[str]) -> list[str]:
    """Split on `sep` only outside braces."""
    parts, depth, start, i = [], 0, 0, 0
    while i < len(text):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif depth == 0 and (m := sep.match(text, i)):
            parts.append(text[start:i])
            start = i = m.end()
            continue
        i += 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


_AND = re.compile(r"\s+and\s+", re.IGNORECASE)
_COMMA = re.compile(r",")


def family_name(name: str) -> str:
    """Family name of one BibTeX name ("Family, Given", "Given Family", "{Corporate}")."""
    name = name.strip()
    if "," in name and len(parts := _split_top(name, _COMMA)) > 1:
        return plain(parts[0])
    if name.startswith("{") and name.endswith("}"):
        return plain(name)
    tokens = _split_top(name, re.compile(r"\s+"))
    i = len(tokens) - 1
    while i > 0 and tokens[i - 1][:1].islower():  # particles: van, der, de, ...
        i -= 1
    return plain(" ".join(tokens[i:]))


def split_authors(value: str | None) -> list[str]:
    return _split_top(value, _AND) if value else []


@dataclass(frozen=True)
class BibEntry:
    key: str
    type: str
    text: str  # the entry exactly as written in its file
    source: str  # POSIX path relative to library/
    title: str
    authors: tuple[str, ...]  # names as written ("Family, Given" or "Given Family")
    year: str | None
    doi: str | None
    arxiv: str | None
    fields: dict[str, str]

    @property
    def families(self) -> list[str]:
        return [family_name(a) for a in self.authors]

    @property
    def edition_id(self) -> str | None:
        """'draft-x-y-23' or 'rfc 9000' when the entry names one Internet-Draft edition or RFC."""
        hay = " ".join(self.fields.get(f, "") for f in ("number", "note", "howpublished", "url", "series")).lower()
        if m := re.search(r"(draft-[a-z0-9-]+?)(?:-|/)(\d{2})(?![\w-])", hay):
            return f"{m.group(1)}-{m.group(2)}"
        if m := re.search(r"\brfc\s*(\d+)\b", hay):
            return f"rfc {m.group(1)}"
        return None


def _arxiv_id(fields: dict[str, str]) -> str | None:
    if fields.get("archiveprefix", "").lower() == "arxiv" and (m := re.search(r"\d{4}\.\d{4,5}", fields.get("eprint", ""))):
        return m.group(0)
    for name in ("eprint", "howpublished", "note", "url", "journal"):
        if m := _ARXIV_RE.search(fields.get(name, "")):
            return m.group(1)
    return None


def entry_from_block(e: Entry, source: str) -> BibEntry:
    fields = {f.key.lower(): str(f.value).strip() for f in e.fields}
    year = re.search(r"\d{4}", fields.get("year", ""))
    url = fields.get("url", "")
    doi = norm_doi(fields.get("doi")) or (norm_doi(url) if "doi.org/" in url else None)
    return BibEntry(key=e.key, type=e.entry_type.lower(), text=e.raw.strip(), source=source,
                    title=plain(fields.get("title", "")), authors=tuple(split_authors(fields.get("author"))),
                    year=year.group(0) if year else None, doi=doi, arxiv=_arxiv_id(fields), fields=fields)


@dataclass
class BibIndex:
    entries: dict[str, BibEntry] = field(default_factory=dict)
    skipped: list[tuple[str, str, str]] = field(default_factory=list)  # (source, key, reason)
    _doi: dict[str, str] = field(default_factory=dict)
    _arxiv: dict[str, str] = field(default_factory=dict)
    _title: dict[str, str] = field(default_factory=dict)

    def _add(self, e: BibEntry) -> None:
        self.entries[e.key] = e
        if e.doi:
            self._doi.setdefault(e.doi, e.key)
        if e.arxiv:
            self._arxiv.setdefault(e.arxiv, e.key)
        if t := norm_title(e.title):
            self._title.setdefault(t, e.key)

    def _clash(self, e: BibEntry) -> str | None:
        if e.key in self.entries:
            return f"key already defined in {self.entries[e.key].source}"
        if e.doi and e.doi in self._doi:
            return f"same DOI as {self._doi[e.doi]}"
        if (t := norm_title(e.title)) and t in self._title:
            other = self.entries[self._title[t]]
            if e.edition_id is None or e.edition_id == other.edition_id:  # editions share titles
                return f"same title as {other.key}"
        return None

    def get(self, key: str) -> BibEntry | None:
        return self.entries.get(key)

    def by_doi(self, doi: str | None) -> BibEntry | None:
        key = self._doi.get(norm_doi(doi) or "")
        return self.entries[key] if key else None

    def by_arxiv(self, arxiv_id: str | None) -> BibEntry | None:
        key = self._arxiv.get(arxiv_id or "")
        return self.entries[key] if key else None

    def by_title(self, title: str) -> BibEntry | None:
        key = self._title.get(norm_title(title))
        return self.entries[key] if key else None

    def search(self, query: str, k: int = 5) -> list[BibEntry]:
        """Entries whose key, title or authors contain every query word (case- and accent-insensitive)."""
        words = norm_title(query).split()
        if not words:
            return []
        scored = []
        for e in self.entries.values():
            title = norm_title(e.title)
            hay = f"{e.key.lower()} {title} {norm_title(' '.join(e.authors))}"
            if all(w in hay for w in words):
                scored.append((norm_title(query) not in title, e.key.lower(), e))
        return [e for *_, e in sorted(scored, key=lambda s: s[:2])][:k]


def _bib_files(library_dir: Path) -> list[Path]:
    primary = library_dir / PRIMARY
    others = sorted(p for p in library_dir.rglob("*.bib") if p.is_file() and p != primary)
    return ([primary] if primary.is_file() else []) + others


def _parse_into(index: BibIndex, path: Path, library_dir: Path, primary: bool) -> None:
    source = path.relative_to(library_dir).as_posix()
    lib = bibtexparser.parse_string(path.read_text(encoding="utf-8", errors="replace"))
    for block in lib.failed_blocks:
        key = getattr(getattr(block, "ignore_error_block", None), "key", "?")
        reason = "duplicate key in the same file" if isinstance(block, DuplicateBlockKeyBlock) else "parse error"
        index.skipped.append((source, key, reason))
    for raw in lib.entries:
        if raw.entry_type.lower() in SKIPPED_TYPES:
            continue
        e = entry_from_block(raw, source)
        if primary:
            index._add(e)
        elif reason := index._clash(e):
            index.skipped.append((source, e.key, reason))
        else:
            index._add(e)


_cache: dict[Path, tuple[tuple, BibIndex]] = {}


def load_bib(library_dir: Path) -> BibIndex:
    """Parse every `.bib` file under `library_dir`; reuse the last parse while no file changed."""
    files = _bib_files(library_dir)
    stamp = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)
    if (hit := _cache.get(library_dir)) and hit[0] == stamp:
        return hit[1]
    index = BibIndex()
    for p in files:
        _parse_into(index, p, library_dir, primary=p.name == PRIMARY and p.parent == library_dir)
    _cache[library_dir] = (stamp, index)
    return index


_BLOCK_START = re.compile(r"^@", re.MULTILINE)
_BLOCK_KEY = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,")


def insert_entries(path: Path, entries: list[str]) -> None:
    """Insert entry texts into a `.bib` file, each before the first entry whose key sorts after it.

    Keys compare with `str.casefold`. Every byte of the existing file stays as it is; the file is
    replaced atomically. A key that the file already has, in any case, raises `ValueError`, and so
    does any text that is not exactly one entry (a second `@` block, unbalanced braces).
    """
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    for new in entries:
        m = _BLOCK_KEY.match(new)
        parsed = bibtexparser.parse_string(new)
        if (m is None or len(parsed.blocks) != 1 or len(parsed.entries) != 1 or parsed.entries[0].key != m.group(1)
                or _BLOCK_START.search(new, 1) or not new.rstrip().endswith("}")):
            raise ValueError(f"not exactly one well-formed BibTeX entry: {new[:60]!r}")  # network text is untrusted
        key = m.group(1).casefold()
        at = None
        for start in (b.start() for b in _BLOCK_START.finditer(text)):
            if (k := _BLOCK_KEY.match(text, start)) is None:
                continue  # @string, @preamble, @comment
            if k.group(1).casefold() == key:
                raise ValueError(f"{path.name} already has key {k.group(1)}: {m.group(1)}")
            if at is None and k.group(1).casefold() > key:
                at = start
        if at is not None:
            text = f"{text[:at]}{new}\n\n{text[at:]}"
        else:
            text = (text if not text or text.endswith("\n") else text + "\n") + ("\n" if text else "") + new + "\n"
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, path.stat().st_mode & 0o7777 if path.exists() else 0o644)  # mkstemp makes it 0600
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise

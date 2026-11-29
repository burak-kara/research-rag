"""`research-rag meta`: link manifest entries to BibTeX entries and fill doi/authors/year.

Sources, in order: the library's `.bib` files (offline), then Crossref (by DOI) and the
arXiv API (by arXiv id). Only public identifiers leave the machine; a title is sent to
Crossref only with `title_search=True`, and never for `own-work/` unless the entry is named.
"""

from __future__ import annotations

import os
import re
import time
# ElementTree reads arXiv Atom only: CPython's expat neither fetches external entities nor allows
# unbounded expansion (3.12+).
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path, PurePosixPath

import bibtexparser
import httpx

from research_rag.bib import (PRIMARY, BibEntry, BibIndex, entry_from_block, family_name, insert_entries, load_bib,
                              norm_doi, norm_title, plain)
from research_rag.config import Config
from research_rag.manifest import Entry, Manifest, default_cite_as

PROTECTED_PREFIX = "own-work/"  # never title-searched unless named with --id
FUZZY_BAR = 0.90  # bib title match that is only proposed
VERIFY_BAR = 0.80  # network title must agree this well with a non-default manifest title
ARXIV_DELAY_S = 3.0  # arXiv API terms: one request every 3 seconds
# Identifiers that come with the file itself; a DOI found in PDF text or by title search needs review.
STRONG_SOURCES = {"crossref:manifest", "crossref:origin", "crossref:acm-id", "arxiv", "datatracker"}

_ACM_ID = re.compile(r"^(\d{7})-(\d{7})$")
_ARXIV_IN = re.compile(r"(?<!\d)(\d{4}\.\d{4,5})(?:v\d+)?(?!\d)")
_DOI_IN_TEXT = re.compile(r"10\.\d{4,9}/[^\s\"<>]+")
_YEAR_IN_CITE = re.compile(r"(?<![\w.])(?:19|20)\d{2}(?=[a-z]?\b)")  # "Kara 2024b", not "Y.1910"


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, norm_title(a), norm_title(b)).ratio()


def format_cite_as(families: list[str], year: str | None) -> str | None:
    """'Kara 2023', 'Kara and Simon 2024', 'Kara et al. 2023' (no year: name part only)."""
    if not families:
        return None
    if len(families) == 1:
        names = families[0]
    elif len(families) == 2:
        names = f"{families[0]} and {families[1]}"
    else:
        names = f"{families[0]} et al."
    return f"{names} {year}" if year else names


def is_default_title(e: Entry) -> bool:
    return e.title == PurePosixPath(e.path).stem


def is_default_cite_as(e: Entry) -> bool:
    return e.cite_as == default_cite_as(e.title, e.edition)


# --- identifier discovery (no network) ------------------------------------------------------

@dataclass(frozen=True)
class Ids:
    dois: tuple[tuple[str, str], ...]  # (doi, source), best first
    arxiv: str | None


def discover_ids(entry: Entry, page_texts: list[str] | None = None) -> Ids:
    dois: list[tuple[str, str]] = []

    def add(doi: str | None, source: str) -> None:
        if doi and doi not in [d for d, _ in dois]:
            dois.append((doi, source))

    add(norm_doi(entry.doi), "manifest")
    origin = entry.origin or ""
    if "doi.org/" in origin:
        add(norm_doi(origin), "origin")
    arxiv = None
    if "arxiv.org/" in origin and (m := _ARXIV_IN.search(origin)):
        arxiv = m.group(1)
    elif m := _ARXIV_IN.fullmatch(PurePosixPath(entry.path).stem):
        arxiv = m.group(1)
    if m := _ACM_ID.match(entry.id):
        add(f"10.1145/{m.group(1)}.{m.group(2)}", "acm-id")
    for i, text in enumerate(page_texts or [], start=1):  # page 1 before page 2: a reference list comes later
        if m := _DOI_IN_TEXT.search(text):
            add(norm_doi(m.group(0)), f"pdf-page-{i}")
            break
    return Ids(tuple(dois), arxiv)


def pdf_first_pages(path: Path, n: int = 2) -> list[str]:
    """Text of the first `n` pages via pypdf; [] when the file cannot be read."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(path)
        return [(reader.pages[i].extract_text() or "") for i in range(min(n, len(reader.pages)))]
    except Exception:  # noqa: BLE001 - pypdf raises many types on malformed files; unreadable means no text
        return []


# --- BibTeX matching ------------------------------------------------------------------------

def _draft_names(entry: Entry) -> list[str]:
    """Identifiers a BibTeX entry must contain to be this Internet-Draft or RFC edition."""
    stem = PurePosixPath(entry.path).stem.lower()
    names = [n for n in {entry.id.lower(), stem} if n.startswith("draft-")]
    if m := re.fullmatch(r"rfc-?(\d+)", entry.id.lower()) or re.fullmatch(r"rfc-?(\d+)", stem):
        names.append(f"rfc {m.group(1)}")
    return names


def _contains_name(b: BibEntry, name: str) -> bool:
    hay = " ".join(b.fields.get(f, "") for f in ("title", "note", "howpublished", "url", "number", "series")).lower()
    if name.startswith("rfc "):
        return re.search(rf"\brfc\s*{name[4:]}\b", hay) is not None
    m = re.fullmatch(r"(draft-[a-z0-9-]+)-(\d{2})", name)
    if m and re.search(rf"(?<![\w-]){re.escape(m.group(1))}/{m.group(2)}(?![\w-])", hay):
        return True  # datatracker URL form: draft-x-y/18/
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", hay) is not None


@dataclass(frozen=True)
class BibMatch:
    entry: BibEntry
    rule: str  # linked | file | draft-name | doi | arxiv | title | fuzzy
    certain: bool


def match_bib(entry: Entry, bib: BibIndex, ids: Ids) -> BibMatch | None:
    if entry.bibkey and (b := bib.get(entry.bibkey)):
        return BibMatch(b, "linked", True)
    name = PurePosixPath(entry.path).name.lower()
    for b in bib.entries.values():
        if (f := b.fields.get("file")) and (entry.path.lower() in f.lower() or name in f.lower()):
            return BibMatch(b, "file", True)
    if entry.type == "ietf-draft":  # editions share a title: only the exact draft name or RFC number counts
        for draft in _draft_names(entry):
            hits = [b for b in bib.entries.values() if _contains_name(b, draft)]
            if len(hits) == 1:
                return BibMatch(hits[0], "draft-name", True)
        return None
    for doi, _ in ids.dois:
        if b := bib.by_doi(doi):
            return BibMatch(b, "doi", True)
    if ids.arxiv and (b := bib.by_arxiv(ids.arxiv)):
        return BibMatch(b, "arxiv", True)
    if is_default_title(entry):
        return None
    if b := bib.by_title(entry.title):
        return BibMatch(b, "title", True)
    best = max(bib.entries.values(), key=lambda b: similarity(b.title, entry.title), default=None)
    if best and similarity(best.title, entry.title) >= FUZZY_BAR:
        return BibMatch(best, "fuzzy", False)
    return None


# --- network clients --------------------------------------------------------------------------

@dataclass(frozen=True)
class Work:
    title: str
    authors: tuple[tuple[str, str], ...]  # (family, given)
    year: str | None
    doi: str | None
    arxiv: str | None
    bibtex: str | None  # entry text from the registry, or None to build one
    names: tuple[str, ...] | None = None  # author names as written, when the registry gives no split


def _user_agent() -> str:
    mailto = os.environ.get("RESEARCH_RAG_CROSSREF_MAILTO")
    return f"research-rag/0.1 (mailto:{mailto})" if mailto else "research-rag/0.1"


class Registry:
    """Crossref and arXiv lookups; every failure returns None and is recorded in `errors`."""

    def __init__(self, transport: httpx.BaseTransport | None = None, arxiv_delay: float = ARXIV_DELAY_S):
        self._client = httpx.Client(transport=transport, timeout=20, follow_redirects=True,
                                    headers={"User-Agent": _user_agent()})
        self._arxiv_delay = arxiv_delay
        self._last_arxiv = 0.0
        self.errors: list[str] = []

    def close(self) -> None:
        self._client.close()

    def _get(self, url: str, **params) -> httpx.Response | None:
        try:
            resp = self._client.get(url, params=params or None)
        except httpx.HTTPError as exc:
            self.errors.append(f"{url}: {type(exc).__name__}")
            return None
        if resp.status_code != 200:
            if resp.status_code != 404:
                self.errors.append(f"{url}: HTTP {resp.status_code}")
            return None
        return resp

    @staticmethod
    def _crossref_work(m: dict) -> Work | None:
        titles = m.get("title") or []
        if not titles:
            return None
        parts = (m.get("issued") or m.get("published") or {}).get("date-parts") or [[None]]
        year = str(parts[0][0]) if parts and parts[0] and parts[0][0] else None
        authors = tuple((a["family"], a.get("given", "")) for a in m.get("author") or [] if a.get("family"))
        return Work(title=" ".join(titles[0].split()), authors=authors, year=year,
                    doi=norm_doi(m.get("DOI")), arxiv=None, bibtex=None)

    def crossref(self, doi: str) -> Work | None:
        resp = self._get(f"https://api.crossref.org/works/{doi}")
        try:
            work = self._crossref_work(resp.json()["message"]) if resp else None
        except (ValueError, KeyError, TypeError):
            self.errors.append(f"crossref {doi}: malformed response")
            return None
        if work and (bib := self._get(f"https://api.crossref.org/works/{doi}/transform/application/x-bibtex")):
            text = bib.text.strip()
            work = replace(work, bibtex=text if text.startswith("@") else None)
        return work

    def crossref_title_search(self, title: str) -> Work | None:
        resp = self._get("https://api.crossref.org/works", **{"query.bibliographic": title, "rows": "1"})
        try:
            items = resp.json()["message"]["items"] if resp else []
        except (ValueError, KeyError, TypeError):
            self.errors.append("crossref search: malformed response")
            return None
        return self._crossref_work(items[0]) if items else None

    def datatracker(self, name: str) -> Work | None:
        """BibTeX of an Internet-Draft edition ("draft-x-y-23") or an RFC ("rfc9000") from the IETF datatracker."""
        if m := re.fullmatch(r"(draft-[a-z0-9-]+)-(\d{2})", name):
            url = f"https://datatracker.ietf.org/doc/{m.group(1)}/{m.group(2)}/bibtex/"
        elif re.fullmatch(r"rfc\d+", name):
            url = f"https://datatracker.ietf.org/doc/{name}/bibtex/"
        else:
            return None
        resp = self._get(url)
        if not resp or "@" not in resp.text:  # older editions start with a "%% cite -NN instead" comment
            return None
        lib = bibtexparser.parse_string(resp.text)
        if not lib.entries:
            self.errors.append(f"datatracker {name}: malformed BibTeX")
            return None
        e = entry_from_block(lib.entries[0], "datatracker")
        return Work(title=e.title, authors=tuple((family_name(a), "") for a in e.authors), year=e.year,
                    doi=e.doi, arxiv=None, bibtex=lib.entries[0].raw, names=tuple(e.authors))

    def arxiv(self, arxiv_id: str) -> Work | None:
        wait = self._last_arxiv + self._arxiv_delay - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        resp = self._get("https://export.arxiv.org/api/query", id_list=arxiv_id)
        self._last_arxiv = time.monotonic()
        if not resp:
            return None
        ns = {"a": "http://www.w3.org/2005/Atom"}
        try:
            node = ET.fromstring(resp.content).find("a:entry", ns)
        except ET.ParseError:
            self.errors.append(f"arxiv {arxiv_id}: malformed response")
            return None
        if node is None or node.find("a:title", ns) is None:
            return None
        authors = []
        for a in node.findall("a:author/a:name", ns):
            *given, family = (a.text or "").split()
            authors.append((family, " ".join(given)))
        published = node.findtext("a:published", default="", namespaces=ns)
        return Work(title=" ".join((node.findtext("a:title", namespaces=ns) or "").split()), authors=tuple(authors),
                    year=published[:4] or None, doi=None, arxiv=arxiv_id, bibtex=None)


# --- proposals -------------------------------------------------------------------------------

@dataclass
class Proposal:
    id: str
    source: str | None = None  # bib rule, or crossref / arxiv / crossref-title
    bibkey: str | None = None
    doi: str | None = None
    authors: list[str] | None = None
    year: str | None = None
    title: str | None = None  # new title, only when the current one is the scan default
    cite_as: str | None = None  # new cite_as, only when the current one is the scan default
    new_bibtex: str | None = None  # entry to insert into library/references.bib
    certain: bool = True  # False: shown for review, applied only with --id
    notes: list[str] = field(default_factory=list)

    @property
    def reembeds(self) -> bool:
        return self.title is not None or self.cite_as is not None


def _bib_key(families: list[str], year: str | None, title: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z]", "", norm_title(families[0]) if families else "anon") or "anon"
    word = next((w for w in norm_title(title).split() if len(w) > 3), "work")
    key, n = f"{base}{year or ''}{word}", 2
    while key.casefold() in taken:  # BibTeX keys are case-insensitive
        key, n = f"{base}{year or ''}{word}{n}", n + 1
    return key


def _escape(value: str) -> str:
    return value.replace("&", r"\&").replace("%", r"\%")


_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_DROPPED_FIELDS = {"abstract"}


def format_entry(type_: str, key: str, fields: dict[str, str]) -> str:
    """One entry in the library's style: aligned names, braced values, bare numbers and month macros."""
    fields = {k: v for k, v in fields.items() if v}
    w = max(map(len, fields), default=0)
    def value(k: str, v: str) -> str:
        return v if v.isdigit() or (k == "month" and v in _MONTHS) else "{" + v + "}"
    body = ",\n".join(f"    {k.ljust(w)} = {value(k, v)}" for k, v in fields.items())
    return f"@{type_}{{{key},\n{body}\n}}"


def tidy_bibtex(text: str, key: str, extra: dict[str, str] | None = None) -> str:
    """Registry BibTeX re-keyed and made safe for plain BibTeX: no empty or abstract fields,
    `month` as a standard macro, ASCII page ranges; `extra` fills fields the registry left empty."""
    raw = bibtexparser.parse_string(text).entries[0]
    fields: dict[str, str] = {}
    for f in raw.fields:
        name, v = f.key.lower(), str(f.value).strip()  # the parser already removed the delimiters
        if name in _DROPPED_FIELDS or not v:
            continue
        if name == "month":
            v = next((m for m in _MONTHS if v.lower().startswith(m)), v)
        if name == "pages":
            v = re.sub(r"\s*[\u2013\u2014]\s*|\s*-+\s*", "--", v)
        fields[name] = v
    for name, v in (extra or {}).items():
        fields.setdefault(name, v)
    return format_entry(raw.entry_type.lower(), key, fields)


def build_bibtex(work: Work, key: str, extra: dict[str, str] | None = None) -> str:
    """Entry text for a registry work, with a known key."""
    if work.bibtex:
        return tidy_bibtex(work.bibtex, key, extra)
    fields = {"author": " and ".join(f"{f}, {g}".rstrip(", ") for f, g in work.authors),
              "title": _escape(work.title), "year": work.year or "",
              "doi": work.doi or "", "eprint": work.arxiv or "",
              "archiveprefix": "arXiv" if work.arxiv else "", **(extra or {})}
    return format_entry("misc", key, fields)


_DATE_LINE = re.compile(r"\b(?:\d{1,2}\s+)?(January|February|March|April|May|June|July|August|September|"
                        r"October|November|December)\s+(\d{4})\b")


def draft_date(header: str) -> tuple[str, str] | None:
    """(year, month macro) of an Internet-Draft from its first-page header; the Expires line is skipped."""
    for line in header.splitlines()[:40]:
        if "expires" in line.lower():
            continue
        if m := _DATE_LINE.search(line):
            return m.group(2), m.group(1)[:3].lower()
    return None


def _apply_identity(p: Proposal, entry: Entry, title: str, families: list[str], year: str | None) -> None:
    if is_default_title(entry) and title:
        p.title = title
    if is_default_cite_as(entry) and (cite := format_cite_as(families, year)):
        p.cite_as = cite
    elif year and (years := _YEAR_IN_CITE.findall(entry.cite_as)) and years[-1] != year:
        p.notes.append(f"year in cite_as ({years[-1]}) differs from {p.source} ({year})")


def propose(entry: Entry, bib: BibIndex, registry: Registry | None, *, title_search: bool = False,
            page_texts: list[str] | Callable[[], list[str]] | None = None,
            taken_keys: set[str] | None = None, fetched: dict[str, str] | None = None,
            draft_header: Callable[[], str] | None = None) -> Proposal:
    """Propose BibTeX metadata for `entry`: from the library's `.bib` files, else from a registry.

    `page_texts` may be a callable: PDF text is then read only if nothing else identifies the work.
    `taken_keys` holds casefolded keys; a new key is added to it. `fetched` maps the DOIs and arXiv ids
    of entries proposed earlier in the run to their keys, so two files of one work share one entry."""
    ids = discover_ids(entry)
    match = match_bib(entry, bib, ids)
    if match is None and page_texts is not None:
        ids = discover_ids(entry, page_texts() if callable(page_texts) else page_texts)
        match = match_bib(entry, bib, ids)
    if match:
        return _from_bib(entry, match, ids)
    p = Proposal(entry.id)
    if registry is None:
        p.notes.append("no BibTeX match (offline)")
        return p
    found = _find_work(entry, ids, registry, title_search, draft_header)
    if found is None:
        p.notes.append("not found: " + ", ".join([d for d, _ in ids.dois] + ([ids.arxiv] if ids.arxiv else []))
                       if ids.dois or ids.arxiv else "no BibTeX match and no identifier")
        return p
    work, p.source, extra = found
    _from_work(p, entry, work, extra, bib, taken_keys, fetched)
    return p


def _from_bib(entry: Entry, match: BibMatch, ids: Ids) -> Proposal:
    b = match.entry
    tied_doi = ids.dois[0][0] if ids.dois and ids.dois[0][1] in ("manifest", "origin") else None
    p = Proposal(entry.id, source=f"bib:{match.rule}", bibkey=b.key, doi=b.doi or tied_doi,
                 authors=list(b.authors) or None, year=b.year, certain=match.certain)
    _apply_identity(p, entry, b.title, b.families, b.year)
    if match.rule == "fuzzy":
        p.notes.append(f"fuzzy title match ({similarity(b.title, entry.title):.2f}): {b.title}")
    return p


def _find_work(entry: Entry, ids: Ids, registry: Registry, title_search: bool,
               draft_header: Callable[[], str] | None) -> tuple[Work, str, dict[str, str]] | None:
    """(work, source, extra BibTeX fields) from the first registry that knows the work: the datatracker
    for a draft or RFC, then Crossref by DOI, arXiv, and (opt-in) a Crossref title search."""
    if entry.type == "ietf-draft":
        for name in _draft_names(entry):
            if (work := registry.datatracker(name.replace("rfc ", "rfc"))) is not None:
                if work.year is None and draft_header and (date := draft_date(draft_header())):
                    # the datatracker leaves some editions undated
                    return replace(work, year=date[0]), "datatracker", {"year": date[0], "month": date[1]}
                return work, "datatracker", {}
    for doi, how in ids.dois:
        if (work := registry.crossref(doi)) is not None:
            return work, f"crossref:{how}", {}
    if ids.arxiv and (work := registry.arxiv(ids.arxiv)) is not None:
        return work, "arxiv", {}
    if (title_search and not is_default_title(entry)
            and (work := registry.crossref_title_search(entry.title)) is not None):
        return work, "crossref-title", {}
    return None


def _set_certainty(p: Proposal, entry: Entry, work: Work) -> None:
    if is_default_title(entry):  # nothing to verify against: trust only identifiers tied to this file
        p.certain = p.source in STRONG_SOURCES
        if not p.certain:
            p.notes.append(f"unverified: {work.title}")
    elif (sim := similarity(work.title, entry.title)) < VERIFY_BAR:
        p.certain = False
        p.notes.append(f"registry title differs ({sim:.2f}): {work.title}")
    if p.source == "crossref-title" and p.certain:  # a title search is never applied without review
        p.certain = False
        p.notes.append(f"title search hit, review it: {work.title}")


def _known_key(work: Work, p: Proposal, bib: BibIndex, fetched: dict[str, str] | None) -> str | None:
    """Key of the work's existing entry: in a `.bib` file, or proposed earlier in this run."""
    known = bib.by_doi(work.doi) or bib.by_arxiv(work.arxiv) or \
        (bib.by_title(work.title) if p.source != "datatracker" else None)  # draft editions share titles
    if known is not None:
        return known.key
    if fetched is None:
        return None
    return fetched.get(work.doi or "") or fetched.get(f"arxiv:{work.arxiv}" if work.arxiv else "")


def _from_work(p: Proposal, entry: Entry, work: Work, extra: dict[str, str], bib: BibIndex,
               taken_keys: set[str] | None, fetched: dict[str, str] | None) -> None:
    families = [plain(f) for f, _ in work.authors]
    _set_certainty(p, entry, work)
    p.doi, p.year = work.doi, work.year
    p.authors = list(work.names) if work.names else [f"{f}, {g}".rstrip(", ") for f, g in work.authors] or None
    if known_key := _known_key(work, p, bib, fetched):
        p.bibkey = known_key
    else:
        taken = taken_keys if taken_keys is not None else {k.casefold() for k in bib.entries}
        own_key = re.match(r"@\w+\{([^,\s]+),", work.bibtex or "")
        if p.source == "datatracker" and own_key and own_key.group(1).casefold() not in taken:
            p.bibkey = own_key.group(1)  # datatracker keys (rfc9000, ietf-moq-transport-23) are already good
        else:
            p.bibkey = _bib_key(families, work.year, work.title, taken)
        taken.add(p.bibkey.casefold())
        p.new_bibtex = build_bibtex(work, p.bibkey, extra)
        if fetched is not None:
            for ident in (work.doi, f"arxiv:{work.arxiv}" if work.arxiv else None):
                if ident:
                    fetched[ident] = p.bibkey
    _apply_identity(p, entry, work.title, families, work.year)


@dataclass
class MetaReport:
    proposals: list[Proposal]
    skipped_bib: list[tuple[str, str, str]]
    errors: list[str]
    applied: list[str] = field(default_factory=list)


def run_meta(cfg: Config, *, ids: list[str] | None = None, title_search: bool = False, apply: bool = False,
             offline: bool = False, transport: httpx.BaseTransport | None = None,
             arxiv_delay: float = ARXIV_DELAY_S) -> MetaReport:
    m = Manifest.load(cfg)
    bib = load_bib(cfg.library_dir)
    if ids:
        unknown = [i for i in ids if m.by_id(i) is None]
        if unknown:
            raise ValueError(f"unknown document id: {', '.join(unknown)}")
    targets = [e for e in m.entries if (e.id in ids if ids else True)]
    registry = None if offline else Registry(transport, arxiv_delay)
    taken, fetched = {k.casefold() for k in bib.entries}, {}
    proposals = []
    try:
        for e in targets:
            if e.bibkey and bib.get(e.bibkey) and e.doi and e.authors and e.year:
                continue  # complete
            searchable = title_search and (not e.path.startswith(PROTECTED_PREFIX) or bool(ids))
            path = cfg.library_dir / e.path
            pages = (lambda path=path: pdf_first_pages(path)) if e.path.lower().endswith(".pdf") else None
            header = (lambda path=path: path.read_text(encoding="utf-8", errors="replace")[:4000]) \
                if e.type == "ietf-draft" and path.suffix.lower() == ".txt" else None
            proposals.append(propose(e, bib, registry, title_search=searchable, page_texts=pages, taken_keys=taken,
                                     fetched=fetched, draft_header=header))
    finally:
        if registry:
            registry.close()
    report = MetaReport(proposals, bib.skipped, registry.errors if registry else [])
    if apply:
        report.applied = _apply(cfg, m, proposals, named=bool(ids))
    return report


def _apply(cfg: Config, m: Manifest, proposals: list[Proposal], *, named: bool) -> list[str]:
    applied, new_entries = [], []
    for p in proposals:
        if p.bibkey is None or not (p.certain or named):
            continue
        e = m.by_id(p.id)
        e.bibkey = p.bibkey
        e.doi = p.doi or e.doi
        e.authors = p.authors or e.authors
        e.year = p.year or e.year
        if p.title:
            e.title = p.title
        if p.cite_as:
            e.cite_as = p.cite_as
        if p.new_bibtex:
            new_entries.append(p.new_bibtex)
        applied.append(p.id)
    if new_entries:
        insert_entries(cfg.library_dir / PRIMARY, new_entries)
    if applied:
        m.save()
    return applied

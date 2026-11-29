"""`research-rag fetch`: download open-access copies of BibTeX works that have no file in the library.

Sources, in order: arXiv, the IETF archive (drafts) or RFC Editor (RFCs), then OpenAlex's
open-access locations for a DOI, each tried in turn (a HAL record with no `pdf_url` serves
its file at `<record>/document`). Nothing behind a login or paywall is fetched; those works
are listed for a manual download. Only public identifiers are sent.
"""

from __future__ import annotations

import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from research_rag.bib import BibEntry, load_bib, norm_title
from research_rag.config import Config
from research_rag.manifest import Manifest, add
from research_rag.meta import draft_date, format_cite_as, pdf_first_pages

TITLE_BAR = 0.80  # share of the title's words that page 1 must contain
DOWNLOAD_DELAY_S = 1.0  # pause between downloads, to be polite to repositories
_UA = {"User-Agent": "research-rag/0.1"}
# A HAL record page (hal.science, its portals, archives-ouvertes.fr); `/document` is its main file.
_HAL_RECORD = re.compile(r"^https://(?:[\w-]+\.)*(?:hal\.science|archives-ouvertes\.fr)/[a-z]+-\d{8}(?:v\d+)?/?$")


@dataclass(frozen=True)
class Source:
    url: str
    kind: str  # arxiv | ietf | rfc | openalex
    suffix: str  # .pdf or .txt


@dataclass
class FetchItem:
    key: str
    title: str
    status: str  # downloaded | would-download | manual | not-a-document | failed | exists
    detail: str = ""
    doc_id: str | None = None


@dataclass
class FetchReport:
    items: list[FetchItem] = field(default_factory=list)

    def by_status(self, status: str) -> list[FetchItem]:
        return [i for i in self.items if i.status == status]


def is_document(e: BibEntry) -> bool:
    """A work research-rag can hold as a file: a paper, a draft or an RFC (not a website, repository or book)."""
    if e.edition_id or e.arxiv:
        return True
    if e.type in ("article", "inproceedings", "incollection", "phdthesis", "mastersthesis", "techreport", "report"):
        return True
    return e.type == "misc" and e.doi is not None


def target_folder(e: BibEntry) -> str:
    if (ed := e.edition_id) and ed.startswith("rfc "):
        return "rfcs"
    return "ietf-drafts" if ed else "papers"


class Resolver:
    def __init__(self, transport: httpx.BaseTransport | None = None):
        self._client = httpx.Client(transport=transport, timeout=30, follow_redirects=True, headers=_UA)
        self.errors: list[str] = []
        # Optional free key: 10x the keyless daily budget. Sent only to OpenAlex, never to a PDF host.
        key = os.environ.get("RESEARCH_RAG_OPENALEX_KEY")
        self._openalex_headers = {"Authorization": f"Bearer {key}"} if key else {}

    def close(self) -> None:
        self._client.close()

    def _openalex(self, doi: str) -> list[str]:
        """Every open-access file URL OpenAlex knows for `doi`, best location first."""
        try:
            resp = self._client.get(f"https://api.openalex.org/works/doi:{doi}",
                                    params={"select": "best_oa_location,locations"},
                                    headers=self._openalex_headers)
        except httpx.HTTPError as exc:
            self.errors.append(f"openalex {doi}: {type(exc).__name__}")
            return []
        if resp.status_code != 200:
            if resp.status_code == 401:
                self.errors.append(f"openalex {doi}: HTTP 401, API key rejected; check RESEARCH_RAG_OPENALEX_KEY")
            elif resp.status_code == 429:
                self.errors.append(f"openalex {doi}: HTTP 429, rate limit or daily budget; set RESEARCH_RAG_OPENALEX_KEY")
            elif resp.status_code != 404:
                self.errors.append(f"openalex {doi}: HTTP {resp.status_code}")
            return []
        try:
            data = resp.json()
        except ValueError:
            self.errors.append(f"openalex {doi}: malformed response")
            return []
        locations = [data.get("best_oa_location") or {}] + list(data.get("locations") or [])
        urls = []
        for loc in locations:
            if not loc.get("is_oa"):
                continue
            landing = loc.get("landing_page_url") or ""
            url = loc.get("pdf_url") or (landing.rstrip("/") + "/document" if _HAL_RECORD.match(landing) else None)
            if url and url not in urls:
                urls.append(url)
        return urls

    def resolve(self, e: BibEntry) -> list[Source]:
        """Where to download `e`, in the order to try; empty when no open copy is known."""
        if e.arxiv:
            return [Source(f"https://arxiv.org/pdf/{e.arxiv}", "arxiv", ".pdf")]
        if ed := e.edition_id:
            if ed.startswith("rfc "):
                return [Source(f"https://www.rfc-editor.org/rfc/rfc{ed[4:]}.txt", "rfc", ".txt")]
            return [Source(f"https://www.ietf.org/archive/id/{ed}.txt", "ietf", ".txt")]
        return [Source(url, "openalex", ".pdf") for url in self._openalex(e.doi)] if e.doi else []

    def download(self, url: str, dest: Path) -> str | None:
        """Save `url` to `dest`; return an error string instead of raising."""
        try:
            resp = self._client.get(url)
        except httpx.HTTPError as exc:
            return type(exc).__name__
        if resp.status_code != 200:
            return f"HTTP {resp.status_code}"
        dest.write_bytes(resp.content)
        return None


def title_coverage(title: str, text: str) -> float:
    """Share of the title's significant words found in `text`."""
    words = [w for w in norm_title(title).split() if len(w) > 3] or norm_title(title).split()
    hay = set(norm_title(text).split())
    return sum(w in hay for w in words) / len(words) if words else 0.0


def check_file(path: Path, source: Source, e: BibEntry) -> str | None:
    """None when `path` is the right work in the right format, else the reason it is not."""
    head = path.read_bytes()[:2048]
    if source.suffix == ".pdf":
        if not head.startswith(b"%PDF"):
            return "not a PDF (probably a login or paywall page)"
        text = " ".join(pdf_first_pages(path, 1))
    else:
        if head.lstrip().startswith(b"<"):
            return "not a plain-text draft"
        text = path.read_text(encoding="utf-8", errors="replace")[:6000]
    if (cov := title_coverage(e.title, text)) < TITLE_BAR:
        return f"page 1 does not carry the title ({cov:.2f})"
    return None


_MONTHS = {m[:3].lower(): m for m in ["January", "February", "March", "April", "May", "June", "July", "August",
                                       "September", "October", "November", "December"]}


def _identity(e: BibEntry, path: Path) -> tuple[str, str | None, str | None]:
    """(cite_as, edition, id) in the library's existing style: draft-x-NN with edition NN,
    "RFC N (Month YYYY)" with id rfcN, or "Family et al. YYYY" for a paper (id from cite_as)."""
    ed = e.edition_id
    if ed and ed.startswith("rfc "):
        n = ed[4:]
        date = draft_date(path.read_text(encoding="utf-8", errors="replace")[:4000])
        return (f"RFC {n} ({_MONTHS[date[1]]} {date[0]})" if date else f"RFC {n}"), None, f"rfc{n}"
    if ed:
        return ed, ed.rsplit("-", 1)[1], ed
    return format_cite_as(e.families, e.year) or e.title, None, None


def _safe_name(e: BibEntry, source: Source) -> str:
    if ed := e.edition_id:
        return (f"rfc{ed[4:]}" if ed.startswith("rfc ") else ed) + source.suffix
    return re.sub(r"[^A-Za-z0-9._-]+", "-", e.key) + source.suffix


def run_fetch(cfg: Config, *, keys: list[str] | None = None, download: bool = False,
              transport: httpx.BaseTransport | None = None, delay: float = DOWNLOAD_DELAY_S) -> FetchReport:
    bib = load_bib(cfg.library_dir)
    m = Manifest.load(cfg)
    linked = {e.bibkey for e in m.entries if e.bibkey}
    if keys:
        unknown = [k for k in keys if bib.get(k) is None]
        if unknown:
            raise ValueError(f"unknown BibTeX key: {', '.join(unknown)}")
    todo = [bib.get(k) for k in keys] if keys else [e for e in bib.entries.values() if e.key not in linked]
    report = FetchReport()
    resolver = Resolver(transport)
    try:
        for e in todo:
            if e.key in linked:
                report.items.append(FetchItem(e.key, e.title, "exists"))
                continue
            if not is_document(e):
                report.items.append(FetchItem(e.key, e.title, "not-a-document", e.type))
                continue
            sources = resolver.resolve(e)
            if not sources:
                link = f"https://doi.org/{e.doi}" if e.doi else "no DOI"
                report.items.append(FetchItem(e.key, e.title, "manual", link))
                continue
            if not download:
                more = f" (+{len(sources) - 1} more)" if len(sources) > 1 else ""
                report.items.append(FetchItem(e.key, e.title, "would-download", sources[0].url + more))
                continue
            report.items.append(_download_one(cfg, resolver, e, sources))
            time.sleep(delay)
    finally:
        resolver.close()
    for err in resolver.errors:
        report.items.append(FetchItem("-", "", "failed", err))
    return report


def _download_one(cfg: Config, resolver: Resolver, e: BibEntry, sources: list[Source]) -> FetchItem:
    """Try each source until one gives the right file; report every failure when none does."""
    with tempfile.TemporaryDirectory() as tmp:
        failures = []
        for source in sources:
            path = Path(tmp) / _safe_name(e, source)
            reason = resolver.download(source.url, path) or check_file(path, source, e)
            if reason is None:
                break
            failures.append(f"{source.url}: {reason}")
        else:
            return FetchItem(e.key, e.title, "manual", "; ".join(failures))
        ed = e.edition_id
        cite_as, edition, doc_id = _identity(e, path)
        entry, new = add(cfg, str(path), into=target_folder(e), type="ietf-draft" if ed else "paper",
                         title=e.title, cite_as=cite_as, edition=edition, origin=source.url)
    m = Manifest.load(cfg)  # add() saved it
    linked = m.by_id(entry.id)
    if new and doc_id and doc_id != linked.id and m.by_id(doc_id) is None:
        linked.id = doc_id
    if linked.bibkey is None:
        linked.bibkey, linked.doi, linked.authors, linked.year = e.key, e.doi, list(e.authors) or None, e.year
    m.save()
    return FetchItem(e.key, e.title, "downloaded" if new else "exists", linked.path, linked.id)

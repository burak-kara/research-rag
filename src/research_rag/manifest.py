from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Literal, get_args
from urllib.parse import urlparse

import httpx
import pathspec

from research_rag.config import Config

DocType = Literal["paper", "spec-pdf", "spec-html", "ietf-draft"]

ALWAYS_IGNORED = {"manifest.json", ".ragignore"}
METADATA_SUFFIXES = {".bib"}  # read by research_rag.bib, never indexed or reported as unsupported


class UnsupportedType(ValueError):
    pass


class OutsideLibrary(ValueError):
    pass


@dataclass
class Entry:
    id: str
    path: str
    sha256: str
    title: str
    cite_as: str
    type: DocType
    edition: str | None
    origin: str | None
    added: str
    # Bibliographic metadata (research-rag meta). Not part of the embed prefix or the re-index check.
    doi: str | None = None
    authors: list[str] | None = None
    year: str | None = None
    bibkey: str | None = None
    # Hand-set id of the edition that replaces this one. Search hides this entry once that document is indexed.
    superseded_by: str | None = None


OPTIONAL_FIELDS = ("doi", "authors", "year", "bibkey", "superseded_by")
_EDITION = re.compile(r"draft-(.+)-\d{2}")


def edition_family(doc_id: str) -> str | None:
    """The draft name without its edition number, or None for a document that is not an Internet-Draft."""
    m = _EDITION.fullmatch(doc_id)
    return m.group(1) if m else None


def superseded_ids(entries: list[Entry], indexed: set[str]) -> frozenset[str]:
    """Ids that default search hides: entries whose `superseded_by` names an indexed document.

    A self-link or a cycle hides nothing, so a typo leaves documents visible (`edition_warnings` reports it).
    """
    by_id = {e.id: e for e in entries}
    return frozenset(e.id for e in entries if e.superseded_by is not None and e.superseded_by in indexed
                     and e.superseded_by != e.id and not _in_cycle(e.id, by_id))


def edition_warnings(entries: list[Entry], indexed: set[str]) -> list[str]:
    """One line per broken `superseded_by` link, and per draft family with more than one current edition."""
    by_id = {e.id: e for e in entries}
    lines = []
    for e in entries:
        target = e.superseded_by
        if target is None:
            continue
        if target == e.id:
            lines.append(f"{e.id}: superseded_by names itself")
        elif target not in by_id:
            lines.append(f"{e.id}: superseded_by {target}, which is not in the manifest")
        elif _in_cycle(e.id, by_id):
            lines.append(f"{e.id}: superseded_by forms a cycle")
        elif target not in indexed:
            lines.append(f"{e.id}: superseded_by {target}, which is not indexed; {e.id} stays visible")
    families: dict[str, list[str]] = {}
    for e in entries:
        if e.superseded_by is None and (fam := edition_family(e.id)) is not None:
            families.setdefault(fam, []).append(e.id)
    for fam, ids in families.items():
        if len(ids) > 1:
            lines.append(f"draft-{fam}: {len(ids)} current editions ({', '.join(sorted(ids))}); "
                         "set superseded_by on the older ones")
    return lines


def _in_cycle(start: str, by_id: dict[str, Entry]) -> bool:
    seen, cur = set(), start
    while (e := by_id.get(cur)) is not None and e.superseded_by is not None:
        if e.superseded_by == start:
            return True
        if cur in seen:
            return False
        seen.add(cur)
        cur = e.superseded_by
    return False


def _entry_dict(e: Entry) -> dict:
    """Entry as JSON; optional metadata fields are written only when set."""
    return {k: v for k, v in asdict(e).items() if v is not None or k not in OPTIONAL_FIELDS}


class Manifest:
    def __init__(self, cfg: Config, entries: list[Entry]):
        self.cfg = cfg
        self.entries = entries

    @staticmethod
    def _file(cfg: Config) -> Path:
        return cfg.library_dir / "manifest.json"

    @classmethod
    def load(cls, cfg: Config) -> Manifest:
        f = cls._file(cfg)
        if not f.exists():
            return cls(cfg, [])
        data = json.loads(f.read_text(encoding="utf-8"))
        return cls(cfg, [Entry(**e) for e in data["entries"]])

    def save(self) -> None:
        f = self._file(self.cfg)
        f.parent.mkdir(parents=True, exist_ok=True)
        payload = {"entries": [_entry_dict(e) for e in self.entries]}
        f.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def by_id(self, id: str) -> Entry | None:
        return next((e for e in self.entries if e.id == id), None)

    def by_sha(self, sha: str) -> Entry | None:
        return next((e for e in self.entries if e.sha256 == sha), None)

    def by_path(self, path: str) -> Entry | None:
        return next((e for e in self.entries if e.path == path), None)

    def unique_id(self, base: str) -> str:
        candidate, n = base, 2
        while self.by_id(candidate):
            candidate, n = f"{base}-{n}", n + 1
        return candidate


@dataclass
class ScanReport:
    added: list[Entry] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    duplicates: list[tuple[str, str]] = field(default_factory=list)  # (path, id of the entry with the same bytes)


def infer_type(rel_path: str) -> DocType:
    p = PurePosixPath(rel_path)
    ext = p.suffix.lower()
    if ext == ".txt":
        return "ietf-draft"
    if ext in (".html", ".htm"):
        return "spec-html"
    if ext == ".pdf":
        return "spec-pdf" if p.parts[0] == "specs" else "paper"
    raise UnsupportedType(f"unsupported file type: {rel_path}")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def default_cite_as(title: str, edition: str | None) -> str:
    return f"{title} ({edition})" if edition else title


def _new_entry(m: Manifest, rel: str, sha: str, type: DocType, title: str | None,
               edition: str | None, cite_as: str | None, origin: str | None) -> Entry:
    title = title or PurePosixPath(rel).stem
    cite_as = cite_as or default_cite_as(title, edition)
    return Entry(id=m.unique_id(_slug(cite_as) or "doc"), path=rel, sha256=sha, title=title,
                 cite_as=cite_as, type=type, edition=edition, origin=origin,
                 added=date.today().isoformat())


def _ignore_spec(cfg: Config) -> pathspec.PathSpec:
    f = cfg.library_dir / ".ragignore"
    lines = f.read_text(encoding="utf-8").splitlines() if f.exists() else []
    return pathspec.PathSpec.from_lines("gitignore", lines)


def scan(cfg: Config, *, dry_run: bool = False) -> ScanReport:
    m = Manifest.load(cfg)
    spec = _ignore_spec(cfg)
    report = ScanReport()
    lib = cfg.library_dir
    seen: set[str] = set()
    for f in sorted(p for p in lib.rglob("*") if p.is_file()):
        rel = f.relative_to(lib).as_posix()
        seen.add(rel)
        if (rel in ALWAYS_IGNORED or f.suffix.lower() in METADATA_SUFFIXES
                or any(part.startswith(".") for part in rel.split("/")) or spec.match_file(rel)):
            continue
        if m.by_path(rel):
            continue
        try:
            type_ = infer_type(rel)
        except UnsupportedType:
            report.unsupported.append(rel)
            continue
        sha = _sha256(f)
        if (same := m.by_sha(sha)) and (lib / same.path).is_file():  # a copy; a moved file falls through
            report.duplicates.append((rel, same.id))
            continue
        entry = _new_entry(m, rel, sha, type_, None, None, None, None)
        m.entries.append(entry)
        report.added.append(entry)
    report.missing = [e.path for e in m.entries if not (lib / e.path).is_file()]
    if not dry_run:
        m.save()
    return report


def _type_from_content_type(content_type: str) -> DocType | None:
    ct = content_type.split(";")[0].strip().lower()
    if ct == "application/pdf":
        return "paper"
    if ct in ("text/html", "application/xhtml+xml"):
        return "spec-html"
    return None


def _download(url: str, dest_dir: Path, transport: httpx.BaseTransport | None) -> tuple[Path, DocType | None]:
    with httpx.Client(follow_redirects=True, transport=transport, timeout=60) as client:
        resp = client.get(url)
        resp.raise_for_status()
    inferred = _type_from_content_type(resp.headers.get("content-type", ""))
    name = PurePosixPath(urlparse(str(resp.url)).path).name or "download"
    if not PurePosixPath(name).suffix:
        name += {"paper": ".pdf", "spec-html": ".html"}.get(inferred or "", "")
    path = dest_dir / name
    path.write_bytes(resp.content)
    return path, inferred


def _free_name(dest_dir: Path, name: str, sha: str) -> Path:
    p = PurePosixPath(name)
    candidate, n = dest_dir / name, 2
    while candidate.exists() and _sha256(candidate) != sha:
        candidate = dest_dir / f"{p.stem}-{n}{p.suffix}"
        n += 1
    return candidate


def add(cfg: Config, source: str, *, into: str = "papers", type: DocType | None = None,
        title: str | None = None, edition: str | None = None, cite_as: str | None = None,
        origin: str | None = None, transport: httpx.BaseTransport | None = None) -> tuple[Entry, bool]:
    lib = cfg.library_dir.resolve()
    dest_dir = (lib / into).resolve()
    if not dest_dir.is_relative_to(lib):
        raise OutsideLibrary(f"--into must stay inside {cfg.library_dir}: {into}")
    with tempfile.TemporaryDirectory() as tmp:
        if source.startswith(("http://", "https://")):
            src, content_type = _download(source, Path(tmp), transport)
            origin = origin or source
            type = type or content_type
        else:
            src, content_type = Path(source), None
            if not src.is_file():
                raise FileNotFoundError(f"no such file: {source}")
        if type is None:
            type = infer_type(src.name)
        elif type not in get_args(DocType):
            raise UnsupportedType(f"unsupported type: {type}")
        if src.suffix.lower() not in (".pdf", ".html", ".htm", ".txt"):
            raise UnsupportedType(f"unsupported file type: {src.name}")

        sha = _sha256(src)
        m = Manifest.load(cfg)
        if existing := m.by_sha(sha):
            return existing, False

        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = _free_name(dest_dir, src.name, sha)
        shutil.copyfile(src, dest)

    rel = dest.relative_to(lib).as_posix()
    entry = _new_entry(m, rel, sha, type, title, edition, cite_as, origin)
    m.entries.append(entry)
    m.save()
    return entry, True

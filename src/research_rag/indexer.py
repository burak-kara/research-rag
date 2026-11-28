"""Incremental indexing: manifest -> parse -> chunk -> embed -> store."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import numpy as np

from research_rag.blocks import ParsedDoc
from research_rag.chunking import CHUNKER_VERSION, PREFIX_RESERVE, Chunk, chunk_document, estimate_tokens, split_chunk
from research_rag.config import Config
from research_rag.embed import Embedder, EmbedError, format_doc
from research_rag.manifest import Entry, Manifest
from research_rag.parse_html import parse_html
from research_rag.parse_ietf import parse_ietf
from research_rag.parse_pdf import parse_pdf
from research_rag.store import DocRecord, Store

MAX_RESPLIT_ROUNDS = 5

Parser = Callable[[Path], ParsedDoc]
DEFAULT_PARSERS: dict[str, Parser] = {
    "paper": parse_pdf,
    "spec-pdf": parse_pdf,
    "spec-html": parse_html,
    "ietf-draft": parse_ietf,
}


@dataclass
class IndexReport:
    indexed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    removed: list[str] = field(default_factory=list)
    full_rebuild_reason: str | None = None


class _DocFailed(Exception):
    """A document-level failure, recorded with this message."""


def _embed_chunk(cfg: Config, embedder: Embedder, entry: Entry, chunk: Chunk,
                 depth: int = 0) -> list[tuple[Chunk, np.ndarray, int]]:
    """Embed a chunk, re-splitting it (bounded) until every piece fits under the cap."""
    vec, tokens = embedder.embed(format_doc([entry.cite_as, *chunk.heading_path], chunk.text))
    if tokens <= cfg.cap_tokens:
        return [(chunk, vec, tokens)]
    if depth == MAX_RESPLIT_ROUNDS:
        raise _DocFailed("chunk exceeds token cap after re-splitting")
    max_tokens = max(1, int(estimate_tokens(chunk.text) * (cfg.cap_tokens - PREFIX_RESERVE) / tokens))
    return [item for piece in split_chunk(chunk, max_tokens)
            for item in _embed_chunk(cfg, embedder, entry, piece, depth + 1)]


def doc_record(entry: Entry, path: str, *, error: str | None = None, chunker_version: str = "",
               scanned: bool = False) -> DocRecord:
    """The store record of a manifest entry: failed when `error` is given, else indexed."""
    return DocRecord(id=entry.id, sha256=entry.sha256, cite_as=entry.cite_as, title=entry.title,
                     edition=entry.edition, type=entry.type, path=path, origin=entry.origin,
                     status="failed" if error is not None else "indexed", error=error,
                     chunker_version=chunker_version, scanned=scanned, n_chunks=0)


def _index_document(cfg: Config, store: Store, embedder: Embedder, entry: Entry, parser: Parser) -> int:
    path = cfg.library_dir / entry.path
    if not path.is_file():
        raise FileNotFoundError(f"file missing: {path}")
    parsed = parser(path)
    chunks = chunk_document(parsed, cfg.target_tokens, cfg.cap_tokens)
    if not chunks:
        raise _DocFailed("no extractable text")
    items = [item for c in chunks for item in _embed_chunk(cfg, embedder, entry, c)]
    items = [(replace(c, ord=i), vec, n) for i, (c, vec, n) in enumerate(items)]
    store.replace_document(doc_record(entry, str(path), chunker_version=CHUNKER_VERSION, scanned=parsed.scanned),
                           items)
    return len(items)


def _unchanged(rec: DocRecord | None, entry: Entry) -> bool:
    return (rec is not None and rec.status == "indexed" and rec.sha256 == entry.sha256
            and rec.cite_as == entry.cite_as and rec.title == entry.title
            and rec.edition == entry.edition and rec.type == entry.type)


def _rebuild_reason(stored: dict[str, str], current: dict[str, str]) -> str | None:
    """Why the whole index must be rebuilt, or None. An index without metadata yet needs no rebuild."""
    differing = sorted(k for k in current.keys() | stored.keys() if stored.get(k) != current.get(k))
    return "index metadata changed: " + ", ".join(differing) if stored and differing else None


def _remove_unlisted(store: Store, manifest: Manifest) -> list[str]:
    """Delete indexed documents that the manifest no longer lists; return their ids."""
    wanted = {e.id for e in manifest.entries}
    removed = [rec.id for rec in store.docs() if rec.id not in wanted]
    for doc_id in removed:
        store.delete_document(doc_id)
    return removed


def _index_one(cfg: Config, store: Store, embedder: Embedder, entry: Entry, parser: Parser,
               report: IndexReport, say: Callable[[str], None]) -> None:
    """Index one entry. A failure is recorded per document; an EmbedError aborts the run."""
    try:
        n = _index_document(cfg, store, embedder, entry, parser)
    except EmbedError:
        raise
    except _DocFailed as exc:
        error = str(exc)
    except Exception as exc:  # noqa: BLE001 - any parse/chunk failure is recorded per document
        error = f"{type(exc).__name__}: {exc}"
    else:
        report.indexed.append(entry.id)
        say(f"indexed {entry.id} ({n} chunks)")
        return
    store.mark_failed(doc_record(entry, str(cfg.library_dir / entry.path), error=error))
    report.failed[entry.id] = error
    say(f"failed {entry.id}: {error}")


def run_index(cfg: Config, store: Store, embedder: Embedder, *, full: bool = False,
              only: str | None = None, parsers: dict[str, Parser] | None = None,
              progress: Callable[[str], None] | None = None) -> IndexReport:
    parsers = parsers or DEFAULT_PARSERS
    say = progress or (lambda _line: None)
    report = IndexReport()
    manifest = Manifest.load(cfg)
    if only is not None and manifest.by_id(only) is None:
        raise ValueError(f"unknown document id: {only}")

    current = {**embedder.fingerprint(), "chunker_version": CHUNKER_VERSION}
    report.full_rebuild_reason = _rebuild_reason(store.get_meta(), current)
    if report.full_rebuild_reason:
        only, full = None, True  # a mixed index is never allowed
    if full and only is None:
        store.clear()  # before set_meta: a crash in between leaves an empty index, never a mixed one
    store.set_meta(current)
    if only is None:
        report.removed = _remove_unlisted(store, manifest)

    for entry in manifest.entries:
        if only is not None and entry.id != only:
            continue
        if not full and _unchanged(store.doc(entry.id), entry):
            report.skipped.append(entry.id)
            continue
        _index_one(cfg, store, embedder, entry, parsers[entry.type], report, say)
    return report


@dataclass(frozen=True)
class DocStatus:
    """A manifest entry and its index state; entries not yet indexed are "pending"."""
    entry: Entry
    status: Literal["pending", "indexed", "failed"]
    n_chunks: int = 0
    indexed_at: str | None = None
    note: str | None = None


def doc_statuses(cfg: Config, store: Store, doc_type: str | None = None) -> list[DocStatus]:
    out = []
    for entry in Manifest.load(cfg).entries:
        if doc_type is not None and entry.type != doc_type:
            continue
        rec = store.doc(entry.id)
        if rec is None:
            out.append(DocStatus(entry, "pending", note="not indexed"))
        else:
            note = rec.error if rec.status == "failed" else "scanned (OCR)" if rec.scanned else None
            out.append(DocStatus(entry, rec.status, rec.n_chunks, rec.indexed_at, note))
    return out


def status_rows(cfg: Config, store: Store) -> list[tuple[str, str, str, int, str, str]]:
    """(id, type, status, n_chunks, indexed_at, note) per manifest entry; unknown values are ""."""
    return [(s.entry.id, s.entry.type, s.status, s.n_chunks, s.indexed_at or "", s.note or "")
            for s in doc_statuses(cfg, store)]

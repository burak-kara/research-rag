"""Incremental indexing: manifest -> parse -> chunk -> embed -> store."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from research_rag.blocks import ParsedDoc
from research_rag.chunking import CHUNKER_VERSION, Chunk, chunk_document, estimate_tokens, split_chunk
from research_rag.config import Config
from research_rag.embed import Embedder, EmbedError, format_doc
from research_rag.manifest import Entry, Manifest
from research_rag.parse_html import parse_html
from research_rag.parse_ietf import parse_ietf
from research_rag.parse_pdf import parse_pdf
from research_rag.store import DocRecord, Store

MAX_RESPLIT_ROUNDS = 5
_RESPLIT_RESERVE = 64  # tokens left for the prefix, as in the chunker
_OVER_CAP_ERROR = "chunk exceeds token cap after re-splitting"
_NO_TEXT_ERROR = "no extractable text"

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


class _OverCap(Exception):
    pass


class _NoText(Exception):
    pass


def _embed_chunk(cfg: Config, embedder: Embedder, entry: Entry, chunk: Chunk,
                 round: int = 0) -> list[tuple[Chunk, np.ndarray, int]]:
    """Embed a chunk, re-splitting it (bounded) until every piece fits under the cap."""
    vec, tokens = embedder.embed(format_doc([entry.cite_as, *chunk.heading_path], chunk.text))
    if tokens <= cfg.cap_tokens:
        return [(chunk, vec, tokens)]
    if round == MAX_RESPLIT_ROUNDS:
        raise _OverCap
    max_tokens = max(1, int(estimate_tokens(chunk.text) * (cfg.cap_tokens - _RESPLIT_RESERVE) / tokens))
    return [item for piece in split_chunk(chunk, max_tokens)
            for item in _embed_chunk(cfg, embedder, entry, piece, round + 1)]


def _index_document(cfg: Config, store: Store, embedder: Embedder, entry: Entry, parser: Parser) -> int:
    path = cfg.library_dir / entry.path
    if not path.is_file():
        raise FileNotFoundError(f"file missing: {path}")
    parsed = parser(path)
    chunks = chunk_document(parsed, cfg.target_tokens, cfg.cap_tokens)
    if not chunks:
        raise _NoText
    items = [item for c in chunks for item in _embed_chunk(cfg, embedder, entry, c)]
    items = [(replace(c, ord=i), vec, n) for i, (c, vec, n) in enumerate(items)]
    store.replace_document(
        DocRecord(id=entry.id, sha256=entry.sha256, cite_as=entry.cite_as, title=entry.title,
                  edition=entry.edition, type=entry.type, path=str(path), origin=entry.origin,
                  status="indexed", error=None, chunker_version=CHUNKER_VERSION,
                  scanned=parsed.scanned, n_chunks=0),
        items)
    return len(items)


def _unchanged(rec: DocRecord | None, entry: Entry) -> bool:
    return (rec is not None and rec.status == "indexed" and rec.sha256 == entry.sha256
            and rec.cite_as == entry.cite_as and rec.title == entry.title
            and rec.edition == entry.edition and rec.type == entry.type)


def run_index(cfg: Config, store: Store, embedder: Embedder, *, full: bool = False,
              only: str | None = None, parsers: dict[str, Parser] | None = None,
              progress: Callable[[str], None] | None = None) -> IndexReport:
    parsers = parsers or DEFAULT_PARSERS
    report = IndexReport()
    manifest = Manifest.load(cfg)
    if only is not None and manifest.by_id(only) is None:
        raise ValueError(f"unknown document id: {only}")

    current = {**embedder.fingerprint(), "chunker_version": CHUNKER_VERSION}
    stored = store.get_meta()
    differing = sorted(k for k in current.keys() | stored.keys() if stored.get(k) != current.get(k))
    if stored and differing:
        report.full_rebuild_reason = "index metadata changed: " + ", ".join(differing)
        only = None  # a mixed index is never allowed
        full = True
    if full and only is None:
        store.clear()
    store.set_meta(current)

    if only is None:
        wanted = {e.id for e in manifest.entries}
        for rec in store.docs():
            if rec.id not in wanted:
                store.delete_document(rec.id)
                report.removed.append(rec.id)

    for entry in manifest.entries:
        if only is not None and entry.id != only:
            continue
        if not full and _unchanged(store.doc(entry.id), entry):
            report.skipped.append(entry.id)
            continue
        try:
            n = _index_document(cfg, store, embedder, entry, parsers[entry.type])
        except EmbedError:
            raise
        except _OverCap:
            error = _OVER_CAP_ERROR
        except _NoText:
            error = _NO_TEXT_ERROR
        except Exception as e:  # noqa: BLE001 - any parse/chunk failure is recorded per document
            error = f"{type(e).__name__}: {e}"
        else:
            report.indexed.append(entry.id)
            if progress:
                progress(f"indexed {entry.id} ({n} chunks)")
            continue
        store.mark_failed(entry, str(cfg.library_dir / entry.path), error)
        report.failed[entry.id] = error
        if progress:
            progress(f"failed {entry.id}: {error}")
    return report


def status_rows(cfg: Config, store: Store) -> list[tuple[str, str, str, int, str]]:
    rows = []
    for entry in Manifest.load(cfg).entries:
        rec = store.doc(entry.id)
        if rec is None:
            rows.append((entry.id, entry.type, "pending", 0, "not indexed"))
        elif rec.status == "failed":
            rows.append((entry.id, entry.type, "failed", rec.n_chunks, rec.error or ""))
        else:
            rows.append((entry.id, entry.type, "indexed", rec.n_chunks, "scanned (OCR)" if rec.scanned else ""))
    return rows

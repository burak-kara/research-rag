"""SQLite store: documents, chunks with vector blobs, and an FTS5 index over chunk text."""
import json
import sqlite3
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np

from research_rag.chunking import Chunk

DIMS = 768
_GENERATION = "generation"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, sha256 TEXT NOT NULL, cite_as TEXT NOT NULL, title TEXT NOT NULL,
    edition TEXT, type TEXT NOT NULL, path TEXT NOT NULL, origin TEXT,
    status TEXT NOT NULL, error TEXT, chunker_version TEXT NOT NULL,
    scanned INTEGER NOT NULL, n_chunks INTEGER NOT NULL, indexed_at TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord INTEGER NOT NULL, text TEXT NOT NULL, heading_path TEXT NOT NULL, section TEXT,
    page_start INTEGER, page_end INTEGER, page_label_start TEXT, page_label_end TEXT,
    anchor TEXT, token_count INTEGER NOT NULL, vector BLOB NOT NULL, sections TEXT,
    UNIQUE (doc_id, ord)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, heading, tokenize='unicode61');
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

_DOC_COLS = ("id, sha256, cite_as, title, edition, type, path, origin, status, error, chunker_version, scanned, "
            "n_chunks, indexed_at")
_CHUNK_COLS = ("id, doc_id, ord, text, heading_path, section, page_start, page_end, "
               "page_label_start, page_label_end, anchor, token_count, sections")


@dataclass
class DocRecord:
    id: str
    sha256: str
    cite_as: str
    title: str
    edition: str | None
    type: str
    path: str
    origin: str | None
    status: Literal["indexed", "failed"]
    error: str | None
    chunker_version: str
    scanned: bool
    n_chunks: int
    indexed_at: str | None = None  # UTC ISO 8601; the store sets it on every write


@dataclass
class ChunkRecord:
    id: int
    doc_id: str
    ord: int
    text: str
    heading_path: list[str]
    section: str | None
    page_start: int | None
    page_end: int | None
    page_label_start: str | None
    page_label_end: str | None
    anchor: str | None
    token_count: int
    sections: list[str] = field(default_factory=list)  # every section the chunk covers; [] in old indexes


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _doc(row: sqlite3.Row | tuple) -> DocRecord:
    return DocRecord(*row[:11], scanned=bool(row[11]), n_chunks=row[12], indexed_at=row[13])


def _chunk(row: tuple) -> ChunkRecord:
    return ChunkRecord(*row[:4], json.loads(row[4]), *row[5:12], sections=json.loads(row[12]) if row[12] else [])


def _filters(doc_ids: Sequence[str] | None, doc_types: Sequence[str] | None,
             exclude_ids: Collection[str] = ()) -> tuple[str, list]:
    """WHERE fragment (joined to documents as d) with placeholders only."""
    clauses, params = [], []
    for col, values in (("d.id", doc_ids), ("d.type", doc_types)):
        if values is not None:
            clauses.append(f"{col} IN ({','.join('?' * len(values))})")
            params.extend(values)
    if exclude_ids:
        clauses.append(f"d.id NOT IN ({','.join('?' * len(exclude_ids))})")
        params.extend(sorted(exclude_ids))
    return "".join(f" AND {c}" for c in clauses), params


def indexed_ids_readonly(path: Path) -> set[str]:
    """Ids of indexed documents, read without creating, migrating or writing the index."""
    if not path.exists():
        return set()
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return {r[0] for r in conn.execute("SELECT id FROM documents WHERE status = 'indexed'")}
    except sqlite3.OperationalError:  # not a research-rag index yet
        return set()
    finally:
        conn.close()


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: transactions are explicit (see _tx).
        self._conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        if "indexed_at" not in {r[1] for r in self._conn.execute("PRAGMA table_info(documents)")}:
            self._conn.execute("ALTER TABLE documents ADD COLUMN indexed_at TEXT")  # index built before it existed
        if "sections" not in {r[1] for r in self._conn.execute("PRAGMA table_info(chunks)")}:
            self._conn.execute("ALTER TABLE chunks ADD COLUMN sections TEXT")

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    # meta

    def get_meta(self) -> dict[str, str]:
        rows = self._conn.execute("SELECT key, value FROM meta WHERE key != ?", (_GENERATION,))
        return dict(rows.fetchall())

    def set_meta(self, d: dict[str, str]) -> None:
        with self._tx() as c:
            c.executemany("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                          [(k, v) for k, v in d.items() if k != _GENERATION])

    def generation(self) -> int:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (_GENERATION,)).fetchone()
        return int(row[0]) if row else 0

    @staticmethod
    def _bump(c: sqlite3.Connection) -> None:
        c.execute("INSERT INTO meta (key, value) VALUES (?, '1') "
                  "ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1", (_GENERATION,))

    # documents

    def docs(self) -> list[DocRecord]:
        return [_doc(r) for r in self._conn.execute(f"SELECT {_DOC_COLS} FROM documents ORDER BY id")]

    def indexed_ids(self) -> set[str]:
        return {r[0] for r in self._conn.execute("SELECT id FROM documents WHERE status = 'indexed'")}

    def doc(self, id: str) -> DocRecord | None:
        row = self._conn.execute(f"SELECT {_DOC_COLS} FROM documents WHERE id = ?", (id,)).fetchone()
        return _doc(row) if row else None

    @staticmethod
    def _drop_chunks(c: sqlite3.Connection, doc_id: str) -> None:
        c.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id = ?)", (doc_id,))
        c.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

    def last_indexed_at(self) -> str | None:
        """Time of the latest document write (indexed or failed), or None if there is none."""
        return self._conn.execute("SELECT MAX(indexed_at) FROM documents").fetchone()[0]

    @staticmethod
    def _upsert_doc(c: sqlite3.Connection, r: DocRecord) -> None:
        r.indexed_at = _now()
        c.execute(f"INSERT OR REPLACE INTO documents ({_DOC_COLS}) VALUES ({','.join('?' * 14)})",
                  (r.id, r.sha256, r.cite_as, r.title, r.edition, r.type, r.path, r.origin,
                   r.status, r.error, r.chunker_version, int(r.scanned), r.n_chunks, r.indexed_at))

    def replace_document(self, rec: DocRecord, chunks: list[tuple[Chunk, np.ndarray, int]]) -> None:
        with self._tx() as c:
            self._drop_chunks(c, rec.id)
            rec.n_chunks = len(chunks)
            self._upsert_doc(c, rec)
            for ch, vec, tokens in chunks:
                cur = c.execute(
                    "INSERT INTO chunks (doc_id, ord, text, heading_path, section, page_start, page_end, "
                    "page_label_start, page_label_end, anchor, token_count, vector, sections) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (rec.id, ch.ord, ch.text, json.dumps(ch.heading_path, ensure_ascii=False), ch.section,
                     ch.page_start, ch.page_end, ch.page_label_start, ch.page_label_end, ch.anchor,
                     tokens, vec.astype("<f4").tobytes(), json.dumps(ch.sections)))
                heading = " › ".join([rec.cite_as, *ch.heading_path])
                c.execute("INSERT INTO chunks_fts (rowid, text, heading) VALUES (?, ?, ?)",
                          (cur.lastrowid, ch.text, heading))
            self._bump(c)

    def mark_failed(self, rec: DocRecord) -> None:
        """Record a document that failed to index; its old chunks are dropped."""
        self.replace_document(rec, [])

    def delete_document(self, id: str) -> None:
        with self._tx() as c:
            self._drop_chunks(c, id)
            c.execute("DELETE FROM documents WHERE id = ?", (id,))
            self._bump(c)

    def clear(self) -> None:
        with self._tx() as c:
            c.execute("DELETE FROM chunks_fts")
            c.execute("DELETE FROM chunks")
            c.execute("DELETE FROM documents")
            self._bump(c)

    # queries

    def fts_search(self, match: str, k: int, doc_ids: Sequence[str] | None,
                   doc_types: Sequence[str] | None, exclude_ids: Collection[str] = ()) -> list[tuple[int, float]]:
        where, params = _filters(doc_ids, doc_types, exclude_ids)
        sql = ("SELECT chunks_fts.rowid, bm25(chunks_fts) AS score FROM chunks_fts "
               "JOIN chunks ch ON ch.id = chunks_fts.rowid JOIN documents d ON d.id = ch.doc_id "
               f"WHERE chunks_fts MATCH ?{where} ORDER BY score LIMIT ?")
        return [(r[0], r[1]) for r in self._conn.execute(sql, [match, *params, k])]

    def all_vectors(self, doc_ids: Sequence[str] | None, doc_types: Sequence[str] | None,
                    exclude_ids: Collection[str] = ()) -> tuple[np.ndarray, np.ndarray]:
        vecs, ids, _ = self.all_vectors_with_docs(doc_ids, doc_types, exclude_ids)
        return vecs, ids

    def all_vectors_with_docs(self, doc_ids: Sequence[str] | None, doc_types: Sequence[str] | None,
                              exclude_ids: Collection[str] = ()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectors, chunk ids and each chunk's doc id, in chunk id order."""
        where, params = _filters(doc_ids, doc_types, exclude_ids)
        rows = self._conn.execute("SELECT ch.id, ch.vector, ch.doc_id FROM chunks ch JOIN documents d "
                                  f"ON d.id = ch.doc_id WHERE 1=1{where} ORDER BY ch.id", params).fetchall()
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        docs = np.array([r[2] for r in rows], dtype=object)
        if not rows:
            return np.empty((0, DIMS), dtype=np.float32), ids, docs
        vecs = np.frombuffer(b"".join(r[1] for r in rows), dtype="<f4").reshape(len(rows), -1)
        return vecs.astype(np.float32), ids, docs

    def chunk(self, id: int) -> ChunkRecord | None:
        row = self._conn.execute(f"SELECT {_CHUNK_COLS} FROM chunks WHERE id = ?", (id,)).fetchone()
        return _chunk(row) if row else None

    def doc_chunks(self, doc_id: str) -> list[ChunkRecord]:
        """Every chunk of a document, in document order."""
        rows = self._conn.execute(f"SELECT {_CHUNK_COLS} FROM chunks WHERE doc_id = ? ORDER BY ord", (doc_id,))
        return [_chunk(r) for r in rows]

    def chunk_docs(self, chunk_ids: Sequence[int]) -> dict[int, str]:
        """Document id of each chunk id; unknown ids are left out."""
        if not chunk_ids:
            return {}
        marks = ",".join("?" * len(chunk_ids))
        rows = self._conn.execute(f"SELECT id, doc_id FROM chunks WHERE id IN ({marks})", list(chunk_ids))
        return {r[0]: r[1] for r in rows}

    def neighbours(self, chunk_id: int, before: int, after: int) -> list[ChunkRecord]:
        rows = self._conn.execute(
            f"SELECT {_CHUNK_COLS} FROM chunks WHERE doc_id = (SELECT doc_id FROM chunks WHERE id = ?) "
            "AND ord BETWEEN (SELECT ord FROM chunks WHERE id = ?) - ? "
            "AND (SELECT ord FROM chunks WHERE id = ?) + ? ORDER BY ord",
            (chunk_id, chunk_id, before, chunk_id, after))
        return [_chunk(r) for r in rows]

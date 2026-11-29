import hashlib
import json

import numpy as np
import pytest

from research_rag.chunking import estimate_tokens
from research_rag.config import Config, load_config
from research_rag.chunking import Chunk
from research_rag.embed import DOC_PREFIX, QUERY_PREFIX, EmbedError
from research_rag.store import DocRecord, Store


@pytest.fixture(autouse=True)
def _no_env_file(request, monkeypatch):
    """Keep the owner's real .env out of tests: entry points skip it unless marked real_env_file."""
    if "real_env_file" not in request.keywords:
        from research_rag import cli, server
        monkeypatch.setattr(cli, "load_env_file", lambda: None)
        monkeypatch.setattr(server, "load_env_file", lambda: None)


@pytest.fixture
def cfg(tmp_path, monkeypatch) -> Config:
    monkeypatch.setenv("RESEARCH_RAG_HOME", str(tmp_path))
    (tmp_path / "library").mkdir()
    (tmp_path / "library" / "manifest.json").write_text(json.dumps({"entries": []}))
    return load_config()


def put(cfg: Config, rel: str, data: bytes) -> None:
    """Write library/<rel>, creating parent directories."""
    p = cfg.library_dir / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


class FakeEmbedder:
    """Deterministic in-process Embedder for tests."""

    def __init__(self, dims_tag="768", token_count=None, vectors=None):
        self.dims_tag = dims_tag
        self.token_count = token_count
        self.vectors = vectors or {}
        self.inputs: list[str] = []

    def embed(self, text):
        self.inputs.append(text)
        if text in self.vectors:
            vec = np.asarray(self.vectors[text], dtype=np.float32)
        else:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
            vec = np.random.default_rng(seed).standard_normal(768).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        n = self.token_count(text) if self.token_count else estimate_tokens(text)
        return vec, n

    def fingerprint(self):
        return {
            "model": "fake",
            "model_digest": "fake",
            "dims": self.dims_tag,
            "query_prefix": QUERY_PREFIX,
            "doc_prefix": DOC_PREFIX,
        }


class DownEmbedder:
    MESSAGE = "Ollama is not reachable at http://localhost:11434 — start it with: ollama serve"

    def embed(self, text):
        raise EmbedError(self.MESSAGE)

    def fingerprint(self):
        raise EmbedError(self.MESSAGE)


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


def doc_rec(id, type="paper", cite_as=None, sha256="sha", title=None, edition=None, origin=None,
            path=None, status="indexed", error=None, chunker_version="1", scanned=False, n_chunks=0):
    return DocRecord(id=id, sha256=sha256, cite_as=cite_as or id, title=title or id, edition=edition,
                     type=type, path=path or f"/lib/{id}.pdf", origin=origin, status=status, error=error,
                     chunker_version=chunker_version, scanned=scanned, n_chunks=n_chunks)


def chunk(ord, text, heading_path=None, section=None, page_start=None, page_end=None,
          page_label_start=None, page_label_end=None, anchor=None):
    return Chunk(ord=ord, text=text, heading_path=heading_path or [], section=section,
                 page_start=page_start, page_end=page_end, page_label_start=page_label_start,
                 page_label_end=page_label_end, anchor=anchor)


def unit_vec(i) -> np.ndarray:
    """768-dim normalised float32 vector, dominated by component i."""
    v = np.full(768, 0.01, dtype=np.float32)
    v[i % 768] = 1.0
    return v / np.linalg.norm(v)


def chunk_id_at(store: Store, doc_id: str, ord: int) -> int:
    return store._conn.execute("SELECT id FROM chunks WHERE doc_id=? AND ord=?", (doc_id, ord)).fetchone()[0]


# --- hybrid-search fixture ---------------------------------------------------------------

RRF_QUERY = "zzrrfterm"


def near_query(cos: float, j: int) -> np.ndarray:
    """Unit vector with cosine `cos` to unit_vec-free axis 0 (the RRF query vector)."""
    v = np.zeros(768, dtype=np.float32)
    v[0] = cos
    v[j] = (1 - cos**2) ** 0.5
    return v


def middle_chunk_id(store: Store) -> int:
    """Id of the ord-2 chunk of the 5-chunk document 'seq'."""
    return chunk_id_at(store, "seq", 2)


@pytest.fixture
def indexed_store(tmp_path, fake_embedder) -> Store:
    """Small mixed library.

    RRF construction for query RRF_QUERY (query vector = axis 0):
      FTS ranks:    A 1, C 2 (B and fillers do not contain the term)
      vector ranks: B 1, C 2, fillers 3-5, A 6  ->  C scores highest; A cannot tie C.
    """
    from research_rag.embed import format_query

    fake_embedder.vectors[format_query(RRF_QUERY)] = near_query(1.0, 1)
    store = Store(tmp_path / "index.sqlite")

    store.replace_document(
        doc_rec("iso", type="spec-pdf", cite_as="ISO/IEC 14496-12:2022"),
        [(chunk(0, "The tfdt box carries the base media decode time.", ["Boxes", "tfdt"], section="8.8.12",
                page_start=14, page_end=14, page_label_start="12", page_label_end="12"), unit_vec(10), 10),
         (chunk(1, "Sample entries describe codecs.", ["Boxes"], section="8.5", page_start=9,
                page_end=9, page_label_start="7", page_label_end="7"), unit_vec(11), 8)])
    store.replace_document(
        doc_rec("seq", type="paper", cite_as="Seq 2024"),
        [(chunk(i, f"sequence chunk number {i} body", ["Seq"], page_start=i + 1, page_end=i + 1),
          unit_vec(20 + i), 8) for i in range(5)])
    store.replace_document(
        doc_rec("hls", type="spec-html", cite_as="RFC 8216bis-15", path="/lib/hls.html",
                origin="https://example.org/hls/"),
        [(chunk(0, "The EXT-X-PART tag identifies a Partial Segment.", ["Tags"], section="4.4.4.9",
                anchor="part-tag"), unit_vec(30), 10),
         (chunk(1, "A part of the playlist", ["Tags"], section="4.1"), unit_vec(31), 6)])

    rrf = [
        ("A", "zzrrfterm zzrrfterm", near_query(0.30, 2)),
        ("B", "unrelated vector favourite", near_query(0.99, 3)),
        ("C", "zzrrfterm with some extra padding words to lengthen it", near_query(0.98, 4)),
        ("F1", "filler one", near_query(0.97, 5)),
        ("F2", "filler two", near_query(0.96, 6)),
        ("F3", "filler three", near_query(0.95, 7)),
    ]
    store.replace_document(
        doc_rec("rrf", type="paper", cite_as="RRF 2024"),
        [(chunk(i, text, ["RRF"]), vec, 8) for i, (_, text, vec) in enumerate(rrf)])
    return store


def rrf_chunk_id(store: Store, label: str) -> int:
    return chunk_id_at(store, "rrf", ["A", "B", "C", "F1", "F2", "F3"].index(label))

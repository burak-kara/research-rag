import hashlib
import json

import numpy as np
import pytest

from research_rag.chunking import estimate_tokens
from research_rag.config import Config, load_config
from research_rag.chunking import Chunk
from research_rag.embed import DOC_PREFIX, QUERY_PREFIX, EmbedError
from research_rag.store import DocRecord, Store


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

import hashlib
import json

import numpy as np
import pytest

from research_rag.chunking import estimate_tokens
from research_rag.config import Config, load_config
from research_rag.embed import DOC_PREFIX, QUERY_PREFIX, EmbedError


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

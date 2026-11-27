import json

import httpx
import numpy as np
import pytest

from research_rag.embed import (
    DOC_PREFIX,
    QUERY_PREFIX,
    EmbedError,
    OllamaEmbedder,
    format_doc,
    format_query,
    make_embedder,
)


def mock(routes: dict[str, dict]) -> httpx.MockTransport:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = routes.get(request.url.path)
        if body is None:
            return httpx.Response(404, json={"error": "not found"})
        return httpx.Response(200, json=body)

    t = httpx.MockTransport(handler)
    t.requests = requests  # type: ignore[attr-defined]
    return t


def refusing() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    return httpx.MockTransport(handler)


def sent_json(t: httpx.MockTransport) -> dict:
    return json.loads(t.requests[-1].content)  # type: ignore[attr-defined]


def test_embed_normalises_and_returns_token_count(cfg):
    t = mock({"/api/embed": {"embeddings": [[3.0, 4.0] + [0.0] * 766], "prompt_eval_count": 12}})
    vec, n = OllamaEmbedder(cfg, transport=t).embed("x")
    assert n == 12 and vec.dtype == np.float32 and abs(np.linalg.norm(vec) - 1) < 1e-6
    assert sent_json(t) == {"model": "embeddinggemma-2", "input": "x", "dimensions": 768}


def test_format_doc_and_query():
    assert format_doc(["8 A", "8.8 B"], "body") == "title: 8 A › 8.8 B | text: body"
    assert format_doc([], "body") == "title: none | text: body"
    assert format_query("tfdt") == "task: search result | query: tfdt"
    assert QUERY_PREFIX.startswith("task: search result") and DOC_PREFIX.startswith("title:")


def test_connection_error_message(cfg):
    with pytest.raises(EmbedError, match="ollama serve"):
        OllamaEmbedder(cfg, transport=refusing()).embed("x")


def test_missing_model_message(cfg):
    with pytest.raises(EmbedError, match="ollama pull embeddinggemma-2"):
        OllamaEmbedder(cfg, transport=mock({"/api/tags": {"models": []}})).fingerprint()


def test_embed_404_means_model_missing(cfg):
    with pytest.raises(EmbedError, match="ollama pull embeddinggemma-2"):
        OllamaEmbedder(cfg, transport=mock({})).embed("x")


def test_wrong_dims_rejected(cfg):
    t = mock({"/api/embed": {"embeddings": [[1.0] * 512], "prompt_eval_count": 1}})
    with pytest.raises(EmbedError, match="Expected 768-dim vector, got 512"):
        OllamaEmbedder(cfg, transport=t).embed("x")


def test_zero_vector_rejected(cfg):
    t = mock({"/api/embed": {"embeddings": [[0.0] * 768], "prompt_eval_count": 1}})
    with pytest.raises(EmbedError, match="zero"):
        OllamaEmbedder(cfg, transport=t).embed("x")


def test_fingerprint_uses_latest_tag_digest(cfg):
    tags = {"models": [
        {"name": "other:latest", "digest": "zzz"},
        {"name": "embeddinggemma-2:latest", "digest": "eaff2253e2ba0000"},
    ]}
    fp = OllamaEmbedder(cfg, transport=mock({"/api/tags": tags})).fingerprint()
    assert fp == {
        "model": "embeddinggemma-2",
        "model_digest": "eaff2253e2ba0000",
        "dims": "768",
        "query_prefix": QUERY_PREFIX,
        "doc_prefix": DOC_PREFIX,
    }


def test_make_embedder_returns_ollama(cfg):
    assert isinstance(make_embedder(cfg), OllamaEmbedder)

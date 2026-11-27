"""Ollama embedding client. Light on purpose: httpx and numpy only."""

from __future__ import annotations

from typing import Protocol

import httpx
import numpy as np

from research_rag.config import Config

QUERY_PREFIX = "task: search result | query: {query}"
DOC_PREFIX = "title: {title} | text: {text}"

TIMEOUT_SECONDS = 120.0  # the first call loads the model


class EmbedError(RuntimeError):
    pass


class Embedder(Protocol):
    def embed(self, text: str) -> tuple[np.ndarray, int]: ...

    def fingerprint(self) -> dict[str, str]: ...


def format_doc(heading_path: list[str], text: str) -> str:
    return DOC_PREFIX.format(title=" › ".join(heading_path) or "none", text=text)


def format_query(q: str) -> str:
    return QUERY_PREFIX.format(query=q)


class OllamaEmbedder:
    def __init__(self, cfg: Config, transport: httpx.BaseTransport | None = None):
        self._cfg = cfg
        self._client = httpx.Client(
            base_url=cfg.ollama_url, transport=transport, timeout=TIMEOUT_SECONDS
        )

    def _missing_model(self) -> EmbedError:
        return EmbedError(
            f"Model {self._cfg.model} not found in Ollama — run: ollama pull {self._cfg.model}"
        )

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            resp = self._client.request(method, path, **kwargs)
        except httpx.ConnectError as exc:
            raise EmbedError(
                f"Ollama is not reachable at {self._cfg.ollama_url} — start it with: ollama serve"
            ) from exc
        except httpx.TimeoutException as exc:
            raise EmbedError(f"Ollama timed out at {self._cfg.ollama_url}") from exc
        if resp.status_code == 404:
            raise self._missing_model()
        if resp.is_error:
            raise EmbedError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:200]}")
        return resp.json()

    def embed(self, text: str) -> tuple[np.ndarray, int]:
        data = self._request(
            "POST",
            "/api/embed",
            json={"model": self._cfg.model, "input": text, "dimensions": self._cfg.dims},
        )
        vec = np.asarray(data["embeddings"][0], dtype=np.float32)
        if vec.shape != (self._cfg.dims,):
            raise EmbedError(f"Expected {self._cfg.dims}-dim vector, got {vec.size}")
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            raise EmbedError("Ollama returned a zero vector")
        return vec / norm, int(data["prompt_eval_count"])

    def fingerprint(self) -> dict[str, str]:
        names = {self._cfg.model, f"{self._cfg.model}:latest"}
        for entry in self._request("GET", "/api/tags").get("models", []):
            if entry.get("name") in names:
                return {
                    "model": self._cfg.model,
                    "model_digest": entry["digest"],
                    "dims": str(self._cfg.dims),
                    "query_prefix": QUERY_PREFIX,
                    "doc_prefix": DOC_PREFIX,
                }
        raise self._missing_model()


def make_embedder(cfg: Config) -> Embedder:
    return OllamaEmbedder(cfg)

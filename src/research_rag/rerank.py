"""Optional cross-encoder reranking of the fused candidates (off by default; RESEARCH_RAG_RERANK=1 turns it on).

The model loads on the first reranked query, so a process with reranking off never imports torch.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Protocol

# 15 pairs of 512 tokens keep the added p50 near 1.5 s on an M1 Pro; 30 x 1,024 took 5.6 s.
RERANK_N = 15  # fused candidates the reranker reorders
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"  # must be a sequence-classification cross-encoder
MAX_LENGTH = 512  # query + chunk tokens; longer chunks lose their tail
BATCH = 8
_ON = {"1", "true", "yes", "on"}


class RerankError(RuntimeError):
    """The reranker could not load or score; search falls back to the fused order."""


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


def rerank_order(scores: list[float]) -> list[int]:
    """Candidate indexes, best score first; ties keep the fused order."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


class CrossEncoderReranker:
    """A Hugging Face sequence-classification cross-encoder, on MPS when available, else CPU."""

    def __init__(self, name: str = DEFAULT_RERANK_MODEL, max_length: int = MAX_LENGTH):
        self.name = name
        self.max_length = max_length
        self._model = None
        self._tokenizer = None
        self._device = "cpu"

    def _load(self) -> None:
        try:
            import torch
            from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

            archs = AutoConfig.from_pretrained(self.name).architectures or []
            if not any(a.endswith("ForSequenceClassification") for a in archs):
                # Any other model would load with a random classification head and score noise.
                raise ValueError(f"not a sequence-classification cross-encoder ({', '.join(archs) or 'no architecture'})")
            self._device = "mps" if torch.backends.mps.is_available() else "cpu"
            self._tokenizer = AutoTokenizer.from_pretrained(self.name)
            model = AutoModelForSequenceClassification.from_pretrained(self.name).to(self._device).eval()
            self._model = model.half() if self._device == "mps" else model  # fp16 is slow or unsupported on CPU
        except Exception as exc:  # missing package, no network for the first download, bad model name
            raise RerankError(f"reranker {self.name} failed to load: {type(exc).__name__}: {exc}") from exc

    def score(self, query: str, texts: list[str]) -> list[float]:
        if self._model is None:
            self._load()
        import torch

        out: list[float] = []
        try:
            with torch.inference_mode():
                for i in range(0, len(texts), BATCH):
                    batch = texts[i:i + BATCH]
                    enc = self._tokenizer([query] * len(batch), batch, padding=True, truncation="only_second",
                                          max_length=self.max_length, return_tensors="pt").to(self._device)
                    out.extend(self._model(**enc).logits.view(-1).float().cpu().tolist())
        except Exception as exc:
            raise RerankError(f"reranker {self.name} failed: {type(exc).__name__}: {exc}") from exc
        return out


def make_reranker(env: Mapping[str, str] = os.environ, *, force: bool = False) -> Reranker | None:
    """The reranker RESEARCH_RAG_RERANK (or `force`) asks for, or None. Nothing is loaded here."""
    if not force and env.get("RESEARCH_RAG_RERANK", "").strip().lower() not in _ON:
        return None
    return CrossEncoderReranker(env.get("RESEARCH_RAG_RERANK_MODEL") or DEFAULT_RERANK_MODEL)

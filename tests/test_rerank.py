import subprocess
import sys

from conftest import RRF_QUERY

from research_rag import server
from research_rag.rerank import DEFAULT_RERANK_MODEL, CrossEncoderReranker, RerankError, make_reranker, rerank_order
from research_rag.search import Searcher


class FakeReranker:
    name = "fake"

    def __init__(self, scorer):
        self.scorer = scorer
        self.calls = []

    def score(self, query, texts):
        self.calls.append((query, list(texts)))
        return [self.scorer(t) for t in texts]


class BrokenReranker:
    name = "broken"

    def score(self, query, texts):
        raise RerankError("reranker broken failed to load: OSError: offline")


def test_rerank_order_ties_keep_fused_order():
    assert rerank_order([0.1, 0.9, 0.9, 0.5]) == [1, 2, 3, 0]


def test_order_follows_the_reranker(indexed_store, fake_embedder):
    plain = Searcher(indexed_store, fake_embedder).search(RRF_QUERY, k=3)
    last = plain[-1].text
    rr = FakeReranker(lambda t: 1.0 if t == last else 0.0)
    hits = Searcher(indexed_store, fake_embedder, rr).search(RRF_QUERY, k=3)
    assert hits[0].text == last and hits[0].rerank_score == 1.0
    assert [h.text for h in hits[1:]] == [h.text for h in plain[:2]]  # ties keep the fused order
    assert hits[0].score == plain[-1].score  # score stays the RRF score
    assert len(rr.calls[0][1]) >= 3  # the reranker sees more candidates than k


def test_filters_apply_before_reranking(indexed_store, fake_embedder):
    rr = FakeReranker(lambda t: len(t))
    hits = Searcher(indexed_store, fake_embedder, rr).search(RRF_QUERY, k=8, doc_ids=["iso"])
    assert hits and {h.doc_id for h in hits} == {"iso"}


def test_failed_reranker_falls_back_and_reports(indexed_store, fake_embedder):
    plain = Searcher(indexed_store, fake_embedder).search(RRF_QUERY, k=3)
    s = Searcher(indexed_store, fake_embedder, BrokenReranker())
    hits = s.search(RRF_QUERY, k=3)
    assert [h.chunk_id for h in hits] == [h.chunk_id for h in plain]
    assert all(h.rerank_score is None for h in hits)
    out = server.tool_search(s, RRF_QUERY, 3)
    assert "Reranking is off" in out["note"] and "offline" in out["note"] and out["results"]


def test_make_reranker_reads_the_environment():
    assert make_reranker({}) is None and make_reranker({"RESEARCH_RAG_RERANK": "0"}) is None
    r = make_reranker({"RESEARCH_RAG_RERANK": "1"})
    assert isinstance(r, CrossEncoderReranker) and r.name == "BAAI/bge-reranker-v2-m3"
    assert make_reranker({"RESEARCH_RAG_RERANK": "on", "RESEARCH_RAG_RERANK_MODEL": "Qwen/x"}).name == "Qwen/x"


def test_bad_model_name_is_a_rerank_error(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    r = CrossEncoderReranker("research-rag-test/no-such-model")
    try:
        r.score("q", ["t"])
    except RerankError as exc:
        assert "no-such-model" in str(exc)
    else:
        raise AssertionError("expected RerankError")


def test_non_cross_encoder_model_is_a_rerank_error(tmp_path):
    # A causal LM (e.g. Qwen3-Reranker) would load with a random classification head and score noise.
    (tmp_path / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}')
    r = CrossEncoderReranker(str(tmp_path))
    try:
        r.score("q", ["t"])
    except RerankError as exc:
        assert "Qwen3ForCausalLM" in str(exc) and "sequence-classification" in str(exc)
    else:
        raise AssertionError("expected RerankError")


def test_reranking_off_never_imports_torch(tmp_path):
    code = (
        "import sys\n"
        "from research_rag.config import Config\n"
        "from research_rag.server import build_server\n"
        f"build_server(Config(home=__import__('pathlib').Path({str(tmp_path)!r}), ollama_url='http://x', model='m'))\n"
        "assert 'torch' not in sys.modules, 'torch imported'\n"
    )
    env = {"PATH": "/usr/bin:/bin", "RESEARCH_RAG_RERANK": "0"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr


def test_make_reranker_force_ignores_the_switch_but_keeps_the_model():
    assert make_reranker({}, force=True).name == DEFAULT_RERANK_MODEL
    assert make_reranker({"RESEARCH_RAG_RERANK": "0", "RESEARCH_RAG_RERANK_MODEL": "Qwen/x"}, force=True).name == "Qwen/x"

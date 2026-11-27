from types import SimpleNamespace

import pytest

from research_rag import cli
from research_rag.evaluate import Question, load_questions, run_eval
from conftest import DownEmbedder, FakeEmbedder


def hit(doc_id, section):
    return SimpleNamespace(doc_id=doc_id, section=section)


class StubSearcher:
    def __init__(self, results):
        self.results = results
        self.k = None

    def search(self, q, k=8):
        self.k = k
        return self.results.get(q, [])


def test_section_prefix_counts_as_hit():
    r = run_eval(StubSearcher({"q1": [hit("iso", "8.8.12")]}), [Question("q1", "iso", "8.8", "seed")])
    assert r.section_recall == 1.0 and r.doc_recall == 1.0


def test_wrong_doc_is_miss():
    r = run_eval(StubSearcher({"q1": [hit("other", "8.8")]}), [Question("q1", "iso", "8.8", "seed")])
    assert r.doc_recall == 0.0 and r.misses == [("q1", ["other"])]


def test_null_section_only_counts_for_doc():
    r = run_eval(StubSearcher({"q": [hit("p", None)]}), [Question("q", "p", None, "user")])
    assert r.doc_recall == 1.0 and r.section_recall == 1.0


def test_section_prefix_requires_dot_boundary():
    r = run_eval(StubSearcher({"q": [hit("iso", "8.80")]}), [Question("q", "iso", "8.8", "seed")])
    assert r.doc_recall == 1.0 and r.section_recall == 0.0
    assert r.misses == [("q", ["iso"])]


def test_section_hit_must_be_in_expected_doc():
    r = run_eval(StubSearcher({"q": [hit("other", "8.8"), hit("iso", "1")]}),
                 [Question("q", "iso", "8.8", "seed")])
    assert r.doc_recall == 1.0 and r.section_recall == 0.0


def test_mixed_denominators_and_k():
    s = StubSearcher({"a": [hit("d", "1")], "b": [hit("d", None)], "c": []})
    qs = [Question("a", "d", "1", "seed"), Question("b", "d", None, "user"), Question("c", "d", "2", "seed")]
    r = run_eval(s, qs, k=3)
    assert r.n == 3 and s.k == 3
    assert r.doc_recall == pytest.approx(2 / 3) and r.section_recall == 0.5
    assert r.misses == [("c", [])]


def test_load_questions(tmp_path):
    p = tmp_path / "q.yaml"
    p.write_text("questions:\n  - {q: x, doc_id: d, section: '1.2', source: seed}\n"
                 "  - {q: y, doc_id: e, section: null, source: user}\n")
    assert load_questions(p) == [Question("x", "d", "1.2", "seed"), Question("y", "e", None, "user")]


def test_load_questions_empty(tmp_path):
    p = tmp_path / "q.yaml"
    p.write_text("questions: []\n")
    assert load_questions(p) == []


def _write_questions(cfg, body):
    d = cfg.home / "eval"
    d.mkdir()
    (d / "questions.yaml").write_text(body)


def test_cli_eval_empty_skips_ollama(cfg, monkeypatch, capsys):
    _write_questions(cfg, "questions: []\n")
    monkeypatch.setattr(cli, "make_embedder", lambda c: pytest.fail("embedder must not be built"))
    assert cli.main(["eval"]) == 0
    assert "no questions in eval/questions.yaml" in capsys.readouterr().out


def test_cli_eval_ollama_down(cfg, monkeypatch, capsys):
    _write_questions(cfg, "questions:\n  - {q: x, doc_id: d, section: null, source: user}\n")
    monkeypatch.setattr(cli, "make_embedder", lambda c: DownEmbedder())
    assert cli.main(["eval"]) == 1
    assert "ollama serve" in capsys.readouterr().err


def test_cli_eval_pass_and_fail_exit_codes(cfg, monkeypatch, capsys):
    from conftest import chunk, doc_rec
    from research_rag.store import Store

    store = Store(cfg.index_path)
    store.replace_document(doc_rec("d"), [(chunk(0, "alpha beta gamma", ["H"], section="1.2"),
                                           FakeEmbedder().embed("x")[0], 5)])
    store.close()
    monkeypatch.setattr(cli, "make_embedder", lambda c: FakeEmbedder())

    _write_questions(cfg, "questions:\n  - {q: alpha, doc_id: d, section: '1', source: seed}\n")
    assert cli.main(["eval"]) == 0
    out = capsys.readouterr().out
    assert "doc recall" in out and "section recall" in out

    (cfg.home / "eval" / "questions.yaml").write_text(
        "questions:\n  - {q: alpha, doc_id: nope, section: '1', source: seed}\n")
    assert cli.main(["eval", "--k", "2"]) == 4
    assert "alpha" in capsys.readouterr().out

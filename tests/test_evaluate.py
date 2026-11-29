import re
from types import SimpleNamespace

import pytest

from research_rag import cli
from research_rag.evaluate import Place, Question, load_questions, run_eval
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
    r = run_eval(StubSearcher({"q1": [hit("iso", "8.8.12")]}), [Question.single("q1", "iso", "8.8", "seed")])
    assert r.section_recall == 1.0 and r.doc_recall == 1.0


def test_wrong_doc_is_miss():
    r = run_eval(StubSearcher({"q1": [hit("other", "8.8")]}), [Question.single("q1", "iso", "8.8", "seed")])
    assert r.doc_recall == 0.0 and r.misses == [("q1", ["other"])]


def test_null_section_only_counts_for_doc():
    r = run_eval(StubSearcher({"q": [hit("p", None)]}), [Question.single("q", "p", None, "user")])
    assert r.doc_recall == 1.0 and r.section_recall == 1.0


def test_section_prefix_requires_dot_boundary():
    r = run_eval(StubSearcher({"q": [hit("iso", "8.80")]}), [Question.single("q", "iso", "8.8", "seed")])
    assert r.doc_recall == 1.0 and r.section_recall == 0.0
    assert r.misses == [("q", ["iso"])]


def test_section_hit_must_be_in_expected_doc():
    r = run_eval(StubSearcher({"q": [hit("other", "8.8"), hit("iso", "1")]}),
                 [Question.single("q", "iso", "8.8", "seed")])
    assert r.doc_recall == 1.0 and r.section_recall == 0.0


def test_mixed_denominators_and_k():
    s = StubSearcher({"a": [hit("d", "1")], "b": [hit("d", None)], "c": []})
    qs = [Question.single("a", "d", "1", "seed"), Question.single("b", "d", None, "user"), Question.single("c", "d", "2", "seed")]
    r = run_eval(s, qs, k=3)
    assert r.n == 3 and s.k == 3
    assert r.doc_recall == pytest.approx(2 / 3) and r.section_recall == 0.5
    assert r.misses == [("c", [])]


def test_load_questions(tmp_path):
    p = tmp_path / "q.yaml"
    p.write_text("questions:\n  - {q: x, doc_id: d, section: '1.2', source: seed}\n"
                 "  - {q: y, doc_id: e, section: null, source: user}\n")
    assert load_questions(p) == [Question.single("x", "d", "1.2", "seed"), Question.single("y", "e", None, "user")]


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


@pytest.mark.parametrize("body, needle", [
    ("questions:\n  - {doc_id: d, section: null, source: seed}\n", "question 1: missing field 'q'"),
    ("questions:\n  - {q: x, section: null, source: seed}\n", "question 1: missing field 'doc_id'"),
    ("questions:\n  - {q: x, doc_id: d, section: null}\n", "question 1: missing field 'source'"),
    ("questions:\n  - {q: x, doc_id: d, section: null, source: bot}\n", "question 1: source must be"),
    ("questions:\n  - {q: x, doc_id: 5, section: null, source: seed}\n", "question 1: doc_id must be a string"),
    ("questions:\n  - {q: a, doc_id: d, section: null, source: seed}\n  - {q: x, doc_id: d, section: 8.1, source: seed}\n",
     'question 2: section must be a quoted string (e.g. "8.10"), got 8.1'),
    ("- just a list\n", "top level must be a mapping"),
    ("questions: nope\n", "'questions' must be a list"),
    ("questions:\n  - plain string\n", "question 1: must be a mapping"),
])
def test_load_questions_rejects_malformed(tmp_path, body, needle):
    from research_rag.evaluate import QuestionsError

    p = tmp_path / "q.yaml"
    p.write_text(body)
    with pytest.raises(QuestionsError, match=needle.replace("(", r"\(").replace(")", r"\)")):
        load_questions(p)


def test_int_section_is_coerced(tmp_path):
    p = tmp_path / "q.yaml"
    p.write_text("questions:\n  - {q: x, doc_id: d, section: 4, source: seed}\n")
    assert load_questions(p)[0].expected == ((Place("d", "4"),),)


@pytest.mark.parametrize("body", ["questions: [unclosed\n", None])
def test_cli_eval_bad_file_exits_2(cfg, capsys, body):
    if body is not None:
        _write_questions(cfg, body)
    assert cli.main(["eval"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and len(err.strip().splitlines()) == 1


def test_cli_eval_bad_entry_exits_2(cfg, capsys):
    _write_questions(cfg, "questions:\n  - {q: x, section: null, source: seed}\n")
    assert cli.main(["eval"]) == 2
    assert "missing field 'doc_id'" in capsys.readouterr().err


def test_cli_eval_reports_embedding_config_mismatch(cfg, monkeypatch, capsys):
    from conftest import chunk, doc_rec
    from research_rag.store import Store

    store = Store(cfg.index_path)
    store.replace_document(doc_rec("d"), [(chunk(0, "alpha"), FakeEmbedder().embed("x")[0], 5)])
    store.set_meta({**FakeEmbedder().fingerprint(), "model_digest": "stale"})
    store.close()
    monkeypatch.setattr(cli, "make_embedder", lambda c: FakeEmbedder())
    _write_questions(cfg, "questions:\n  - {q: alpha, doc_id: d, section: null, source: seed}\n")
    assert cli.main(["eval"]) == 1
    err = capsys.readouterr().err
    assert err.strip() == "Index built with a different embedding config (model_digest: stale ≠ fake) — run: research-rag index"


def test_section_match_uses_every_covered_section():
    from types import SimpleNamespace
    from research_rag.evaluate import Question, run_eval
    hit = SimpleNamespace(doc_id="rfc9221", section="5.3", sections=["5.3", "5.4"])
    s = SimpleNamespace(search=lambda q, k: [hit])
    r = run_eval(s, [Question.single("q", "rfc9221", "5.4", "seed")], k=3)
    assert r.section_recall == 1.0


def test_mrr_and_recall_at_n_from_known_ranks():
    s = StubSearcher({
        "a": [hit("d", "1")],                                   # rank 1
        "b": [hit("x", None), hit("x", None), hit("d", None)],  # rank 3
        "c": [hit("d", "9"), hit("d", "2.1")],                  # rank 2: section 2 is covered by 2.1
        "e": [hit("x", None)],                                  # no answer
    })
    qs = [Question.single("a", "d", "1", "seed"), Question.single("b", "d", None, "seed"),
          Question.single("c", "d", "2", "seed"), Question.single("e", "d", None, "seed")]
    r = run_eval(s, qs)
    assert r.ranks == [1, 3, 2, None]
    assert r.mrr == pytest.approx((1 + 1 / 3 + 1 / 2) / 4)
    assert (r.recall_at(1), r.recall_at(3)) == (0.25, 0.75)
    assert len(r.latencies_s) == 4 and r.latency(0.5) >= 0


def test_latency_quantiles():
    from research_rag.evaluate import EvalResult
    r = EvalResult(n=0, doc_recall=1, section_recall=1, misses=[], latencies_s=[0.1, 0.2, 0.3, 0.4, 1.0])
    assert r.latency(0.5) == pytest.approx(0.3)
    assert EvalResult(n=0, doc_recall=1, section_recall=1, misses=[]).mrr == 0.0


def test_cli_eval_questions_path_is_read_from_research_rag_home(cfg, monkeypatch, capsys, tmp_path):
    (cfg.home / "eval").mkdir(exist_ok=True)
    (cfg.home / "eval" / "extra.yaml").write_text("questions: []\n")
    monkeypatch.chdir(tmp_path.parent)  # the current directory must not matter
    assert cli.main(["eval", "--questions", "eval/extra.yaml"]) == 0
    assert "no questions in eval/extra.yaml" in capsys.readouterr().out


def test_load_expected_groups(tmp_path):
    p = tmp_path / "q.yaml"
    p.write_text("questions:\n  - q: x\n    expected:\n"
                 "      - [{doc_id: a, section: '7'}]\n"
                 "      - [{doc_id: b-05}, {doc_id: b-03, section: 3}]\n    source: seed\n")
    assert load_questions(p) == [Question("x", ((Place("a", "7"),), (Place("b-05"), Place("b-03", "3"))), "seed")]


@pytest.mark.parametrize("body, needle", [
    ("{q: x, doc_id: d, expected: [[{doc_id: d}]], source: seed}", "question 1: give doc_id or expected, not both"),
    ("{q: x, section: '1', expected: [[{doc_id: d}]], source: seed}", "question 1: section goes inside expected"),
    ("{q: x, expected: [], source: seed}", "question 1: expected must be a non-empty list of groups"),
    ("{q: x, expected: [[]], source: seed}", "question 1: expected group 1 must be a non-empty list"),
    ("{q: x, expected: [[{section: '1'}]], source: seed}",
     "question 1: expected group 1 place 1: missing field 'doc_id'"),
    ("{q: x, expected: [[{doc_id: d, section: 8.1}]], source: seed}",
     "question 1: expected group 1 place 1: section must be a quoted string"),
])
def test_load_expected_rejects_malformed(tmp_path, body, needle):
    from research_rag.evaluate import QuestionsError

    p = tmp_path / "q.yaml"
    p.write_text(f"questions:\n  - {body}\n")
    with pytest.raises(QuestionsError, match=re.escape(needle)):
        load_questions(p)


STEER = Question("s", ((Place("hls", "7"),), (Place("cs-05"), Place("cs-03"))), "seed")


def test_any_place_in_a_group_satisfies_it():
    r = run_eval(StubSearcher({"s": [hit("cs-03", "3"), hit("hls", "7.1")]}), [STEER])
    assert r.groups == [(2, 2)] and r.complete == 1.0 and r.ranks == [1] and r.section_recall == 1.0


def test_missing_group_fails_section_and_doc_recall_but_keeps_rank():
    r = run_eval(StubSearcher({"s": [hit("x", None), hit("hls", "7")]}), [STEER])
    assert r.ranks == [2] and r.groups == [(1, 2)] and r.group_recall == 0.5 and r.complete == 0.0
    assert r.doc_recall == 0.0 and r.section_recall == 0.0
    assert r.missing == {"s": ["cs-05 | cs-03"]}


def test_distinct_docs_counts_top_k():
    r = run_eval(StubSearcher({"q": [hit("a", None), hit("a", None), hit("b", None)]}),
                 [Question.single("q", "a", None, "seed")])
    assert r.distinct_docs == [2] and r.groups == []  # single-group questions are not in groups
    assert r.mean_distinct_docs == 2.0


def test_cli_eval_prints_multi_source_lines(cfg, monkeypatch, capsys):
    from conftest import chunk, doc_rec
    from research_rag.store import Store

    store = Store(cfg.index_path)
    store.replace_document(doc_rec("d"), [(chunk(0, "alpha beta", ["H"], section="1"), FakeEmbedder().embed("x")[0], 5)])
    store.close()
    monkeypatch.setattr(cli, "make_embedder", lambda c: FakeEmbedder())
    _write_questions(cfg, "questions:\n  - q: alpha\n    expected:\n      - [{doc_id: d, section: '1'}]\n"
                          "      - [{doc_id: e}]\n    source: seed\n")
    assert cli.main(["eval"]) == 4
    out = capsys.readouterr().out
    assert "distinct docs@8: 1.0 (mean)" in out
    assert "multi-source: 1 questions, group recall@8 0.500, complete@8 0.000" in out
    assert "  missing: e" in out

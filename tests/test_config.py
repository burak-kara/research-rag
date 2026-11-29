import os
from pathlib import Path
from unittest import mock

import pytest

from research_rag import cli, server
from research_rag.config import ConfigError, load_config, load_env_file


def test_relative_research_rag_home_is_rejected(monkeypatch):
    monkeypatch.setenv("RESEARCH_RAG_HOME", "relative/home")
    with pytest.raises(ConfigError, match="RESEARCH_RAG_HOME must be an absolute path: relative/home"):
        load_config()


def test_research_rag_home_expands_user(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("RESEARCH_RAG_HOME", "~/research-rag")
    assert load_config().home == (tmp_path / "research-rag").resolve()


def test_cli_relative_research_rag_home_is_one_line_exit_2(monkeypatch, capsys):
    monkeypatch.setenv("RESEARCH_RAG_HOME", "relative/home")
    assert cli.main(["status"]) == 2
    out = capsys.readouterr()
    assert out.out == "" and out.err == "error: RESEARCH_RAG_HOME must be an absolute path: relative/home\n"


def test_server_relative_research_rag_home_is_one_line_on_stderr(monkeypatch, capsys):
    monkeypatch.setenv("RESEARCH_RAG_HOME", "relative/home")
    with pytest.raises(SystemExit) as exc:
        server.main()
    out = capsys.readouterr()
    assert exc.value.code == 2
    assert out.out == "" and out.err == "error: RESEARCH_RAG_HOME must be an absolute path: relative/home\n"
    assert not Path("relative").exists()


# --- $RESEARCH_RAG_HOME/.env ------------------------------------------------------------------------------

@pytest.fixture
def env_home(tmp_path, monkeypatch):
    """A research-rag home with an empty library; os.environ is restored in full afterwards.

    load_env_file writes os.environ directly, which monkeypatch does not track.
    """
    (tmp_path / "library").mkdir()
    (tmp_path / "library" / "manifest.json").write_text('{"entries": []}')
    with mock.patch.dict(os.environ):
        monkeypatch.setenv("RESEARCH_RAG_HOME", str(tmp_path))
        for key in ("RESEARCH_RAG_TEST_A", "RESEARCH_RAG_TEST_B", "RESEARCH_RAG_OLLAMA_URL", "RESEARCH_RAG_OPENALEX_KEY",
                    "RESEARCH_RAG_CROSSREF_MAILTO", "RESEARCH_RAG_RERANK", "RESEARCH_RAG_RERANK_MODEL"):
            os.environ.pop(key, None)
        yield tmp_path


def test_env_file_sets_unset_variables(env_home):
    (env_home / ".env").write_text('RESEARCH_RAG_TEST_A=from-file\nexport RESEARCH_RAG_TEST_B="quoted value"  # note\n')
    load_env_file()
    assert os.environ["RESEARCH_RAG_TEST_A"] == "from-file"
    assert os.environ["RESEARCH_RAG_TEST_B"] == "quoted value"


def test_real_environment_beats_env_file(env_home):
    os.environ["RESEARCH_RAG_TEST_A"] = "from-shell"
    (env_home / ".env").write_text("RESEARCH_RAG_TEST_A=from-file\n")
    load_env_file()
    assert os.environ["RESEARCH_RAG_TEST_A"] == "from-shell"


def test_blank_value_in_env_file_leaves_variable_unset(env_home):
    (env_home / ".env").write_text("RESEARCH_RAG_OLLAMA_URL=\nRESEARCH_RAG_TEST_A\n")
    load_env_file()
    assert "RESEARCH_RAG_OLLAMA_URL" not in os.environ and "RESEARCH_RAG_TEST_A" not in os.environ
    assert load_config().ollama_url == "http://localhost:11434"


def test_missing_env_file_is_fine(env_home):
    load_env_file()
    assert "RESEARCH_RAG_TEST_A" not in os.environ


def test_research_rag_home_in_env_file_is_ignored_with_a_warning(env_home, capsys, tmp_path_factory):
    other = tmp_path_factory.mktemp("other")
    (env_home / ".env").write_text(f"RESEARCH_RAG_HOME={other}\n")
    load_env_file()
    assert os.environ["RESEARCH_RAG_HOME"] == str(env_home)
    assert "RESEARCH_RAG_HOME is ignored" in capsys.readouterr().err


def test_env_file_is_read_from_research_rag_home_not_cwd(env_home, monkeypatch, tmp_path_factory):
    cwd = tmp_path_factory.mktemp("cwd")
    (cwd / ".env").write_text("RESEARCH_RAG_TEST_A=from-cwd\n")
    monkeypatch.chdir(cwd)
    load_env_file()
    assert "RESEARCH_RAG_TEST_A" not in os.environ


def test_unreadable_env_file_is_a_config_error(env_home):
    (env_home / ".env").write_bytes(b"RESEARCH_RAG_TEST_A=\xff\xfe\n")
    with pytest.raises(ConfigError, match=r"cannot read .*\.env"):
        load_env_file()


@pytest.mark.real_env_file
def test_cli_loads_env_file_before_dispatch(env_home):
    (env_home / ".env").write_text("RESEARCH_RAG_TEST_A=from-file\n")
    cli.main(["status"])
    assert os.environ["RESEARCH_RAG_TEST_A"] == "from-file"


@pytest.mark.real_env_file
def test_server_loads_env_file_before_building(env_home, monkeypatch):
    (env_home / ".env").write_text("RESEARCH_RAG_TEST_A=from-file\n")
    seen = {}

    def fake_build_server(cfg):
        seen["a"] = os.environ.get("RESEARCH_RAG_TEST_A")
        return mock.Mock()

    monkeypatch.setattr(server, "build_server", fake_build_server)
    server.main()
    assert seen["a"] == "from-file"


def test_env_file_reaches_every_consumer(env_home):
    """The variables .env.example documents arrive where they are used, not just in os.environ."""
    from research_rag.fetch import Resolver
    from research_rag.meta import Registry
    from research_rag.rerank import make_reranker

    (env_home / ".env").write_text("RESEARCH_RAG_OPENALEX_KEY=k\nRESEARCH_RAG_CROSSREF_MAILTO=me@example.org\n"
                                   "RESEARCH_RAG_RERANK=1\nRESEARCH_RAG_RERANK_MODEL=some/model\n")
    load_env_file()
    resolver, registry = Resolver(), Registry()
    try:
        assert resolver._openalex_headers == {"Authorization": "Bearer k"}
        assert registry._client.headers["User-Agent"] == "research-rag/0.1 (mailto:me@example.org)"
    finally:
        resolver.close()
        registry.close()
    reranker = make_reranker()  # loads nothing until the first query
    assert reranker is not None and reranker.name == "some/model"

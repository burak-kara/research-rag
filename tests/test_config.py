from pathlib import Path

import pytest

from research_rag import cli, server
from research_rag.config import ConfigError, load_config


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

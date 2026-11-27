import json

import pytest

from research_rag.config import Config, load_config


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

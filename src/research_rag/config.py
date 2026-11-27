from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "embeddinggemma-2"


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Config:
    home: Path
    ollama_url: str
    model: str
    dims: int = 768
    target_tokens: int = 500
    cap_tokens: int = 1024

    @property
    def library_dir(self) -> Path:
        return self.home / "library"

    @property
    def index_path(self) -> Path:
        return self.home / "index" / "research-rag.sqlite"


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        pyproject = parent / "pyproject.toml"
        if pyproject.is_file():
            try:
                name = tomllib.loads(pyproject.read_text()).get("project", {}).get("name")
            except tomllib.TOMLDecodeError:
                continue
            if name == "research-rag":
                return parent
    raise RuntimeError("RESEARCH_RAG_HOME is not set and the research-rag repo root was not found")


def _home_from_env(value: str) -> Path:
    home = Path(value).expanduser()
    if not home.is_absolute():  # never resolve from the current directory
        raise ConfigError(f"RESEARCH_RAG_HOME must be an absolute path: {value}")
    return home.resolve()


def load_config() -> Config:
    home = os.environ.get("RESEARCH_RAG_HOME")
    return Config(
        home=_home_from_env(home) if home else _repo_root(),
        ollama_url=os.environ.get("RESEARCH_RAG_OLLAMA_URL", DEFAULT_OLLAMA_URL),
        model=os.environ.get("RESEARCH_RAG_MODEL", DEFAULT_MODEL),
    )

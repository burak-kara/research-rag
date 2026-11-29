from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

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


def _resolve_home() -> Path:
    home = os.environ.get("RESEARCH_RAG_HOME")
    return _home_from_env(home) if home else _repo_root()


def load_env_file() -> None:
    """Copy <home>/.env into os.environ. Variables already set win; blank values are skipped.

    Only the entry points call this, once, before anything reads the environment.
    """
    path = _resolve_home() / ".env"  # never a search from the current directory
    if not path.is_file():
        return
    try:
        values = dotenv_values(path)
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    for key, value in values.items():
        if key == "RESEARCH_RAG_HOME":  # the file is found through RESEARCH_RAG_HOME, so it cannot move itself
            print(f"warning: {path}: RESEARCH_RAG_HOME is ignored here; set it in the environment", file=sys.stderr)
        elif value:
            os.environ.setdefault(key, value)


def load_config() -> Config:
    return Config(
        home=_resolve_home(),
        ollama_url=os.environ.get("RESEARCH_RAG_OLLAMA_URL", DEFAULT_OLLAMA_URL),
        model=os.environ.get("RESEARCH_RAG_MODEL", DEFAULT_MODEL),
    )

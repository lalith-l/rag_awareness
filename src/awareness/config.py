"""Repo paths and the pins file. No other module hardcodes a version or a port."""

from __future__ import annotations

import os
from pathlib import Path

PINS_NAME = "config/pins.env"


def repo_root() -> Path:
    env = os.environ.get("AWARENESS_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / PINS_NAME).exists():
            return candidate
    raise RuntimeError("Cannot find config/pins.env. Set AWARENESS_ROOT.")


def load_pins(root: Path | None = None) -> dict[str, str]:
    path = (root or repo_root()) / PINS_NAME
    pins: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        pins[key.strip()] = value.strip()
    return pins


class Settings:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or repo_root()
        self.pins = load_pins(self.root)

    def _int(self, key: str) -> int:
        return int(self.pins[key])

    @property
    def database(self) -> str:
        return os.environ.get("AWARENESS_DB", self.pins["POSTGRES_DB"])

    @property
    def qdrant_url(self) -> str:
        port = self.pins["QDRANT_HTTP_PORT"]
        return os.environ.get("AWARENESS_QDRANT_URL", f"http://127.0.0.1:{port}")

    @property
    def collection(self) -> str:
        return self.pins["QDRANT_COLLECTION"]

    @property
    def embedding_model(self) -> str:
        return self.pins["EMBEDDING_MODEL"]

    @property
    def embedding_dim(self) -> int:
        return self._int("EMBEDDING_DIM")

    @property
    def chunk_tokens(self) -> int:
        return self._int("CHUNK_TOKENS")

    @property
    def chunk_overlap(self) -> int:
        return self._int("CHUNK_OVERLAP")

    @property
    def question_seed(self) -> int:
        return self._int("QUESTION_SEED")

    @property
    def question_count(self) -> int:
        return self._int("QUESTION_COUNT")

    @property
    def top_k(self) -> int:
        return self._int("TOP_K")

    @property
    def answer_k(self) -> int:
        return self._int("ANSWER_K")

    @property
    def handbook_sha(self) -> str:
        return self.pins["HANDBOOK_SHA"]

    @property
    def handbook_dir(self) -> Path:
        return self.root / "data" / "handbook"

    @property
    def handbook_md(self) -> Path:
        return self.handbook_dir / "content" / "handbook"

    @property
    def var_dir(self) -> Path:
        return self.root / "var"

    @property
    def model_dir(self) -> Path:
        return self.var_dir / "models"

    @property
    def embedding_dir(self) -> Path:
        return self.var_dir / "embeddings"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def schema_path(self) -> Path:
        return self.root / "sql" / "schema.sql"

    @property
    def qdrant_binary(self) -> Path:
        return self.var_dir / "bin" / "qdrant"

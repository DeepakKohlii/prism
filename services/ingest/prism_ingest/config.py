"""Filesystem layout for the data lake.

Every pipeline writes parquet to `data/` before anything touches Solr, so a failed Solr
load never costs you a re-download. `data/` is gitignored.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def repo_root() -> Path:
    if env := os.environ.get("PRISM_ROOT"):
        return Path(env).resolve()
    # services/ingest/prism_ingest/config.py -> repo root
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Paths:
    root: Path

    @classmethod
    def default(cls) -> "Paths":
        return cls(root=repo_root())

    @property
    def data(self) -> Path:
        return Path(os.environ.get("PRISM_DATA_DIR", self.root / "data"))

    @property
    def datasets(self) -> Path:
        return self.root / "datasets"

    def raw(self, source: str) -> Path:
        return self.data / "raw" / source

    def catalog(self, source: str) -> Path:
        return self.data / "catalog" / source

    def judgments(self, source: str) -> Path:
        return self.data / "judgments" / source

    def events(self, source: str) -> Path:
        return self.data / "events" / source

    def images(self, source: str) -> Path:
        return self.data / "images" / source

    def vectors(self, source: str) -> Path:
        return self.data / "vectors" / source

    def ensure(self, p: Path) -> Path:
        p.mkdir(parents=True, exist_ok=True)
        return p


SOLR_URL = os.environ.get("SOLR_URL", "http://localhost:8983/solr")
SOLR_CORE = os.environ.get("SOLR_CORE", "prism_catalog")

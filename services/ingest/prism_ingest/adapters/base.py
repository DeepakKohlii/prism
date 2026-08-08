"""Adapter protocols and the registry.

ABO, ESCI, and H&M are not special-cased anywhere — they are three implementations of these
protocols, registered by name. A new data source means a new adapter, or for CSV/JSONL, a
field-mapping YAML and no code at all.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from prism_contracts import CatalogDoc, Event, Qrel, Query

from prism_ingest.config import Paths


class Adapter:
    """Common base: adapters get their name, their YAML config, and the data lake paths."""

    kind: str = "catalog"

    def __init__(self, name: str, config: dict[str, Any], paths: Paths) -> None:
        self.name = name
        self.config = config
        self.paths = paths

    @property
    def raw_dir(self) -> Path:
        return self.paths.ensure(self.paths.raw(self.name))

    def download(self) -> None:
        """Fetch raw files into `raw_dir`. Must be idempotent — re-running skips what exists."""
        raise NotImplementedError


@runtime_checkable
class CatalogSource(Protocol):
    name: str

    def download(self) -> None: ...
    def iter_docs(self) -> Iterator[CatalogDoc]: ...


@runtime_checkable
class JudgmentSource(Protocol):
    name: str

    def download(self) -> None: ...
    def iter_queries(self) -> Iterator[Query]: ...
    def iter_qrels(self) -> Iterator[Qrel]: ...


@runtime_checkable
class EventSource(Protocol):
    name: str

    def download(self) -> None: ...
    def iter_events(self) -> Iterator[Event]: ...


_REGISTRY: dict[str, type[Adapter]] = {}


def register(type_name: str):
    """Register an adapter under the `type:` key used in datasets/*.yaml."""

    def deco(cls: type[Adapter]) -> type[Adapter]:
        _REGISTRY[type_name] = cls
        return cls

    return deco


def get_adapter(type_name: str) -> type[Adapter]:
    if type_name not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY)) or "(none)"
        raise KeyError(f"Unknown adapter type '{type_name}'. Registered: {known}")
    return _REGISTRY[type_name]


def registered() -> list[str]:
    return sorted(_REGISTRY)

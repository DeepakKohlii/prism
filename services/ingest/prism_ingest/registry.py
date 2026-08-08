"""Dataset registry — one YAML per source in `datasets/`.

ABO ships as a built-in adapter but is configured exactly like a user-supplied CSV would be.
Nothing about it is special-cased, which is the property that makes the extensibility story
true rather than aspirational.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from prism_ingest.adapters import ensure_adapters_imported
from prism_ingest.adapters.base import Adapter, get_adapter
from prism_ingest.config import Paths


def dataset_files(paths: Paths) -> list[Path]:
    return sorted(paths.datasets.glob("*.yaml"))


def available(paths: Paths) -> list[tuple[str, str, str]]:
    """(name, kind, adapter type) for every registered dataset."""
    out: list[tuple[str, str, str]] = []
    for f in dataset_files(paths):
        try:
            cfg = yaml.safe_load(f.read_text()) or {}
        except yaml.YAMLError as e:
            out.append((f.stem, "INVALID", str(e).split("\n")[0]))
            continue
        out.append((cfg.get("source", f.stem), cfg.get("kind", "catalog"), cfg.get("type", "?")))
    return out


def load_dataset(name: str, paths: Paths) -> Adapter:
    ensure_adapters_imported()
    path = paths.datasets / f"{name}.yaml"
    if not path.exists():
        known = ", ".join(n for n, _, _ in available(paths)) or "(none)"
        raise FileNotFoundError(f"No dataset config at {path}. Available: {known}")

    cfg = yaml.safe_load(path.read_text()) or {}
    if "type" not in cfg:
        raise ValueError(f"{path} needs a `type:` (the adapter to use)")

    adapter_cls = get_adapter(cfg["type"])
    source = cfg.get("source", name)
    adapter = adapter_cls(name=source, config=cfg, paths=paths)

    declared = cfg.get("kind", "catalog")
    if declared != adapter.kind:
        raise ValueError(
            f"{path} declares kind='{declared}' but adapter '{cfg['type']}' is a "
            f"'{adapter.kind}' adapter"
        )
    return adapter

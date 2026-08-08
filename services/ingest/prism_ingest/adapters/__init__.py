"""Adapter package.

Adapters self-register via the `@register("type")` decorator, so the registry is only
populated once the modules are imported. `ensure_adapters_imported` makes that explicit
rather than relying on import side effects happening in the right order.
"""

from __future__ import annotations

_IMPORTED = False


def ensure_adapters_imported() -> None:
    global _IMPORTED
    if _IMPORTED:
        return
    # Import for side effects: each module registers its adapter types.
    from prism_ingest.adapters import abo, generic  # noqa: F401

    _IMPORTED = True


__all__ = ["ensure_adapters_imported"]

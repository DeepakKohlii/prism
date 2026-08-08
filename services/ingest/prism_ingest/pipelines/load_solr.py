"""Parquet -> Solr.

Commits once at the end rather than per batch: a commit per batch on a 147k-doc load means
147 segment flushes and searcher reopens, which is slower by an order of magnitude and buys
nothing while nobody is querying.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice
from typing import Any

import httpx
from prism_contracts import CatalogDoc


def _chunks(it: Iterator[Any], size: int) -> Iterator[list[Any]]:
    iterator = iter(it)
    while chunk := list(islice(iterator, size)):
        yield chunk


def load_to_solr(
    docs: Iterator[CatalogDoc],
    solr_url: str,
    core: str,
    *,
    batch_size: int = 1000,
    timeout: float = 120.0,
) -> int:
    update = f"{solr_url.rstrip('/')}/{core}/update"
    total = 0

    with httpx.Client(timeout=timeout) as client:
        # Fail fast on a missing core rather than after parsing 147k documents.
        ping = client.get(f"{solr_url.rstrip('/')}/{core}/admin/ping", params={"wt": "json"})
        if ping.status_code == 404:
            raise RuntimeError(
                f"Core '{core}' not found at {solr_url}. Run `make solr-create`."
            )

        for batch in _chunks(docs, batch_size):
            payload = [d.to_solr() for d in batch]
            r = client.post(update, json=payload, params={"commit": "false"})
            if r.status_code >= 400:
                raise RuntimeError(f"Solr rejected a batch ({r.status_code}): {r.text[:800]}")
            total += len(batch)
            print(f"  indexed {total:,}")

        print("  committing")
        r = client.get(update, params={"commit": "true", "waitSearcher": "true"})
        r.raise_for_status()

    print(f"  committed {total:,} docs to '{core}'")
    return total


def clear_core(solr_url: str, core: str, *, source: str | None = None) -> None:
    """Delete everything, or just one source's documents.

    Scoping by source matters once a second catalog exists — reloading ABO should not wipe
    another catalog sharing the collection.
    """
    query = f"source:{source}" if source else "*:*"
    with httpx.Client(timeout=60.0) as client:
        r = client.post(
            f"{solr_url.rstrip('/')}/{core}/update",
            json={"delete": {"query": query}},
            params={"commit": "true"},
        )
        r.raise_for_status()
    print(f"  deleted docs matching {query} from '{core}'")

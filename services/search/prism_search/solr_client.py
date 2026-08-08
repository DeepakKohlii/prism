"""Thin async Solr client.

Deliberately thin: no ORM, no query builder DSL. The Solr params are the interesting part of
this project, so they stay visible at the call site rather than being hidden behind an
abstraction that has to be reverse-engineered later.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlencode

import httpx


class SolrError(RuntimeError):
    pass


class SolrClient:
    def __init__(self, base_url: str, core: str, timeout: float = 20.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.core = core
        self._client = httpx.AsyncClient(timeout=timeout)

    @property
    def core_url(self) -> str:
        return f"{self.base_url}/{self.core}"

    async def close(self) -> None:
        await self._client.aclose()

    async def ping(self) -> bool:
        try:
            r = await self._client.get(f"{self.core_url}/admin/ping", params={"wt": "json"})
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def num_docs(self) -> int:
        data = await self.select({"q": "*:*", "rows": 0})
        return int(data["response"]["numFound"])

    async def select(self, params: dict[str, Any]) -> dict[str, Any]:
        """POST rather than GET: KNN queries carry a 512-float vector in `q`, which blows
        past URL length limits well before it blows past any POST body limit."""
        payload = {"wt": "json", **params}
        # Encode the form body by hand rather than passing `data=`: httpx only form-encodes
        # a dict, and a dict cannot express Solr's repeated keys (fq, facet.field). Handed a
        # list of tuples it falls back to treating them as a raw *sync* byte stream, which
        # an AsyncClient then refuses to send.
        body = urlencode(_flatten(payload))
        try:
            r = await self._client.post(
                f"{self.core_url}/select",
                content=body,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
        except httpx.HTTPError as e:
            raise SolrError(f"Solr unreachable at {self.core_url}: {e}") from e

        if r.status_code >= 400:
            raise SolrError(f"Solr returned {r.status_code}: {_error_detail(r)}")
        return r.json()


def _flatten(params: dict[str, Any]) -> list[tuple[str, str]]:
    """Solr takes repeated keys for multi-valued params (fq, facet.field), which dicts can't
    express — so flatten to a list of pairs."""
    out: list[tuple[str, str]] = []
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            out.extend((key, str(v)) for v in value)
        elif isinstance(value, bool):
            out.append((key, "true" if value else "false"))
        else:
            out.append((key, str(value)))
    return out


def _error_detail(r: httpx.Response) -> str:
    try:
        body = r.json()
        err = body.get("error", {})
        return str(err.get("msg") or err)[:500]
    except Exception:
        return r.text[:500]

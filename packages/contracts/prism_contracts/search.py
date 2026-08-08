"""Search API request/response models.

Shared so `prism-agent` and `prism-web` are typed against the same shapes `prism-search`
returns, instead of each guessing at the JSON.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class SearchMode(StrEnum):
    LEXICAL = "lexical"
    VISUAL = "visual"
    HYBRID = "hybrid"


class Filters(BaseModel):
    """Compiled to Solr `fq` params. Kept structured rather than raw strings so the LLM
    query-understanding layer and the UI facets build filters the same way."""

    brand: list[str] = Field(default_factory=list)
    color: list[str] = Field(default_factory=list)
    category: list[str] = Field(default_factory=list)
    source: list[str] = Field(default_factory=list)
    price_min: float | None = None
    price_max: float | None = None
    in_stock_only: bool = False

    def to_fq(self) -> list[str]:
        fq: list[str] = []
        for field, values in (
            ("brand_str", self.brand),
            ("color", self.color),
            ("category_path", self.category),
            ("source", self.source),
        ):
            if values:
                joined = " OR ".join(f'"{v}"' for v in values)
                fq.append(f"{field}:({joined})")

        if self.price_min is not None or self.price_max is not None:
            lo = self.price_min if self.price_min is not None else "*"
            hi = self.price_max if self.price_max is not None else "*"
            fq.append(f"price:[{lo} TO {hi}]")

        if self.in_stock_only:
            fq.append("in_stock:true")

        return fq


class SearchRequest(BaseModel):
    q: str | None = None
    mode: SearchMode = SearchMode.LEXICAL
    filters: Filters = Field(default_factory=Filters)
    limit: int = 20
    offset: int = 0
    facets: list[str] = Field(default_factory=lambda: ["brand_str", "color", "category_l1"])
    # Set by the ranking layer; surfaced so the UI can show why a result ranked where it did.
    explain: bool = False


class SearchHit(BaseModel):
    id: str
    doc_id: str
    source: str
    title: str
    description: str | None = None
    brand: str | None = None
    color: str | None = None
    price: float | None = None
    currency: str | None = None
    image_url: str | None = None
    category_path: list[str] = Field(default_factory=list)
    score: float = 0.0
    # Per-retriever ranks, present on hybrid searches. Makes RRF debuggable instead of
    # a black box: you can see which retriever actually surfaced a given result.
    lexical_rank: int | None = None
    visual_rank: int | None = None
    explanation: str | None = None


class FacetValue(BaseModel):
    value: str
    count: int


class SearchResponse(BaseModel):
    hits: list[SearchHit] = Field(default_factory=list)
    total: int = 0
    mode: SearchMode = SearchMode.LEXICAL
    took_ms: int = 0
    facets: dict[str, list[FacetValue]] = Field(default_factory=dict)
    # The actual Solr params used. Kept in the response because "why did I get these
    # results" is the question you ask most while building a ranking stack.
    debug: dict[str, Any] = Field(default_factory=dict)

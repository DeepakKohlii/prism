"""Contract A — the normalized product document.

Every catalog adapter produces these, and only these. `prism-search` reads them back
out of Solr. Keeping the definition in one shared package is what stops the ingest
side and the query side from drifting apart, which is the failure mode that shows up
as silently-missing fields at query time.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

_UNSAFE = re.compile(r"[^a-z0-9_]+")


def attr_field(name: str) -> str:
    """Map a free-form attribute name onto the `attr_*` dynamic field in Solr.

    Prefix-only wildcard: Solr dynamic fields accept a leading OR a trailing asterisk,
    never both, so `attr_*_s` is rejected at core load.
    """
    slug = _UNSAFE.sub("_", name.strip().lower()).strip("_")
    return f"attr_{slug}"


class CatalogDoc(BaseModel):
    """One product, source-agnostic.

    `id` is unique within a source, not globally — the Solr `id` is `source:id`, so two
    catalogs can share the same collection without colliding.
    """

    id: str
    source: str
    title: str
    description: str | None = None
    brand: str | None = None
    color: str | None = None
    category_path: list[str] = Field(default_factory=list)
    price: float | None = None
    currency: str | None = None
    attributes: dict[str, str] = Field(default_factory=dict)
    image_urls: list[str] = Field(default_factory=list)
    image_paths: list[str] = Field(default_factory=list)
    in_stock: bool = True
    # Anything source-specific worth keeping but not worth promoting to a real field.
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("title")
    @classmethod
    def _title_must_not_be_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("title must not be blank")
        return v.strip()

    @field_validator("id", "source")
    @classmethod
    def _no_colon(cls, v: str) -> str:
        # `source:id` is the Solr key, so a colon in either half makes it ambiguous.
        if ":" in v:
            raise ValueError("id and source must not contain ':'")
        return v

    @property
    def solr_id(self) -> str:
        return f"{self.source}:{self.id}"

    def to_solr(self) -> dict[str, Any]:
        """Flatten to a Solr document matching solr/configsets/prism_catalog/conf/schema.xml.

        Vectors are added later by the embed loader, not here — ingest and embedding are
        separate passes so a re-ingest doesn't force a re-embed.
        """
        doc: dict[str, Any] = {
            "id": self.solr_id,
            "doc_id": self.id,
            "source": self.source,
            "title": self.title,
            "title_str": self.title,
            "in_stock": self.in_stock,
        }

        if self.description:
            doc["description"] = self.description
        if self.brand:
            doc["brand"] = self.brand
            doc["brand_str"] = self.brand
        if self.color:
            doc["color"] = self.color
        if self.price is not None:
            doc["price"] = self.price
        if self.currency:
            doc["currency"] = self.currency
        if self.image_urls:
            doc["image_urls"] = self.image_urls
            doc["image_url"] = self.image_urls[0]
        if self.image_paths:
            doc["image_paths"] = self.image_paths
            doc["image_path"] = self.image_paths[0]

        if self.category_path:
            doc["category_path"] = self.category_path
            # Flattened levels give cheap facets without parsing the path at query time.
            for i, level in enumerate(self.category_path[:3], start=1):
                doc[f"category_l{i}"] = level
            doc["category_leaf"] = self.category_path[-1]

        for key, value in self.attributes.items():
            if value is None or value == "":
                continue
            doc[attr_field(key)] = str(value)

        return doc

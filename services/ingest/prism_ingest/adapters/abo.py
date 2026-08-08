"""Amazon Berkeley Objects — the storefront catalog.

~147k products, ~398k images. Chosen over the alternatives for one property: multiple images
per product. That gives free, honest image-search ground truth (query with image A, the
target is the other images of the same item_id), and without it the headline feature can only
be eyeballed, never measured.

License: CC BY-NC 4.0 — non-commercial. Stated in the README, not hidden.

KNOWN GAP: ABO listings carry no price. The `price` field on every doc this adapter emits is
None. See docs/PLAN.md §5.3 — the Amazon Reviews join (by ASIN, since ABO's item_id *is* the
ASIN) is the candidate real source for both price and popularity. Nothing is synthesised here.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
from collections.abc import Iterator
from typing import Any

from prism_contracts import CatalogDoc

from prism_ingest.adapters.base import Adapter, register
from prism_ingest.net import download_file

S3 = "https://amazon-berkeley-objects.s3.amazonaws.com"
SHARDS = "0123456789abcdef"  # listings_0.json.gz ... listings_f.json.gz

_HTML = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")

# Promoted to `attr_*_s` so they are facetable without bloating the core schema.
ATTRIBUTE_FIELDS = (
    "material",
    "style",
    "pattern",
    "fabric_type",
    "finish_type",
    "item_shape",
    "model_number",
    "model_year",
)


def _pick(values: Any, lang: str = "en") -> str | None:
    """ABO stores most fields as a list of {language_tag, value}.

    Without filtering, titles come out as a mix of languages — the same product carries
    en_US, de_DE, ja_JP entries in one list.
    """
    if not values:
        return None
    if isinstance(values, str):
        return values
    if isinstance(values, dict):
        values = [values]
    for v in values:
        if not isinstance(v, dict):
            continue
        if str(v.get("language_tag", "")).lower().startswith(lang):
            got = v.get("value")
            if got:
                return str(got)
    for v in values:
        if isinstance(v, dict) and v.get("value"):
            return str(v["value"])
    return None


def _pick_color(values: Any) -> str | None:
    """Prefer the standardized colour over the marketing name ('Navy Blue' -> 'Blue')."""
    if not values:
        return None
    if isinstance(values, dict):
        values = [values]
    for v in values:
        if isinstance(v, dict) and str(v.get("language_tag", "")).lower().startswith("en"):
            std = v.get("standardized_values")
            if std:
                return str(std[0])
            if v.get("value"):
                return str(v["value"])
    return _pick(values)


def _clean(text: str | None) -> str | None:
    if not text:
        return None
    return _WS.sub(" ", _HTML.sub(" ", text)).strip() or None


def _category_path(nodes: Any) -> list[str]:
    """ABO node_name looks like '/Categories/Furniture/Chairs/Dining Chairs'.

    Multiple nodes per product are common; the deepest one is the most specific.
    """
    if not nodes:
        return []
    best: list[str] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        name = node.get("node_name")
        if not name:
            continue
        parts = [p.strip() for p in str(name).split("/") if p.strip()]
        if parts and parts[0].lower() == "categories":
            parts = parts[1:]
        if len(parts) > len(best):
            best = parts
    return best


def _dimensions(dims: Any) -> dict[str, str]:
    if not isinstance(dims, dict):
        return {}
    out: dict[str, str] = {}
    for axis in ("height", "width", "length"):
        d = dims.get(axis)
        if isinstance(d, dict) and d.get("value") is not None:
            unit = d.get("unit", "")
            out[axis] = f"{d['value']} {unit}".strip()
    return out


@register("abo")
class ABOAdapter(Adapter):
    kind = "catalog"

    def download(self) -> None:
        print(f"[{self.name}] downloading listing metadata (16 shards, ~10MB each)")
        for s in SHARDS:
            download_file(
                f"{S3}/listings/metadata/listings_{s}.json.gz",
                self.raw_dir / f"listings_{s}.json.gz",
            )
        print(f"[{self.name}] downloading image index")
        download_file(f"{S3}/images/metadata/images.csv.gz", self.raw_dir / "images.csv.gz")
        download_file(
            f"{S3}/LICENSE-CC-BY-NC-4.0.txt", self.raw_dir / "LICENSE-CC-BY-NC-4.0.txt"
        )
        print(
            f"[{self.name}] metadata ready. Images (3.25GB tar) are a separate step:\n"
            f"           prism-ingest images --dataset {self.name}"
        )

    def _image_index(self) -> dict[str, str]:
        """image_id -> relative path, e.g. '14/1431dd45.jpg'."""
        path = self.raw_dir / "images.csv.gz"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing — run `prism-ingest download --dataset {self.name}` first"
            )
        index: dict[str, str] = {}
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("image_id") and row.get("path"):
                    index[row["image_id"]] = row["path"]
        return index

    def iter_docs(self) -> Iterator[CatalogDoc]:
        images = self._image_index()
        skipped_no_title = 0
        skipped_no_image = 0

        for s in SHARDS:
            shard = self.raw_dir / f"listings_{s}.json.gz"
            if not shard.exists():
                raise FileNotFoundError(
                    f"{shard} missing — run `prism-ingest download --dataset {self.name}` first"
                )
            with gzip.open(shard, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    raw = json.loads(line)

                    title = _clean(_pick(raw.get("item_name")))
                    if not title:
                        skipped_no_title += 1
                        continue

                    image_ids = [raw.get("main_image_id")] + list(raw.get("other_image_id") or [])
                    paths = [images[i] for i in image_ids if i and i in images]
                    if not paths:
                        # No image means no image search, which is the point of this catalog.
                        skipped_no_image += 1
                        continue

                    bullets = raw.get("bullet_point") or []
                    bullet_text = " ".join(
                        filter(None, (_clean(_pick([b])) for b in bullets))
                    ).strip()
                    description = bullet_text or _clean(_pick(raw.get("product_description")))

                    attributes: dict[str, str] = {}
                    for field in ATTRIBUTE_FIELDS:
                        if value := _clean(_pick(raw.get(field))):
                            attributes[field] = value
                    attributes.update(_dimensions(raw.get("item_dimensions")))
                    if pt := _pick(raw.get("product_type")):
                        attributes["product_type"] = str(pt)

                    category = _category_path(raw.get("node"))
                    if not category and (pt := attributes.get("product_type")):
                        # product_type is coarse ('CHAIR') but better than an empty facet.
                        category = [pt.replace("_", " ").title()]

                    yield CatalogDoc(
                        id=str(raw["item_id"]),
                        source=self.name,
                        title=title,
                        description=description,
                        brand=_clean(_pick(raw.get("brand"))),
                        color=_pick_color(raw.get("color")),
                        category_path=category,
                        price=None,  # ABO carries no price. See module docstring.
                        currency=None,
                        attributes=attributes,
                        image_urls=[f"{S3}/images/small/{p}" for p in paths],
                        image_paths=paths,
                        in_stock=True,
                        extra={"marketplace": raw.get("marketplace"), "country": raw.get("country")},
                    )

        if skipped_no_title or skipped_no_image:
            print(
                f"[{self.name}] skipped {skipped_no_title} without an English title, "
                f"{skipped_no_image} without a resolvable image"
            )

    def download_images(self) -> None:
        """The 3.25GB small-images tar. Separate from `download` because Phase 1 (lexical
        search) does not need it — only Phase 2's embedding job does."""
        tar = self.raw_dir / "abo-images-small.tar"
        download_file(f"{S3}/archives/abo-images-small.tar", tar, timeout=None)
        dest = self.paths.ensure(self.paths.images(self.name))
        print(f"[{self.name}] extracting to {dest} (this takes a few minutes)")
        import tarfile

        with tarfile.open(tar) as tf:
            tf.extractall(dest, filter="data")
        print(f"[{self.name}] images ready at {dest}")

"""Bring-your-own-data adapters — CSV and JSONL, driven by a field-mapping YAML.

This is the point of the contracts: a future catalog (or a catalog plus its own relevance
judgments) needs a config file, not a pull request. See datasets/example_catalog.yaml.

    mapping:
      id:            sku
      title:         product_name
      price:         { field: mrp,    transform: to_float }
      category_path: { field: cat,    transform: 'split("/")' }
      grade:         { field: label,  map: { perfect: 1.0, good: 0.5, bad: 0.0 } }
"""

from __future__ import annotations

import csv
import gzip
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from prism_contracts import CatalogDoc, Qrel, Query

from prism_ingest.adapters.base import Adapter, register

_SPLIT = re.compile(r'^split\((["\'])(.*?)\1\)$')


def _apply_transform(value: Any, spec: str) -> Any:
    if value is None:
        return None
    if m := _SPLIT.match(spec):
        sep = m.group(2)
        return [p.strip() for p in str(value).split(sep) if p.strip()]
    match spec:
        case "to_float":
            try:
                return float(str(value).replace(",", "").replace("$", "").strip())
            except ValueError:
                return None
        case "to_int":
            try:
                return int(float(str(value).strip()))
            except ValueError:
                return None
        case "to_bool":
            return str(value).strip().lower() in {"1", "true", "yes", "y", "in_stock", "available"}
        case "strip":
            return str(value).strip()
        case "lower":
            return str(value).strip().lower()
        case "upper":
            return str(value).strip().upper()
        case "title":
            return str(value).strip().title()
        case _:
            raise ValueError(f"Unknown transform '{spec}'")


def _resolve(row: dict[str, Any], spec: Any) -> Any:
    """Resolve one mapping entry against a source row."""
    if spec is None:
        return None
    if isinstance(spec, str):
        value = row.get(spec)
        return value if value not in ("", None) else None

    if not isinstance(spec, dict):
        raise ValueError(f"Mapping entry must be a string or object, got {type(spec).__name__}")

    value = row.get(spec["field"]) if "field" in spec else None
    if value in ("", None):
        value = spec.get("default")
    if value in ("", None):
        return None

    if transform := spec.get("transform"):
        value = _apply_transform(value, transform)
    if mapping := spec.get("map"):
        key = str(value).strip()
        # Fall through to the raw value when unmapped, so an unexpected label is visible
        # in the data rather than silently becoming null.
        value = mapping.get(key, mapping.get(key.lower(), value))
    return value


def _iter_rows(path: Path, fmt: str) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as fh:  # type: ignore[operator]
        if fmt == "csv":
            yield from csv.DictReader(fh)
        elif fmt == "tsv":
            yield from csv.DictReader(fh, delimiter="\t")
        elif fmt == "jsonl":
            for line in fh:
                if line.strip():
                    yield json.loads(line)
        else:
            raise ValueError(f"Unsupported format '{fmt}'")


class _FileAdapter(Adapter):
    def _path(self) -> Path:
        raw = self.config.get("path")
        if not raw:
            raise ValueError(f"[{self.name}] config needs a `path:`")
        p = Path(raw)
        if not p.is_absolute():
            p = self.paths.root / p
        if not p.exists():
            raise FileNotFoundError(f"[{self.name}] no file at {p}")
        return p

    def _fmt(self) -> str:
        fmt = self.config.get("type", "csv")
        return {"csv": "csv", "tsv": "tsv", "jsonl": "jsonl", "json": "jsonl"}[fmt]

    def download(self) -> None:
        # Local files are supplied by the user; nothing to fetch.
        print(f"[{self.name}] local file adapter — expecting {self.config.get('path')}")


@register("csv")
@register("tsv")
@register("jsonl")
class GenericCatalogAdapter(_FileAdapter):
    kind = "catalog"

    def iter_docs(self) -> Iterator[CatalogDoc]:
        mapping = self.config.get("mapping") or {}
        if "id" not in mapping or "title" not in mapping:
            raise ValueError(f"[{self.name}] mapping must define at least `id` and `title`")

        attr_cfg = self.config.get("attributes") or {}
        include: list[str] = attr_cfg.get("include") or []
        skipped = 0

        for row in _iter_rows(self._path(), self._fmt()):
            doc_id = _resolve(row, mapping["id"])
            title = _resolve(row, mapping["title"])
            if not doc_id or not title:
                skipped += 1
                continue

            def get(key: str, default: Any = None) -> Any:
                return _resolve(row, mapping[key]) if key in mapping else default

            def as_list(key: str) -> list[str]:
                v = get(key)
                if v is None:
                    return []
                return [str(x) for x in v] if isinstance(v, list) else [str(v)]

            yield CatalogDoc(
                id=str(doc_id),
                source=self.name,
                title=str(title),
                description=get("description"),
                brand=get("brand"),
                color=get("color"),
                category_path=as_list("category_path"),
                price=get("price"),
                currency=get("currency") or self.config.get("currency"),
                attributes={k: str(row[k]) for k in include if row.get(k) not in ("", None)},
                image_urls=as_list("image_urls"),
                image_paths=as_list("image_paths"),
                in_stock=bool(get("in_stock", True)),
            )

        if skipped:
            print(f"[{self.name}] skipped {skipped} rows missing id or title")


@register("csv_judgments")
@register("tsv_judgments")
class GenericJudgmentsAdapter(_FileAdapter):
    """Relevance judgments from a flat file.

    Handles the common shape where queries and judgments live in one denormalized file
    (one row per query/doc pair, query text repeated). If they are in two files, point
    `queries_path` at the second one.
    """

    kind = "judgments"

    def _fmt(self) -> str:
        return "tsv" if self.config.get("type", "").startswith("tsv") else "csv"

    def iter_queries(self) -> Iterator[Query]:
        mapping = self.config["mapping"]
        seen: set[str] = set()
        for row in _iter_rows(self._path(), self._fmt()):
            qid = _resolve(row, mapping["query_id"])
            text = _resolve(row, mapping.get("query_text"))
            if not qid or qid in seen:
                continue
            seen.add(str(qid))
            yield Query(
                query_id=str(qid),
                query_text=str(text or ""),
                source=self.name,
                split=_resolve(row, mapping["split"]) if "split" in mapping else None,
            )

    def iter_qrels(self) -> Iterator[Qrel]:
        mapping = self.config["mapping"]
        for row in _iter_rows(self._path(), self._fmt()):
            qid = _resolve(row, mapping["query_id"])
            doc_id = _resolve(row, mapping["doc_id"])
            grade = _resolve(row, mapping["grade"])
            if not qid or not doc_id or grade is None:
                continue
            try:
                gain = float(grade)
            except (TypeError, ValueError):
                # An unmapped label reaching here means the `map:` block is incomplete —
                # loud, because a silently-dropped judgment corrupts NDCG invisibly.
                raise ValueError(
                    f"[{self.name}] grade '{grade}' is not numeric and has no `map:` entry"
                ) from None
            yield Qrel(
                query_id=str(qid),
                doc_id=str(doc_id),
                gain=gain,
                label=str(grade) if not isinstance(grade, (int, float)) else None,
                source=self.name,
            )

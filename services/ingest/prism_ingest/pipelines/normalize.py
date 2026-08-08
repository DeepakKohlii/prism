"""Adapter output -> parquet.

Everything lands in the data lake before Solr sees it. A failed Solr load then costs a
re-load, not a re-download and re-parse of 16 gzipped shards.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from prism_contracts import CatalogDoc

CATALOG_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("title", pa.string(), nullable=False),
        pa.field("description", pa.string()),
        pa.field("brand", pa.string()),
        pa.field("color", pa.string()),
        pa.field("category_path", pa.list_(pa.string())),
        pa.field("price", pa.float64()),
        pa.field("currency", pa.string()),
        pa.field("attributes", pa.map_(pa.string(), pa.string())),
        pa.field("image_urls", pa.list_(pa.string())),
        pa.field("image_paths", pa.list_(pa.string())),
        pa.field("in_stock", pa.bool_()),
        pa.field("extra", pa.string()),  # JSON blob; source-specific, rarely queried
    ]
)


def _to_row(doc: CatalogDoc) -> dict:
    return {
        "id": doc.id,
        "source": doc.source,
        "title": doc.title,
        "description": doc.description,
        "brand": doc.brand,
        "color": doc.color,
        "category_path": doc.category_path,
        "price": doc.price,
        "currency": doc.currency,
        "attributes": list(doc.attributes.items()),
        "image_urls": doc.image_urls,
        "image_paths": doc.image_paths,
        "in_stock": doc.in_stock,
        "extra": json.dumps(doc.extra) if doc.extra else None,
    }


def write_catalog(
    docs: Iterator[CatalogDoc], dest_dir: Path, *, batch_size: int = 5000, limit: int | None = None
) -> int:
    """Stream docs to parquet. Never materializes the whole catalog in memory."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / "part-00000.parquet"

    writer: pq.ParquetWriter | None = None
    batch: list[dict] = []
    total = 0

    def flush() -> None:
        nonlocal writer, batch
        if not batch:
            return
        table = pa.Table.from_pylist(batch, schema=CATALOG_SCHEMA)
        if writer is None:
            writer = pq.ParquetWriter(out, CATALOG_SCHEMA, compression="zstd")
        writer.write_table(table)
        batch = []

    try:
        for doc in docs:
            batch.append(_to_row(doc))
            total += 1
            if len(batch) >= batch_size:
                flush()
                print(f"  normalized {total:,}")
            if limit and total >= limit:
                break
        flush()
    finally:
        if writer is not None:
            writer.close()

    if total == 0:
        raise RuntimeError("Adapter produced zero documents")
    print(f"  wrote {total:,} docs -> {out}")
    return total


def read_catalog(src_dir: Path) -> Iterator[CatalogDoc]:
    files = sorted(src_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet in {src_dir} — run `normalize` first")
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=2000):
            for row in batch.to_pylist():
                extra = row.pop("extra", None)
                row["extra"] = json.loads(extra) if extra else {}
                row["attributes"] = dict(row.get("attributes") or [])
                row["category_path"] = row.get("category_path") or []
                row["image_urls"] = row.get("image_urls") or []
                row["image_paths"] = row.get("image_paths") or []
                yield CatalogDoc(**row)

"""Tests for the bring-your-own-data path — the mapping YAML is the whole extensibility
story, so it needs to actually work."""

import csv

import pytest
from prism_ingest.adapters.generic import GenericCatalogAdapter, GenericJudgmentsAdapter, _resolve
from prism_ingest.config import Paths


@pytest.fixture
def csv_catalog(tmp_path):
    path = tmp_path / "products.csv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sku", "name", "mrp", "cat", "imgs", "material"])
        w.writerow(["S1", "Oak Chair", "1,299.00", "Home/Seating", "a.jpg|b.jpg", "Oak"])
        w.writerow(["S2", "", "99", "Home", "c.jpg", ""])  # no title -> skipped
    return path


def _adapter(cls, tmp_path, config):
    return cls(name="t", config=config, paths=Paths(root=tmp_path))


def test_generic_csv_maps_and_transforms(csv_catalog, tmp_path):
    adapter = _adapter(
        GenericCatalogAdapter,
        tmp_path,
        {
            "type": "csv",
            "path": str(csv_catalog),
            "mapping": {
                "id": "sku",
                "title": "name",
                "price": {"field": "mrp", "transform": "to_float"},
                "category_path": {"field": "cat", "transform": 'split("/")'},
                "image_urls": {"field": "imgs", "transform": 'split("|")'},
            },
            "attributes": {"include": ["material"]},
        },
    )
    docs = list(adapter.iter_docs())

    assert len(docs) == 1  # the row without a title is skipped, not crashed on
    doc = docs[0]
    assert doc.id == "S1"
    assert doc.price == 1299.0  # commas stripped
    assert doc.category_path == ["Home", "Seating"]
    assert doc.image_urls == ["a.jpg", "b.jpg"]
    assert doc.attributes == {"material": "Oak"}


def test_unmapped_label_falls_through_rather_than_nulling():
    """A surprise value must stay visible in the data, not silently become null."""
    spec = {"field": "label", "map": {"good": 1.0}}
    assert _resolve({"label": "good"}, spec) == 1.0
    assert _resolve({"label": "weird"}, spec) == "weird"


def test_bad_price_becomes_none_not_an_exception():
    assert _resolve({"p": "N/A"}, {"field": "p", "transform": "to_float"}) is None


def test_judgments_label_to_gain_mapping(tmp_path):
    path = tmp_path / "qrels.csv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["qid", "query", "sku", "label"])
        w.writerow(["q1", "oak chair", "S1", "perfect"])
        w.writerow(["q1", "oak chair", "S2", "bad"])
    adapter = _adapter(
        GenericJudgmentsAdapter,
        tmp_path,
        {
            "type": "csv_judgments",
            "path": str(path),
            "mapping": {
                "query_id": "qid",
                "query_text": "query",
                "doc_id": "sku",
                "grade": {"field": "label", "map": {"perfect": 1.0, "bad": 0.0}},
            },
        },
    )
    qrels = list(adapter.iter_qrels())
    assert [q.gain for q in qrels] == [1.0, 0.0]
    # Queries are de-duplicated even though the file repeats the query text per row.
    assert len(list(adapter.iter_queries())) == 1


def test_unmappable_grade_raises_loudly(tmp_path):
    """A silently-dropped judgment corrupts NDCG invisibly, which is the worst failure mode."""
    path = tmp_path / "qrels.csv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["qid", "sku", "label"])
        w.writerow(["q1", "S1", "totally-unknown"])
    adapter = _adapter(
        GenericJudgmentsAdapter,
        tmp_path,
        {
            "type": "csv_judgments",
            "path": str(path),
            "mapping": {"query_id": "qid", "doc_id": "sku", "grade": {"field": "label", "map": {}}},
        },
    )
    with pytest.raises(ValueError, match="not numeric"):
        list(adapter.iter_qrels())

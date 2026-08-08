from prism_contracts import CatalogDoc, Filters, JudgmentSet, Qrel, Query, attr_field


def test_solr_id_is_namespaced_by_source():
    doc = CatalogDoc(id="B07XYZ", source="abo", title="Leather Chair")
    assert doc.solr_id == "abo:B07XYZ"
    assert doc.to_solr()["id"] == "abo:B07XYZ"
    # doc_id survives separately so joins back to the source dataset still work.
    assert doc.to_solr()["doc_id"] == "B07XYZ"


def test_colon_in_id_is_rejected():
    """`source:id` is the Solr key, so a colon in either half makes it ambiguous."""
    import pytest

    with pytest.raises(ValueError):
        CatalogDoc(id="a:b", source="abo", title="x")


def test_category_path_is_flattened_into_levels():
    doc = CatalogDoc(
        id="1", source="abo", title="Chair", category_path=["Furniture", "Chairs", "Dining"]
    )
    solr = doc.to_solr()
    assert solr["category_l1"] == "Furniture"
    assert solr["category_l3"] == "Dining"
    assert solr["category_leaf"] == "Dining"
    assert solr["category_path"] == ["Furniture", "Chairs", "Dining"]


def test_absent_fields_are_omitted_not_nulled():
    """Solr treats an explicit null differently from an absent field; omitting keeps
    documents small and avoids writing empty values into docValues."""
    solr = CatalogDoc(id="1", source="abo", title="Chair").to_solr()
    assert "price" not in solr
    assert "brand" not in solr
    assert "image_url" not in solr


def test_attributes_map_to_dynamic_fields():
    doc = CatalogDoc(
        id="1", source="abo", title="Chair", attributes={"Fabric Type": "Velvet", "empty": ""}
    )
    solr = doc.to_solr()
    assert solr[attr_field("Fabric Type")] == "Velvet"
    # Prefix wildcard only — Solr rejects a dynamic field with both leading and trailing '*'.
    assert attr_field("Fabric Type") == "attr_fabric_type"
    # Empty values are dropped rather than indexed as "".
    assert "attr_empty" not in solr


def test_filters_compile_to_fq():
    fq = Filters(brand=["Rivet"], price_min=100, price_max=500, in_stock_only=True).to_fq()
    assert 'brand_str:("Rivet")' in fq
    assert "price:[100.0 TO 500.0]" in fq
    assert "in_stock:true" in fq


def test_open_ended_price_range_uses_wildcard():
    assert "price:[* TO 500.0]" in Filters(price_max=500).to_fq()
    assert "price:[100.0 TO *]" in Filters(price_min=100).to_fq()


def test_empty_filters_produce_no_fq():
    assert Filters().to_fq() == []


def test_judgment_set_converts_to_ranx_shape():
    js = JudgmentSet(
        source="t",
        queries=[Query(query_id="q1", query_text="chair", source="t")],
        qrels=[
            Qrel(query_id="q1", doc_id="d1", gain=1.0, label="E"),
            Qrel(query_id="q1", doc_id="d2", gain=0.1, label="S"),
        ],
    )
    assert js.to_ranx() == {"q1": {"d1": 1.0, "d2": 0.1}}


def test_qrel_trec_format():
    assert Qrel(query_id="q1", doc_id="d1", gain=1.0).to_trec() == "q1\t0\td1\t1.0"

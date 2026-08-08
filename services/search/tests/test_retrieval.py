from prism_search.retrieval import _parse_facets, reciprocal_rank_fusion


def test_rrf_rewards_agreement_between_retrievers():
    """A document both retrievers rank highly should beat one that only one ranks first.

    This is the property that makes RRF useful for hybrid search: consensus wins.
    """
    lexical = ["a", "b", "c"]
    visual = ["b", "a", "d"]
    scores = reciprocal_rank_fusion([lexical, visual])
    # b is 2nd and 1st; a is 1st and 2nd — tied here, and both must beat the singletons.
    assert scores["b"] > scores["c"]
    assert scores["a"] > scores["d"]


def test_rrf_ignores_score_scale_entirely():
    """The whole point: BM25 (~14.7) and cosine (~0.83) are incomparable scales, so only
    rank order may enter the fusion."""
    scores = reciprocal_rank_fusion([["x", "y"]])
    assert scores["x"] > scores["y"]
    assert scores["x"] == 1 / 61  # k=60, rank=1


def test_rrf_weights_shift_the_balance():
    equal = reciprocal_rank_fusion([["a"], ["b"]])
    assert equal["a"] == equal["b"]
    tilted = reciprocal_rank_fusion([["a"], ["b"]], weights=[2.0, 1.0])
    assert tilted["a"] > tilted["b"]


def test_rrf_rejects_mismatched_weights():
    import pytest

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])


def test_facet_parsing_handles_solrs_flat_pair_list():
    data = {
        "facet_counts": {
            "facet_fields": {"brand_str": ["Rivet", 12, "Stone & Beam", 7], "color": []}
        }
    }
    facets = _parse_facets(data)
    assert [f.value for f in facets["brand_str"]] == ["Rivet", "Stone & Beam"]
    assert facets["brand_str"][0].count == 12
    # Empty facet fields are dropped rather than returned as empty lists.
    assert "color" not in facets


def test_facet_parsing_survives_missing_facet_block():
    assert _parse_facets({"response": {}}) == {}

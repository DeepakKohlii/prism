"""Retrieval strategies.

Phase 1 implements lexical. Visual (`{!knn}`) and hybrid (RRF) land in Phase 4 — the shapes
are here so the API contract does not change when they arrive.
"""

from __future__ import annotations

import time
from typing import Any

from prism_contracts import FacetValue, SearchHit, SearchMode, SearchRequest, SearchResponse

from prism_search.solr_client import SolrClient

# Field weights for edismax. Title dominates: in a product catalog the title carries the
# category, the brand, and usually the key attribute, while descriptions are marketing prose
# that matches almost everything.
QF = "title^4.0 brand^2.0 color^1.5 category_path^1.5 description^0.6 text^0.3"

# Phrase boost — rewards documents where the query terms appear adjacently in the title,
# which is what separates "leather office chair" from a chair described as having a leather
# pad and an office use case.
PF = "title^6.0"

# Multiplicative popularity boost. `def(pop_score, 0)` matters: ABO has no behavioral data,
# so pop_score is absent on every document today and this must degrade to boost=1 rather
# than silently zeroing every score. That asymmetry is real and stays handled.
POP_BOOST = "sum(1,mul({w},def(pop_score,0)))"


def _hit_from_solr(doc: dict[str, Any], score: float | None = None) -> SearchHit:
    return SearchHit(
        id=doc.get("id", ""),
        doc_id=doc.get("doc_id", ""),
        source=doc.get("source", ""),
        title=doc.get("title", ""),
        description=doc.get("description"),
        brand=doc.get("brand"),
        color=doc.get("color"),
        price=doc.get("price"),
        currency=doc.get("currency"),
        image_url=doc.get("image_url"),
        category_path=doc.get("category_path") or [],
        score=float(score if score is not None else doc.get("score", 0.0) or 0.0),
    )


def _parse_facets(data: dict[str, Any]) -> dict[str, list[FacetValue]]:
    """Solr returns facet counts as a flat [value, count, value, count, ...] list."""
    raw = (data.get("facet_counts") or {}).get("facet_fields") or {}
    out: dict[str, list[FacetValue]] = {}
    for field, flat in raw.items():
        pairs = [
            FacetValue(value=str(flat[i]), count=int(flat[i + 1]))
            for i in range(0, len(flat) - 1, 2)
            if flat[i] not in (None, "")
        ]
        if pairs:
            out[field] = pairs
    return out


FIELD_LIST = (
    "id,doc_id,source,title,description,brand,color,price,currency,"
    "image_url,category_path,score"
)


async def lexical_search(
    solr: SolrClient, req: SearchRequest, *, pop_weight: float = 0.5
) -> SearchResponse:
    started = time.perf_counter()
    q = (req.q or "").strip()

    params: dict[str, Any] = {
        "q": q if q else "*:*",
        "defType": "edismax",
        "qf": QF,
        "pf": PF,
        # mm=2<75% — a two-word query must match both terms; longer queries may drop a
        # quarter of theirs. Requiring every term on a long query is how you produce
        # zero-result searches, which is the metric we care about reducing.
        "mm": "2<75%",
        "tie": 0.1,
        "rows": req.limit,
        "start": req.offset,
        "fl": FIELD_LIST,
        "fq": req.filters.to_fq(),
    }

    if q:
        params["boost"] = POP_BOOST.format(w=pop_weight)
    else:
        # Browsing with no query: relevance is meaningless, so order by popularity.
        params["sort"] = "pop_score desc, id asc"

    if req.facets:
        params["facet"] = "true"
        params["facet.field"] = req.facets
        params["facet.mincount"] = 1
        params["facet.limit"] = 20

    if req.explain:
        params["debugQuery"] = "true"

    data = await solr.select(params)
    response = data.get("response", {})
    hits = [_hit_from_solr(d) for d in response.get("docs", [])]
    for rank, hit in enumerate(hits, start=1):
        hit.lexical_rank = rank

    if req.explain:
        explains = (data.get("debug") or {}).get("explain") or {}
        for hit in hits:
            hit.explanation = explains.get(hit.id)

    return SearchResponse(
        hits=hits,
        total=int(response.get("numFound", 0)),
        mode=SearchMode.LEXICAL,
        took_ms=int((time.perf_counter() - started) * 1000),
        facets=_parse_facets(data),
        debug={"solr_params": {k: v for k, v in params.items() if k != "debugQuery"}},
    )


def reciprocal_rank_fusion(
    rankings: list[list[str]], *, k: int = 60, weights: list[float] | None = None
) -> dict[str, float]:
    """RRF over ranked ID lists.

    BM25 returns scores around 14.7 and cosine similarity returns 0.83 — different units, on
    different scales, whose distributions shift per query. They cannot be added. RRF throws
    the scores away and fuses ranks instead, which makes it scale-free and needs no tuning.

    k=60 is the constant from Cormack et al. (2009); it damps the influence of the very top
    ranks so one retriever's confident-but-wrong first hit cannot dominate the fusion.
    """
    weights = weights or [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights and rankings must be the same length")

    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    return scores

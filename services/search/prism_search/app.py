"""prism-search — the retrieval API.

One service owns all retrieval modes. It is named `search`, not `search-by-image`, because
the same service serves the shopping agent's lexical queries — feature-named services rot
the moment a second feature uses them.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from prism_contracts import Filters, SearchMode, SearchRequest, SearchResponse

from prism_search.retrieval import lexical_search
from prism_search.solr_client import SolrClient, SolrError

SOLR_URL = os.environ.get("SOLR_URL", "http://localhost:8983/solr")
SOLR_CORE = os.environ.get("SOLR_CORE", "prism_catalog")
POP_WEIGHT = float(os.environ.get("PRISM_POP_WEIGHT", "0.5"))

solr = SolrClient(SOLR_URL, SOLR_CORE)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await solr.close()


app = FastAPI(title="prism-search", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("PRISM_CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict:
    reachable = await solr.ping()
    docs = await solr.num_docs() if reachable else 0
    return {
        "status": "ok" if reachable else "degraded",
        "solr": {"url": solr.core_url, "reachable": reachable, "docs": docs},
    }


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest) -> SearchResponse:
    if req.mode is not SearchMode.LEXICAL:
        raise HTTPException(
            status_code=501,
            detail=f"mode '{req.mode}' arrives in Phase 4; only 'lexical' is implemented",
        )
    try:
        return await lexical_search(solr, req, pop_weight=POP_WEIGHT)
    except SolrError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@app.get("/search", response_model=SearchResponse)
async def search_get(
    q: str | None = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    brand: list[str] = Query(default=[]),
    color: list[str] = Query(default=[]),
    category: list[str] = Query(default=[]),
    price_min: float | None = None,
    price_max: float | None = None,
    explain: bool = False,
) -> SearchResponse:
    """Convenience GET so you can poke at the index with curl."""
    req = SearchRequest(
        q=q,
        limit=limit,
        offset=offset,
        explain=explain,
        filters=Filters(
            brand=brand,
            color=color,
            category=category,
            price_min=price_min,
            price_max=price_max,
        ),
    )
    return await search(req)


@app.get("/product/{doc_id:path}")
async def product(doc_id: str) -> dict:
    data = await solr.select({"q": f'id:"{doc_id}"', "rows": 1, "fl": "*"})
    docs = data.get("response", {}).get("docs", [])
    if not docs:
        raise HTTPException(status_code=404, detail=f"No product with id '{doc_id}'")
    return docs[0]

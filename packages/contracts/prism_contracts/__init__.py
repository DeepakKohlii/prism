"""Shared contracts for the Prism services.

Three ingest contracts (catalog documents, relevance judgments, interaction events) plus the
search API shapes. Adding a new data source means writing an adapter that emits these types —
or, for CSV/JSONL, writing a field-mapping YAML and no code at all.
"""

from prism_contracts.catalog import CatalogDoc, attr_field
from prism_contracts.events import DocSignals, Event, EventType
from prism_contracts.judgments import JudgmentSet, Qrel, Query
from prism_contracts.search import (
    FacetValue,
    Filters,
    SearchHit,
    SearchMode,
    SearchRequest,
    SearchResponse,
)

__all__ = [
    "CatalogDoc",
    "attr_field",
    "Query",
    "Qrel",
    "JudgmentSet",
    "Event",
    "EventType",
    "DocSignals",
    "SearchMode",
    "Filters",
    "SearchRequest",
    "SearchHit",
    "SearchResponse",
    "FacetValue",
]

"""Contract C — user interaction events.

Signal computation reads only this contract, so it never knows or cares whether the events
came from H&M transactions, an Amazon review dump, or a click log you get later.

Note on honesty: a review dump is a popularity/quality prior, not a click log. `EventType`
distinguishes them so the README can say which one a given `pop_score` was actually built
from, rather than calling everything "user behavior".
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class EventType(StrEnum):
    VIEW = "view"
    CLICK = "click"
    CART = "cart"
    PURCHASE = "purchase"
    REVIEW = "review"


class Event(BaseModel):
    doc_id: str
    event_type: EventType
    ts: datetime
    source: str
    user_id: str | None = None
    price: float | None = None
    qty: int = 1
    # Present for REVIEW events; None otherwise.
    rating: float | None = None


class DocSignals(BaseModel):
    """Per-document aggregate, the output of the signals pipeline.

    `pop_score` is normalized to [0, 1] across the catalog so the ranking function can blend
    it without re-tuning weights every time the event source changes.
    """

    doc_id: str
    source: str
    event_count: int = 0
    purchase_count: int = 0
    # Exponentially decayed by recency, so a product that sold well two years ago does not
    # outrank one selling well today.
    recency_weighted_count: float = 0.0
    avg_rating: float | None = None
    pop_score: float = 0.0
    # Which EventTypes fed this — carried through so the provenance stays visible.
    derived_from: list[EventType] = Field(default_factory=list)

    def to_solr_update(self) -> dict:
        """Solr atomic update — sets signal fields without rewriting the whole document."""
        return {
            "id": f"{self.source}:{self.doc_id}",
            "pop_score": {"set": self.pop_score},
            "event_count": {"set": self.event_count},
            "purchase_count": {"set": self.purchase_count},
        }

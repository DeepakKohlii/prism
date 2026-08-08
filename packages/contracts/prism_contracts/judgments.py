"""Contract B — queries and relevance judgments, in TREC qrels layout.

Deliberately not a bespoke format. Using the standard layout means `ranx` / `pytrec_eval`
compute the metrics, and hand-rolled NDCG is a classic source of silent bugs: tie handling,
missing-doc handling, and the ideal-DCG denominator are all easy to get subtly wrong, and a
wrong metric quietly invalidates every number downstream.

It also means any BEIR-format dataset drops straight into the eval harness.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Query(BaseModel):
    query_id: str
    query_text: str
    source: str
    # e.g. train / dev / test — the harness filters on this so you never evaluate on train.
    split: str | None = None


class Qrel(BaseModel):
    """One (query, document) relevance judgment.

    `gain` is what NDCG consumes. `label` keeps whatever the source called it, because the
    label -> gain mapping is a convention rather than a law: ESCI's
    Exact/Substitute/Complement/Irrelevant -> 1.0/0.1/0.01/0.0 is the common choice, but
    keeping the raw label means a different mapping can be tried without re-ingesting
    millions of judgments.
    """

    query_id: str
    doc_id: str
    gain: float
    label: str | None = None
    source: str = ""

    def to_trec(self) -> str:
        """`query_id 0 doc_id gain` — the column of zeros is the unused TREC iteration field."""
        return f"{self.query_id}\t0\t{self.doc_id}\t{self.gain}"


class JudgmentSet(BaseModel):
    """A queries + qrels pair, which is the unit the eval harness actually runs against."""

    source: str
    queries: list[Query] = Field(default_factory=list)
    qrels: list[Qrel] = Field(default_factory=list)

    def to_ranx(self) -> dict[str, dict[str, float]]:
        """Shape `ranx.Qrels` expects: {query_id: {doc_id: gain}}."""
        out: dict[str, dict[str, float]] = {}
        for qrel in self.qrels:
            out.setdefault(qrel.query_id, {})[qrel.doc_id] = qrel.gain
        return out

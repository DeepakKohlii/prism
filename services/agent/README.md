# prism-agent — Phase 3

Not implemented yet. Decisions recorded so the implementation doesn't re-litigate them.

## What it is

An LLM tool loop over `prism-search`. The agent gets function definitions and decides which to call:

- `search_products(query, filters)`
- `filter_results(...)`
- `compare_products(ids)`
- `get_product_details(id)`
- `search_by_image(image)` — added in Phase 6, and the piece that makes the two demos into one

## Three non-negotiables

**Tools, not prompt stuffing.** The alternative — dump 50 products into the context and ask the model to pick — doesn't scale past a page of results, hallucinates products that aren't in the catalog, and can't act. The distinction is what a senior reviewer looks for.

**Every product mentioned must come from a retrieval result**, never from model memory. This is the difference between a shopping agent and a liability.

**Multi-turn state**, so `"cheaper"` and `"compare the top two"` resolve against the previous turn rather than starting a fresh search.

## Why it doesn't wait for image search

The agent needs *lexical* retrieval, not vector retrieval — "black leather sofa under $500" is a text query with filters. So it only depends on Phase 1, and it gets built while the CLIP embedding job churns in the background. The embed job is wall-clock-bound, not effort-bound.

## Note on scope

Building this also delivers part of the query-understanding work for free: intent detection and entity extraction *are* the agent's tool-call arguments. What it won't have is a measured NDCG behind it — that needs the ESCI sidecar, which is deferred. See [docs/PLAN.md](../../docs/PLAN.md) §6.

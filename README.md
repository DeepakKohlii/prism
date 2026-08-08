# Prism

**Multimodal product discovery — search by image and an AI shopping agent, retrieved entirely with Apache Solr.**

Two things this is built to demonstrate:

1. **Search by image** — photograph or upload a product, get visually similar catalog items back. CLIP embeddings in Solr's HNSW index, with a DINOv2 reranking stage.
2. **AI shopping agent** — discover, compare, and decide through conversation. An LLM tool loop over the same retrieval API.

They compose: photograph a chair, then ask *"find me something like this but cheaper, in oak."*

Everything runs on real public data with real relevance judgments. Nothing is synthesised.

---

## Status

Phase 1 of 6. Honest state of things:

| | |
|---|---|
| ✅ | Ingest adapter framework + ABO catalog (147k products) |
| ✅ | Solr 9.10.1 schema, HNSW vector field, lexical retrieval API |
| ✅ | Bring-your-own-catalog and bring-your-own-judgments via YAML |
| 🔜 | CLIP embeddings and `{!knn}` visual search (Phase 2/4) |
| 🔜 | Shopping agent (Phase 3) |
| 🔜 | Recall@10 eval harness (Phase 5) |
| 🔜 | DINOv2 rerank, query-time detection, hybrid RRF (Phase 6) |

Full plan: [docs/PLAN.md](docs/PLAN.md). Why each model and library, and what was rejected: [docs/STACK.md](docs/STACK.md).

---

## Quickstart

Requires Python 3.11+, Java 11+, and about 2GB of disk. **No Docker.**

```bash
make up
```

That creates a venv, downloads and starts Solr 9.10.1, creates the core, and indexes 2,000 ABO products (~3 minutes). Then:

```bash
make search-api
curl 'localhost:8010/search?q=blue+velvet+sofa&limit=3'
```

```
Q 'blue velvet sofa'  total=3  took=16ms
  [22.32] Amazon Brand – Rivet Eva Mid-Century Modern Tufted Velvet Down-Filled Sofa
           brand=Rivet color=Blue cat=Furniture/Living Room Furniture
```

For the full 147k catalog, `make abo` instead of `make abo-smoke`. `make help` lists everything.

---

## Architecture

```
                    ┌──────────────┐
   user photo ─────▶│    embed     │  CLIP 512-d  (+ DINOv2 rerank, open-vocab detect)
                    └──────┬───────┘
                           │ vector
   text query ────────────▶│
                    ┌──────▼───────┐
                    │    search    │  lexical (BM25) · visual ({!knn}) · hybrid (RRF)
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │  Solr 9.10   │  one engine: BM25 + HNSW + facets + filters
                    └──────▲───────┘
                           │
                    ┌──────┴───────┐
   datasets ───────▶│    ingest    │  adapters → CatalogDoc → parquet → Solr
                    └──────────────┘
```

```
services/ingest    adapters, ETL, Solr loading
services/embed     CLIP + DINOv2 + detector; batch CLI and HTTP    (Phase 2)
services/search    retrieval API over Solr
services/agent     LLM tool loop                                    (Phase 3)
services/web       Next.js storefront                               (Phase 3)
packages/contracts CatalogDoc · Qrel · Event · search API models
solr/configsets    schema.xml, solrconfig.xml — reviewable in a PR
```

### Why Solr for vectors instead of a vector database

Not because Solr's HNSW beats Qdrant or FAISS — it probably doesn't. The reason is **unification**. With a separate vector store you must solve cross-system filtering ("nearest neighbours, but only in-stock items under ₹5000"), consistency between two stores, and two deployment surfaces. Solr keeps BM25, faceting, filtering, and ANN over one document in one engine.

Three constraints that follow from that choice, all visible in [`schema.xml`](solr/configsets/prism_catalog/conf/schema.xml):

- **512 dimensions**, because Lucene 9.x caps HNSW vectors at 1024 and CLIP ViT-B/32 leaves headroom while halving index size against a 768-d model.
- **`dot_product` requires unit-normalized vectors**, so normalization happens once in `prism-embed` and index-time and query-time vectors can never disagree.
- **Solr has no native RRF**, so hybrid fusion is implemented in the API layer. Twelve lines, and owning it means being able to explain it.

---

## Bring your own data

The three ingest contracts are the extensibility story. Adding a catalog — or a catalog *with its own relevance judgments* — needs a config file, not a pull request:

```yaml
# datasets/my_catalog.yaml
source: my_catalog
kind: catalog
type: csv
path: data/raw/my_catalog.csv
mapping:
  id:            sku
  title:         product_name
  price:         { field: mrp, transform: to_float }
  category_path: { field: cat, transform: 'split("/")' }
```

```bash
prism-ingest normalize --dataset my_catalog --limit 100   # check the mapping
prism-ingest load      --dataset my_catalog
```

Judgments use the **TREC qrels layout** rather than a bespoke format, so `ranx` / `pytrec_eval` compute the metrics. Hand-rolled NDCG gets tie handling, missing-doc handling, and the ideal-DCG denominator subtly wrong, and a wrong metric quietly invalidates every number downstream. It also means any BEIR-format dataset drops straight in.

See [`datasets/example_catalog.yaml`](datasets/example_catalog.yaml) and [`datasets/example_judgments.yaml`](datasets/example_judgments.yaml).

---

## Data and licensing

**Amazon Berkeley Objects (ABO)** — ~147k products, ~398k images, **CC BY-NC 4.0, non-commercial use only**. Chosen over the alternatives for one property: multiple images per product, which is what makes honest image-search ground truth possible (query with image A, the target is the other images of the same `item_id`). Without it the headline feature can only be eyeballed, never measured.

**Known gap: ABO carries no price.** Every document currently has `price=None`, and nothing is invented to fill it. ABO's `item_id` is the Amazon ASIN, so the Amazon Reviews dataset is a candidate real source for both price and a popularity prior — pending a coverage check, since ABO skews to Amazon private-label brands. See [docs/PLAN.md](docs/PLAN.md) §5.3.

**No synthetic data.** No fabricated relevance labels, no simulated click logs, no padded vectors. Where a signal is missing it stays missing and is documented as missing.

---

## Development

```bash
make setup          # venv + editable installs
make test           # pytest
make solr-recreate  # wipe and rebuild the core after a schema change
make clean-all      # remove venv, Solr, and all downloaded data
```

Solr runs from a pinned tarball in `.solr/`, with its index in `.solr/home/` — separate from the distribution, so you can wipe the index without re-downloading. Homebrew only carries Solr 8.11 and 10.0; 9.x is what essentially all documentation and production e-commerce search targets.

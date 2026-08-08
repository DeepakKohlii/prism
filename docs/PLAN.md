# Prism — Multimodal Product Discovery Platform

> Search by image, LLM query understanding, an AI shopping agent, and a self-service
> knowledge platform — retrieved entirely with Apache Solr.

This document is the build plan. Nothing is implemented yet.
Stack rationale — *why* each model and library, and what we rejected — lives in `STACK.md`.

---

## 0. Decisions locked

| Decision | Choice |
|---|---|
| Project name | **Prism** (folder `search-by-image` → `prism`) |
| Storefront catalog | **ABO only** — one catalog, everything runs on it |
| Benchmark sidecar | **Amazon ESCI** — separate collection, text-only, eval use only |
| Behavioral data | Real interaction data only — source decided by §5.3 |
| **Synthetic data** | **None.** Real catalogs, real judgments, real signals only |
| Ingest | **Pluggable.** Any catalog, any judgment file, any event log — via adapters |
| Search engine | **Apache Solr 9.x only** — lexical *and* vector (`DenseVectorField` + HNSW) |
| Embedding (recall) | CLIP ViT-B/32, **512-d**, shared image/text space |
| Embedding (rerank) | DINOv2, top-100 only |
| Detection | Open-vocabulary (OWLv2 / GroundingDINO), **query-time only** |
| **Scope** | **Two demos first: image search + shopping agent.** Everything else deferred (§6) |
| Repos | 5 service repos + 1 thin umbrella repo |
| Compute | Device-agnostic: `cuda` → `mps` (Apple Silicon) → `cpu`, resumable |

### The two architectural decisions worth remembering

**Detection runs at query time, never at index time.** Catalog images are studio shots — one
product, white background, already effectively cropped. User photos are the cluttered ones.
This removes detection from the batch pipeline entirely.

**Retrieval is two-stage.** CLIP is *category-level* (it will happily return a different black
sneaker); DINOv2 is *instance-level*. Cheap CLIP recall over the whole catalog, expensive
DINOv2 precision over the top-100. See `STACK.md` §1.2.

---

## 1. Data

### 1.1 One catalog, two sidecars

**ABO (Amazon Berkeley Objects) is the storefront.** ~147k products, ~398k images,
`s3://amazon-berkeley-objects/`, CC BY-NC 4.0.

It was chosen over the alternatives for one specific property: **multiple images per product.**
That gives free, honest image-search ground truth — query with image A, the target is the other
images of the same `item_id`. Without it you cannot measure the headline feature at all, only
eyeball it. That matters more than anything the other datasets offer.

Practical notes: use `images/small/` (max 256px — CLIP resizes to 224 anyway, so the full-res
set is wasted bandwidth); metadata is 16 gzipped JSON shards; values are multilingual with a
`language_tag`, so filter `en_US` or titles come out as a language salad.

**ESCI is a benchmark sidecar, not a catalog.** ~130k real queries, ~2.6M relevance judgments,
~1.8M products, Apache-2.0. It is parquet only — **no images, which is the entire cost of a
catalog ingest** — so it lands in its own `prism_esci` collection in under a day and never
touches the storefront schema. It buys three things nothing else can: a real NDCG@10, a real
zero-result-rate measurement, and a truthful "1M+ products" claim.

**H&M is optional.** 105k images + `transactions_train.csv` (~31.8M rows). It is a genuine
second catalog — 105k image downloads, a second normalization pass — and its signals only
attach to its own articles, so you can't take the transactions without taking the catalog. It
adds nothing to image-search ground truth (one image per article; grouping by `product_code`
only yields colorway variants, and "red shirt → blue shirt" is the wrong notion of same-product
when colour is something users search on). Take it in Phase 5 if you want behavioral signals to
be real data. See §5.3 for what to do if you skip it.

### 1.2 Three ingest contracts — this is the extensibility story

Everything above is an *instance* of one of three contracts. Bringing your own catalog, your
own relevance judgments, or your own click log means writing an adapter — or, for CSV/JSONL,
writing no code at all.

**Contract A — `CatalogDoc`**

```
id, source, title, description, brand, color, category_path[],
price, currency, attributes{k:v}, image_urls[], image_paths[],
in_stock, extra{}
```
→ `data/catalog/{source}/part-*.parquet`

**Contract B — Judgments (TREC qrels layout)**

```
queries.tsv   query_id \t query_text
qrels.tsv     query_id  0  doc_id  grade
```
`grade` is a float gain. Dataset-specific labels are mapped on ingest — ESCI's
E/S/C/I becomes 1.0 / 0.1 / 0.01 / 0.0. Keep the original label in a `label` column too, so a
different gain mapping can be tried without re-ingesting.

**Contract C — Events**

```
user_id, doc_id, event_type (view|click|cart|purchase), ts, price, qty
```
→ `data/events/{source}/part-*.parquet`

H&M transactions map to this. So does any click log you get later. Signal computation reads
only this contract, so it never knows or cares where the events came from.

### 1.3 Adapters

```python
class CatalogSource(Protocol):
    name: str
    def download(self, dest: Path) -> None: ...
    def iter_docs(self) -> Iterator[CatalogDoc]: ...

class JudgmentSource(Protocol):
    name: str
    def iter_queries(self) -> Iterator[Query]: ...
    def iter_qrels(self)   -> Iterator[Qrel]: ...

class EventSource(Protocol):
    name: str
    def iter_events(self) -> Iterator[Event]: ...
```

Adapters are registered in `datasets/*.yaml`, one file per source. ABO, ESCI, and H&M ship as
built-in adapters; they are not special-cased anywhere.

### 1.4 Bring your own data — the no-code path

The generic CSV/JSONL adapter is driven by a field-mapping YAML, so a future catalog needs a
config file, not a pull request:

```yaml
# datasets/my_catalog.yaml
source: my_catalog
kind: catalog
type: csv
path: data/raw/my_catalog.csv
mapping:
  id:            sku
  title:         product_name
  description:   long_desc
  brand:         brand_name
  price:         { field: mrp,    transform: to_float }
  category_path: { field: cat,    transform: 'split("/")' }
  image_urls:    { field: images, transform: 'split("|")' }
attributes:
  include: [material, size, gender]
```

```yaml
# datasets/my_qrels.yaml
source: my_qrels
kind: judgments
type: csv
path: data/raw/judgments.csv
mapping:
  query_id:   qid
  query_text: query
  doc_id:     sku
  grade:      { field: label, map: { perfect: 1.0, good: 0.5, bad: 0.0 } }
```

Then:

```
prism-ingest run --dataset my_catalog
prism-eval  run --collection my_catalog --judgments my_qrels
```

Images referenced by URL are fetched by a cached downloader; local paths are used as-is.

### 1.5 Why TREC/BEIR layout specifically

Adopting the standard qrels layout rather than inventing one is worth doing for three concrete
reasons:

1. **`ranx` / `pytrec_eval` compute the metrics for you.** Hand-rolled NDCG is a classic source
   of silent bugs — tie handling, missing-doc handling, and the ideal-DCG denominator are all
   easy to get subtly wrong, and a wrong metric quietly invalidates every number downstream.
2. **~15 public IR datasets drop in for free** in BEIR format. Your relevance harness becomes
   reusable beyond this project.
3. Anyone who has worked in search recognizes the format immediately, which is worth something
   when the reviewer is a search engineer.

### 1.6 Solr collections

| Collection | Docs | Vectors | Purpose |
|---|---|---|---|
| `prism_catalog` | ~147k (ABO) | `img_vec`, `txt_vec` | Storefront, image search, agent |
| `prism_esci` | ~1.8M | none | Relevance benchmarking, scale proof |
| `prism_docs` | ~2k chunks | `txt_vec` | Knowledge platform RAG |
| *(future)* | any | optional | One collection per ingested catalog |

The catalog schema carries a `source` field from day one even though there is only one source
today. It costs nothing now and means a second catalog is a new adapter plus a config entry,
not a migration.

---

## 2. Repos

Five service repos plus a thin umbrella. Separate repos read like a real service org on your
GitHub profile, but they make the project hard to actually *run* — the umbrella fixes that with
one `docker compose up`, and it's the single link that goes on the resume.

```
prism            # umbrella: docker-compose, architecture docs, eval charts, README
prism-ingest     # adapter framework + built-in ABO / ESCI / H&M adapters + signals
prism-embed      # CLIP + DINOv2: batch CLI and online FastAPI service
prism-search     # Solr configsets + retrieval API (lexical / knn / hybrid) + eval harness
prism-brain      # LLM layer: query understanding, agent tools, knowledge RAG
prism-web        # Next.js storefront: camera & upload, SERP, compare, chat
```

---

## 3. Service specs

### 3.1 `prism-ingest`

A small plugin framework, not a pile of scripts. Every pipeline is resumable and writes
parquet to a local `data/` lake before anything touches Solr — so a failed Solr load never
costs you a re-download.

- `download` → raw files, cached, checksummed
- `normalize` → adapter → `CatalogDoc` / `Qrel` / `Event` parquet
- `signals` → events → per-doc `pop_score` (see §5.3)
- `load` → parquet + vectors → Solr

The H&M events pipeline streams `transactions_train.csv` in chunks. 31.8M rows will exhaust
memory if read whole.

### 3.2 `prism-embed`

- **CLIP ViT-B/32 → 512-d**, image and text in one space, so `"red leather sofa"` KNNs directly
  against `img_vec` with no captioning step. 512-d also sits safely under Lucene's 1024-d cap.
- **DINOv2** for reranking the top-100 — instance-level discrimination is exactly what CLIP
  lacks. Added in Phase 3 *after* CLIP-only numbers exist, so the ablation proves it earned its
  place.
- **Open-vocab detector** (OWLv2 / GroundingDINO) on the query path only. Class prompts are
  derived from the catalog's own `product_type` taxonomy, so they update when the catalog does.
- Device resolution `cuda → mps → cpu`. On Apple Silicon, ~150k ABO images on MPS is roughly
  1–3 hours.
- **Checkpointed in SQLite, keyed by doc id.** Non-negotiable — an unresumable multi-hour job
  will be interrupted and you will lose the run.
- **L2 normalization happens here**, at the boundary, so index-time and query-time vectors can
  never disagree.

### 3.3 `prism-search`

Solr configsets plus a FastAPI retrieval API. The technical center of the project.

```xml
<fieldType name="knn_512" class="solr.DenseVectorField"
           vectorDimension="512" similarityFunction="dot_product"
           knnAlgorithm="hnsw" hnswMaxConnections="16" hnswBeamWidth="100"/>
<field name="img_vec" type="knn_512" indexed="true" stored="false"/>
<field name="txt_vec" type="knn_512" indexed="true" stored="false"/>
```

Three modes on one API: `/search/visual` (`{!knn}` + `fq` facets), `/search/lexical` (edismax,
`bf` boost on `pop_score`), `/search/hybrid` (both in parallel, fused with **RRF** in the API
layer — Solr has no native RRF).

The **eval harness lives here** (`eval/`), not in a notebook, and reads the §1.2 contracts — so
it runs against ESCI today and against any future judgment file with no code change.

### 3.4 `prism-brain`

Claude-based. `claude-sonnet-5` on the hot path, `claude-opus-5` for offline eval.

1. **Query understanding** — raw query → `{intent, entities, expansions}` → compiled to edismax
   + `fq`. Cached hard on normalized query string; an 800ms LLM call on every search is a demo,
   not a product.
2. **Shopping agent** — tool-using loop over `prism-search`. Tools, not a stuffed prompt.
   Multi-turn state so "cheaper" resolves against the previous turn. Every product mentioned
   must come from a retrieval result, never from model memory.
3. **Knowledge platform** — project docs + dataset schemas → `prism_docs` → RAG, refreshed on
   commit. Doubles as this project's own documentation site.

### 3.5 `prism-web`

Next.js. Camera capture and drag-drop upload, detected-object chips to pick what to search,
SERP with facets and a visual/lexical/hybrid toggle (showing the difference *is* the demo),
PDP, compare view, agent chat panel.

---

## 4. Ranking

```
final = w1 · rrf(bm25_rank, knn_rank) + w2 · pop_score + w3 · exact_title_match
```

Weights tuned on the ESCI dev split, reported with an **ablation table**. An ablation table is
what turns "improved relevance" from a claim into evidence.

BM25 returns ~14.7 and cosine returns ~0.83 — different units, different scales, shifting per
query. They cannot be added directly. RRF discards scores and fuses ranks:
`Σ 1/(k + rank_i)`, `k=60`.

---

## 5. Metrics

Every number on the resume must be reproducible by `make eval`. No exceptions.

| Bullet | Metric | Method |
|---|---|---|
| Search by image | **Recall@1 / @10, mAP** | ABO products with ≥2 images, held out |
| Image robustness | Recall@10 under perturbation | Crop / rotate / brightness / clutter on the query |
| Two-stage retrieval | Recall@10 delta | CLIP only vs. CLIP + DINOv2 rerank |
| Query understanding | **NDCG@10** | ESCI test split, gains E=1.0 S=0.1 C=0.01 I=0.0 |
| Zero-result reduction | **% queries returning 0 docs** | Same set, baseline vs. LLM-rewritten |
| Behavioral ranking | NDCG@10 delta | With and without `pop_score` |
| ANN quality | **recall vs. brute force** | HNSW is approximate — measure it, don't assume it |
| Scale | **p50 / p95 latency** | 1.8M lexical docs, 147k image vectors, under load |

If a measured number lands below what the resume currently claims, **change the resume.** A
number you can reproduce live in an interview beats a bigger one you can't.

### 5.3 Behavioral signals, with no synthetic data allowed

**Constraint: nothing is generated. Every number in the demo traces back to a real dataset
with real judgments.** That rules out the simulated click log / counterfactual-LTR approach
entirely — it was a good story, but it is fabricated data and it is out.

It also means `pop_score` needs a real interaction source. Three candidates, in the order to
try them:

**Option A — Amazon Reviews joined to ABO by ASIN.** ← try this first

ABO's `item_id` *is* the Amazon ASIN. The Amazon Reviews dataset (McAuley Lab / UCSD) carries
ASIN, star rating, and timestamp. If they join, you get review count, average rating, and
recency — a real popularity prior **on the catalog you are already using**, with no second
catalog and no image downloads.

The risk is coverage: ABO is heavily Amazon private-label (Rivet, Stone & Beam, AmazonBasics,
Amazon Collection). Those products do carry reviews, but the join rate is an empirical question
and must be measured before anything is built on it. **This is a one-day spike, not a
commitment:** pull the ASIN column from both, intersect, report the coverage percentage. If
coverage is decent, this is strictly the best option. If it is thin, fall back.

Note what this signal *is*: a popularity/quality prior from reviews, not a click log. Say that
plainly rather than calling it "user behavior."

**Option B — H&M.** Real purchases, 31.8M of them, unambiguously behavioral. The cost is a full
second catalog: 105k image downloads, a second normalization pass, and a storefront that now
sells sofas and t-shirts. Take it if Option A's coverage comes up short and the behavioral
bullet matters to you.

**Option C — drop the behavioral half of the bullet.** Ship query understanding on ESCI alone,
with real NDCG and real zero-result numbers, and say the ranking work is lexical + semantic
fusion. Honest, smaller, and still fully measured.

### 5.4 One judgment call on the robustness test

The perturbation test (crop / rotate / brightness on query images) *transforms* real catalog
images rather than fabricating them — the products, the images, and the ground truth are all
real. I'd consider that within your constraint, since it is a standard robustness protocol and
invents no relevance judgment. But it does create input files that did not ship with the
dataset, so label it clearly in the README as a transformation of ABO images. If you'd rather
keep the line absolutely clean, drop this row and keep the plain Recall@10 on unmodified
held-out images.

---

## 6. Phases

Two demos are in scope: **search by image** and the **AI shopping agent**. Everything else is
parked until those are working and we decide it's worth it.

### Track 1 — ship the two demos

| Phase | Deliverable | Repo(s) |
|---|---|---|
| **1** | Adapter framework + ABO ingested + **lexical search on 147k** | `prism-ingest`, `prism-search` |
| **2** | **Start the CLIP batch embed job.** Runs 1–3h on MPS, unattended | `prism-embed` |
| **3** | **Shopping agent** — tools over the search API, multi-turn, chat UI *(built while Phase 2 runs)* | `prism-brain`, `prism-web` |
| **4** | **Image search** — `img_vec` into Solr, `{!knn}` endpoint, upload UI + **manual crop box** | `prism-search`, `prism-web` |
| **5** | Recall@10 harness on ABO multi-image ground truth — the one number that backs the demo | `prism-search` |
| **6** | Quality: DINOv2 rerank → auto-detection → hybrid RRF, **each measured against Phase 5** | `prism-embed`, `prism-search` |

**Phase 1 is shared foundation** — both demos need the catalog in Solr, and the agent needs
*lexical* search, not vector search. So the agent is genuinely cheaper to build than image
search, and it does not have to wait for it.

**Phase 2 before Phase 3 is deliberate.** The embed job is wall-clock-bound, not effort-bound —
it just churns. Kick it off the moment the catalog exists and build the agent while it runs,
rather than sitting and watching a progress bar.

**Manual crop before auto-detection (Phase 4, not 6).** For a live demo where someone
photographs a real object, cropping is what makes results good — but a drag-a-box UI gets most
of that benefit for zero model work. Ship that, then replace it with the open-vocab detector
once the rest works.

### The demo the two features make together

They aren't two separate demos. **Photograph a chair → results → "find me something like this
but cheaper, and in oak"** — the agent picks up the visual result as conversation context. A
multimodal shopping agent is a materially better story than either half alone, and it costs
nothing extra once both exist: the agent just gets one more tool, `search_by_image`.

Build toward that as the closing demo.

### Deferred — revisit only after Track 1 works

| | Why it's parked |
|---|---|
| ESCI sidecar, NDCG, zero-result | Supports the *query understanding* bullet, not either chosen demo |
| Behavioral signals (§5.3) | Same — and it needs the ASIN-coverage spike first |
| Knowledge platform | Independent of both demos |
| Scale benchmark | Only meaningful once ESCI is in |
| Fine-tuning YOLO / CLIP | Learning goal, not demo material |

Worth knowing: **building the agent gets you part of the query-understanding bullet for free.**
Intent detection and entity extraction are what the agent's tool-call arguments already are —
you just won't have a measured NDCG behind it until ESCI lands.

---

## 7. Risks

- **ABO is CC BY-NC 4.0.** Portfolio use is fine. State it plainly in every README.
- **HNSW recall is not guaranteed.** Measure against brute force or your Recall@10 number is
  measuring two things at once and you won't know which one moved.
- **31.8M-row CSV** (if H&M) will exhaust memory if read whole. Chunked streaming from day one.
- **MPS + torch version drift** occasionally breaks CLIP inference. Test the CPU fallback;
  don't assume it.
- **1.8M docs on a laptop Solr** needs heap tuning (~4GB) and a single shard. Budget an
  afternoon in Phase 4.
- **Ultralytics YOLO is AGPL-3.0** if you reach Phase 8. YOLOX / RT-DETR / DETR are Apache-2.0.

# Prism — Tech Stack Rationale

For every component: **what it does → why this one → what else exists and why not → what you
actually have to learn → the gotcha that will bite you.**

The goal is that you can defend every box in the architecture diagram in an interview,
including the ones you decided *not* to use.

---

## Part 1 — Search by Image

### 1.0 The pipeline, and where each model sits

```
user photo
   │
   ├─▶ [1] DETECT      find the objects, get boxes         ← YOLO / GroundingDINO / OWLv2
   │
   ├─▶ [2] CROP        one clean object per crop
   │
   ├─▶ [3] EMBED       crop → 512-d vector                 ← CLIP / SigLIP
   │
   ├─▶ [4] ANN         vector → top-100 candidates         ← Solr HNSW
   │
   ├─▶ [5] RERANK      top-100 → top-10, precisely         ← DINOv2 / geometric verification
   │
   └─▶ [6] RANK        blend with price, popularity, stock
```

Stages 1, 3, 4, 5 are four *different* model families solving four *different* problems.
The most common beginner mistake is thinking CLIP does all of it.

---

### 1.1 Detection — do we need YOLO at all?

**What object detection does:** takes an image, returns a list of `(box, class, confidence)`.
It answers *"what is in this picture and where."* It does **not** tell you which product it is —
it tells you "there is a chair, at these pixel coordinates."

**Why you need it here.** Consider a user photographing a living room to find the sofa. The
photo contains a sofa, a rug, a lamp, a plant, a wall, and a window. If you embed that whole
image, CLIP gives you one vector that means *"a photo of a living room"* — and you retrieve
other living-room photos, not that sofa. Detection lets you cut the sofa out and embed only
the sofa. **This single step is usually worth more retrieval accuracy than upgrading the
embedding model.**

It also unlocks the Google Lens UX: dots on each detected object, user taps one, you search
for that.

#### The insight that shapes the architecture

**You need detection at query time, not at index time.**

Catalog images (ABO, H&M) are studio shots — one product, centered, white background,
already effectively "cropped." Running detection over 250k catalog images buys you almost
nothing. User photos are cluttered, angled, badly lit, and contain many objects.

So: **index the whole catalog image; detect-and-crop only the incoming query.** That halves
the work and removes detection from the batch pipeline entirely.

This asymmetry has a name — the **domain gap** (studio catalog images vs. real-world consumer
photos; the literature calls the fashion version *street-to-shop*). Cropping is your cheapest
mitigation for it. It is also why raw CLIP similarity scores look disappointing on real photos
and fine on catalog-to-catalog tests.

#### "YOLO datasets aren't sufficient, we need to train it" — you're right, and here's the exact shape of the problem

Stock YOLO is trained on **COCO: 80 classes.** Check them against your catalog:

| Your catalog | COCO coverage |
|---|---|
| ABO furniture/home | **Good** — chair, couch, bed, dining table, tv, laptop, vase, potted plant, clock, book, bottle, cup |
| Fashion accessories | **Partial** — handbag, backpack, suitcase, tie, umbrella |
| **H&M clothing** | **None.** COCO has `person`. It has no shirt, dress, trousers, skirt, jacket, shoes. |

So COCO-YOLO handles roughly your ABO half and fails your H&M half. You have three ways out,
and I'd take the third.

**Option A — fine-tune YOLO on a fashion detection dataset.**

- **DeepFashion2** — ~491k images, 13 clothing categories with boxes + landmarks. The
  standard choice. Research-only license, requires a request form to get the download.
- **Fashionpedia** — ~48k images, 46 fine-grained apparel categories with segmentation masks.
- **ModaNet** — ~55k street images, 13 categories.

Cost: dataset access request, a training run (a few GPU-hours), an mAP evaluation, and a model
you now own and must maintain. **Educationally this is the most valuable option** — you'd
learn anchor boxes, IoU, NMS, mAP@0.5:0.95, augmentation, and the whole detection training
loop. If your goal is to *learn*, do this in a later phase as a deliberate exercise.

**Option B — two detectors.** COCO-YOLO for furniture, fine-tuned model for fashion. Routing
complexity for little gain. Skip.

**Option C — open-vocabulary detection: no training at all.** ← *my recommendation for the build*

Open-vocab detectors take **text prompts** instead of a fixed class list. You pass
`"shirt. dress. shoes. sofa. lamp. handbag."` and get boxes back. They work by aligning a
detector's region features with a CLIP-like text encoder — which is exactly the trick that
makes them zero-shot.

| Model | Notes | License |
|---|---|---|
| **GroundingDINO** | Strongest zero-shot quality; heavier, ~100-300ms/image on GPU | Apache-2.0 |
| **OWLv2** (Google) | Clean HuggingFace integration, easy to run | Apache-2.0 |
| **YOLO-World** | Open-vocab *and* real-time — the speed/quality compromise | check license before use |

Your class vocabulary is then **derived from your own catalog taxonomy** — ABO `product_type`
+ H&M `product_type_name` give you the prompt list for free, and it updates automatically when
the catalog does. A fine-tuned YOLO would need retraining for a new category.

#### The YOLO licensing trap

**Ultralytics YOLOv8/v11 is AGPL-3.0.** For an open-source portfolio repo that is fine. But
AGPL is viral over network use — if you ever put this behind a hosted API in a commercial
setting, you'd have to open-source the service. Permissive alternatives: **YOLOX (Apache-2.0)**,
**RT-DETR (Apache-2.0)**, **DETR (Apache-2.0)**. Knowing this distinction is a genuine
signal of production experience; most candidates have never checked.

#### Also worth knowing: SAM (Segment Anything)

**SAM / SAM 2** (Meta, Apache-2.0) does *class-agnostic segmentation* — it outputs pixel masks
for "everything," or for whatever point you click. It doesn't name objects. Two real uses:
tap-to-select in the UI, and masking the background out of a crop before embedding (which
narrows the domain gap further than a rectangular box does). It's heavy. Treat as a stretch
goal.

#### What to actually learn here

Bounding-box formats (xyxy vs. xywh vs. normalized), **IoU**, **NMS** and why duplicate boxes
appear without it, **mAP@0.5** vs **mAP@0.5:0.95**, confidence thresholding, and why a
detector trained on one image distribution degrades on another.

---

### 1.2 Embeddings — CLIP vs SigLIP vs DINOv2

**What an embedding model does:** maps an image to a fixed-length vector such that *similar
images land near each other*. All of retrieval rests on what that model was trained to
consider "similar" — and the three candidates were trained to consider **different things
similar.** That is the whole decision.

#### CLIP (OpenAI, 2021)

Two encoders — one for images, one for text — trained contrastively on ~400M image/caption
pairs to put a photo and its caption at the same point in space.

- ViT-B/32 → **512-d**
- Weights are MIT-licensed
- **Superpower: image and text share one space.** A text query embeds into the same space as
  your image vectors, so `"red leather sofa"` can KNN directly against `img_vec` with no
  captioning step. You get semantic text search for free from the image index.
- **Weakness: it's category-level, not instance-level.** It was trained on alt-text, which
  describes *kinds* of things ("a black running shoe"), not *particular* things. So it will
  confidently return a different black running shoe. For "find me *this exact* product,"
  that's precisely the wrong failure mode.

#### SigLIP (Google, 2023) / SigLIP 2 (2025)

Same idea, better loss. CLIP's softmax contrastive loss normalizes across every pair in the
batch, so it needs enormous batches and cross-device coordination. SigLIP replaces it with a
**pairwise sigmoid loss** — each pair is judged independently. Simpler, scales better, trains
well at smaller batch sizes, and generally beats CLIP at equal model size.

- Base → **768-d**, Apache-2.0
- Same category-level limitation as CLIP — it's a better-trained model of the same idea.

#### DINOv2 (Meta, 2023)

**Self-supervised, vision only, no text.** Trained by self-distillation on images alone —
never told what anything is called. What comes out is a feature space organized by *visual
structure*: texture, shape, pattern, part layout.

- ViT-B/14 → **768-d**; re-licensed to Apache-2.0 (verify before you rely on it)
- **Superpower: instance-level retrieval.** It reliably separates *this* chair from a
  visually similar different chair. This is the actual Google Lens task.
- **Weakness: no text tower.** No text→image search from that space, ever. It is a pure
  image-to-image model.

#### The decision

Don't pick one. **Use two, in a two-stage cascade** — and this is the most interesting design
decision in the whole project:

| Stage | Model | Job | Why this model |
|---|---|---|---|
| **Recall** | CLIP ViT-B/32, 512-d, in Solr HNSW | 250k → top-100 | Cheap, small index, fits Lucene's ≤1024-d cap, and gives free text→image |
| **Precision** | DINOv2, on the fly over 100 crops | top-100 → top-10 | Instance-level discrimination is exactly what CLIP lacks |

This mirrors how real retrieval systems are built — a cheap recall-oriented first stage over
everything, an expensive precision-oriented second stage over a short list. You only pay
DINOv2's cost on 100 images per query, not 250k. And the ablation ("recall@10 with CLIP only
vs. CLIP + DINOv2 rerank") is a concrete number for your README.

Start with CLIP alone in Phase 2 so you have a working system, then add the reranker in Phase
3 and **measure the delta.** That ordering is deliberate: it means you can prove the second
stage earned its place.

#### Alternatives you should be able to dismiss on the spot

- **Caption-then-search (BLIP-2 etc.)** — describe the image with a captioning model, then run
  a text search. Naive and lossy: a caption is ~15 words, an embedding is 512 numbers.
  Everything fine-grained — exact shade, pattern, stitching — is destroyed. Also slow.
- **SIFT/ORB local features + RANSAC geometric verification** — the pre-deep-learning method,
  and *still better than embeddings* for rigid, textured, flat objects: book covers, logos,
  packaging, artwork. Early Google Goggles worked this way. Legitimately worth adding as a
  third rerank stage for rigid categories. Don't dismiss it as obsolete — it isn't.
- **Perceptual hashing (pHash)** — near-duplicate detection only. Useless for retrieval, but
  genuinely useful in your ETL for de-duplicating catalog images. Use it there.
- **Fine-tuned metric learning (ArcFace / triplet loss)** — the "if I had labeled data" answer.
  **And you do have labels:** ABO products with multiple images give you free positive pairs
  (two photos of the same item), and H&M co-purchase data gives you weak similarity signal.
  Fine-tuning CLIP on ABO's multi-image pairs is a real, achievable improvement and a strong
  late-phase deliverable. Log it as a stretch goal.

#### What to actually learn here

Contrastive learning and InfoNCE, why cosine similarity needs L2-normalized vectors, what a
`[CLS]` token / pooled embedding is, why 512-d vs 768-d is a memory/quality tradeoff, and the
difference between **category-level** and **instance-level** similarity. That last distinction
is the conceptual core of this entire project.

---

### 1.3 ANN retrieval — Solr HNSW

**What ANN does:** exact nearest-neighbour search over 250k vectors means 250k dot products
per query. ANN trades a small amount of recall for orders-of-magnitude speed.

**HNSW** (Hierarchical Navigable Small World) builds a layered proximity graph. Search enters
at a sparse top layer, greedily walks toward the query, descends. Two parameters you must
understand:

- `hnswMaxConnections` (Lucene's `M`) — edges per node. Higher = better recall, more memory.
- `hnswBeamWidth` (`efConstruction`) — candidates considered while building. Higher = better
  graph, slower indexing.

Then at query time, `topK` interacts with search-time beam width. **Recall is not free and
not guaranteed** — you must measure it against brute-force ground truth. That's a job for the
eval harness, not an assumption.

**Why Solr rather than a dedicated vector DB.** Not because Solr's HNSW is better — Qdrant or
FAISS would likely beat it in isolation. The reason is **unification**: with a separate vector
DB you must solve cross-system filtering ("KNN, but only in-stock items under ₹5000"),
consistency between two stores, and two deployment surfaces. Solr keeps BM25, faceting,
filtering, and ANN in one engine over one document. That's the honest architectural argument,
and it's also why Netcore/Unbxd-style stacks look like this.

**Alternatives, briefly:** Elasticsearch/OpenSearch (kNN *plus* native RRF — arguably a better
fit, but Solr is the constraint and it's what the e-commerce search world actually runs);
Vespa (best-in-class hybrid ranking, steep learning curve); Qdrant/Weaviate/Pinecone
(vector-only, so you'd still need Solr alongside — two systems, not one).

**Gotchas.** Lucene 9.x caps vector dimension at **1024** — this is why 512-d CLIP was chosen,
not an accident. `dot_product` requires unit-normalized vectors and Solr will reject or
misrank otherwise, so normalize once in `prism-embed` and never again. HNSW deletions are
expensive — bulk reindex rather than incrementally delete. And 1.8M × 512 × 4 bytes ≈ 3.7GB,
which is exactly why ESCI is indexed text-only. If you ever do need vectors at that scale,
look at Solr's `BYTE` vector encoding (int8 quantization, ~4× smaller, small recall cost).

---

## Part 2 — Hybrid ranking

### 2.1 Why you can't just add the scores

BM25 returns something like `14.7`. Cosine similarity returns `0.83`. These are different
units on different scales with different distributions, and the scales shift per query. Adding
or weighting them directly is meaningless — a fact worth stating out loud in an interview,
because a lot of people do it anyway.

### 2.2 Reciprocal Rank Fusion

Throw the scores away, keep the **ranks**:

```
RRF(d) = Σ  1 / (k + rank_i(d))          k = 60 by convention
```

Scale-free, no tuning, no normalization, and surprisingly hard to beat. `k=60` comes from
Cormack et al. (2009) and mostly just damps the influence of the very top ranks.

**Solr has no native RRF** (Elasticsearch does), so you implement it in `prism-search`. Good —
it's twelve lines, and owning it means you can explain it.

### 2.3 Behavioral signals

`pop_score` from H&M's 31M transactions, applied as an edismax `bf` boost or a re-rank query.
The thing to be careful about: **popularity boosting creates a feedback loop.** Popular items
rank higher, so they get more clicks, so they rank higher still. Real systems counter this
with exploration and position-bias correction. You won't build that — but *knowing* it is the
difference between having used a ranking signal and understanding one.

---

## Part 3 — LLM query understanding

**What it does:** `"cheap black leather sofa for small living room"` →
`{intent: browse, category: sofa, color: black, material: leather, price_intent: low}`
→ compiled into an edismax query plus `fq` filters.

**Why an LLM rather than Solr's built-ins.** Solr already has SynonymGraphFilter, spellcheck,
and a suggester. Those are static dictionaries — they map token to token. They cannot handle
*compositional* intent ("for a small living room" implying a size constraint), never-before-seen
tail queries, or attribute extraction that depends on context. That's the argument, and it's
also why you should keep the Solr features on: the LLM handles the tail, the dictionaries
handle the head faster and cheaper.

**The real engineering problem is latency and cost**, not quality. An 800ms LLM call on every
search is a demo, not a product. Mitigations, in order: cache aggressively on normalized query
string (head queries are a tiny set with enormous volume), skip the LLM when the lexical path
already returns confident results, and use a small fast model with a strict output schema.

**Alternatives:** classic NER + a dictionary (fast, cheap, brittle on tail); a fine-tuned small
classifier (fast, needs labeled data); query rewriting learned from click logs (what large
shops actually do, needs traffic you don't have).

**Measure it on ESCI** — NDCG@10 and zero-result rate, baseline vs. rewritten. If the LLM
doesn't move those numbers, you've learned something real and should say so.

---

## Part 4 — The shopping agent

**Tools, not prompt stuffing.** The agent gets function definitions — `search_products`,
`filter_results`, `compare_products`, `get_product_details` — and decides which to call. The
alternative (dump 50 products into the context and ask it to pick) doesn't scale, hallucinates
products, and can't act.

What to learn: tool/function calling schemas, multi-turn state so `"cheaper"` resolves against
the previous turn, and grounding — **every product the agent mentions must come from a
retrieval result**, never from model memory. That last one is the difference between a
shopping agent and a liability.

---

## Part 5 — Learning path

Ordered so each item is motivated by a problem you've already hit:

1. Vector search fundamentals — cosine vs. dot product vs. L2, why normalize
2. HNSW — the graph, `M`, `efConstruction`, the recall/latency curve
3. Contrastive learning — InfoNCE, CLIP's training objective, SigLIP's sigmoid variant
4. Category-level vs. instance-level similarity — **the core concept of this project**
5. Object detection — IoU, NMS, mAP, anchor-based vs. DETR-style
6. Open-vocabulary detection — how CLIP's text tower removes the need to retrain
7. Two-stage retrieval — cheap recall, expensive precision
8. Rank fusion — why score addition fails, why RRF works
9. Relevance evaluation — NDCG, gain mappings, recall@k, building honest ground truth
10. LLM query understanding — schema-constrained output, caching, latency budgets

---

## Appendix — Stack summary

| Layer | Choice | Main alternative | Why not the alternative |
|---|---|---|---|
| Detection | OWLv2 / GroundingDINO (open-vocab) | Fine-tuned YOLO | COCO has zero clothing classes; open-vocab needs no training and follows the catalog taxonomy |
| Detection (learning goal) | YOLO fine-tuned on DeepFashion2 | — | Do this later, deliberately, to learn the training loop |
| Embedding (recall) | CLIP ViT-B/32, 512-d | SigLIP 768-d | 512-d halves the index; CLIP's shared text space gives free text→image |
| Embedding (rerank) | DINOv2 | CLIP alone | CLIP is category-level; instance-level is the actual task |
| ANN | Solr HNSW | Qdrant / FAISS | Unified filtering + BM25 + facets in one engine |
| Fusion | RRF in the API | Score addition | BM25 and cosine are not comparable scales |
| Behavioral | H&M purchase priors | Synthetic popularity | Real data; and it makes the resume bullet true |
| Query understanding | LLM + cache | Solr synonyms/spellcheck | Static dictionaries can't do compositional intent — keep both |
| Search engine | Solr 9 | Elasticsearch | Project constraint, and it's what e-commerce search actually runs |

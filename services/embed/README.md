# prism-embed — Phase 2

Not implemented yet. This file records the decisions so the implementation doesn't re-litigate them.

## What goes here

| Model | Job | Why this one |
|---|---|---|
| **CLIP ViT-B/32** (512-d) | Recall: embed every catalog image, embed the query | Image and text share one space, so `"red leather sofa"` KNNs directly against `img_vec` with no captioning step. 512-d fits under Lucene's 1024-d cap and halves index size against 768-d. |
| **DINOv2** | Precision: rerank the top-100 | CLIP is *category-level* — trained on alt-text, which names kinds of things, so it will confidently return a *different* black sneaker. DINOv2 is self-supervised on images and is instance-level, which is the actual Google-Lens task. |
| **OWLv2 / GroundingDINO** | Query-time object detection | Open-vocabulary: takes text prompts instead of a fixed class list, so no training run. Class prompts come from the catalog's own `product_type` taxonomy and update when the catalog does. |

Full reasoning, including what was rejected and why: [docs/STACK.md](../../docs/STACK.md) §1.

## Two decisions that shape the implementation

**Detection runs at query time only, never at index time.** Catalog images are studio shots — one product, white background, already effectively cropped. Running a detector over 147k of them buys nearly nothing. User photos are the cluttered ones, and embedding a whole living-room photo produces a vector meaning "living room" rather than "that sofa."

**Manual crop ships before auto-detection.** A drag-a-box UI gets most of the benefit for zero model work. Auto-detection replaces it once the rest works.

## Requirements when built

- Device resolution `cuda → mps → cpu`. On Apple Silicon, ~147k ABO images on MPS is roughly 1–3 hours.
- **Checkpointed in SQLite, keyed by doc id.** Non-negotiable: an unresumable multi-hour job will be interrupted and the run will be lost.
- **L2 normalization happens here**, at the boundary, because `schema.xml` uses `dot_product`, which requires unit vectors.
- Batch CLI writes vectors to parquet; a separate loader pushes them into Solr as atomic updates, so re-embedding never requires re-ingesting metadata.

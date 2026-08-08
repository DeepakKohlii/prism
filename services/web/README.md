# prism-web — Phase 3

Not implemented yet. Next.js storefront where both demos live.

## Screens

- **Search** — text box, results grid, facets (brand / colour / category), and a **lexical / visual / hybrid toggle**. The toggle matters: showing the same query under three retrieval strategies *is* the demo, because the differences are what the whole project is about.
- **Image search** — camera capture and drag-drop upload, plus a **manual crop box** (Phase 4). Auto-detected object chips replace the manual box in Phase 6.
- **PDP** — product detail, with "visually similar" as a KNN query.
- **Compare** — side-by-side attributes.
- **Chat** — the agent panel, sharing state with the current result set so "cheaper" means cheaper *than these*.

## Why the crop box matters more than it looks

For a live demo where someone photographs a real object, cropping is what separates good results from mediocre ones — a whole cluttered scene embeds to a vector meaning "living room," not "that sofa." The drag-a-box UI gets most of that benefit for zero model work, which is why it ships before the detector.

## Notes

- Typed against `packages/contracts` search models — the API shapes are generated from the same source `prism-search` returns, so the UI can't drift from the API.
- `prism-search` runs on **:8010**, not :8000.

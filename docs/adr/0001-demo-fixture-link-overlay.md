# ADR 0001: Demo fixture link overlay as HTML comments

Status: accepted
Date: 2026-12-05
Context: SPEC §9.2–§9.4, DEMO-DATA §7, SPEC-PART2 §10

## Context

`tests/fixtures/demo/demo-calibration.json` is the authoritative source for the
20 demo page bodies and for the 74 directed edges.  The two parts contradict
each other: scanning the `pages[].body` prose produces only 52 directed edges, while
`edges[]` and each page's `links[]` declare 74.  The 22 extra edges are topology-only; the demo
acceptance scenarios (SPEC-PART2 §10) and the L0/L1 membership assertions
require all 74 edges and the resulting PageRank/HITS values.

The generator (`seed_demo_wiki.py`) is not allowed to rewrite bodies, titles,
summaries, edges, L0/L1 membership, or the calibrated page token counts
(SPEC §9.7).  It also may not add weight-bearing prose that would change BM25
or the 0-hop gate.

## Decision

The generator keeps the calibrated body verbatim and appends each missing link
as a Markdown HTML comment on one extra line:

```
<!-- [[arch]] [[cache]] -->
```

The link scanner walks the whole body, including HTML comments, so all 74
edges exist.  BM25 body preprocessing replaces HTML tags with spaces, so the
comment contributes no searchable text; prose, BM25, vectors, the gate, and
the three acceptance scenarios stay exactly as calibrated.  The comment is the
only mechanism used to realise the 74 declared edges.

The same overlay mechanism is visible in the generated L1 block for pages that
carry missing links (for example `arch`, `cache`, `lint`, `ingest`, `bm25`,
`ppr`).  L1 blocks must stay byte-identical across runs, which they do because
the overlay is deterministic.

## Consequences

- SPEC-PART2 §10 never asserts L1 `tokens_est`, so the acceptance suite is
  unaffected by the overlay comment length.
- L1 `sources` now renders `path[:lines]` per SPEC §5.4.  Together with the
  comment overlay this makes the generated demo `l1_tokens_est` 793 (L0 556,
  prefix 4676 bytes), not the 737 recorded in DEMO-DATA §5, which was
  calculated over path-only anchors and comment-free calibration bodies.  The
  unit tests assert the actual generated-artifact value; the 9-page APPENDIX C
  fixture (no sources, no overlay) still yields 257/293.
- `content_digest` and `wiki_state_hash` are computed from the generated page
  bytes, including comments and the `schema` dead-link line, as §9.6 requires.
- Anyone changing the fixture bodies or edge list must re-run calibration and
  update DEMO-DATA/SPEC-PART2 §9–§10 numbers rather than relax assertions.

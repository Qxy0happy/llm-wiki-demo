# WikiMem

WikiMem compiles a local `wiki/*.md` knowledge base, builds a link graph with
personalized PageRank retrieval, and answers queries with a static L0/L1 prompt
prefix and a 0-hop shortcut.

This repository currently contains the installable `wikimem` package skeleton,
configuration model, and CLI contract; retrieval, indexing, ingest, and lint
algorithms are delivered by later changes.

```bash
uv sync
uv run wikimem --help
uv run pytest tests/unit
```

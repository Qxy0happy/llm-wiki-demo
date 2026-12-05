# WikiMem

WikiMem compiles a local `wiki/*.md` knowledge base, builds a link graph with
personalized PageRank retrieval, and answers queries with a static L0/L1 prompt
prefix and a 0-hop shortcut.

The five commands (`index`, `status`, `query`, `ingest`, `lint`) are wired end
to end; mock mode is deterministic and fully offline.

```bash
uv sync
uv run wikimem --help
uv run pytest tests/unit
```

## Real mode (manual smoke only)

Real mode is optional and is **not** part of CI or acceptance. Mock mode never
imports or constructs an OpenAI client.

Credentials come from the environment only:

```bash
export OPENAI_API_KEY=...                 # required by real index/query/ingest/lint --semantic
export MODEL_NAME=gpt-4o-mini             # required by query/ingest/lint --semantic
export OPENAI_BASE_URL=https://api.openai.com/v1   # optional; trailing slash and userinfo are removed
```

Then, in a workspace with `wiki/*.md`:

```bash
uv run wikimem index --json              # real embeddings (text-embedding-3-small, 1536 dims)
uv run wikimem query "缓存分层如何工作"   # gate + retrieval first, then one chat over the static L0/L1 prefix
uv run wikimem ingest raw/note.md --json  # adapter-backed extraction, then the normal page/MOC/cache pipeline
uv run wikimem lint --semantic --json    # adapter-backed semantic audit, then local validation
```

Status of each real command:

- `index`: generates/reuses `.wikimem/embeddings.npz` with real vectors. Rows
  are reused by `sha256(title + "\n" + summary)`; changing the embedding model
  or dimension rebuilds the whole table. Real embeddings and mock embeddings
  are not interchangeable, so re-run `index` after switching modes.
- `query`: loads the real embedding table, computes the real 0-hop gate and
  the retrieval pipeline (seed recall, PPR, cards), then either answers from
  the L1 0-hop template (gate eligible, no chat) or makes exactly one
  non-streaming chat call with the static prefix as the system message. The
  trace reports the real gate; `zero_hop` is `tool_calls.total==0`. It does
  **not** run the mock tool loop; `--strict` still checks citations against
  the L1 set.
- `lint --semantic`: sends each in-scope page and its source text to the model,
  then validates every returned finding locally (claim must appear in the page
  body, quote in the source; otherwise it is dropped). A per-page API failure
  becomes a `semantic_audit_failed` warning.
- `ingest`: real mode asks the adapter for a validated
  `{title, summary, points[]}` JSON object, then reuses the same template,
  frontmatter, source, MOC, and cache pipeline as mock mode with
  `generator="llm-v1"`. A failed or malformed extraction exits 4
  (`llm_unavailable`); missing credentials exit 2.
- `status`: always local (no adapter, no network).

Prompt cache: `llm.prompt_cache` accepts `auto`, `explicit`, or `off`.
`explicit` passes a vendor marker through request metadata (never through
`prefix.text`); prefixes below `llm.cache_min_prefix_tokens` are skipped
(`skipped="below_min"`), and an endpoint that rejects the marker (400/422) is
retried once without it and degrades to `auto` with one WARNING. Cache
metadata never fails a query. Mock mode reports `mode="mock"` with null
`hit`/`skipped`.

Retries: chat uses `llm.timeout_s=60`, `llm.max_retries=2`; embeddings use
`embedding.timeout_s=30`, `embedding.max_retries=2`. Backoff is 1s then 2s
(`Retry-After` capped at 10s). Only 408/429/5xx, connection errors, and
read timeouts are retried; 401/403 exit 2 with `auth_failed`, other terminal
4xx exit 2 with `llm_bad_request`, and exhausted retries exit 4 with
`llm_unavailable`. API keys never appear in logs, JSON, trace, or exception
text.

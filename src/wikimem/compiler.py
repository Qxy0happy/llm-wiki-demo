"""Command orchestration for ``index``, ``ingest``, ``lint``, and ``status``.

Every command has a deterministic mock path.  Real-mode ingest reuses the same
template/frontmatter/source/MOC/cache pipeline after an adapter-backed
extraction, with ``generator="llm-v1"``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from .agent import prefetch_candidates
from .cache_manager import build_static_prefix, cache_section
from .config import (
    METRICS_FILE,
    RAW_DIR,
    WIKI_DIR,
    effective_status_config,
    env_api_key,
    env_model_name,
)
from .errors import (
    DataError,
    DuplicateIdError,
    InputError,
    InternalError,
    MissingCredentialError,
)
from .graph_engine import (
    LINK_RE,
    PAGERANK_ALPHA,
    alias_key,
    build_graph,
    compute_global_pagerank,
    compute_graph_metrics,
    count_components,
    read_graph_metrics,
    scan_wiki,
    write_graph_metrics,
)
from .models import (
    ROLE_CORE,
    ROLE_MOC,
    Config,
    GraphMetrics,
    IndexReport,
    IngestReport,
    LintFinding,
    LintReport,
    Page,
    PrefetchResult,
    ScanResult,
    SourceRef,
)
from .retrieval import (
    build_mock_embeddings,
    ensure_mock_embeddings,
    ensure_real_embeddings,
    load_mock_embeddings,
    load_real_embeddings,
)
from .tokenizer import clip, one_line

_CACHE_LOGGER = logging.getLogger("wikimem.cache")

#: Injected semantic auditor: ``(page, source_contexts) -> raw findings``.
SemanticAuditor = Callable[[Page, list[dict[str, Any]]], Sequence[Mapping[str, Any]]]

_SEVERITY_ORDER = {"fatal": 0, "error": 1, "warning": 2, "info": 3}

_SEVERITY_BY_CODE: dict[str, str] = {
    "duplicate_id": "fatal",
    "invalid_id": "error",
    "unreadable_page": "error",
    "missing_frontmatter": "error",
    "invalid_frontmatter": "error",
    "missing_sources": "error",
    "invalid_source_anchor": "error",
    "source_outside_raw": "error",
    "dangling_source": "error",
    "source_unreadable": "error",
    "source_range_invalid": "error",
    "source_conflict": "error",
    "missing_title": "warning",
    "missing_summary": "warning",
    "invalid_summary": "warning",
    "source_hash_mismatch": "warning",
    "dead_link": "warning",
    "orphan": "warning",
    "unsupported_subdir": "warning",
    "unsupported_entry": "warning",
    "updated_at_invalid": "warning",
    "semantic_drift": "warning",
    "unsupported_claim": "warning",
    "semantic_audit_failed": "warning",
    "alias_shadowed": "info",
    "peripheral_page": "info",
}

_SEMANTIC_CODES = frozenset({"semantic_drift", "unsupported_claim", "source_conflict"})
_SKIPPED_CODES = {
    "invalid_id": "invalid_id",
    "unreadable_page": "unreadable_page",
    "invalid_encoding": "unreadable_page",
    "invalid_frontmatter": "invalid_frontmatter",
}
_ANCHOR_RE = re.compile(r"L(\d+)(?:-L(\d+))?")


def _wiki_has_entries(workspace: Path) -> bool:
    wiki = Path(workspace) / WIKI_DIR
    if not wiki.is_dir():
        return False
    for entry in wiki.iterdir():
        if entry.name.startswith(".") or entry.name.endswith(".tmp"):
            continue
        return True
    return False


def _require_real_embeddings(config: Config, adapter: Any | None) -> Any:
    if adapter is not None:
        return adapter
    from .llm import create_adapter

    return create_adapter(config, require_model=False)


def run_index(
    *,
    workspace: Path,
    config: Config,
    top_n: int,
    adapter: Any | None = None,
) -> IndexReport:
    workspace = Path(workspace)
    scan = scan_wiki(workspace)
    if scan.duplicate_ids:
        raise DuplicateIdError(
            "duplicate page id: " + ", ".join(scan.duplicate_ids),
            hint="give every page a unique id and filename stem",
        )
    if not scan.pages and _wiki_has_entries(workspace):
        raise DataError(
            "wiki/ contains no valid pages",
            code="no_valid_pages",
            hint="fix the skipped pages or remove them from wiki/",
        )
    real_adapter = None if config.mock else _require_real_embeddings(config, adapter)

    metrics, graph = compute_graph_metrics(
        scan.pages,
        scan.edges,
        wiki_state_hash=scan.wiki_state_hash,
        content_digest=scan.content_digest,
    )
    write_graph_metrics(workspace, metrics)
    if config.mock:
        embeddings = ensure_mock_embeddings(workspace, scan.pages)
    else:
        embeddings = ensure_real_embeddings(workspace, scan.pages, real_adapter, config)
    prefix = build_static_prefix(scan.pages, metrics, config)
    cache = cache_section(prefix, config.cache)

    roles = {ROLE_MOC: 0, ROLE_CORE: 0}
    for role in metrics.node_role.values():
        roles[role] = roles.get(role, 0) + 1

    ranked = sorted(metrics.pagerank.items(), key=lambda item: (-item[1], item[0]))
    if top_n > 0:
        ranked = ranked[:top_n]

    bidirectional = sum(len(neighbors) for neighbors in graph.bidir_neighbors) // 2
    warnings: list[str] = []
    if not metrics.pagerank_converged:
        warnings.append("pagerank_not_converged")
    if not metrics.hits_converged and not metrics.hits_degenerate:
        warnings.append("hits_not_converged")
    warnings.extend(f"alias_shadowed: {key}" for key in scan.alias_shadowed)

    return IndexReport(
        schema_version=1,
        command="index",
        mock=config.mock,
        status="partial" if scan.skipped else "ok",
        workspace=str(workspace),
        wiki_state_hash=scan.wiki_state_hash,
        graph={
            "nodes": len(graph.ids),
            "edges_directed": len(graph.edges),
            "edges_bidirectional": bidirectional,
            "components": count_components(graph),
            "isolated": sum(1 for degree in graph.degrees if degree == 0),
            "dead_links": len(scan.dead_links),
        },
        hits={
            "converged": metrics.hits_converged,
            "iterations": metrics.hits_iterations,
            "degenerate": metrics.hits_degenerate,
            "roles": roles,
        },
        pagerank={
            "alpha": metrics.pagerank_alpha,
            "converged": metrics.pagerank_converged,
            "iterations": metrics.pagerank_iterations,
            "top": [{"id": node, "score": score} for node, score in ranked],
        },
        embeddings=embeddings.to_dict(),
        cache={
            "l0_entries": cache["l0"]["entries"],
            "l1_pages": len(cache["l1"]["pages"]),
            "prefix_sha256": cache["prefix"]["sha256"],
            "prefix_bytes": cache["prefix"]["bytes"],
            "prefix_tokens_est": cache["prefix"]["tokens_est"],
        },
        warnings=warnings,
        skipped=list(scan.skipped),
    )


def _ranked_top(scores: dict[str, float], top_n: int) -> list[dict[str, Any]]:
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    if top_n > 0:
        ranked = ranked[:top_n]
    return [{"id": node, "score": score} for node, score in ranked]


def _metrics_match(metrics: GraphMetrics | None, scan: ScanResult) -> bool:
    """True when the on-disk metrics cover exactly the scanned pages."""

    if metrics is None:
        return False
    ids = {page.id for page in scan.pages}
    return (
        metrics.pagerank_alpha == 0.15
        and metrics.content_digest == scan.content_digest
        and set(metrics.pagerank) == ids
        and set(metrics.node_role) == ids
        and set(metrics.hits_hub) == ids
        and set(metrics.hits_auth) == ids
    )


def run_status(*, workspace: Path, config: Config, top_n: int) -> dict[str, Any]:
    """Build the read-only ``status`` report (section 5.7).

    Missing, stale, or damaged metrics are recomputed in memory and reported
    through ``cache.stale``; nothing under ``.wikimem`` is written.
    """

    workspace = Path(workspace)
    scan = scan_wiki(workspace)
    if scan.duplicate_ids:
        raise DuplicateIdError(
            "duplicate page id: " + ", ".join(scan.duplicate_ids),
            hint="give every page a unique id and filename stem",
        )

    graph = build_graph([page.id for page in scan.pages], scan.edges)
    bidirectional = sum(len(neighbors) for neighbors in graph.bidir_neighbors) // 2

    metrics = read_graph_metrics(workspace)
    stale = False
    if (metrics is not None or scan.pages) and not _metrics_match(metrics, scan):
        metrics, _ = compute_graph_metrics(
            scan.pages,
            scan.edges,
            wiki_state_hash=scan.wiki_state_hash,
            content_digest=scan.content_digest,
        )
        stale = True

    roles = {ROLE_MOC: 0, ROLE_CORE: 0}
    if metrics is not None:
        for page in scan.pages:
            role = metrics.node_role.get(page.id)
            if role is not None:
                roles[role] = roles.get(role, 0) + 1

    prefix = build_static_prefix(scan.pages, metrics, config)
    cache = cache_section(prefix, config.cache)
    cache["stale"] = stale
    if stale:
        _CACHE_LOGGER.warning(
            "graph metrics are stale; run 'wikimem index' to refresh them"
        )

    alpha = (
        metrics.pagerank_alpha if metrics is not None else config.graph.pagerank_alpha
    )
    return {
        "schema_version": 1,
        "mock": config.mock,
        "workspace": str(workspace),
        "graph": {
            "nodes": len(graph.ids),
            "edges_directed": len(graph.edges),
            "edges_bidirectional": bidirectional,
            "isolated": sum(1 for degree in graph.degrees if degree == 0),
            "dead_links": len(scan.dead_links),
            "components": count_components(graph),
        },
        "hits": {
            "converged": metrics.hits_converged if metrics is not None else True,
            "iterations": metrics.hits_iterations if metrics is not None else 0,
            "degenerate": metrics.hits_degenerate if metrics is not None else True,
            "roles": roles,
        },
        "graph_metrics": {
            "pagerank": {
                "alpha": alpha,
                "top": _ranked_top(metrics.pagerank, top_n)
                if metrics is not None
                else [],
            },
            "hub": {
                "top": _ranked_top(metrics.hits_hub, top_n)
                if metrics is not None
                else [],
            },
            "authority": {
                "top": _ranked_top(metrics.hits_auth, top_n)
                if metrics is not None
                else [],
            },
        },
        "cache": cache,
        "config": effective_status_config(config),
    }


# ---------------------------------------------------------------------------
# ingest (section 7)
# ---------------------------------------------------------------------------

_RAW_MAX_FILE_BYTES = 1024 * 1024
_RAW_MAX_N1_BYTES = 32768
_RAW_SUFFIXES = (".md", ".txt")
_MOCK_GENERATOR = "mock-v1"
_LLM_GENERATOR = "llm-v1"
_FRONTMATTER_ORDER = (
    "id",
    "title",
    "summary",
    "sources",
    "updated_at",
    "aliases",
    "generator",
)
_MAX_POOL = 20
_MAX_RELATED = 3
_MOC_MAX_LINKS = 2
_TITLE_MAX = 80
_SUMMARY_MAX = 120

_ATX_H1_RE = re.compile(r"^#[ \t]+(.+?)[ \t]*#*[ \t]*$")
_HEADING_RE = re.compile(r"^[ \t]{0,3}#{1,6}(?:[ \t]|$)")
_HR_RE = re.compile(r"^[ \t]{0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$")
_LIST_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+")
_QUOTE_RE = re.compile(r"^[ \t]{0,3}>[ \t]?")
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_HTML_TAG_RE = re.compile(r"<[^>]*>")
_INLINE_MARK_RE = re.compile(r"[`*_~]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])\s*|(?<=[A-Za-z0-9]\.)\s*")
_MOC_HEADING = "## 相关页面"


def _decode_ingest_raw(data: bytes) -> str:
    """Section 2.3 N1: strip BOM, strict UTF-8, normalize line endings."""

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise InputError(
            "raw file is not valid UTF-8", code="invalid_encoding"
        ) from None
    text = text.removeprefix("\ufeff")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _load_ingest_raw(workspace: Path, raw_file: str) -> tuple[str, str, str]:
    """Validate one raw file and return ``(relative_path, N1_text, sha256)``."""

    raw_root = (Path(workspace) / RAW_DIR).resolve()
    candidate = Path(raw_file)
    if not candidate.is_absolute():
        candidate = Path(workspace) / candidate
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        raise InputError("raw file does not exist", code="raw_not_found") from None
    if not resolved.is_relative_to(raw_root):
        raise InputError("raw path is outside the raw/ directory", code="raw_not_found")
    if not resolved.exists():
        raise InputError("raw file does not exist", code="raw_not_found")
    if resolved.is_dir():
        raise InputError("raw path is a directory", code="is_directory")
    if resolved.suffix.lower() not in _RAW_SUFFIXES:
        raise InputError(
            "raw file must end with .md or .txt", code="unsupported_raw_type"
        )
    if not resolved.is_file():
        raise InputError("raw path is not a regular file", code="unsupported_raw_type")
    try:
        size = resolved.stat().st_size
    except OSError:
        raise InputError("raw file cannot be read", code="raw_not_found") from None
    if size > _RAW_MAX_FILE_BYTES:
        raise InputError("raw file exceeds 1 MiB", code="raw_too_large")
    try:
        data = resolved.read_bytes()
    except OSError:
        raise InputError("raw file cannot be read", code="raw_not_found") from None
    text = _decode_ingest_raw(data)
    n1_bytes = len(text.encode("utf-8"))
    if n1_bytes > _RAW_MAX_N1_BYTES:
        raise InputError(
            "raw file exceeds 32768 bytes after normalisation",
            code="raw_too_large",
        )
    if "\x00" in text:
        raise InputError("raw file contains NUL bytes", code="not_text")
    if not text.strip():
        raise InputError("raw file is empty", code="empty_raw")
    encoded = text.encode("utf-8")
    raw_sha256 = hashlib.sha256(encoded).hexdigest()
    try:
        relative = resolved.relative_to(Path(workspace).resolve()).as_posix()
    except ValueError:
        raise InputError(
            "raw path is outside the workspace", code="raw_not_found"
        ) from None
    return relative, text, raw_sha256


def _require_real_ingest_credentials() -> None:
    if env_api_key() is None:
        raise MissingCredentialError(
            "OPENAI_API_KEY is required for real-mode ingest",
            hint="set OPENAI_API_KEY or pass --mock",
        )
    if env_model_name() is None:
        raise MissingCredentialError(
            "MODEL_NAME is required for real-mode ingest",
            code="missing_model",
            hint="set MODEL_NAME or pass --mock",
        )


def _compile_date() -> str:
    """Ingest compile date: ``WIKIMEM_NOW`` (ISO 8601) else UTC today."""

    configured = os.environ.get("WIKIMEM_NOW")
    if configured is None or not configured.strip():
        return datetime.now(timezone.utc).date().isoformat()
    value = configured.strip()
    if value.endswith(("Z", "z")):
        value = value[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise InputError(
            "WIKIMEM_NOW is not a valid ISO 8601 timestamp",
            code="invalid_input",
        ) from None
    return parsed.date().isoformat()


def _slugify(title: str) -> str:
    """Section 7.3 slug: NFKC + casefold, ``_``/symbols to ``-``, max 64."""

    text = unicodedata.normalize("NFKC", title).strip().casefold()
    text = text.replace("_", "-")
    text = re.sub(r"[^\w-]", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-")
    if not text:
        digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:8]
        return f"page-{digest}"
    return (
        text[:64].rstrip("-")
        or f"page-{hashlib.sha256(title.encode('utf-8')).hexdigest()[:8]}"
    )


def _suffixed_slug(base: str, suffix: str) -> str:
    room = max(1, 64 - len(suffix))
    return base[:room].rstrip("-") + suffix


def _resolve_slug(workspace: Path, title: str, raw_sha256: str, ids: set[str]) -> str:
    base = _slugify(title)
    wiki = Path(workspace) / WIKI_DIR

    def taken(candidate: str) -> bool:
        return candidate in ids or (wiki / f"{candidate}.md").exists()

    if not taken(base):
        return base
    for number in range(2, 102):
        candidate = _suffixed_slug(base, f"-{number}")
        if not taken(candidate):
            return candidate
    digest = hashlib.sha256((title + "\0" + raw_sha256).encode("utf-8")).hexdigest()[:8]
    candidate = _suffixed_slug(base, f"-{digest}")
    if not taken(candidate):
        return candidate
    raise DataError("no available slug for the new page", code="slug_exhausted")


def _max_date(old: Any, compile_date: str) -> str:
    if old is None or not str(old).strip():
        return compile_date
    return max(str(old), compile_date)


def _source_hash_matches(page: Page, raw_path: str, raw_sha256: str) -> bool:
    hashes = [source.sha256 for source in page.sources if source.path == raw_path]
    return bool(hashes) and all(value == raw_sha256 for value in hashes)


def _mock_title(text: str, stem: str) -> str:
    for line in text.split("\n")[:40]:
        match = _ATX_H1_RE.match(line)
        if match:
            value = one_line(match.group(1))
            if value:
                return value
    return stem


def _clean_prose_lines(text: str) -> list[str]:
    """Strip fences, comments, headings, tables, rules, markers, and images."""

    text = re.sub(r"(?s)<!--.*?-->", "", text)
    rows: list[str] = []
    fence: str | None = None
    for line in text.split("\n"):
        stripped = line.strip()
        if fence is not None:
            if stripped.startswith(fence):
                fence = None
            continue
        if stripped.startswith(("```", "~~~")):
            fence = stripped[:3]
            continue
        if _HEADING_RE.match(line) or _HR_RE.match(line):
            continue
        if stripped.startswith("|"):
            continue
        line = _QUOTE_RE.sub("", line)
        line = _LIST_RE.sub("", line)
        line = _MD_IMAGE_RE.sub("", line)
        line = _MD_LINK_RE.sub(lambda match: match.group(1), line)
        line = LINK_RE.sub(lambda match: match.group(3) or match.group(1) or "", line)
        line = _HTML_TAG_RE.sub("", line)
        line = _INLINE_MARK_RE.sub("", line)
        rows.append(line)
    return rows


def _mock_sentences(rows: Sequence[str]) -> list[str]:
    sentences: list[str] = []
    blocks = re.split(r"\n[ \t]*\n", "\n".join(rows))
    for block in blocks:
        joined = " ".join(part.strip() for part in block.split("\n") if part.strip())
        if not joined:
            continue
        for part in _SENTENCE_SPLIT_RE.split(joined):
            value = one_line(part)
            if len(value) >= 4:
                sentences.append(value)
    return sentences


def _prose_head(text: str, limit: int = 1000) -> str:
    return "\n".join(_clean_prose_lines(text)).strip()[:limit]


def _mock_extract(text: str, stem: str) -> tuple[str, str, list[str]]:
    """Section 7.4 mock extraction: title, summary, and 要点 bullets."""

    title = _mock_title(text, stem)
    rows = _clean_prose_lines(text)
    sentences = _mock_sentences(rows)
    summary = ""
    if sentences:
        summary = one_line(" ".join(sentences[:2]))
        if len(summary) > 60:
            summary = clip(summary, 60)
    if not summary:
        summary = one_line(" ".join(rows))[:120]
    if not summary:
        summary = title
    points = [item for item in sentences[2:] if 8 <= len(item) <= 120][:3]
    if not points:
        points = [item for item in sentences if 8 <= len(item) <= 120][:3]
    return title, summary, [clip(point, 80) for point in points]


def _display_title(title: str) -> str:
    value = one_line(title) or "未命名页面"
    return clip(value, _TITLE_MAX)


def _display_summary(summary: str, title: str) -> str:
    value = one_line(summary) or one_line(title)
    if not value:
        value = "未命名页面"
    return clip(value, _SUMMARY_MAX)


def _source_dict(source: SourceRef) -> dict[str, Any]:
    payload: dict[str, Any] = {"path": source.path, "sha256": source.sha256}
    if source.lines is not None:
        payload["lines"] = source.lines
    return payload


def _ordered_frontmatter(mapping: Mapping[str, Any]) -> dict[str, Any]:
    ordered: dict[str, Any] = {}
    for key in _FRONTMATTER_ORDER:
        value = mapping.get(key)
        if value is None or value == "":
            continue
        ordered[key] = value
    for key in sorted(key for key in mapping if key not in _FRONTMATTER_ORDER):
        value = mapping[key]
        if value is not None:
            ordered[key] = value
    return ordered


def _render_page_text(mapping: Mapping[str, Any], body: str) -> str:
    frontmatter = yaml.safe_dump(
        _ordered_frontmatter(mapping),
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )
    trimmed = body.rstrip("\n")
    if trimmed:
        return f"---\n{frontmatter}---\n{trimmed}\n"
    return f"---\n{frontmatter}---\n"


def _split_page_text(text: str) -> tuple[dict[str, Any], str]:
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, text
    closing = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            closing = index
            break
    if closing is None:
        return {}, text
    payload = yaml.safe_load("\n".join(lines[1:closing]))
    mapping = dict(payload) if isinstance(payload, Mapping) else {}
    body = "\n".join(lines[closing + 1 :]).removeprefix("\n")
    return mapping, body


def _read_page_text(workspace: Path, page: Page) -> str:
    try:
        data = (Path(workspace) / page.path).read_bytes()
    except OSError:
        raise InternalError(
            f"cannot read page {page.id}", code="write_failed"
        ) from None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise InternalError(
            f"page {page.id} is not valid UTF-8", code="write_failed"
        ) from None
    return text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _atomic_write(path: Path, text: str) -> None:
    """Write page bytes through ``.<name>.tmp`` plus ``os.replace``."""

    path = Path(path)
    temporary = path.with_name("." + path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_bytes(text.encode("utf-8"))
        os.replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise InternalError(f"cannot write {path.name}", code="write_failed") from None


def _alias_table(pages: Sequence[Page]) -> dict[str, str]:
    ordered = sorted(pages, key=lambda page: page.id)
    table: dict[str, str] = {}
    for page in ordered:
        table.setdefault(alias_key(page.id), page.id)
    for page in ordered:
        stem = PurePosixPath(page.path).stem
        if stem != page.id:
            table.setdefault(alias_key(stem), page.id)
    for page in ordered:
        for alias in page.aliases:
            if alias.strip():
                table.setdefault(alias_key(alias), page.id)
    return table


def _rewrite_links(
    body: str,
    *,
    page_id: str,
    table: Mapping[str, str],
    cap: int,
) -> tuple[str, int, int]:
    """Canonicalise resolved links; drop self/duplicate links and cap out-links."""

    removed = 0
    repaired = 0
    kept: set[str] = set()
    kept_count = 0

    def replace(text: str) -> str:
        nonlocal removed, repaired, kept_count

        def repl(match: re.Match[str]) -> str:
            nonlocal removed, repaired, kept_count
            target = match.group(1).strip()
            anchor = match.group(2)
            display = match.group(3)
            label = display if display else target
            if not target:
                return label
            resolved = table.get(alias_key(target))
            if resolved is None:
                removed += 1
                return label
            if resolved == page_id:
                return label
            if resolved in kept or kept_count >= cap:
                return label
            kept.add(resolved)
            kept_count += 1
            if target != resolved:
                repaired += 1
            token = f"[[{resolved}"
            if anchor and anchor.strip():
                token += f"#{anchor}"
            if display:
                token += f"|{display}"
            return token + "]]"

        return LINK_RE.sub(repl, text)

    output: list[str] = []
    fence: str | None = None
    for line in body.split("\n"):
        stripped = line.strip()
        if fence is not None:
            if stripped.startswith(fence):
                fence = None
            output.append(line)
            continue
        if stripped.startswith(("```", "~~~")):
            fence = stripped[:3]
            output.append(line)
            continue
        parts = re.split(r"(`+[^`]*?`+)", line)
        output.append(
            "".join(part if part.startswith("`") else replace(part) for part in parts)
        )
    return "\n".join(output), removed, repaired


def _mock_body(
    *,
    title: str,
    summary: str,
    points: Sequence[str],
    related: Sequence[Any],
    raw_path: str,
    page_id: str,
    table: Mapping[str, str],
    cap: int,
) -> tuple[str, int, int]:
    parts = [f"# {title}", f"> {summary}"]
    if points:
        parts.append("## 要点\n" + "\n".join(f"- {point}" for point in points))
    if related:
        parts.append(
            "## 关联\n"
            + "\n".join(f"- [[{card.id}]] — {card.title}" for card in related)
        )
    parts.append(f"## 溯源\n- {raw_path}")
    body = "\n\n".join(parts)
    return _rewrite_links(body, page_id=page_id, table=table, cap=cap)


def _moc_entry(page_id: str, summary: str, title: str) -> str:
    text = one_line(summary)
    parts = _SENTENCE_SPLIT_RE.split(text) if text else []
    first = parts[0].strip().rstrip("。！？!?；;.") if parts else ""
    if not first:
        first = one_line(title)
    if not first:
        first = page_id
    if len(first) > 40:
        first = clip(first, 40)
    return f"- [[{page_id}]] — {first}"


def _insert_moc_entry(body: str, entry: str) -> str:
    lines = body.rstrip("\n").split("\n")
    heading = None
    for index, line in enumerate(lines):
        if line.strip() == _MOC_HEADING:
            heading = index
            break
    if heading is None:
        block = f"{_MOC_HEADING}\n{entry}"
        if lines == [""]:
            return block + "\n"
        return "\n".join(lines).rstrip("\n") + "\n\n" + block + "\n"
    end = len(lines)
    for index in range(heading + 1, len(lines)):
        if re.match(r"^##\s", lines[index]):
            end = index
            break
    insert_at = end
    while insert_at - 1 > heading and not lines[insert_at - 1].strip():
        insert_at -= 1
    lines.insert(insert_at, entry)
    return "\n".join(lines) + "\n"


def _append_moc_link(
    workspace: Path,
    moc: Page,
    entry: str,
    compile_date: str,
) -> bool:
    text = _read_page_text(workspace, moc)
    mapping, body = _split_page_text(text)
    updated = dict(mapping)
    updated["updated_at"] = _max_date(mapping.get("updated_at"), compile_date)
    rendered = _render_page_text(updated, _insert_moc_entry(body, entry))
    if rendered == text:
        return False
    _atomic_write(Path(workspace) / moc.path, rendered)
    return True


def _merge_sources(
    sources: Sequence[Mapping[str, Any]], raw_path: str, raw_sha256: str
) -> list[dict[str, Any]]:
    """Section 7.3: union old and new sources; same path takes the new hash."""

    merged: list[dict[str, Any]] = []
    replaced = False
    for item in sources:
        if not isinstance(item, Mapping):
            continue
        source = dict(item)
        if source.get("path") == raw_path:
            source["sha256"] = raw_sha256
            replaced = True
        merged.append(source)
    if not replaced:
        merged.append({"path": raw_path, "sha256": raw_sha256})
    return merged


def _with_old_updated_at(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of ``mapping`` with its current ``updated_at`` (or none) restored."""

    probe = dict(mapping)
    old_updated = probe.get("updated_at")
    if old_updated is None or not str(old_updated).strip():
        probe.pop("updated_at", None)
    else:
        probe["updated_at"] = old_updated
    return probe


def _update_moc_provenance(
    workspace: Path,
    moc: Page,
    raw_path: str,
    raw_sha256: str,
    compile_date: str,
) -> bool:
    """Section 7.2: MOC owners only refresh the matching source's provenance."""

    text = _read_page_text(workspace, moc)
    mapping, body = _split_page_text(text)
    sources = _merge_sources(mapping.get("sources") or [], raw_path, raw_sha256)
    updated = dict(mapping)
    updated["sources"] = sources
    if _render_page_text(_with_old_updated_at(updated), body) == text:
        return False
    updated["updated_at"] = _max_date(mapping.get("updated_at"), compile_date)
    rendered = _render_page_text(updated, body)
    if rendered == text:
        return False
    _atomic_write(Path(workspace) / moc.path, rendered)
    return True


def _render_content_update(
    workspace: Path,
    page: Page,
    fields: Mapping[str, Any],
    body: str,
    compile_date: str,
    *,
    raw_path: str,
    raw_sha256: str,
) -> str | None:
    """Render an updated page, or ``None`` when its bytes would not change."""

    text = _read_page_text(workspace, page)
    mapping, _old_body = _split_page_text(text)
    old_sources = mapping.get("sources")
    if not isinstance(old_sources, list):
        old_sources = [_source_dict(source) for source in page.sources]
    merged = dict(mapping)
    merged.update(fields)
    merged["sources"] = _merge_sources(old_sources, raw_path, raw_sha256)
    if _render_page_text(_with_old_updated_at(merged), body) == text:
        return None
    merged["updated_at"] = _max_date(mapping.get("updated_at"), compile_date)
    return _render_page_text(merged, body)


def _content_update_eligible(page: Page, raw_path: str, generator: str) -> bool:
    return (
        page.generator == generator
        and len(page.sources) == 1
        and page.sources[0].path == raw_path
    )


def _cache_is_fresh(workspace: Path, scan: ScanResult, config: Config) -> bool:
    metrics = read_graph_metrics(workspace)
    if not _metrics_match(metrics, scan):
        return False
    try:
        if config.mock:
            load_mock_embeddings(workspace, scan.pages)
        else:
            load_real_embeddings(workspace, scan.pages, config)
    except DataError:
        return False
    return True


def _select_mocs(
    *,
    page_id: str,
    pages: Sequence[Page],
    metrics: GraphMetrics,
    pool: Sequence[Page],
    card_ids: set[str],
    ppr_scores: Mapping[str, float],
    pagerank: Mapping[str, float],
    edges: set[tuple[str, str]],
) -> list[Page]:
    candidates: list[Page] = []
    seen: set[str] = set()
    linked = [
        page
        for page in pages
        if metrics.node_role.get(page.id) == ROLE_MOC
        and page.id != page_id
        and (page.id, page_id) in edges
    ]
    if linked:
        linked.sort(key=lambda page: (-pagerank.get(page.id, 0.0), page.id))
        for page in linked:
            if page.id not in seen:
                seen.add(page.id)
                candidates.append(page)
    else:
        cards = [
            page
            for page in pool
            if page.id != page_id
            and page.id in card_ids
            and metrics.node_role.get(page.id) == ROLE_MOC
        ]
        cards.sort(key=lambda page: (-ppr_scores.get(page.id, 0.0), page.id))
        for page in cards:
            if page.id not in seen:
                seen.add(page.id)
                candidates.append(page)
    candidates.sort(key=lambda page: (-pagerank.get(page.id, 0.0), page.id))
    return candidates[:_MOC_MAX_LINKS]


def run_ingest(
    *,
    workspace: Path,
    config: Config,
    raw_file: str,
    adapter: Any | None = None,
) -> IngestReport:
    """Compile one raw document into the wiki (section 7).

    Owner pages whose stored source hash differs from the current raw are
    refreshed up to the per-run write budget (section 7.5); the remainder is
    reported as ``pending``.  Writes use ``.<name>.md.tmp`` plus
    ``os.replace`` and never rename an existing page.

    Concurrency is intentionally unsupported: there is no lock, and two
    concurrent ingests are last-writer-wins for both pages and cache files.
    """

    workspace = Path(workspace)
    raw_path, text, raw_sha256 = _load_ingest_raw(workspace, raw_file)
    generator = _MOCK_GENERATOR
    real_adapter: Any | None = None
    ingest_extractor: Callable[[str, str], tuple[str, str, list[str]]] | None = None
    if not config.mock:
        _require_real_ingest_credentials()
        from .llm import build_ingest_extractor, create_adapter

        real_adapter = adapter if adapter is not None else create_adapter(config)
        ingest_extractor = build_ingest_extractor(real_adapter)
        generator = _LLM_GENERATOR
    llm_calls = 0

    def extract(document: str, document_stem: str) -> tuple[str, str, list[str]]:
        nonlocal llm_calls
        if ingest_extractor is None:
            return _mock_extract(document, document_stem)
        llm_calls += 1
        title, summary, points = ingest_extractor(document, document_stem)
        return title, summary, [clip(point, 80) for point in points]

    compile_date = _compile_date()
    stem = PurePosixPath(raw_path).stem
    title_candidate = _mock_title(text, stem)

    wiki = workspace / WIKI_DIR
    if not wiki.is_dir():
        wiki.mkdir(parents=True, exist_ok=True)
    scan = scan_wiki(workspace)
    if scan.duplicate_ids:
        raise DuplicateIdError(
            "duplicate page id: " + ", ".join(scan.duplicate_ids),
            hint="give every page a unique id and filename stem",
        )
    wiki_state_before = scan.wiki_state_hash
    pages_by_id = {page.id: page for page in scan.pages}

    owners = [
        page for page in scan.pages if any(s.path == raw_path for s in page.sources)
    ]
    matching = [
        page for page in owners if _source_hash_matches(page, raw_path, raw_sha256)
    ]
    stale = [page for page in owners if page.id not in {p.id for p in matching}]
    if owners and not stale:
        cache_status = "fresh" if _cache_is_fresh(workspace, scan, config) else "stale"
        return IngestReport(
            status="unchanged",
            raw_path=raw_path,
            raw_sha256=raw_sha256,
            wiki_state_before=wiki_state_before,
            wiki_state_after=wiki_state_before,
            unchanged=sorted(page.id for page in owners),
            cache_status=cache_status,
            llm_calls=0,
        )

    if scan.pages:
        metrics = read_graph_metrics(workspace)
        if metrics is None or not _metrics_match(metrics, scan):
            metrics, _ = compute_graph_metrics(
                scan.pages,
                scan.edges,
                wiki_state_hash=scan.wiki_state_hash,
                content_digest=scan.content_digest,
            )
        if config.mock:
            embeddings = build_mock_embeddings(scan.pages)
        else:
            assert real_adapter is not None
            embeddings = ensure_real_embeddings(
                workspace, scan.pages, real_adapter, config
            )
        query = title_candidate + "\n" + _prose_head(text)
        prefetch = prefetch_candidates(
            query,
            pages=scan.pages,
            metrics=metrics,
            embeddings=embeddings,
            edges=scan.edges,
            config=config,
        )
    else:
        metrics = GraphMetrics(
            wiki_state_hash=scan.wiki_state_hash,
            content_digest=scan.content_digest,
        )
        prefetch = PrefetchResult()
    pagerank = metrics.pagerank
    recall = prefetch.seed_recall
    seeds_present = bool(recall is not None and recall.rrf)
    ppr_scores = {entry.id: entry.ppr_score for entry in (prefetch.ppr_ranking or [])}
    table = _alias_table(scan.pages)
    cap = 3 if config.mock else 12
    edges = {(source, target) for source, target in scan.edges}

    pool_ids: list[str] = []
    for page in sorted(owners, key=lambda page: (-pagerank.get(page.id, 0.0), page.id)):
        if page.id not in pool_ids:
            pool_ids.append(page.id)
    for card in prefetch.cards:
        if card.id not in pool_ids:
            pool_ids.append(card.id)
    pool = [
        pages_by_id[page_id]
        for page_id in pool_ids[:_MAX_POOL]
        if page_id in pages_by_id
    ]
    card_ids = {card.id for card in prefetch.cards}

    def related_for(page_id: str) -> list[Any]:
        if not seeds_present:
            return []
        return [card for card in prefetch.cards if card.id != page_id][:_MAX_RELATED]

    created: list[str] = []
    updated: list[str] = []
    moc_updated: list[str] = []
    pending: list[str] = []
    removed_links = 0
    repaired_anchors = 0
    content_writes = 0
    moc_writes = 0
    total_writes = 0
    targets: list[tuple[str, str, str]] = []
    max_content = config.ingest.max_content_writes
    max_moc = config.ingest.max_moc_writes
    max_files = 4

    def attempt_content_update(page: Page) -> bool:
        nonlocal content_writes, total_writes, removed_links, repaired_anchors
        if content_writes >= max_content or total_writes >= max_files:
            pending.append(page.id)
            return False
        if not _content_update_eligible(page, raw_path, generator):
            pending.append(page.id)
            return False
        extracted_title, extracted_summary, points = extract(text, stem)
        display_summary = _display_summary(extracted_summary, extracted_title)
        body, removed, repaired = _mock_body(
            title=page.title,
            summary=display_summary,
            points=points,
            related=related_for(page.id),
            raw_path=raw_path,
            page_id=page.id,
            table=table,
            cap=cap,
        )
        fields = {"summary": display_summary}
        rendered = _render_content_update(
            workspace,
            page,
            fields,
            body,
            compile_date,
            raw_path=raw_path,
            raw_sha256=raw_sha256,
        )
        if rendered is None:
            return False
        _atomic_write(workspace / page.path, rendered)
        updated.append(page.id)
        content_writes += 1
        total_writes += 1
        removed_links += removed
        repaired_anchors += repaired
        targets.append((page.id, display_summary, page.title))
        return True

    if owners:
        for owner in sorted(
            stale, key=lambda page: (-pagerank.get(page.id, 0.0), page.id)
        ):
            role = metrics.node_role.get(owner.id, ROLE_CORE)
            if role == ROLE_MOC:
                if moc_writes >= max_moc or total_writes >= max_files:
                    pending.append(owner.id)
                    continue
                if _update_moc_provenance(
                    workspace, owner, raw_path, raw_sha256, compile_date
                ):
                    moc_updated.append(owner.id)
                    moc_writes += 1
                    total_writes += 1
                continue
            attempt_content_update(owner)
    else:
        exact_key = alias_key(title_candidate)
        matches = [
            page
            for page in scan.pages
            if metrics.node_role.get(page.id) != ROLE_MOC
            and alias_key(page.title) == exact_key
        ]
        matches.sort(key=lambda page: (-ppr_scores.get(page.id, 0.0), page.id))
        if matches:
            attempt_content_update(matches[0])
        else:
            page_id = _resolve_slug(
                workspace, title_candidate, raw_sha256, set(pages_by_id)
            )
            extracted_title, extracted_summary, points = extract(text, stem)
            display_title = _display_title(extracted_title)
            display_summary = _display_summary(extracted_summary, extracted_title)
            body, removed, repaired = _mock_body(
                title=display_title,
                summary=display_summary,
                points=points,
                related=related_for(page_id),
                raw_path=raw_path,
                page_id=page_id,
                table=table,
                cap=cap,
            )
            mapping = {
                "id": page_id,
                "title": display_title,
                "summary": display_summary,
                "sources": [_source_dict(SourceRef(raw_path, raw_sha256))],
                "updated_at": compile_date,
                "generator": generator,
            }
            _atomic_write(wiki / f"{page_id}.md", _render_page_text(mapping, body))
            created.append(page_id)
            content_writes += 1
            total_writes += 1
            removed_links += removed
            repaired_anchors += repaired
            targets.append((page_id, display_summary, display_title))

    forward_refs = {
        (link.source_id, alias_key(link.target)) for link in scan.dead_links
    }
    if seeds_present:
        appended: set[tuple[str, str]] = set()
        for page_id, summary, title in targets:
            if moc_writes >= max_moc or total_writes >= max_files:
                break
            for moc in _select_mocs(
                page_id=page_id,
                pages=scan.pages,
                metrics=metrics,
                pool=pool,
                card_ids=card_ids,
                ppr_scores=ppr_scores,
                pagerank=pagerank,
                edges=edges,
            ):
                if moc_writes >= max_moc or total_writes >= max_files:
                    break
                key = (moc.id, page_id)
                if key in edges or key in appended:
                    continue
                if (moc.id, alias_key(page_id)) in forward_refs:
                    continue
                entry = _moc_entry(page_id, summary, title)
                if _append_moc_link(workspace, moc, entry, compile_date):
                    appended.add(key)
                    moc_updated.append(moc.id)
                    moc_writes += 1
                    total_writes += 1

    if total_writes:
        refreshed = scan_wiki(workspace)
        wiki_state_after = refreshed.wiki_state_hash
        try:
            metrics_after, _ = compute_graph_metrics(
                refreshed.pages,
                refreshed.edges,
                wiki_state_hash=refreshed.wiki_state_hash,
                content_digest=refreshed.content_digest,
            )
            write_graph_metrics(workspace, metrics_after)
            if config.mock:
                ensure_mock_embeddings(workspace, refreshed.pages)
            else:
                assert real_adapter is not None
                ensure_real_embeddings(
                    workspace, refreshed.pages, real_adapter, config
                )
            cache_status = "fresh"
        except (OSError, InternalError):
            cache_status = "stale"
    else:
        wiki_state_after = wiki_state_before
        cache_status = "fresh" if _cache_is_fresh(workspace, scan, config) else "stale"

    if pending:
        status = "partial"
    elif total_writes:
        status = "written"
    else:
        status = "unchanged"

    return IngestReport(
        status=status,
        raw_path=raw_path,
        raw_sha256=raw_sha256,
        wiki_state_before=wiki_state_before,
        wiki_state_after=wiki_state_after,
        created=sorted(created),
        updated=sorted(updated),
        unchanged=sorted(page.id for page in matching),
        moc_updated=list(dict.fromkeys(moc_updated)),
        pending=sorted(pending),
        removed_links=removed_links,
        repaired_anchors=repaired_anchors,
        warnings=[],
        cache_status=cache_status,
        llm_calls=llm_calls,
    )


# ---------------------------------------------------------------------------
# lint helpers
# ---------------------------------------------------------------------------


def _finding(
    code: str,
    message: str,
    *,
    page: Page | None = None,
    file: str | None = None,
    line: int | None = None,
    details: Mapping[str, Any] | None = None,
) -> LintFinding:
    return LintFinding(
        code=code,
        severity=_SEVERITY_BY_CODE[code],
        message=message,
        page_id=None if page is None else page.id,
        file=page.path if page is not None else file,
        line=line,
        details=dict(details or {}),
    )


def _normalize_raw(data: bytes) -> str:
    text = data.decode("utf-8")
    text = text.removeprefix("\ufeff")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _line_count(text: str) -> int:
    return len(text.splitlines())


def _read_text(path: Path) -> tuple[str | None, str | None]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        return None, " ".join(str(exc).split()) or "cannot read file"
    try:
        return _normalize_raw(data), None
    except UnicodeDecodeError:
        return None, "file is not valid UTF-8"


def _has_frontmatter(text: str) -> bool:
    return text.split("\n", 1)[0].strip() == "---"


def _valid_updated_at(value: str) -> bool:
    text = value.strip()
    if not text:
        return False
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        datetime.fromisoformat(text)
    except ValueError:
        return False
    return True


def _source_outside_raw(workspace: Path, path: str) -> bool:
    if not path or "\\" in path:
        return True
    if path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        return True
    if ".." in PurePosixPath(path).parts:
        return True
    if not path.startswith(f"{RAW_DIR}/"):
        return True
    resolved = (workspace / path).resolve()
    raw_root = (workspace / RAW_DIR).resolve()
    return resolved != raw_root and not resolved.is_relative_to(raw_root)


def _source_findings(
    workspace: Path,
    page: Page,
    source: Any,
    source_texts: dict[str, str],
) -> list[LintFinding]:
    findings: list[LintFinding] = []
    path = source.path
    if _source_outside_raw(workspace, path):
        return [
            _finding(
                "source_outside_raw",
                f"source path {path!r} must be workspace-relative under raw/",
                page=page,
                details={"path": path},
            )
        ]

    anchor: tuple[int, int] | None = None
    if source.lines is not None:
        match = _ANCHOR_RE.fullmatch(source.lines)
        if match is None:
            findings.append(
                _finding(
                    "invalid_source_anchor",
                    f"source lines {source.lines!r} is not L<n> or L<a>-L<b>",
                    page=page,
                    details={"path": path, "lines": source.lines},
                )
            )
        else:
            start = int(match.group(1))
            end = int(match.group(2) or match.group(1))
            anchor = (start, end)

    raw_path = (workspace / path).resolve()
    if not raw_path.is_file():
        findings.append(
            _finding(
                "dangling_source",
                f"source file {path!r} does not exist",
                page=page,
                details={"path": path},
            )
        )
        return findings

    text, error = _read_text(raw_path)
    if text is None:
        findings.append(
            _finding(
                "source_unreadable",
                f"source file {path!r} is unreadable: {error}",
                page=page,
                details={"path": path},
            )
        )
        return findings
    if "\x00" in text:
        findings.append(
            _finding(
                "source_unreadable",
                f"source file {path!r} contains NUL bytes",
                page=page,
                details={"path": path},
            )
        )
        return findings

    source_texts[path] = text
    actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if source.sha256 != actual:
        findings.append(
            _finding(
                "source_hash_mismatch",
                f"source hash for {path!r} does not match the normalized raw file",
                page=page,
                details={
                    "path": path,
                    "expected": source.sha256,
                    "actual": actual,
                },
            )
        )

    if anchor is not None:
        start, end = anchor
        count = _line_count(text)
        if start < 1 or end < start or end > count:
            findings.append(
                _finding(
                    "source_range_invalid",
                    f"source lines {source.lines!r} fall outside {path!r}",
                    page=page,
                    details={"path": path, "lines": source.lines, "line_count": count},
                )
            )
    return findings


def _deterministic_findings(
    workspace: Path, scan: ScanResult
) -> tuple[list[LintFinding], dict[str, str]]:
    findings: list[LintFinding] = []
    source_texts: dict[str, str] = {}
    for page in scan.all_pages:
        text, error = _read_text(workspace / page.path)
        if text is None:
            findings.append(
                _finding(
                    "unreadable_page",
                    f"page is unreadable: {error}",
                    page=page,
                )
            )
        elif not _has_frontmatter(text):
            findings.append(
                _finding(
                    "missing_frontmatter",
                    "page has no YAML frontmatter",
                    page=page,
                    line=1,
                )
            )

        if not page.title.strip():
            findings.append(_finding("missing_title", "page has no title", page=page))
        summary = page.summary
        if not summary.strip():
            findings.append(
                _finding("missing_summary", "page has no summary", page=page)
            )
        elif "\n" in summary or "\r" in summary or len(summary) > 120:
            findings.append(
                _finding(
                    "invalid_summary",
                    "summary must be a single line of at most 120 characters",
                    page=page,
                    details={"chars": len(summary)},
                )
            )
        if page.updated_at is not None and not _valid_updated_at(page.updated_at):
            findings.append(
                _finding(
                    "updated_at_invalid",
                    "updated_at is not a valid ISO 8601 timestamp",
                    page=page,
                    details={"updated_at": page.updated_at},
                )
            )

        if not page.sources:
            findings.append(
                _finding(
                    "missing_sources",
                    "page has no sources",
                    page=page,
                    details={"path": page.path},
                )
            )
        for source in page.sources:
            findings.extend(_source_findings(workspace, page, source, source_texts))
    return findings, source_texts


def _entry_findings(workspace: Path) -> list[LintFinding]:
    wiki = workspace / WIKI_DIR
    findings: list[LintFinding] = []
    if not wiki.is_dir():
        return findings
    for entry in sorted(wiki.iterdir(), key=lambda item: item.name):
        if entry.name.startswith("."):
            continue
        relative = f"{WIKI_DIR}/{entry.name}"
        if entry.is_dir():
            findings.append(
                _finding(
                    "unsupported_subdir",
                    f"subdirectory {relative!r} is not scanned",
                    file=relative,
                )
            )
        elif entry.is_file() and not (
            entry.name.endswith(".md") and not entry.name.endswith(".tmp")
        ):
            if entry.name.endswith(".tmp"):
                continue
            findings.append(
                _finding(
                    "unsupported_entry",
                    f"entry {relative!r} is not a Markdown page",
                    file=relative,
                )
            )
    return findings


def _skipped_findings(scan: ScanResult) -> list[LintFinding]:
    findings: list[LintFinding] = []
    for skipped in scan.skipped:
        code = _SKIPPED_CODES.get(skipped.reason, "unreadable_page")
        findings.append(
            _finding(
                code,
                skipped.message or f"page skipped: {skipped.reason}",
                file=skipped.path,
                details={"reason": skipped.reason},
            )
        )
    return findings


def _duplicate_findings(scan: ScanResult) -> list[LintFinding]:
    findings: list[LintFinding] = []
    for page_id in scan.duplicate_ids:
        files = [page.path for page in scan.all_pages if page.id == page_id]
        findings.append(
            LintFinding(
                code="duplicate_id",
                severity="fatal",
                message=f"duplicate page id {page_id!r}",
                page_id=page_id,
                file=files[0] if files else None,
                details={"files": files},
            )
        )
    return findings


def _alias_findings(scan: ScanResult) -> list[LintFinding]:
    return [
        _finding(
            "alias_shadowed",
            f"alias {key!r} is shadowed by an earlier alias layer",
            details={"alias": key},
        )
        for key in scan.alias_shadowed
    ]


def _dead_link_findings(scan: ScanResult) -> list[LintFinding]:
    pages = {page.id: page for page in scan.pages}
    findings: list[LintFinding] = []
    for link in scan.dead_links:
        page = pages.get(link.source_id)
        findings.append(
            _finding(
                "dead_link",
                f"link [[{link.target}]] resolves to no page",
                page=page,
                line=link.line,
                details={"target": link.target},
            )
        )
    return findings


def _graph_findings(
    graph: Any,
    pagerank: Mapping[str, float],
    pages: Mapping[str, Page],
    *,
    periphery: bool,
) -> list[LintFinding]:
    findings: list[LintFinding] = []
    total = len(graph.ids)
    for position, node in enumerate(graph.ids):
        page = pages[node]
        degree = graph.degrees[position]
        if degree == 0:
            findings.append(
                _finding(
                    "orphan",
                    "page has no links in or out",
                    page=page,
                    details={"degree": 0},
                )
            )
        if periphery and degree == 1 and pagerank[node] < 1.0 / total:
            findings.append(
                _finding(
                    "peripheral_page",
                    "page has a single link and below-average PageRank",
                    page=page,
                    details={"degree": 1},
                )
            )
    return findings


def _read_cached_pagerank(
    workspace: Path, scan: ScanResult, node_ids: Sequence[str]
) -> tuple[dict[str, float], int, bool] | None:
    try:
        payload = json.loads((workspace / METRICS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, Mapping):
        return None
    if payload.get("schema_version") != 1:
        return None
    if payload.get("wiki_state_hash") != scan.wiki_state_hash:
        return None
    if payload.get("content_digest") != scan.content_digest:
        return None
    if payload.get("pagerank_alpha") != PAGERANK_ALPHA:
        return None
    raw = payload.get("pagerank")
    if not isinstance(raw, Mapping) or set(raw) != set(node_ids):
        return None
    pagerank: dict[str, float] = {}
    for node in node_ids:
        value = raw[node]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        pagerank[node] = float(value)
    iterations = payload.get("pagerank_iterations")
    converged = payload.get("pagerank_converged")
    if not isinstance(iterations, int) or not isinstance(converged, bool):
        return None
    return pagerank, iterations, converged


def _pagerank_for(
    workspace: Path, scan: ScanResult, node_ids: Sequence[str], graph: Any
) -> tuple[dict[str, float], int, bool]:
    cached = _read_cached_pagerank(workspace, scan, node_ids)
    if cached is not None:
        return cached
    return compute_global_pagerank(graph)


def validate_semantic_findings(
    page: Page,
    findings: Sequence[Any],
    source_texts: Mapping[str, str],
) -> tuple[list[LintFinding], int]:
    """Validate raw semantic findings; return ``(accepted, dropped)``."""

    if isinstance(findings, (str, bytes)) or not isinstance(findings, Sequence):
        return [], 1
    allowed_paths = {source.path for source in page.sources}
    accepted: list[LintFinding] = []
    dropped = 0
    for item in findings:
        if not isinstance(item, Mapping):
            dropped += 1
            continue
        code = item.get("code")
        claim = item.get("claim")
        quote = item.get("quote")
        source_path = item.get("source_path")
        if code not in _SEMANTIC_CODES:
            dropped += 1
            continue
        if not isinstance(claim, str) or not claim or claim not in page.body:
            dropped += 1
            continue
        if not isinstance(source_path, str) or source_path not in allowed_paths:
            dropped += 1
            continue
        text = source_texts.get(source_path)
        if not isinstance(quote, str) or not quote or text is None or quote not in text:
            dropped += 1
            continue
        rationale = item.get("rationale")
        if not isinstance(rationale, str):
            rationale = ""
        lines = item.get("lines")
        if not isinstance(lines, str):
            lines = None
        message = " ".join((rationale or claim).split())[:200]
        accepted.append(
            LintFinding(
                code=code,
                severity=_SEVERITY_BY_CODE[code],
                message=message,
                page_id=page.id,
                file=page.path,
                details={
                    "claim": claim,
                    "source_path": source_path,
                    "lines": lines,
                    "quote": quote,
                    "rationale": rationale,
                },
            )
        )
    return accepted, dropped


def _require_semantic_credentials() -> None:
    if env_api_key() is None:
        raise MissingCredentialError(
            "OPENAI_API_KEY is required for --semantic",
            hint="set OPENAI_API_KEY or run with --mock",
        )
    if env_model_name() is None:
        raise MissingCredentialError(
            "MODEL_NAME is required for --semantic",
            code="missing_model",
            hint="set MODEL_NAME",
        )


def _semantic_findings(
    scan: ScanResult,
    pagerank: Mapping[str, float],
    source_texts: Mapping[str, str],
    *,
    top_n: int,
    auditor: SemanticAuditor,
) -> list[LintFinding]:
    scope = sorted(scan.pages, key=lambda page: (-pagerank.get(page.id, 0.0), page.id))
    if top_n > 0:
        scope = scope[:top_n]
    findings: list[LintFinding] = []
    for page in scope:
        contexts = [
            {
                "path": source.path,
                "text": source_texts[source.path],
                "lines": source.lines,
            }
            for source in page.sources
            if source.path in source_texts
        ]
        try:
            raw = auditor(page, contexts)
        except Exception as exc:  # noqa: BLE001 - one page must not abort lint
            findings.append(
                _finding(
                    "semantic_audit_failed",
                    "semantic audit failed for this page",
                    page=page,
                    details={"error": " ".join(str(exc).split())[:200]},
                )
            )
            continue
        accepted, _dropped = validate_semantic_findings(page, raw, source_texts)
        findings.extend(accepted)
    return findings


def _sort_key(finding: LintFinding) -> tuple[Any, ...]:
    severity = _SEVERITY_ORDER[finding.severity]
    if finding.page_id is None:
        return (severity, 0, finding.code)
    return (
        severity,
        1,
        -(finding.pagerank if finding.pagerank is not None else 0.0),
        finding.page_id,
        finding.file or "",
        finding.line or 0,
        finding.code,
    )


def run_lint(
    *,
    workspace: Path,
    config: Config,
    top_n: int = 20,
    strict: bool = False,
    periphery: bool = False,
    semantic: bool = False,
    auditor: SemanticAuditor | None = None,
    adapter: Any | None = None,
) -> LintReport:
    workspace = Path(workspace)
    scan = scan_wiki(workspace)

    findings: list[LintFinding] = []
    findings.extend(_skipped_findings(scan))
    deterministic, source_texts = _deterministic_findings(workspace, scan)
    findings.extend(deterministic)
    findings.extend(_entry_findings(workspace))
    findings.extend(_alias_findings(scan))
    findings.extend(_dead_link_findings(scan))

    pages_by_id = {page.id: page for page in scan.pages}
    pagerank: dict[str, float] = {}
    rank: dict[str, int] = {}
    semantic_status: bool | str = False

    if scan.duplicate_ids:
        findings.extend(_duplicate_findings(scan))
        graph_payload = {
            "nodes": 0,
            "edges": 0,
            "graph_available": False,
            "pagerank_alpha": PAGERANK_ALPHA,
            "pagerank_converged": False,
            "pagerank_iterations": 0,
        }
        if semantic:
            # A duplicate id means no graph and no ranking, so the semantic
            # scope cannot be ordered; report the real reason even in mock.
            semantic_status = "skipped_no_graph"
    else:
        graph = build_graph([page.id for page in scan.pages], scan.edges)
        pagerank, iterations, converged = _pagerank_for(
            workspace, scan, graph.ids, graph
        )
        rank = {
            node: position + 1
            for position, node in enumerate(
                sorted(graph.ids, key=lambda node: (-pagerank[node], node))
            )
        }
        findings.extend(
            _graph_findings(graph, pagerank, pages_by_id, periphery=periphery)
        )
        graph_payload = {
            "nodes": len(graph.ids),
            "edges": len(graph.edges),
            "graph_available": True,
            "pagerank_alpha": PAGERANK_ALPHA,
            "pagerank_converged": converged,
            "pagerank_iterations": iterations,
        }
        if semantic:
            if config.mock:
                semantic_status = "skipped_mock"
            else:
                _require_semantic_credentials()
                if auditor is None:
                    from .llm import build_semantic_auditor, create_adapter

                    semantic_adapter = (
                        adapter if adapter is not None else create_adapter(config)
                    )
                    auditor = build_semantic_auditor(semantic_adapter)
                findings.extend(
                    _semantic_findings(
                        scan,
                        pagerank,
                        source_texts,
                        top_n=top_n,
                        auditor=auditor,
                    )
                )
                semantic_status = "enabled"

    enriched: list[LintFinding] = []
    for finding in findings:
        if finding.page_id is not None and finding.page_id in pagerank:
            finding = replace(
                finding,
                pagerank=pagerank[finding.page_id],
                rank=rank.get(finding.page_id),
            )
        enriched.append(finding)

    ordered = sorted(enriched, key=_sort_key)
    summary = {"fatal": 0, "error": 0, "warning": 0, "info": 0}
    for finding in ordered:
        summary[finding.severity] += 1

    displayed: list[LintFinding] = []
    suppressed: dict[str, int] = {}
    shown = 0
    for finding in ordered:
        if finding.severity in ("fatal", "error"):
            displayed.append(finding)
            continue
        if top_n <= 0 or shown < top_n:
            displayed.append(finding)
            shown += 1
            continue
        suppressed[finding.code] = suppressed.get(finding.code, 0) + 1

    return LintReport(
        schema_version=1,
        command="lint",
        workspace=str(workspace),
        wiki_state_hash=scan.wiki_state_hash,
        graph=graph_payload,
        params={
            "top_n": top_n,
            "strict": bool(strict),
            "periphery": bool(periphery),
            "semantic": semantic_status,
        },
        summary=summary,
        suppressed=dict(sorted(suppressed.items())),
        findings=displayed,
    )

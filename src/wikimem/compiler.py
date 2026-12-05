"""Command orchestration for ``index``, ``ingest``, ``lint``, and ``status``.

``index``, ``lint``, and ``status`` are implemented here; ``ingest`` still
raises an internal error until its owning change lands.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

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
    InternalError,
    MissingCredentialError,
)
from .graph_engine import (
    PAGERANK_ALPHA,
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
    ScanResult,
)
from .retrieval import ensure_mock_embeddings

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


def _require_real_embeddings() -> None:
    if env_api_key() is None:
        raise MissingCredentialError(
            "OPENAI_API_KEY is required for real-mode indexing",
            hint="set OPENAI_API_KEY or pass --mock",
        )
    raise InternalError("real-mode embeddings are not available in this build")


def run_index(*, workspace: Path, config: Config, top_n: int) -> IndexReport:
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
    if not config.mock:
        _require_real_embeddings()

    metrics, graph = compute_graph_metrics(
        scan.pages,
        scan.edges,
        wiki_state_hash=scan.wiki_state_hash,
        content_digest=scan.content_digest,
    )
    write_graph_metrics(workspace, metrics)
    embeddings = ensure_mock_embeddings(workspace, scan.pages)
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


def run_ingest(*, workspace: Path, config: Config, raw_file: str) -> IngestReport:
    raise InternalError("ingest is not implemented yet")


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
        if semantic and not config.mock:
            _require_semantic_credentials()
            semantic_status = "skipped_no_graph"
        elif semantic:
            semantic_status = "skipped_mock"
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
                    raise InternalError("semantic audit is not available in this build")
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

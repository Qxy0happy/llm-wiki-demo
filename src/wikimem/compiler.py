"""Command orchestration for ``index``, ``ingest``, ``lint``, and ``status``.

``index`` and ``status`` are complete; ``ingest``/``lint`` still raise an
internal error until their owning changes land.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .cache_manager import build_static_prefix, cache_section
from .config import WIKI_DIR, effective_status_config, env_api_key
from .errors import (
    DataError,
    DuplicateIdError,
    InternalError,
    MissingCredentialError,
)
from .graph_engine import (
    build_graph,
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
    LintReport,
    ScanResult,
)
from .retrieval import ensure_mock_embeddings

_CACHE_LOGGER = logging.getLogger("wikimem.cache")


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


def run_lint(
    *,
    workspace: Path,
    config: Config,
    top_n: int,
    strict: bool = False,
    periphery: bool = False,
    semantic: bool = False,
) -> LintReport:
    raise InternalError("lint is not implemented yet")

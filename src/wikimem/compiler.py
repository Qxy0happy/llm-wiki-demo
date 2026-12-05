"""Command orchestration for ``index``, ``ingest``, ``lint``, and ``status``.

``index`` is complete; the other commands still raise an internal error until
their owning changes land.
"""

from __future__ import annotations

from pathlib import Path

from .cache_manager import build_static_prefix, cache_section
from .config import WIKI_DIR, env_api_key
from .errors import (
    DataError,
    DuplicateIdError,
    InternalError,
    MissingCredentialError,
)
from .graph_engine import (
    compute_graph_metrics,
    count_components,
    scan_wiki,
    write_graph_metrics,
)
from .models import (
    Config,
    IndexReport,
    IngestReport,
    LintReport,
    ROLE_CORE,
    ROLE_MOC,
)
from .retrieval import ensure_mock_embeddings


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
            "l1_pages": cache["l1"]["pages"],
            "prefix_sha256": cache["prefix"]["sha256"],
            "prefix_bytes": cache["prefix"]["bytes"],
            "prefix_tokens_est": cache["prefix"]["tokens_est"],
        },
        warnings=warnings,
        skipped=list(scan.skipped),
    )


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

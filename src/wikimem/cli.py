"""Command-line interface: argument parsing, logging, output, exit codes."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

from .config import SCHEMA_VERSION, load_config
from .errors import (
    ExitCode,
    InputError,
    InternalError,
    UsageError,
    WikimemError,
    redact,
    register_secret,
)

COMMANDS: tuple[str, ...] = ("index", "query", "ingest", "status", "lint")

COMPONENTS: tuple[str, ...] = (
    "cli",
    "config",
    "tokenizer",
    "graph",
    "retrieval",
    "cache",
    "agent",
    "compiler",
    "llm",
)

DEFAULT_TOP_N: dict[str, int] = {
    "index": 10,
    "query": 15,
    "status": 5,
    "lint": 20,
}

QUERY_MAX_TOP_N = 15


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


class _LogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        name = record.name
        component = name.split(".", 1)[1] if "." in name else "cli"
        message = redact(record.getMessage())
        return f"{record.levelname.lower()} {component}: {message}"


def configure_logging(verbosity: int = 0) -> None:
    """Configure stderr-only logging exactly once per process invocation."""

    if verbosity >= 2:
        level = logging.DEBUG
    elif verbosity == 1:
        level = logging.INFO
    else:
        level = logging.WARNING

    logger = logging.getLogger("wikimem")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_LogFormatter())
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    register_secret(os.environ.get("OPENAI_API_KEY"))


def get_logger(component: str) -> logging.Logger:
    if component not in COMPONENTS:
        raise ValueError(f"unknown log component: {component}")
    return logging.getLogger(f"wikimem.{component}")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {value!r}") from None
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


class _Parser(argparse.ArgumentParser):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> NoReturn:
        raise UsageError(message, code="invalid_option")


def _add_common(
    parser: argparse.ArgumentParser,
    *,
    suppress: bool = False,
    include_top_n: bool = True,
) -> None:
    missing = argparse.SUPPRESS
    parser.add_argument(
        "--workspace", metavar="PATH", default=missing if suppress else None
    )
    parser.add_argument(
        "--mock", action="store_true", default=missing if suppress else False
    )
    parser.add_argument(
        "--json",
        dest="json",
        action="store_true",
        default=missing if suppress else False,
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=missing if suppress else 0,
        help="repeat for INFO (-v) or DEBUG (-vv)",
    )
    if include_top_n:
        parser.add_argument(
            "--top-n",
            dest="top_n",
            type=_non_negative_int,
            default=missing if suppress else None,
            metavar="N",
            help="maximum entries in ranked output (0 = all)",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="wikimem",
        description="Local Markdown knowledge base retrieval and Q&A.",
    )
    _add_common(parser)
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    index = subparsers.add_parser("index", help="build graph and metric caches")
    _add_common(index, suppress=True)

    query = subparsers.add_parser("query", help="answer a question")
    _add_common(query, suppress=True)
    query.add_argument("query_text", nargs="?", metavar="QUESTION")
    query.add_argument("--no-trace", action="store_true", default=False)
    query.add_argument("--strict", action="store_true", default=False)

    ingest = subparsers.add_parser("ingest", help="compile one raw document")
    _add_common(ingest, suppress=True, include_top_n=False)
    ingest.add_argument("raw_file", nargs="?", metavar="RAW_FILE")

    status = subparsers.add_parser("status", help="show local workspace status")
    _add_common(status, suppress=True)

    lint = subparsers.add_parser("lint", help="run deterministic checks")
    _add_common(lint, suppress=True)
    lint.add_argument("--strict", action="store_true", default=False)
    lint.add_argument("--periphery", action="store_true", default=False)
    lint.add_argument("--semantic", action="store_true", default=False)

    return parser


def _has_json_flag(argv: Sequence[str]) -> bool:
    return "--json" in argv


def _verbosity_from_argv(argv: Sequence[str]) -> int:
    count = 0
    for token in argv:
        if token in ("-v", "--verbose"):
            count += 1
        elif token.startswith("-") and not token.startswith("--"):
            body = token[1:]
            if body and set(body) == {"v"}:
                count += len(body)
    return count


def _detect_command(argv: Sequence[str]) -> str:
    value_options = {"--workspace", "--top-n"}
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--":
            index += 1
            continue
        if token in value_options:
            index += 2
            continue
        if token.startswith(("--workspace=", "--top-n=")):
            index += 1
            continue
        if token.startswith("-"):
            index += 1
            continue
        return token if token in COMMANDS else "global"
    return "global"


def _resolve_top_n(command: str, provided: int | None) -> int | None:
    if command == "ingest":
        if provided is not None:
            raise UsageError("--top-n is not accepted by ingest", code="invalid_option")
        return None
    value = DEFAULT_TOP_N[command] if provided is None else provided
    if command == "query" and value > QUERY_MAX_TOP_N:
        raise UsageError(
            f"--top-n must be between 0 and {QUERY_MAX_TOP_N} for query",
            code="invalid_option",
        )
    return value


def _resolve_workspace(value: str | None) -> Path:
    raw = Path(value) if value else Path.cwd()
    try:
        resolved = raw.resolve(strict=True)
    except (OSError, RuntimeError):
        raise InputError(
            "workspace does not exist", code="workspace_not_found"
        ) from None
    if not resolved.is_dir():
        raise InputError("workspace is not a directory", code="workspace_not_directory")
    return resolved


# ---------------------------------------------------------------------------
# Output and error rendering
# ---------------------------------------------------------------------------


def _one_line(text: Any) -> str:
    return " ".join(redact(text).split())


def _write_json(payload: Any) -> None:
    sys.stdout.write(
        json.dumps(payload, ensure_ascii=False, sort_keys=False, separators=(",", ":"))
        + "\n"
    )
    sys.stdout.flush()


def _report_error(exc: WikimemError, command: str, json_requested: bool) -> None:
    message = _one_line(str(exc))
    if json_requested:
        error: dict[str, Any] = {
            "code": exc.code,
            "message": message,
            "retryable": bool(exc.retryable),
        }
        if exc.hint:
            error["hint"] = _one_line(exc.hint)
        _write_json(
            {
                "schema_version": SCHEMA_VERSION,
                "command": command,
                "error": error,
            }
        )
        return
    sys.stderr.write(f"wikimem: error: {exc.code}: {message}\n")
    if exc.hint:
        sys.stderr.write(f"wikimem: hint: {_one_line(exc.hint)}\n")
    sys.stderr.flush()


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def _status_payload(workspace: Path, cli_mock: bool, top_n: int) -> dict[str, Any]:
    from .compiler import run_status

    config = load_config(workspace, mock=cli_mock)
    return run_status(workspace=workspace, config=config, top_n=top_n)


def _score_top(entries: list[dict[str, Any]]) -> str:
    return (
        ", ".join(f"{entry['id']}={entry['score']:.4f}" for entry in entries)
        or "(none)"
    )


def _id_list(ids: list[str], limit: int = 20) -> str:
    if not ids:
        return "(none)"
    shown = ids[:limit]
    text = ", ".join(shown)
    if len(ids) > limit:
        text += f" …(+{len(ids) - limit})"
    return text


def _format_status_human(payload: dict[str, Any]) -> str:
    graph = payload["graph"]
    hits = payload["hits"]
    metrics = payload["graph_metrics"]
    cache = payload["cache"]
    roles = hits["roles"]
    sha = cache["prefix"]["sha256"]
    short_sha = f"{sha[:6]}…{sha[-4:]}" if sha else "(none)"
    l0 = cache["l0"]
    l1 = cache["l1"]
    prefix = cache["prefix"]
    lines = [
        f"WikiMem status · mock={'true' if payload['mock'] else 'false'}",
        (
            "graph: "
            f"nodes={graph['nodes']} edges={graph['edges_directed']} "
            f"bidirectional={graph['edges_bidirectional']} isolated={graph['isolated']} "
            f"dead_links={graph['dead_links']} components={graph['components']}"
        ),
        (
            f"hits: converged={'true' if hits['converged'] else 'false'} "
            f"iterations={hits['iterations']} "
            f"degenerate={'true' if hits['degenerate'] else 'false'}"
        ),
        f"roles: MOC/综述={roles['MOC/综述']} 核心事实={roles['核心事实']}",
        (
            f"pagerank: alpha={metrics['pagerank']['alpha']:.4f} "
            f"top={_score_top(metrics['pagerank']['top'])}"
        ),
        f"hub: top={_score_top(metrics['hub']['top'])}",
        f"authority: top={_score_top(metrics['authority']['top'])}",
        (
            f"cache: l0={l0['entries']} entries {l0['tokens_est']}/"
            f"{l0['budget_tokens']} tokens l1={len(l1['pages'])} pages "
            f"{l1['tokens_est']}/{l1['budget_tokens']} tokens "
            f"prefix={short_sha} bytes={prefix['bytes']} "
            f"tokens={prefix['tokens_est']} "
            f"stale={'true' if cache['stale'] else 'false'}"
        ),
        f"l0: {_id_list(l0['ids'])}",
        f"l1: {_id_list(l1['pages'])}",
    ]
    return "\n".join(lines)


def _format_index_human(payload: dict[str, Any]) -> str:
    graph = payload["graph"]
    hits = payload["hits"]
    pagerank = payload["pagerank"]
    embeddings = payload["embeddings"]
    cache = payload["cache"]
    roles = hits["roles"]
    sha = cache["prefix_sha256"]
    short_sha = f"{sha[:6]}…{sha[-4:]}" if sha else "(none)"
    top = (
        ", ".join(f"{entry['id']}={entry['score']:.4f}" for entry in pagerank["top"])
        or "(none)"
    )
    lines = [
        f"WikiMem index · mock={'true' if payload['mock'] else 'false'} "
        f"status={payload['status']}",
        (
            "graph: "
            f"nodes={graph['nodes']} edges={graph['edges_directed']} "
            f"bidirectional={graph['edges_bidirectional']} "
            f"components={graph['components']} isolated={graph['isolated']} "
            f"dead_links={graph['dead_links']}"
        ),
        (
            f"hits: converged={'true' if hits['converged'] else 'false'} "
            f"iterations={hits['iterations']} "
            f"degenerate={'true' if hits['degenerate'] else 'false'}"
        ),
        f"roles: MOC/综述={roles['MOC/综述']} 核心事实={roles['核心事实']}",
        f"pagerank: alpha={pagerank['alpha']:.4f} top={top}",
        (
            f"embeddings: mode={embeddings['mode']} model={embeddings['model']} "
            f"dim={embeddings['dim']} rows={embeddings['rows']} "
            f"rebuilt={'true' if embeddings['rebuilt'] else 'false'}"
        ),
        (
            f"cache: l0={cache['l0_entries']} l1={cache['l1_pages']} "
            f"prefix={short_sha} bytes={cache['prefix_bytes']} "
            f"tokens={cache['prefix_tokens_est']}"
        ),
    ]
    if payload["skipped"]:
        lines.append(f"skipped: {len(payload['skipped'])}")
    if payload["warnings"]:
        lines.append("warnings: " + ", ".join(payload["warnings"]))
    return "\n".join(lines)


def _format_ingest_human(payload: dict[str, Any]) -> str:
    sha = payload["raw_sha256"]
    short_sha = f"{sha[:8]}…" if sha else "(none)"
    lines = [
        f"WikiMem ingest · status={payload['status']}",
        f"raw: {payload['raw_path']} sha256={short_sha}",
        f"created: {_id_list(payload['created'])}",
        f"updated: {_id_list(payload['updated'])}",
        f"unchanged: {_id_list(payload['unchanged'])}",
        f"moc_updated: {_id_list(payload['moc_updated'])}",
        f"pending: {_id_list(payload['pending'])}",
        (
            f"removed_links={payload['removed_links']} "
            f"repaired_anchors={payload['repaired_anchors']}"
        ),
        (f"cache: {payload['cache_status']} llm_calls={payload['llm_calls']}"),
    ]
    if payload["warnings"]:
        lines.append("warnings: " + ", ".join(payload["warnings"]))
    return "\n".join(lines)


def _format_lint_human(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    graph = payload["graph"]
    lines = [
        (
            f"WikiMem lint · fatal={summary['fatal']} error={summary['error']} "
            f"warning={summary['warning']} info={summary['info']}"
        ),
        (
            f"graph: nodes={graph['nodes']} edges={graph['edges']} "
            f"available={'true' if graph['graph_available'] else 'false'} "
            f"pagerank_converged={'true' if graph['pagerank_converged'] else 'false'}"
        ),
    ]
    findings = payload["findings"]
    if not findings:
        lines.append("findings: (none)")
    else:
        lines.append(f"findings: {len(findings)}")
        for finding in findings:
            location = []
            if finding["page_id"] is not None:
                location.append(f"page={finding['page_id']}")
            if finding["file"] is not None:
                location.append(f"file={finding['file']}")
            if finding["line"] is not None:
                location.append(f"line={finding['line']}")
            prefix = " ".join(location)
            suffix = f" {prefix}" if prefix else ""
            lines.append(
                f"  {finding['severity'].upper()} {finding['code']}"
                f"{suffix} — {finding['message']}"
            )
    suppressed = payload["suppressed"]
    if suppressed:
        pairs = ", ".join(f"{code}={count}" for code, count in suppressed.items())
        lines.append(f"suppressed: {pairs}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# query
# ---------------------------------------------------------------------------


def _format_query_human(payload: dict[str, Any]) -> str:
    from .agent import render_cards

    trace = payload["trace"]
    seed_recall = trace.get("seed_recall") or {}
    cards = trace.get("cards") or []
    # Only the short-circuit path has no retrieval payload; real mode can
    # report zero_hop=true (tool_calls.total==0) while still retaining the
    # seed/card data computed before its single chat call.
    zero_hop = bool(trace.get("zero_hop")) and not seed_recall and not cards

    def route_line(label: str, hits: list[dict[str, Any]], key: str) -> str:
        rendered = ", ".join(f"{hit['id']}={hit[key]:.4f}" for hit in hits) or "(none)"
        return f"seeds {label}: {rendered}"

    lines = [
        f"WikiMem query · mock={'true' if trace['mode'] == 'mock' else 'false'} "
        f"status={trace['status']}",
        f"query: {trace['query']}",
        f"tokens: {trace['n_tokens']} [{' '.join(trace['tokens'])}]",
    ]
    if zero_hop:
        lines.extend(
            [
                "seeds bm25: skipped (0-hop)",
                "seeds vector: skipped (0-hop)",
                "seeds rrf: skipped (0-hop)",
                "cards: skipped (0-hop)",
                "listwise: skipped (0-hop)",
                "reads: skipped (0-hop)",
            ]
        )
    else:
        lines.extend(
            [
                route_line("bm25", seed_recall.get("bm25_ranking") or [], "score"),
                route_line("vector", seed_recall.get("vector_ranking") or [], "score"),
                route_line("rrf", seed_recall.get("rrf") or [], "rrf_score"),
                (
                    f"cards: {len(cards)}/{trace.get('card_total', 0)} "
                    f"truncated={'true' if trace.get('card_truncated') else 'false'}"
                ),
            ]
        )
        rendered = render_cards([_card_from_dict(card) for card in cards])
        if rendered:
            lines.extend(rendered.split("\n\n"))
        listwise = trace.get("listwise") or {}
        lines.append(
            "listwise: selected="
            + (", ".join(listwise.get("selected") or []) or "(none)")
            + f" source={listwise.get('source', '-')} "
            + f"forced={'true' if listwise.get('forced') else 'false'}"
        )
        reads = trace.get("reads") or []
        pages_read = sorted(
            {
                doc_id
                for entry in reads
                if entry.get("tool") == "read_wiki_pages"
                for doc_id in (entry.get("returned") or [])
            }
        )
        lines.append(
            f"reads: rounds={trace.get('read_rounds', 0)} "
            f"pages={len(pages_read)} calls={trace.get('tool_calls', {}).get('total', 0)}"
        )
    citation = trace.get("citation") or {}
    lines.append(
        "citation: cited="
        + (", ".join(citation.get("cited") or []) or "(none)")
        + " unread="
        + (", ".join(citation.get("unread") or []) or "(none)")
        + " unknown="
        + (", ".join(citation.get("unknown") or []) or "(none)")
    )
    lines.append("answer:")
    lines.append(payload["answer"])
    decision = trace.get("decision_sha256") or ""
    short = f"{decision[:12]}…{decision[-4:]}" if decision else "(none)"
    lines.append(
        f"trace: status={trace['status']} decision={short} "
        f"read_rounds={trace.get('read_rounds', 0)}"
    )
    return "\n".join(lines)


def _card_from_dict(payload: dict[str, Any]) -> Any:
    from .models import CandidateCard

    return CandidateCard(
        id=payload["id"],
        title=payload["title"],
        summary=payload["summary"],
        role=payload["role"],
        ppr_score=payload["ppr_score"],
        is_seed=payload["is_seed"],
        in_links_count=payload["in_links_count"],
        out_links_count=payload["out_links_count"],
    )


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def _dispatch(args: argparse.Namespace) -> int:
    command = args.command
    if command is None:
        raise UsageError(
            "missing command",
            code="missing_command",
            hint="run 'wikimem --help' for usage",
        )

    top_n = _resolve_top_n(command, getattr(args, "top_n", None))
    workspace = _resolve_workspace(getattr(args, "workspace", None))
    json_output = bool(getattr(args, "json", False))
    mock_flag = bool(getattr(args, "mock", False))

    if command == "status":
        payload = _status_payload(workspace, mock_flag, int(top_n or 0))
        if json_output:
            _write_json(payload)
        else:
            sys.stdout.write(_format_status_human(payload) + "\n")
        return int(ExitCode.OK)

    config = load_config(workspace, mock=mock_flag)

    if command == "index":
        from .compiler import run_index

        report = run_index(workspace=workspace, config=config, top_n=int(top_n or 0))
        payload = report.to_dict()
        if json_output:
            _write_json(payload)
        else:
            sys.stdout.write(_format_index_human(payload) + "\n")
        return int(ExitCode.FAILURE) if payload["skipped"] else int(ExitCode.OK)

    if command == "query":
        from .agent import run_query

        query_text = args.query_text
        if query_text is None:
            raise UsageError("query expects exactly one argument", code="invalid_input")
        result = run_query(
            workspace=workspace,
            config=config,
            query=query_text,
            top_n=int(top_n or 0),
            strict=bool(args.strict),
            no_trace=bool(args.no_trace),
        )
        payload = result.to_dict()
        if json_output:
            _write_json(payload)
        else:
            sys.stdout.write(_format_query_human(payload) + "\n")
        trace = payload["trace"] or {}
        citation = trace.get("citation") or {}
        if bool(args.strict) and (
            trace.get("status") == "forced"
            or bool(citation.get("unread"))
            or bool(citation.get("unknown"))
        ):
            return int(ExitCode.FAILURE)
        return int(ExitCode.OK)

    if command == "ingest":
        from .compiler import run_ingest

        raw_file = args.raw_file
        if raw_file is None:
            raise UsageError(
                "ingest expects exactly one argument", code="invalid_input"
            )
        report = run_ingest(workspace=workspace, config=config, raw_file=raw_file)
        payload = report.to_dict()
        if json_output:
            _write_json(payload)
        else:
            sys.stdout.write(_format_ingest_human(payload) + "\n")
        if (
            payload["status"] in ("written", "unchanged")
            and payload["cache_status"] == "fresh"
        ):
            return int(ExitCode.OK)
        return int(ExitCode.FAILURE)

    if command == "lint":
        from .compiler import run_lint

        report = run_lint(
            workspace=workspace,
            config=config,
            top_n=int(top_n or 0),
            strict=bool(args.strict),
            periphery=bool(args.periphery),
            semantic=bool(args.semantic),
        )
        payload = report.to_dict()
        if json_output:
            _write_json(payload)
        else:
            sys.stdout.write(_format_lint_human(payload) + "\n")
        summary = payload["summary"]
        if summary["fatal"] or summary["error"]:
            return int(ExitCode.DATA)
        if bool(args.strict) and summary["warning"]:
            return int(ExitCode.FAILURE)
        return int(ExitCode.OK)

    raise UsageError(f"unknown command: {command}", code="invalid_option")


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    register_secret(os.environ.get("OPENAI_API_KEY"))
    json_requested = _has_json_flag(arguments)
    command_hint = _detect_command(arguments)
    configure_logging(_verbosity_from_argv(arguments))

    try:
        args = build_parser().parse_args(arguments)
        configure_logging(int(getattr(args, "verbose", 0) or 0))
        return _dispatch(args)
    except SystemExit:
        raise
    except WikimemError as exc:
        _report_error(exc, command_hint, json_requested)
        return int(exc.exit_code)
    except Exception as exc:  # noqa: BLE001 - top-level boundary
        get_logger("cli").debug("unexpected exception: %s", redact(repr(exc)))
        error = InternalError("unexpected internal error")
        _report_error(error, command_hint, json_requested)
        return int(ExitCode.INTERNAL)


if __name__ == "__main__":
    raise SystemExit(main())

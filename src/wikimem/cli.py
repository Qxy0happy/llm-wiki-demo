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

from .cache_manager import build_static_prefix, empty_cache_section
from .config import (
    SCHEMA_VERSION,
    WIKI_DIR,
    effective_status_config,
    load_config,
)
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


def _wiki_page_files(wiki: Path) -> list[Path]:
    if not wiki.is_dir():
        return []
    files = [
        entry
        for entry in wiki.iterdir()
        if entry.is_file()
        and entry.name.endswith(".md")
        and not entry.name.startswith(".")
        and not entry.name.endswith(".tmp")
    ]
    return sorted(files, key=lambda path: path.name)


def _status_payload(workspace: Path, cli_mock: bool) -> dict[str, Any]:
    config = load_config(workspace, mock=cli_mock)
    wiki = workspace / WIKI_DIR
    if not wiki.is_dir():
        raise InputError(
            "workspace has no wiki/ directory",
            code="wiki_not_found",
            hint="create wiki/ and add Markdown pages",
        )
    if _wiki_page_files(wiki):
        raise InternalError("status for a non-empty wiki is not implemented yet")

    prefix = build_static_prefix([], None, config)
    cache = empty_cache_section(prefix, config.cache)
    return {
        "schema_version": SCHEMA_VERSION,
        "mock": config.mock,
        "workspace": str(workspace),
        "graph": {
            "nodes": 0,
            "edges_directed": 0,
            "edges_bidirectional": 0,
            "isolated": 0,
            "dead_links": 0,
            "components": 0,
        },
        "hits": {
            "converged": True,
            "iterations": 0,
            "degenerate": True,
            "roles": {"MOC/综述": 0, "核心事实": 0},
        },
        "graph_metrics": {
            "pagerank": {"alpha": config.graph.pagerank_alpha, "top": []},
            "hub": {"top": []},
            "authority": {"top": []},
        },
        "cache": cache,
        "config": effective_status_config(config),
    }


def _format_status_human(payload: dict[str, Any]) -> str:
    graph = payload["graph"]
    hits = payload["hits"]
    metrics = payload["graph_metrics"]
    cache = payload["cache"]
    roles = hits["roles"]
    top_pagerank = metrics["pagerank"]["top"]
    pagerank_text = (
        ", ".join(f"{entry['id']}={entry['score']:.4f}" for entry in top_pagerank)
        or "(none)"
    )
    sha = cache["prefix"]["sha256"]
    short_sha = f"{sha[:6]}…{sha[-4:]}" if sha else "(none)"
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
        f"pagerank: alpha={metrics['pagerank']['alpha']:.4f} top={pagerank_text}",
        "hub: top=(none)",
        "authority: top=(none)",
        (
            f"cache: l0={cache['l0']['entries']} l1={cache['l1']['pages']} "
            f"prefix={short_sha} stale={'true' if cache['stale'] else 'false'}"
        ),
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
        payload = _status_payload(workspace, mock_flag)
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
            sys.stdout.write(payload["answer"].rstrip("\n") + "\n")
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
            sys.stdout.write(f"WikiMem ingest · status={payload['status']}\n")
        return int(ExitCode.OK)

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

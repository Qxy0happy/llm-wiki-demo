"""Command orchestration for ``index``, ``ingest``, ``lint``, and ``status``.

Only the CLI entry points exist in the skeleton; each raises an internal error
instead of producing a report until its owning change lands.
"""

from __future__ import annotations

from pathlib import Path

from .errors import InternalError
from .models import Config, IndexReport, IngestReport, LintReport


def run_index(*, workspace: Path, config: Config, top_n: int) -> IndexReport:
    raise InternalError("index is not implemented yet")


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

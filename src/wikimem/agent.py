"""Agent loop, candidate cards, tool harness, and mock listwise selection.

The query pipeline is delivered by later changes.  This module exposes the CLI
entry point so flag parsing and error rendering are already exercised end to
end; it never fabricates an answer.
"""

from __future__ import annotations

from pathlib import Path

from .errors import InternalError
from .models import Config, QueryResult


def run_query(
    *,
    workspace: Path,
    config: Config,
    query: str,
    top_n: int,
    strict: bool = False,
    no_trace: bool = False,
) -> QueryResult:
    """Execute ``wikimem query`` (not implemented in the skeleton)."""

    raise InternalError("query is not implemented yet")

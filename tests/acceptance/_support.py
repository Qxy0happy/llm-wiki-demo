"""Shared helpers for end-to-end acceptance tests.

Acceptance tests observe the product only through ``python -m wikimem``
subprocesses (SPEC §11.5); they never import ``wikimem`` internals.  Everything
here is therefore limited to process invocation, JSON decoding, and byte-level
file inspection.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR = REPO_ROOT / "seed_demo_wiki.py"

#: Fixed clock used by every ingest invocation.
NOW = "2026-12-04T00:00:00Z"

#: Never a real credential; the demo accepts must prove it never leaks.
CANARY_KEY = "sk-canary-DO-NOT-LEAK"

#: A discard port: any attempted HTTP call fails immediately instead of
#: reaching a network service, which makes mock-mode regressions observable.
DEAD_BASE_URL = "http://127.0.0.1:9/v1"


def base_env(**overrides: str | None) -> dict[str, str]:
    """Return an isolated environment for one CLI subprocess.

    A real API key is never inherited: mock mode must not need or use one.
    Overrides with ``None`` remove the variable.
    """

    env = dict(os.environ)
    for name in ("WIKIMEM_MOCK", "MODEL_NAME", "OPENAI_API_KEY"):
        env.pop(name, None)
    env["WIKIMEM_NOW"] = NOW
    env["OPENAI_BASE_URL"] = DEAD_BASE_URL
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    for name, value in overrides.items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    return env


def run(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Invoke ``python -m wikimem`` with ``argv`` and captured text output."""

    return subprocess.run(
        [sys.executable, "-m", "wikimem", *argv],
        cwd=str(cwd or REPO_ROOT),
        env=dict(env if env is not None else base_env()),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )


def _describe(argv: Sequence[str], result: subprocess.CompletedProcess[str]) -> str:
    return (
        f"command: python -m wikimem {' '.join(argv)}\n"
        f"exit: {result.returncode}\n"
        f"stdout:\n{result.stdout[-4000:]}\n"
        f"stderr:\n{result.stderr[-4000:]}"
    )


def parse_single_json(
    argv: Sequence[str], result: subprocess.CompletedProcess[str]
) -> dict[str, Any]:
    """Assert that stdout is exactly one JSON document and decode it."""

    stdout = result.stdout
    if not stdout.endswith("\n"):
        raise AssertionError(
            "--json stdout must end with exactly one newline\n"
            + _describe(argv, result)
        )
    if stdout.count("\n") != 1:
        raise AssertionError(
            "--json stdout must contain exactly one JSON document\n"
            + _describe(argv, result)
        )
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"--json stdout is not a single JSON document: {exc}\n"
            + _describe(argv, result)
        ) from exc
    if not isinstance(payload, dict):
        raise AssertionError(
            "--json stdout must decode to a JSON object\n" + _describe(argv, result)
        )
    return payload


def run_json(
    argv: Sequence[str],
    *,
    expect: int = 0,
    env: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], subprocess.CompletedProcess[str]]:
    """Run a CLI command, assert its exit code, and decode its JSON document."""

    result = run(argv, env=env)
    if result.returncode != expect:
        raise AssertionError(
            f"expected exit {expect}, got {result.returncode}\n"
            + _describe(argv, result)
        )
    return parse_single_json(argv, result), result


def seed_workspace(workspace: Path) -> Path:
    """Populate ``workspace`` with the deterministic demo fixture."""

    workspace = Path(workspace)
    result = subprocess.run(
        [sys.executable, str(GENERATOR), "--workspace", str(workspace)],
        cwd=str(REPO_ROOT),
        env=base_env(),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"demo generator failed with exit {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return workspace


def load_acceptance(workspace: Path) -> dict[str, Any]:
    payload = json.loads(
        (Path(workspace) / "acceptance.json").read_text(encoding="utf-8")
    )
    if not isinstance(payload, dict):
        raise AssertionError("acceptance.json must decode to an object")
    return payload


def nonseed_ids(trace: Mapping[str, Any]) -> list[str]:
    """Return non-seed ids in ``ppr_ranking`` order (SPEC §10.1)."""

    ranking = trace.get("ppr_ranking")
    assert isinstance(ranking, list) and ranking, "trace.ppr_ranking must be non-empty"
    return [row["id"] for row in ranking if not row["is_seed"]]


def nonseed_rank(trace: Mapping[str, Any], node: str) -> int:
    """1-based rank among non-seed nodes; fails when ``node`` is a seed."""

    ids = nonseed_ids(trace)
    try:
        return ids.index(node) + 1
    except ValueError as exc:
        raise AssertionError(
            f"{node!r} is absent from the non-seed ppr_ranking: {ids}"
        ) from exc


def ppr_score(trace: Mapping[str, Any], node: str) -> float:
    ranking = trace.get("ppr_ranking")
    assert isinstance(ranking, list), "trace.ppr_ranking must be a list"
    for row in ranking:
        if row["id"] == node:
            return float(row["ppr_score"])
    raise AssertionError(f"{node!r} does not appear in trace.ppr_ranking")


def card_for(trace: Mapping[str, Any], node: str) -> dict[str, Any] | None:
    return next((card for card in trace.get("cards", []) if card["id"] == node), None)


def ranking_score(seed_recall: Mapping[str, Any], route: str, node: str) -> float:
    """Score for ``node`` on ``bm25``/``vector``; absent hits score 0 (SPEC §6.6)."""

    for hit in seed_recall.get(f"{route}_ranking", []):
        if hit["id"] == node:
            return float(hit["score"])
    return 0.0


def manifest(root: Path) -> dict[str, str]:
    """sha256 manifest of ``wiki/``, ``raw/`` and ``.wikimem/`` files."""

    root = Path(root)
    digests: dict[str, str] = {}
    for name in ("wiki", "raw", ".wikimem"):
        base = root / name
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and not path.is_symlink():
                digests[str(path.relative_to(root))] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
    return digests


def without_timing(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of ``trace`` with the only wall-clock field removed."""

    return {key: value for key, value in trace.items() if key != "timing_ms"}


def trace_lines(workspace: Path) -> list[dict[str, Any]]:
    path = Path(workspace) / ".wikimem" / "traces" / "query.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]

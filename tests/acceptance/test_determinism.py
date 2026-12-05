"""Determinism, canary secrecy, and read-only lint (SPEC §10.7/§11.5)."""

from __future__ import annotations

from pathlib import Path

from support import cli as _support
import pytest

pytestmark = pytest.mark.acceptance

HASH_SEEDS = ("0", "7", "12345")


def _query(workspace: Path, query: str, *, env=None) -> dict:
    payload, _ = _support.run_json(
        ["query", query, "--workspace", str(workspace), "--mock", "--json"],
        env=env,
    )
    return payload


def test_two_identical_queries_are_byte_deterministic(indexed: Path) -> None:
    query = _support.load_acceptance(indexed)["scenario1"]["query"]
    first = _query(indexed, query)
    second = _query(indexed, query)

    assert first["trace"]["decision_sha256"] == second["trace"]["decision_sha256"]
    assert _support.without_timing(first["trace"]) == _support.without_timing(
        second["trace"]
    )

    lines = _support.trace_lines(indexed)
    assert len(lines) == 2
    assert _support.without_timing(lines[0]) == _support.without_timing(lines[1])
    # The JSONL line and the --json trace are field-identical (SPEC §8.5/§6.6).
    assert _support.without_timing(lines[0]) == _support.without_timing(first["trace"])
    assert lines[0]["decision_sha256"] == lines[1]["decision_sha256"]


def test_pythonhashseed_does_not_change_trace(indexed: Path) -> None:
    query = _support.load_acceptance(indexed)["scenario2"]["query"]
    traces = []
    for seed in HASH_SEEDS:
        payload = _query(indexed, query, env=_support.base_env(PYTHONHASHSEED=seed))
        traces.append(payload["trace"])

    stripped = [_support.without_timing(trace) for trace in traces]
    assert stripped[0] == stripped[1] == stripped[2]
    assert len({trace["decision_sha256"] for trace in traces}) == 1


def test_lint_is_read_only(indexed: Path) -> None:
    before = _support.manifest(indexed)
    report, _ = _support.run_json(
        [
            "lint",
            "--semantic",
            "--periphery",
            "--workspace",
            str(indexed),
            "--mock",
            "--json",
        ]
    )
    assert report["command"] == "lint"
    after = _support.manifest(indexed)
    assert after == before
    assert not any(path.startswith(".wikimem/traces/") for path in after)


def test_canary_never_leaks_and_mock_stays_offline(tmp_path: Path) -> None:
    workspace = _support.seed_workspace(tmp_path / "canary")
    env = _support.base_env(
        OPENAI_API_KEY=_support.CANARY_KEY, MODEL_NAME="canary-model"
    )
    query = _support.load_acceptance(workspace)["scenario1"]["query"]
    commands = [
        ["index", "--workspace", str(workspace), "--mock", "-vv", "--json"],
        ["status", "--workspace", str(workspace), "--mock", "-vv", "--json"],
        [
            "lint",
            "--semantic",
            "--periphery",
            "--workspace",
            str(workspace),
            "--mock",
            "-vv",
            "--json",
        ],
        [
            "query",
            query,
            "--workspace",
            str(workspace),
            "--mock",
            "-vv",
            "--json",
        ],
        [
            "ingest",
            "raw/缓存一致性协议.md",
            "--workspace",
            str(workspace),
            "--mock",
            "-vv",
            "--json",
        ],
    ]

    outputs = []
    for argv in commands:
        result = _support.run(argv, env=env)
        # OPENAI_BASE_URL points at a discard port; a real call would fail.
        assert result.returncode == 0, (
            f"{argv} failed with {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        outputs.append(result.stdout + result.stderr)

    for output in outputs:
        assert _support.CANARY_KEY not in output

    scanned = 0
    for path in sorted(workspace.rglob("*")):
        if path.is_file():
            scanned += 1
            assert _support.CANARY_KEY.encode() not in path.read_bytes(), (
                f"canary leaked into {path}"
            )
    assert scanned > 0

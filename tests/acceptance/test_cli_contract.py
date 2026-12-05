"""CLI contract, exit-code matrix, and lint report shape (SPEC §8/§10.6)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from support import cli as _support
import pytest

pytestmark = pytest.mark.acceptance

COMMANDS = ("index", "query", "ingest", "status", "lint")

ENVELOPE_KEYS = {"schema_version", "command", "error"}
ERROR_KEYS = {"code", "message", "retryable", "hint", "details"}


def _scenario_query(workspace: Path, name: str) -> str:
    return _support.load_acceptance(workspace)[name]["query"]


def _duplicate_workspace(base: Path) -> Path:
    """Seeded workspace whose wiki has two pages with the same id."""

    workspace = _support.seed_workspace(base)
    shutil.copyfile(
        workspace / "wiki" / "cache.md", workspace / "wiki" / "cache-copy.md"
    )
    return workspace


def test_help_and_argument_errors() -> None:
    env = _support.base_env()

    main_help = _support.run(["--help"], env=env)
    assert main_help.returncode == 0
    assert "usage: wikimem" in main_help.stdout
    assert main_help.stderr == ""

    for command in COMMANDS:
        result = _support.run([command, "--help"], env=env)
        assert result.returncode == 0, f"{command} --help failed: {result.stderr}"
        assert "usage: wikimem" in result.stdout

    missing = _support.run([], env=env)
    assert missing.returncode == 2
    assert missing.stdout == ""

    unknown = _support.run(["frobnicate"], env=env)
    assert unknown.returncode == 2

    bad_option = _support.run(["status", "--frobnicate"], env=env)
    assert bad_option.returncode == 2


def test_all_five_commands_succeed(indexed: Path) -> None:
    workspace = str(indexed)

    index, _ = _support.run_json(
        ["index", "--workspace", workspace, "--mock", "--json"]
    )
    assert index["command"] == "index"
    assert index["status"] == "ok"
    assert index["mock"] is True
    assert index["graph"]["nodes"] == 20
    assert index["graph"]["edges_directed"] == 74
    assert index["graph"]["dead_links"] == 1
    assert index["pagerank"]["alpha"] == 0.15
    assert index["embeddings"]["mode"] == "mock"

    status, _ = _support.run_json(
        ["status", "--workspace", workspace, "--mock", "--json"]
    )
    assert status["mock"] is True
    assert status["cache"]["stale"] is False

    lint, _ = _support.run_json(
        ["lint", "--semantic", "--workspace", workspace, "--mock", "--json"]
    )
    assert lint["command"] == "lint"
    assert lint["summary"]["fatal"] == 0
    assert lint["summary"]["error"] == 0
    assert lint["summary"]["warning"] >= 1

    for name in ("scenario1", "scenario2", "scenario3"):
        payload, _ = _support.run_json(
            [
                "query",
                _scenario_query(indexed, name),
                "--workspace",
                workspace,
                "--mock",
                "--json",
            ]
        )
        assert set(payload) == {"answer", "trace"}
        assert payload["trace"]["status"] == "ok"

    first, _ = _support.run_json(
        [
            "ingest",
            "raw/缓存一致性协议.md",
            "--workspace",
            workspace,
            "--mock",
            "--json",
        ]
    )
    assert first["command"] == "ingest"
    assert first["status"] == "written"
    assert "缓存一致性协议" in first["created"]
    assert first["llm_calls"] == 0
    assert first["cache_status"] == "fresh"

    second, _ = _support.run_json(
        [
            "ingest",
            "raw/缓存一致性协议.md",
            "--workspace",
            workspace,
            "--mock",
            "--json",
        ]
    )
    assert second["status"] == "unchanged"
    assert second["created"] == []
    assert second["updated"] == []
    assert second["pending"] == []
    assert second["llm_calls"] == 0
    assert second["wiki_state_after"] == first["wiki_state_after"]


def test_global_options_before_and_after_subcommand(indexed: Path) -> None:
    workspace = str(indexed)
    after, _ = _support.run_json(
        ["status", "--workspace", workspace, "--mock", "--json", "--top-n", "0"]
    )
    before, _ = _support.run_json(
        ["--workspace", workspace, "--mock", "--json", "--top-n", "0", "status"]
    )
    assert before == after

    verbose = _support.run(
        ["--workspace", workspace, "-v", "status", "--mock", "--json", "--top-n", "0"],
        env=_support.base_env(),
    )
    assert verbose.returncode == 0
    assert json.loads(verbose.stdout) == after


def test_top_n_defaults_overrides_and_ingest_rejection(indexed: Path) -> None:
    workspace = str(indexed)
    index, _ = _support.run_json(
        ["index", "--workspace", workspace, "--mock", "--json"]
    )
    assert len(index["pagerank"]["top"]) == 10

    status, _ = _support.run_json(
        ["status", "--workspace", workspace, "--mock", "--json"]
    )
    assert len(status["graph_metrics"]["pagerank"]["top"]) == 5

    lint, _ = _support.run_json(["lint", "--workspace", workspace, "--mock", "--json"])
    assert lint["params"]["top_n"] == 20

    query = _scenario_query(indexed, "scenario1")
    payload, _ = _support.run_json(
        ["query", query, "--workspace", workspace, "--mock", "--json"]
    )
    assert payload["trace"]["card_total"] == 20
    assert len(payload["trace"]["cards"]) == 15

    narrowed, _ = _support.run_json(
        ["index", "--workspace", workspace, "--mock", "--json", "--top-n", "3"]
    )
    assert len(narrowed["pagerank"]["top"]) == 3

    everything, _ = _support.run_json(
        ["status", "--workspace", workspace, "--mock", "--json", "--top-n", "0"]
    )
    assert len(everything["graph_metrics"]["pagerank"]["top"]) == 20

    zero, _ = _support.run_json(
        ["query", query, "--workspace", workspace, "--mock", "--json", "--top-n", "0"]
    )
    assert len(zero["trace"]["cards"]) == 15

    rejected = _support.run(
        [
            "ingest",
            "raw/ops.md",
            "--workspace",
            workspace,
            "--mock",
            "--json",
            "--top-n",
            "5",
        ]
    )
    assert rejected.returncode == 2
    envelope = json.loads(rejected.stdout)
    assert envelope["command"] == "ingest"
    assert envelope["error"]["code"] == "invalid_option"

    too_large = _support.run(
        ["query", query, "--workspace", workspace, "--mock", "--json", "--top-n", "16"]
    )
    assert too_large.returncode == 2


def test_query_exactly_one_positional(indexed: Path) -> None:
    workspace = str(indexed)

    missing = _support.run(["query", "--workspace", workspace, "--mock", "--json"])
    assert missing.returncode == 2
    envelope = json.loads(missing.stdout)
    assert set(envelope) == ENVELOPE_KEYS
    assert envelope["error"]["code"] == "invalid_input"

    extra = _support.run(
        ["query", "one", "two", "--workspace", workspace, "--mock", "--json"]
    )
    assert extra.returncode == 2
    envelope = json.loads(extra.stdout)
    assert envelope["error"]["code"] == "invalid_option"

    empty, _ = _support.run_json(
        ["query", "", "--workspace", workspace, "--mock", "--json"]
    )
    assert set(empty) == {"answer", "trace"}
    assert empty["trace"]["query"] == ""
    assert empty["trace"]["status"] == "ok"


def test_json_stdout_is_one_document(indexed: Path) -> None:
    result = _support.run(["status", "--workspace", str(indexed), "--mock", "--json"])
    assert result.returncode == 0
    assert result.stdout.endswith("\n")
    assert result.stdout.count("\n") == 1
    payload = json.loads(result.stdout)
    assert payload["mock"] is True
    assert payload["workspace"] == str(indexed)
    assert result.stderr == ""


def test_failure_envelope(indexed: Path) -> None:
    missing_workspace = indexed / "does-not-exist"
    result = _support.run(
        ["index", "--workspace", str(missing_workspace), "--mock", "--json"]
    )
    assert result.returncode == 2
    payload = json.loads(result.stdout)
    assert set(payload) == ENVELOPE_KEYS
    assert payload["schema_version"] == 1
    assert payload["command"] == "index"
    error = payload["error"]
    assert {"code", "message", "retryable"} <= set(error)
    assert set(error) <= ERROR_KEYS
    assert error["code"] == "workspace_not_found"
    assert error["retryable"] is False
    assert error["message"]


def test_exit_code_one_quality_degradation(tmp_path: Path) -> None:
    skipped = _support.seed_workspace(tmp_path / "skipped")
    (skipped / "wiki" / "broken.md").write_bytes(b"\xff\xfe\x00")
    result = _support.run(["index", "--workspace", str(skipped), "--mock", "--json"])
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["status"] == "partial"
    assert report["skipped"][0]["reason"] == "invalid_encoding"

    strict = _support.seed_workspace(tmp_path / "strict")
    _support.run_json(["index", "--workspace", str(strict), "--mock", "--json"])
    result = _support.run(
        ["lint", "--workspace", str(strict), "--mock", "--strict", "--json"]
    )
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["command"] == "lint"
    assert report["summary"]["fatal"] == 0
    assert report["summary"]["error"] == 0
    assert report["summary"]["warning"] >= 1

    partial = _support.seed_workspace(tmp_path / "partial")
    _support.run_json(["index", "--workspace", str(partial), "--mock", "--json"])
    raw = partial / "raw" / "ops.md"
    raw.write_text(
        raw.read_text(encoding="utf-8") + "\n新增一行用于验收。\n", encoding="utf-8"
    )
    result = _support.run(
        [
            "ingest",
            "raw/ops.md",
            "--workspace",
            str(partial),
            "--mock",
            "--json",
        ]
    )
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["command"] == "ingest"
    assert report["status"] == "partial"
    assert report["pending"]
    assert report["llm_calls"] == 0


def test_exit_code_two_usage_input_and_credentials(
    indexed: Path, tmp_path: Path
) -> None:
    env = _support.base_env()

    unknown = _support.run(["frobnicate", "--json"], env=env)
    assert unknown.returncode == 2
    assert json.loads(unknown.stdout)["command"] == "global"

    bad_option = _support.run(["status", "--frobnicate", "--json"], env=env)
    assert bad_option.returncode == 2

    missing_workspace = _support.run(
        ["index", "--workspace", str(tmp_path / "absent"), "--mock", "--json"],
        env=env,
    )
    assert missing_workspace.returncode == 2
    assert (
        json.loads(missing_workspace.stdout)["error"]["code"] == "workspace_not_found"
    )

    bad_path = _support.run(
        [
            "ingest",
            "raw/nope.md",
            "--workspace",
            str(indexed),
            "--mock",
            "--json",
        ],
        env=env,
    )
    assert bad_path.returncode == 2
    assert json.loads(bad_path.stdout)["error"]["code"] == "raw_not_found"

    (indexed / "raw" / "not-allowed.bin").write_bytes(b"bin")
    bad_type = _support.run(
        [
            "ingest",
            "raw/not-allowed.bin",
            "--workspace",
            str(indexed),
            "--mock",
            "--json",
        ],
        env=env,
    )
    assert bad_type.returncode == 2
    assert json.loads(bad_type.stdout)["error"]["code"] == "unsupported_raw_type"

    real_without_key = _support.run(
        ["query", "x", "--workspace", str(indexed), "--json"], env=env
    )
    assert real_without_key.returncode == 2
    envelope = json.loads(real_without_key.stdout)
    assert envelope["error"]["code"] == "missing_api_key"
    assert envelope["error"]["retryable"] is False


def test_exit_code_three_data_errors(tmp_path: Path) -> None:
    duplicate = _duplicate_workspace(tmp_path / "lint-dup")
    result = _support.run(["lint", "--workspace", str(duplicate), "--mock", "--json"])
    assert result.returncode == 3
    report = json.loads(result.stdout)
    assert report["summary"]["fatal"] >= 1
    assert report["graph"]["graph_available"] is False
    assert report["graph"]["pagerank_converged"] is False
    assert "duplicate_id" in [finding["code"] for finding in report["findings"]]

    stale = _support.seed_workspace(tmp_path / "stale")
    result = _support.run(
        [
            "query",
            _scenario_query(stale, "scenario1"),
            "--workspace",
            str(stale),
            "--mock",
            "--json",
        ]
    )
    assert result.returncode == 3
    envelope = json.loads(result.stdout)
    assert set(envelope) == ENVELOPE_KEYS
    assert envelope["error"]["code"] == "stale_index"

    conflict = _duplicate_workspace(tmp_path / "ingest-dup")
    result = _support.run(
        [
            "ingest",
            "raw/ops.md",
            "--workspace",
            str(conflict),
            "--mock",
            "--json",
        ]
    )
    assert result.returncode == 3
    envelope = json.loads(result.stdout)
    assert set(envelope) == ENVELOPE_KEYS
    assert envelope["error"]["code"] == "duplicate_id"


def test_exit_code_four_write_failure(tmp_path: Path) -> None:
    workspace = _support.seed_workspace(tmp_path / "blocked")
    (workspace / ".wikimem").write_text("not a directory\n", encoding="utf-8")
    result = _support.run(["index", "--workspace", str(workspace), "--mock", "--json"])
    assert result.returncode == 4
    envelope = json.loads(result.stdout)
    assert set(envelope) == ENVELOPE_KEYS
    assert envelope["command"] == "index"
    assert envelope["error"]["code"] == "write_failed"
    assert envelope["error"]["retryable"] is False


def test_lint_json_shape_and_semantic_mock(indexed: Path) -> None:
    report, _ = _support.run_json(
        [
            "lint",
            "--semantic",
            "--workspace",
            str(indexed),
            "--mock",
            "--json",
        ]
    )
    assert set(report) == {
        "schema_version",
        "command",
        "workspace",
        "wiki_state_hash",
        "graph",
        "params",
        "summary",
        "suppressed",
        "findings",
    }
    assert report["command"] == "lint"
    assert report["schema_version"] == 1
    assert set(report["graph"]) == {
        "nodes",
        "edges",
        "graph_available",
        "pagerank_alpha",
        "pagerank_converged",
        "pagerank_iterations",
    }
    assert report["graph"]["graph_available"] is True
    assert set(report["params"]) == {"top_n", "strict", "periphery", "semantic"}
    assert report["params"]["semantic"] == "skipped_mock"
    assert set(report["summary"]) == {"fatal", "error", "warning", "info"}
    assert report["summary"]["fatal"] == 0
    assert report["summary"]["error"] == 0
    assert report["summary"]["warning"] >= 1
    assert "dead_link" in [finding["code"] for finding in report["findings"]]
    for finding in report["findings"]:
        assert set(finding) == {
            "code",
            "severity",
            "message",
            "page_id",
            "file",
            "line",
            "pagerank",
            "rank",
            "details",
        }
        assert finding["severity"] in {"fatal", "error", "warning", "info"}


def test_lint_periphery_reports_info(seeded: Path) -> None:
    catalog_sha = hashlib.sha256(
        (seeded / "raw" / "catalog.md").read_bytes()
    ).hexdigest()
    (seeded / "wiki" / "leaf.md").write_text(
        "---\n"
        "id: leaf\n"
        "title: 边缘叶\n"
        "summary: 单链路的验收叶节点。\n"
        "sources:\n"
        "  - path: raw/catalog.md\n"
        f"    sha256: {catalog_sha}\n"
        "---\n"
        "边缘叶只链到 [[edge]]。\n",
        encoding="utf-8",
    )
    report, _ = _support.run_json(
        ["lint", "--periphery", "--workspace", str(seeded), "--mock", "--json"]
    )
    assert report["params"]["periphery"] is True
    infos = [
        finding
        for finding in report["findings"]
        if finding["code"] == "peripheral_page"
    ]
    assert infos
    assert all(finding["severity"] == "info" for finding in infos)
    assert any(finding["page_id"] == "leaf" for finding in infos)
    assert report["summary"]["info"] >= 1

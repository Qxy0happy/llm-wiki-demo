from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def run_cli(
    *arguments: str,
    cwd: Path,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for name in ("WIKIMEM_MOCK", "OPENAI_API_KEY", "OPENAI_BASE_URL", "MODEL_NAME"):
        env.pop(name, None)
    env["PYTHONHASHSEED"] = "0"
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "wikimem", *arguments],
        cwd=str(cwd),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def parse_single_json_document(stdout: str) -> dict:
    decoder = json.JSONDecoder()
    payload, end = decoder.raw_decode(stdout.lstrip())
    assert stdout.lstrip()[end:].strip() == ""
    assert isinstance(payload, dict)
    return payload


def empty_workspace(tmp_path: Path) -> Path:
    (tmp_path / "wiki").mkdir()
    return tmp_path


def test_help_exits_zero(tmp_path: Path) -> None:
    result = run_cli("--help", cwd=tmp_path)
    assert result.returncode == 0
    assert "usage: wikimem" in result.stdout
    assert result.stderr == ""


def test_missing_command_exits_two_with_envelope(tmp_path: Path) -> None:
    result = run_cli("--json", cwd=tmp_path)
    assert result.returncode == 2
    payload = parse_single_json_document(result.stdout)
    assert payload == {
        "schema_version": 1,
        "command": "global",
        "error": {
            "code": "missing_command",
            "message": "missing command",
            "retryable": False,
            "hint": "run 'wikimem --help' for usage",
        },
    }
    assert result.stderr == ""


def test_unknown_command_exits_two(tmp_path: Path) -> None:
    result = run_cli("frobnicate", "--json", cwd=tmp_path)
    assert result.returncode == 2
    payload = parse_single_json_document(result.stdout)
    assert payload["command"] == "global"
    assert payload["error"]["code"] == "invalid_option"


def test_unknown_option_after_command_exits_two(tmp_path: Path) -> None:
    result = run_cli("status", "--nope", "--json", cwd=tmp_path)
    assert result.returncode == 2
    payload = parse_single_json_document(result.stdout)
    assert payload["command"] == "status"
    assert payload["error"]["code"] == "invalid_option"


def test_unknown_option_before_command_exits_two(tmp_path: Path) -> None:
    result = run_cli("--nope", "status", "--json", cwd=tmp_path)
    assert result.returncode == 2
    assert (
        parse_single_json_document(result.stdout)["error"]["code"] == "invalid_option"
    )


def test_missing_workspace_exits_two(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    result = run_cli("--workspace", str(missing), "status", "--json", cwd=tmp_path)
    assert result.returncode == 2
    payload = parse_single_json_document(result.stdout)
    assert payload["error"]["code"] == "workspace_not_found"
    assert result.stderr == ""


def test_human_error_uses_stderr_and_empty_stdout(tmp_path: Path) -> None:
    result = run_cli("frobnicate", cwd=tmp_path)
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.startswith("wikimem: error: invalid_option: ")


def test_missing_wiki_directory_exits_two(tmp_path: Path) -> None:
    result = run_cli("status", "--mock", "--json", cwd=tmp_path)
    assert result.returncode == 2
    payload = parse_single_json_document(result.stdout)
    assert payload["error"]["code"] == "wiki_not_found"


def test_empty_status_json_shape(tmp_path: Path) -> None:
    workspace = empty_workspace(tmp_path)
    result = run_cli("status", "--mock", "--json", cwd=workspace)
    assert result.returncode == 0, result.stderr
    payload = parse_single_json_document(result.stdout)

    assert list(payload) == [
        "schema_version",
        "mock",
        "workspace",
        "graph",
        "hits",
        "graph_metrics",
        "cache",
        "config",
    ]
    assert payload["schema_version"] == 1
    assert payload["mock"] is True
    assert payload["workspace"] == str(workspace.resolve())
    assert payload["graph"] == {
        "nodes": 0,
        "edges_directed": 0,
        "edges_bidirectional": 0,
        "isolated": 0,
        "dead_links": 0,
        "components": 0,
    }
    assert payload["hits"]["roles"] == {"MOC/综述": 0, "核心事实": 0}
    assert payload["graph_metrics"] == {
        "pagerank": {"alpha": 0.15, "top": []},
        "hub": {"top": []},
        "authority": {"top": []},
    }
    cache = payload["cache"]
    assert cache["l0"]["entries"] == 0 and cache["l0"]["ids"] == []
    assert cache["l1"]["pages"] == 0
    assert cache["stale"] is False
    assert cache["zero_hop_version"] == "zhg1"
    assert cache["prefix"]["sha256"]
    assert cache["prefix"]["bytes"] > 0
    assert set(payload["config"]) == {
        "cache.l0_budget_tokens",
        "cache.l1_budget_tokens",
        "cache.l1_max_pages",
        "cache.zero_hop_min_matches",
        "cache.zero_hop_min_cover",
        "llm.mode",
        "llm.prompt_cache",
    }
    assert payload["config"]["llm.mode"] == "mock"
    assert payload["config"]["llm.prompt_cache"] == "off"
    assert not (workspace / ".wikimem").exists()
    assert result.stderr == ""


def test_global_options_accepted_before_subcommand(tmp_path: Path) -> None:
    workspace = empty_workspace(tmp_path)
    result = run_cli("--mock", "--json", "--top-n", "3", "status", cwd=workspace)
    assert result.returncode == 0, result.stderr
    parse_single_json_document(result.stdout)


def test_top_n_is_rejected_for_ingest(tmp_path: Path) -> None:
    workspace = empty_workspace(tmp_path)
    result = run_cli("--top-n", "3", "ingest", "raw/a.txt", "--json", cwd=workspace)
    assert result.returncode == 2
    assert (
        parse_single_json_document(result.stdout)["error"]["code"] == "invalid_option"
    )


def test_query_requires_exactly_one_argument(tmp_path: Path) -> None:
    workspace = empty_workspace(tmp_path)
    result = run_cli("query", "--mock", "--json", cwd=workspace)
    assert result.returncode == 2
    assert parse_single_json_document(result.stdout)["error"]["code"] == "invalid_input"


def test_query_top_n_upper_bound(tmp_path: Path) -> None:
    workspace = empty_workspace(tmp_path)
    result = run_cli("query", "q", "--top-n", "16", "--mock", "--json", cwd=workspace)
    assert result.returncode == 2
    assert (
        parse_single_json_document(result.stdout)["error"]["code"] == "invalid_option"
    )


def test_unimplemented_commands_report_internal_error(tmp_path: Path) -> None:
    workspace = empty_workspace(tmp_path)
    for command in ("index", "lint"):
        result = run_cli(command, "--mock", "--json", cwd=workspace)
        assert result.returncode == 4
        payload = parse_single_json_document(result.stdout)
        assert payload["command"] == command
        assert payload["error"]["code"] == "internal"
    result = run_cli("query", "hello", "--mock", "--json", cwd=workspace)
    assert result.returncode == 4
    assert parse_single_json_document(result.stdout)["error"]["code"] == "internal"
    result = run_cli("ingest", "raw/a.txt", "--mock", "--json", cwd=workspace)
    assert result.returncode == 4
    assert parse_single_json_document(result.stdout)["error"]["code"] == "internal"

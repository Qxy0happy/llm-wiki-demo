from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

CANARY = "sk-canary-never-print-this"


def build_workspace(root: Path) -> None:
    (root / "wiki").mkdir()
    (root / "wiki" / "alpha.md").write_text(
        "---\nid: alpha\ntitle: Alpha\nsummary: Alpha summary\n---\nAlpha body.\n",
        encoding="utf-8",
    )
    (root / "raw").mkdir()
    (root / "raw" / "a.txt").write_text("raw text\n", encoding="utf-8")


def run_cli(
    *arguments: str, cwd: Path, env_extra: dict[str, str] | None = None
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


def payload(result: subprocess.CompletedProcess[str]) -> dict:
    return json.loads(result.stdout)


def test_index_real_missing_key_exits_two(tmp_path: Path) -> None:
    build_workspace(tmp_path)
    result = run_cli("index", "--json", cwd=tmp_path)

    assert result.returncode == 2
    assert payload(result)["error"]["code"] == "missing_api_key"
    assert not (tmp_path / ".wikimem").exists()


def test_query_real_missing_key_and_model_exit_two(tmp_path: Path) -> None:
    build_workspace(tmp_path)
    missing_key = run_cli("query", "q", "--json", cwd=tmp_path)
    assert missing_key.returncode == 2
    assert payload(missing_key)["error"]["code"] == "missing_api_key"

    missing_model = run_cli(
        "query",
        "q",
        "--json",
        cwd=tmp_path,
        env_extra={"OPENAI_API_KEY": CANARY},
    )
    assert missing_model.returncode == 2
    assert payload(missing_model)["error"]["code"] == "missing_model"
    assert CANARY not in missing_model.stdout
    assert CANARY not in missing_model.stderr


def test_lint_semantic_real_missing_model_exits_two(tmp_path: Path) -> None:
    build_workspace(tmp_path)
    result = run_cli(
        "lint",
        "--semantic",
        "--json",
        cwd=tmp_path,
        env_extra={"OPENAI_API_KEY": CANARY},
    )

    assert result.returncode == 2
    assert payload(result)["error"]["code"] == "missing_model"
    assert CANARY not in result.stdout + result.stderr


def test_ingest_real_missing_model_exits_two(tmp_path: Path) -> None:
    build_workspace(tmp_path)
    result = run_cli(
        "ingest",
        "raw/a.txt",
        "--json",
        cwd=tmp_path,
        env_extra={"OPENAI_API_KEY": CANARY},
    )

    assert result.returncode == 2
    assert payload(result)["error"]["code"] == "missing_model"
    assert CANARY not in result.stdout + result.stderr

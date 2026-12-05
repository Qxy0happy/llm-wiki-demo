from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

THREE_PAGE_FIXTURE = {
    "alpha.md": (
        "---\n"
        "id: alpha\n"
        "title: Alpha\n"
        "summary: 讲 alpha 的摘要\n"
        "---\n"
        "Alpha 指向 [[beta]] 与 [[gamma]]。\n"
    ),
    "beta.md": (
        "---\nid: beta\ntitle: Beta\nsummary: ''\n---\nBeta 指向 [[alpha]]。\n"
    ),
    "gamma.md": (
        "---\n"
        "id: gamma\n"
        "title: Gamma\n"
        "summary: gamma 摘要\n"
        "---\n"
        "Gamma 指向 [[alpha]] 和死链 [[nope]]。\n"
    ),
}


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


def parse_single_json_document(stdout: str) -> dict:
    decoder = json.JSONDecoder()
    payload, end = decoder.raw_decode(stdout.lstrip())
    assert stdout.lstrip()[end:].strip() == ""
    assert isinstance(payload, dict)
    return payload


def workspace(tmp_path: Path, pages: dict[str, str] | None = None) -> Path:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    for name, text in (pages or {}).items():
        (wiki / name).write_text(text, encoding="utf-8")
    return tmp_path


def test_index_three_page_fixture_json(tmp_path: Path) -> None:
    root = workspace(tmp_path, THREE_PAGE_FIXTURE)
    result = run_cli("index", "--mock", "--json", cwd=root)

    assert result.returncode == 0, result.stderr
    payload = parse_single_json_document(result.stdout)
    assert list(payload) == [
        "schema_version",
        "command",
        "mock",
        "status",
        "workspace",
        "wiki_state_hash",
        "graph",
        "hits",
        "pagerank",
        "embeddings",
        "cache",
        "warnings",
        "skipped",
    ]
    assert payload["mock"] is True
    assert payload["status"] == "ok"
    assert payload["workspace"] == str(root.resolve())
    assert payload["wiki_state_hash"]
    assert payload["graph"] == {
        "nodes": 3,
        "edges_directed": 4,
        "edges_bidirectional": 2,
        "components": 1,
        "isolated": 0,
        "dead_links": 1,
    }
    assert payload["hits"]["converged"] is True
    assert set(payload["hits"]["roles"]) == {"MOC/综述", "核心事实"}
    assert sum(payload["hits"]["roles"].values()) == 3
    assert payload["pagerank"]["alpha"] == 0.15
    assert [entry["id"] for entry in payload["pagerank"]["top"]] == [
        "alpha",
        "beta",
        "gamma",
    ]
    assert all(set(entry) == {"id", "score"} for entry in payload["pagerank"]["top"])
    assert payload["embeddings"]["mode"] == "mock"
    assert payload["embeddings"]["model"] == "mock-tf-v1"
    assert payload["embeddings"]["rows"] == 3
    assert payload["embeddings"]["rebuilt"] is True
    assert payload["embeddings"]["dim"] > 0
    assert payload["cache"]["l0_entries"] == 3
    assert payload["cache"]["l1_pages"] == 3
    assert len(payload["cache"]["prefix_sha256"]) == 64
    assert payload["cache"]["prefix_bytes"] > 0
    assert payload["cache"]["prefix_tokens_est"] > 0
    assert payload["warnings"] == []
    assert payload["skipped"] == []

    metrics = json.loads((root / ".wikimem" / "graph_metrics.json").read_text("utf-8"))
    assert metrics["pagerank_alpha"] == 0.15
    assert set(metrics["pagerank"]) == {"alpha", "beta", "gamma"}
    assert not (root / ".wikimem" / "traces").exists()
    assert not list((root / ".wikimem").glob("*.tmp"))


def test_index_second_run_reuses_embeddings(tmp_path: Path) -> None:
    root = workspace(tmp_path, THREE_PAGE_FIXTURE)
    assert run_cli("index", "--mock", "--json", cwd=root).returncode == 0
    result = run_cli("index", "--mock", "--json", cwd=root)

    assert result.returncode == 0
    payload = parse_single_json_document(result.stdout)
    assert payload["embeddings"]["rebuilt"] is False
    assert payload["embeddings"]["reason"] is None


def test_index_top_n_only_trims_pagerank_top(tmp_path: Path) -> None:
    root = workspace(tmp_path, THREE_PAGE_FIXTURE)
    default = parse_single_json_document(
        run_cli("index", "--mock", "--json", cwd=root).stdout
    )
    assert len(default["pagerank"]["top"]) == 3
    assert default["cache"]["l0_entries"] == 3

    trimmed = parse_single_json_document(
        run_cli("index", "--mock", "--json", "--top-n", "2", cwd=root).stdout
    )
    assert len(trimmed["pagerank"]["top"]) == 2
    assert trimmed["cache"]["l0_entries"] == 3

    everything = parse_single_json_document(
        run_cli("index", "--mock", "--json", "--top-n", "0", cwd=root).stdout
    )
    assert len(everything["pagerank"]["top"]) == 3


def test_index_human_output(tmp_path: Path) -> None:
    root = workspace(tmp_path, THREE_PAGE_FIXTURE)
    result = run_cli("index", "--mock", cwd=root)

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("WikiMem index · mock=true status=ok\n")
    assert "nodes=3" in result.stdout
    assert "alpha=0.1500" in result.stdout
    assert result.stdout.endswith("\n")


def test_index_duplicate_id_exits_three_without_cache(tmp_path: Path) -> None:
    pages = {
        "one.md": "---\nid: dup\n---\nbody\n",
        "two.md": "---\nid: dup\n---\nbody\n",
    }
    root = workspace(tmp_path, pages)
    result = run_cli("index", "--mock", "--json", cwd=root)

    assert result.returncode == 3
    payload = parse_single_json_document(result.stdout)
    assert payload["command"] == "index"
    assert payload["error"]["code"] == "duplicate_id"
    assert not (root / ".wikimem").exists()


def test_index_empty_wiki_exits_zero_and_writes_empty_caches(tmp_path: Path) -> None:
    root = workspace(tmp_path)
    result = run_cli("index", "--mock", "--json", cwd=root)

    assert result.returncode == 0, result.stderr
    payload = parse_single_json_document(result.stdout)
    assert payload["graph"] == {
        "nodes": 0,
        "edges_directed": 0,
        "edges_bidirectional": 0,
        "components": 0,
        "isolated": 0,
        "dead_links": 0,
    }
    assert payload["pagerank"] == {
        "alpha": 0.15,
        "converged": True,
        "iterations": 0,
        "top": [],
    }
    assert payload["hits"]["roles"] == {"MOC/综述": 0, "核心事实": 0}
    assert payload["embeddings"]["dim"] == 0
    assert payload["embeddings"]["rows"] == 0
    assert payload["cache"]["l0_entries"] == 0
    assert payload["cache"]["l1_pages"] == 0
    metrics = json.loads((root / ".wikimem" / "graph_metrics.json").read_text("utf-8"))
    assert metrics["pagerank"] == {}
    assert metrics["wiki_state_hash"]
    assert (root / ".wikimem" / "embeddings.npz").is_file()


def test_index_skipped_page_exits_one(tmp_path: Path) -> None:
    pages = {
        "good.md": "---\nid: good\ntitle: Good\n---\nbody [[good]]\n",
        "bad.md": "---\nid: bad|id\n---\nbody\n",
    }
    root = workspace(tmp_path, pages)
    result = run_cli("index", "--mock", "--json", cwd=root)

    assert result.returncode == 1, result.stderr
    payload = parse_single_json_document(result.stdout)
    assert payload["status"] == "partial"
    assert payload["graph"]["nodes"] == 1
    assert payload["skipped"] == [
        {
            "path": "wiki/bad.md",
            "reason": "invalid_id",
            "message": "page id 'bad|id' is invalid",
        }
    ]
    assert (root / ".wikimem" / "graph_metrics.json").is_file()


def test_index_dead_link_does_not_block(tmp_path: Path) -> None:
    pages = {
        "a.md": "---\nid: a\n---\n[[missing-target]]\n",
    }
    root = workspace(tmp_path, pages)
    result = run_cli("index", "--mock", "--json", cwd=root)

    assert result.returncode == 0, result.stderr
    assert parse_single_json_document(result.stdout)["graph"]["dead_links"] == 1


def test_index_no_valid_pages_exits_three_without_cache(tmp_path: Path) -> None:
    root = workspace(tmp_path, {"bad.md": "---\nid: bad#id\n---\nbody\n"})
    result = run_cli("index", "--mock", "--json", cwd=root)

    assert result.returncode == 3
    payload = parse_single_json_document(result.stdout)
    assert payload["error"]["code"] == "no_valid_pages"
    assert not (root / ".wikimem").exists()


def test_index_requires_workspace_wiki_directory(tmp_path: Path) -> None:
    result = run_cli("index", "--mock", "--json", cwd=tmp_path)

    assert result.returncode == 2
    assert (
        parse_single_json_document(result.stdout)["error"]["code"] == "wiki_not_found"
    )
    assert not (tmp_path / ".wikimem").exists()


def test_index_write_failure_exits_four(tmp_path: Path) -> None:
    root = workspace(tmp_path, THREE_PAGE_FIXTURE)
    (root / ".wikimem").write_text("not a directory", encoding="utf-8")

    result = run_cli("index", "--mock", "--json", cwd=root)

    assert result.returncode == 4
    payload = parse_single_json_document(result.stdout)
    assert payload["error"]["code"] == "write_failed"


def test_index_real_mode_without_key_exits_two(tmp_path: Path) -> None:
    root = workspace(tmp_path, THREE_PAGE_FIXTURE)
    result = run_cli("index", "--json", cwd=root)

    assert result.returncode == 2
    payload = parse_single_json_document(result.stdout)
    assert payload["error"]["code"] == "missing_api_key"
    assert not (root / ".wikimem").exists()

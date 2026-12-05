from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from support import demo

from wikimem.cache_manager import build_static_prefix
from wikimem.compiler import run_index
from wikimem.config import load_config
from wikimem.graph_engine import read_graph_metrics, scan_wiki

REPO_ROOT = demo.REPO_ROOT
GENERATOR = demo.GENERATOR
CALIBRATION = demo.CALIBRATION

EXTRA_RAW = "raw/缓存一致性协议.md"
EXTRA_RAW_SHA256 = "cbf99b617257bb3dd62c7fc248066c77ea7acffa14277a8e87eda7b07cfc4073"
DEAD_LINK_LINE = "另见 [[obsolete-fixture]]（该链接为故意保留的死链，用于 lint 夹具）。"
FRONTMATTER_KEYS = (
    "id",
    "title",
    "summary",
    "sources",
    "updated_at",
    "generator",
)

EXPECTED_ACCEPTANCE = json.loads(demo.ACCEPTANCE.read_text(encoding="utf-8"))


def clean_env() -> dict[str, str]:
    env = os.environ.copy()
    for name in ("WIKIMEM_MOCK", "OPENAI_API_KEY", "OPENAI_BASE_URL", "MODEL_NAME"):
        env.pop(name, None)
    env["PYTHONHASHSEED"] = "0"
    return env


def run_generator(workspace: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(GENERATOR), "--workspace", str(workspace)],
        cwd=str(REPO_ROOT),
        env=clean_env(),
        text=True,
        capture_output=True,
        check=False,
    )


def run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "wikimem", *arguments],
        cwd=str(REPO_ROOT),
        env=clean_env(),
        text=True,
        capture_output=True,
        check=False,
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def n1_bytes(path: Path) -> bytes:
    text = path.read_bytes().decode("utf-8-sig")
    return text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def demo_manifest(workspace: Path) -> dict[str, str]:
    paths = [path for path in (workspace / "wiki").glob("*") if path.is_file()]
    paths += [path for path in (workspace / "raw").rglob("*") if path.is_file()]
    paths.append(workspace / "acceptance.json")
    return {
        path.relative_to(workspace).as_posix(): sha256_file(path)
        for path in sorted(paths)
    }


def split_page(path: Path) -> tuple[dict[str, Any], str, str]:
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    assert lines[0] == "---"
    closing = lines.index("---", 1)
    meta = yaml.safe_load("\n".join(lines[1:closing]))
    body = "\n".join(lines[closing + 1 :]).removesuffix("\n")
    return meta, body, text


def load_calibration() -> dict[str, Any]:
    return json.loads(CALIBRATION.read_text(encoding="utf-8"))


def test_generator_writes_exact_demo_fixture(tmp_path: Path) -> None:
    result = run_generator(tmp_path)
    assert result.returncode == 0, result.stderr
    calibration = load_calibration()

    pages = sorted((tmp_path / "wiki").iterdir())
    assert len(pages) == 20
    assert all(path.is_file() and path.suffix == ".md" for path in pages)
    assert [path.stem for path in pages] == sorted(
        page["id"] for page in calibration["pages"]
    )

    raws = sorted(
        path.relative_to(tmp_path).as_posix()
        for path in (tmp_path / "raw").rglob("*")
        if path.is_file()
    )
    assert raws == sorted([*calibration["raws"].keys(), EXTRA_RAW])
    assert (tmp_path / "acceptance.json").is_file()
    assert not (tmp_path / ".wikimem").exists()

    for raw_path, raw in calibration["raws"].items():
        path = tmp_path / raw_path
        assert hashlib.sha256(n1_bytes(path)).hexdigest() == raw["sha256"]
        assert path.read_bytes().endswith(b"\n")

    extra = tmp_path / EXTRA_RAW
    assert extra.read_bytes().decode("utf-8").count("\n") == 7
    assert hashlib.sha256(extra.read_bytes()).hexdigest() == EXTRA_RAW_SHA256

    calibration_pages = {page["id"]: page for page in calibration["pages"]}
    for page_id, expected in calibration_pages.items():
        meta, body, text = split_page(tmp_path / "wiki" / f"{page_id}.md")
        assert list(meta) == list(FRONTMATTER_KEYS)
        assert meta["id"] == page_id
        assert meta["title"] == expected["title"]
        assert meta["summary"] == expected["summary"]
        assert meta["updated_at"] == "2026-12-04"
        assert meta["generator"] == "mock-v1"
        assert meta["sources"] == expected["frontmatter"]["sources"]
        assert text.endswith("\n") and not text.endswith("\n\n")
        expected_body = expected["body"]
        missing = [
            target
            for target in expected["links"]
            if f"[[{target}]]" not in expected["body"]
        ]
        if missing:
            expected_body += (
                "\n<!-- " + " ".join(f"[[{target}]]" for target in missing) + " -->"
            )
        if page_id == "schema":
            expected_body += f"\n{DEAD_LINK_LINE}"
        assert body == expected_body

    assert not (tmp_path / "wiki" / "obsolete-fixture.md").exists()
    assert DEAD_LINK_LINE in (tmp_path / "wiki" / "schema.md").read_text(
        encoding="utf-8"
    )


def test_second_generation_is_byte_identical(tmp_path: Path) -> None:
    assert run_generator(tmp_path).returncode == 0
    first = demo_manifest(tmp_path)
    assert len(first) == 20 + 8 + 1

    assert run_generator(tmp_path).returncode == 0
    second = demo_manifest(tmp_path)
    assert second == first


def test_generated_workspace_indexes_to_demo_graph(tmp_path: Path) -> None:
    assert run_generator(tmp_path).returncode == 0
    result = run_cli("index", "--workspace", str(tmp_path), "--mock", "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)

    assert payload["command"] == "index"
    assert payload["status"] == "ok"
    assert payload["mock"] is True
    assert payload["graph"]["nodes"] == 20
    assert payload["graph"]["edges_directed"] == 74
    assert payload["graph"]["edges_bidirectional"] == 56
    assert payload["graph"]["dead_links"] == 1
    assert payload["pagerank"]["alpha"] == 0.15


def test_acceptance_json_is_exact(tmp_path: Path) -> None:
    assert run_generator(tmp_path).returncode == 0
    text = (tmp_path / "acceptance.json").read_text(encoding="utf-8")
    payload = json.loads(text)

    assert payload == EXPECTED_ACCEPTANCE
    assert list(payload) == ["scenario1", "scenario2", "scenario3"]
    assert list(payload["scenario1"]) == ["query", "hub", "bridge"]
    assert list(payload["scenario2"]) == ["query", "seed_a", "seed_b", "bridge"]
    assert list(payload["scenario3"]) == ["query", "page"]
    assert text.endswith("\n") and not text.endswith("\n\n")


def test_generated_artifact_prefix_has_source_anchors_and_is_byte_stable(
    tmp_path: Path,
) -> None:
    """Inspect the real generated workspace, not a private copy of the JSON."""

    demo.seed_workspace(tmp_path)
    config = load_config(tmp_path, mock=True, env={})
    run_index(workspace=tmp_path, config=config, top_n=20)
    scan = scan_wiki(tmp_path)
    metrics = read_graph_metrics(tmp_path)

    prefix = build_static_prefix(scan.pages, metrics, config)
    assert "raw/design.md:L5-L7" in prefix.text
    assert "sources: raw/cache.md\n" in prefix.text
    # path[:lines] anchors plus the 22 comment-only links (ADR 0001).
    assert prefix.l1_tokens_est == 793
    assert build_static_prefix(scan.pages, metrics, config) == prefix

    run_index(workspace=tmp_path, config=config, top_n=20)
    rebuilt = build_static_prefix(scan_wiki(tmp_path).pages, metrics, config)
    assert rebuilt.sha256 == prefix.sha256
    assert rebuilt.bytes == prefix.bytes

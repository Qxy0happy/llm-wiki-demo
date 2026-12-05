from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

from wikimem.graph_engine import scan_wiki

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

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


def workspace(tmp_path: Path, pages: dict[str, str]) -> Path:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    for name, text in pages.items():
        (wiki / name).write_text(text, encoding="utf-8")
    return tmp_path


def demo_workspace(tmp_path: Path) -> Path:
    """A calibration fixture: page bodies from the JSON, metrics from its table.

    The demo constants (L0 556, ``cache`` at index 1) are properties of the
    calibration's PageRank table, which is authoritative for this ticket.  L1
    renders ``path[:lines]``, so this calibration-body fixture yields 749
    estimated tokens; the generated artifact with the link overlay yields 793.
    """

    raw = json.loads((FIXTURES / "demo" / "demo-calibration.json").read_text("utf-8"))
    wiki = tmp_path / "wiki"
    wiki.mkdir(parents=True)
    for entry in raw["pages"]:
        frontmatter = yaml.safe_dump(
            entry["frontmatter"], allow_unicode=True, sort_keys=False
        )
        (wiki / f"{entry['id']}.md").write_text(
            "---\n" + frontmatter + "---\n" + entry["body"] + "\n",
            encoding="utf-8",
        )
    scan = scan_wiki(tmp_path)
    metrics = {
        "schema_version": 1,
        "wiki_state_hash": scan.wiki_state_hash,
        "content_digest": scan.content_digest,
        "pagerank": {entry["id"]: entry["pagerank"] for entry in raw["pages"]},
        "pagerank_alpha": 0.15,
        "pagerank_iterations": 0,
        "pagerank_converged": True,
        "hits_hub": {entry["id"]: entry["hits_hub"] for entry in raw["pages"]},
        "hits_auth": {entry["id"]: entry["hits_auth"] for entry in raw["pages"]},
        "hits_iterations": 11,
        "hits_converged": True,
        "hits_degenerate": False,
        "node_role": {entry["id"]: entry["node_role"] for entry in raw["pages"]},
        "degrees": {entry["id"]: entry["degree"] for entry in raw["pages"]},
        "in_degrees": {entry["id"]: entry["in_degree"] for entry in raw["pages"]},
        "out_degrees": {entry["id"]: entry["out_degree"] for entry in raw["pages"]},
    }
    metadata = tmp_path / ".wikimem"
    metadata.mkdir()
    (metadata / "graph_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
    return tmp_path


def snapshot(root: Path) -> dict[str, bytes]:
    metadata = root / ".wikimem"
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(metadata.rglob("*"))
        if path.is_file()
    }


def test_status_json_shape_after_index(tmp_path: Path) -> None:
    root = workspace(tmp_path, THREE_PAGE_FIXTURE)
    assert run_cli("index", "--mock", "--json", cwd=root).returncode == 0

    result = run_cli("status", "--mock", "--json", cwd=root)

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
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
    assert payload["workspace"] == str(root.resolve())
    assert payload["graph"] == {
        "nodes": 3,
        "edges_directed": 4,
        "edges_bidirectional": 2,
        "isolated": 0,
        "dead_links": 1,
        "components": 1,
    }
    assert sum(payload["hits"]["roles"].values()) == 3
    assert set(payload["hits"]["roles"]) == {"MOC/综述", "核心事实"}
    assert payload["hits"]["iterations"] >= 1
    metrics = payload["graph_metrics"]
    assert metrics["pagerank"]["alpha"] == 0.15
    assert len(metrics["pagerank"]["top"]) == 3
    assert len(metrics["hub"]["top"]) == 3
    assert len(metrics["authority"]["top"]) == 3
    assert metrics["pagerank"]["top"][0]["id"] == "alpha"
    cache = payload["cache"]
    assert cache["l0"]["ids"] == ["alpha", "beta", "gamma"]
    assert cache["l1"]["pages"] == ["alpha", "beta", "gamma"]
    assert re.fullmatch(r"[0-9a-f]{64}", cache["prefix"]["sha256"])
    assert cache["prefix"]["tokens_est"] == (
        cache["prefix"]["protocol_tokens_est"]
        + cache["l0"]["tokens_est"]
        + cache["l1"]["tokens_est"]
    )
    assert cache["stale"] is False
    assert cache["zero_hop_version"] == "zhg1"
    assert list(payload["config"]) == [
        "cache.l0_budget_tokens",
        "cache.l1_budget_tokens",
        "cache.l1_max_pages",
        "cache.zero_hop_min_matches",
        "cache.zero_hop_min_cover",
        "llm.mode",
        "llm.prompt_cache",
    ]
    assert payload["config"]["llm.mode"] == "mock"
    assert payload["config"]["llm.prompt_cache"] == "off"


def test_status_demo_calibration_is_byte_stable(tmp_path: Path) -> None:
    root = demo_workspace(tmp_path)
    before = snapshot(root)
    first = run_cli("status", "--mock", "--json", cwd=root)
    second = run_cli("status", "--mock", "--json", cwd=root)

    assert first.returncode == second.returncode == 0
    assert first.stdout == second.stdout
    assert first.stderr == second.stderr == ""
    payload = json.loads(first.stdout)
    cache = payload["cache"]
    assert cache["l0"]["tokens_est"] == 556
    # Calibration bodies without the generator's HTML comment overlay; the
    # real generated artifact is 793 (tests/unit/test_cache_prefix.py).
    assert cache["l1"]["tokens_est"] == 749
    assert cache["l0"]["entries"] == 20
    assert cache["l1"]["pages"] == [
        "arch",
        "cache",
        "lint",
        "ingest",
        "moc",
        "guide",
        "bm25",
        "ppr",
    ]
    assert cache["l1"]["pages"].index("cache") == 1
    assert cache["prefix"]["sha256"] == (
        "15202d59cbd15b30bcdca78583ed2c0101a3d3ddface63294154bd509c512798"
    )
    assert cache["prefix"]["bytes"] == 4555
    assert cache["stale"] is False
    assert snapshot(root) == before


def test_status_prefix_is_independent_of_hash_seed_and_workspace_path(
    tmp_path: Path,
) -> None:
    first_root = demo_workspace(tmp_path / "one")
    second_root = demo_workspace(tmp_path / "two")
    outputs = []
    for root, seed in (
        (first_root, "0"),
        (first_root, "7"),
        (first_root, "12345"),
        (second_root, "0"),
    ):
        result = run_cli(
            "status", "--mock", "--json", cwd=root, env_extra={"PYTHONHASHSEED": seed}
        )
        assert result.returncode == 0, result.stderr
        payload = json.loads(result.stdout)
        outputs.append(
            (
                payload["cache"]["prefix"]["sha256"],
                payload["cache"]["prefix"]["bytes"],
                payload["cache"]["prefix"]["tokens_est"],
            )
        )
    assert len(set(outputs)) == 1


def test_status_top_n_only_trims_graph_metric_tops(tmp_path: Path) -> None:
    root = demo_workspace(tmp_path)
    trimmed = json.loads(
        run_cli("status", "--mock", "--json", "--top-n", "1", cwd=root).stdout
    )
    everything = json.loads(
        run_cli("status", "--mock", "--json", "--top-n", "0", cwd=root).stdout
    )

    assert len(trimmed["graph_metrics"]["pagerank"]["top"]) == 1
    assert len(trimmed["graph_metrics"]["hub"]["top"]) == 1
    assert len(trimmed["graph_metrics"]["authority"]["top"]) == 1
    assert len(everything["graph_metrics"]["pagerank"]["top"]) == 20
    assert len(everything["graph_metrics"]["hub"]["top"]) == 20
    assert len(everything["graph_metrics"]["authority"]["top"]) == 20
    assert trimmed["cache"]["l0"]["ids"] == everything["cache"]["l0"]["ids"]
    assert trimmed["cache"]["l1"]["pages"] == everything["cache"]["l1"]["pages"]
    assert len(trimmed["cache"]["l0"]["ids"]) == 20


def test_status_human_output_is_diffable(tmp_path: Path) -> None:
    root = demo_workspace(tmp_path)
    result = run_cli("status", "--mock", cwd=root)

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    assert lines[0] == "WikiMem status · mock=true"
    assert result.stdout.endswith("\n")
    assert any(line.startswith("graph: nodes=20 ") for line in lines)
    assert any(line.startswith("hits: converged=true ") for line in lines)
    assert any(line.startswith("roles: MOC/综述=") for line in lines)
    assert lines[4].startswith("pagerank: alpha=0.1500 top=")
    assert lines[5].startswith("hub: top=")
    assert lines[6].startswith("authority: top=")
    assert "stale=false" in lines[7]
    assert "l1: arch, cache, lint, ingest, moc, guide, bm25, ppr" == lines[9]
    assert re.search(r"prefix=[0-9a-f]{6}…[0-9a-f]{4} ", lines[7])
    assert re.search(r"=\d+\.\d{4}\b", lines[4])
    assert str(root) not in result.stdout
    assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", result.stdout)


def test_status_human_truncates_long_l0_list(tmp_path: Path) -> None:
    pages = {
        f"p{index:02d}.md": (
            f"---\nid: p{index:02d}\ntitle: Page {index:02d}\n"
            f"summary: 摘要 {index:02d}\n---\nBody {index:02d} [[p{(index + 1) % 21:02d}]].\n"
        )
        for index in range(21)
    }
    root = workspace(tmp_path, pages)
    assert run_cli("index", "--mock", "--json", cwd=root).returncode == 0

    result = run_cli("status", "--mock", cwd=root)

    assert result.returncode == 0, result.stderr
    l0_line = next(
        line for line in result.stdout.splitlines() if line.startswith("l0: ")
    )
    assert "…(+1)" in l0_line
    assert l0_line.count("p") <= 20 + 1


def test_status_stale_metrics_recompute_in_memory_without_writes(
    tmp_path: Path,
) -> None:
    root = workspace(tmp_path, THREE_PAGE_FIXTURE)
    assert run_cli("index", "--mock", "--json", cwd=root).returncode == 0
    fresh = json.loads(run_cli("status", "--mock", "--json", cwd=root).stdout)
    (root / ".wikimem" / "graph_metrics.json").unlink()
    before = snapshot(root)

    result = run_cli("status", "--mock", "--json", cwd=root)

    assert result.returncode == 0
    assert "wikimem index" in result.stderr
    payload = json.loads(result.stdout)
    assert payload["cache"]["stale"] is True
    assert payload["cache"]["prefix"] == fresh["cache"]["prefix"]
    assert payload["cache"]["l0"]["ids"] == fresh["cache"]["l0"]["ids"]
    assert payload["cache"]["l1"]["pages"] == fresh["cache"]["l1"]["pages"]
    assert snapshot(root) == before
    assert not (root / ".wikimem" / "graph_metrics.json").exists()


def test_status_stale_digest_and_damaged_metrics_are_read_only(
    tmp_path: Path,
) -> None:
    root = workspace(tmp_path, THREE_PAGE_FIXTURE)
    assert run_cli("index", "--mock", "--json", cwd=root).returncode == 0
    metadata = root / ".wikimem" / "graph_metrics.json"
    written = metadata.read_bytes()

    (root / "wiki" / "alpha.md").write_text(
        "---\nid: alpha\ntitle: Alpha\nsummary: 改过的摘要\n---\n正文已改。\n",
        encoding="utf-8",
    )
    stale = run_cli("status", "--mock", "--json", cwd=root, env_extra={})
    assert stale.returncode == 0
    assert json.loads(stale.stdout)["cache"]["stale"] is True
    assert metadata.read_bytes() == written

    metadata.write_bytes(b"{not json")
    before = snapshot(root)
    damaged = run_cli("status", "--mock", "--json", cwd=root, env_extra={})
    assert damaged.returncode == 0
    assert json.loads(damaged.stdout)["cache"]["stale"] is True
    assert snapshot(root) == before
    assert metadata.read_bytes() == b"{not json"


def test_status_duplicate_id_exits_three_without_cache(tmp_path: Path) -> None:
    pages = {
        "one.md": "---\nid: same\ntitle: One\n---\nbody\n",
        "two.md": "---\nid: same\ntitle: Two\n---\nbody\n",
    }
    root = workspace(tmp_path, pages)

    result = run_cli("status", "--mock", "--json", cwd=root)

    assert result.returncode == 3
    payload = parse_single_json_document(result.stdout)
    assert payload["command"] == "status"
    assert payload["error"]["code"] == "duplicate_id"
    assert not (root / ".wikimem").exists()


def test_status_never_requires_an_api_key(tmp_path: Path) -> None:
    root = workspace(tmp_path, THREE_PAGE_FIXTURE)
    result = run_cli("status", "--json", cwd=root)

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["mock"] is False
    assert payload["config"]["llm.mode"] == "real"
    assert payload["config"]["llm.prompt_cache"] == "auto"
    assert payload["cache"]["stale"] is True
    assert not (root / ".wikimem").exists()

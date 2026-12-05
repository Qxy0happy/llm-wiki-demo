#!/usr/bin/env python3
"""Seed the deterministic WikiMem demo workspace (SPEC part 2, section 9).

The generator is a repository-root build artefact, not part of the ``wikimem``
wheel.  It writes exactly the calibrated 20 wiki pages, the seven calibrated
raw files plus the acceptance-only eighth raw, and ``acceptance.json``.  It
never writes ``.wikimem``, traces, timestamps, or random identifiers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent
CALIBRATION_PATH = REPO_ROOT / "tests" / "fixtures" / "demo" / "demo-calibration.json"

#: Fixed key order from SPEC section 2.2; absent optional keys are omitted.
FRONTMATTER_KEYS = (
    "id",
    "title",
    "summary",
    "sources",
    "updated_at",
    "aliases",
    "generator",
)

DEAD_LINK_PAGE = "schema"
DEAD_LINK_LINE = "另见 [[obsolete-fixture]]（该链接为故意保留的死链，用于 lint 夹具）。"

EXTRA_RAW_PATH = "raw/缓存一致性协议.md"
EXTRA_RAW_SHA256 = "cbf99b617257bb3dd62c7fc248066c77ea7acffa14277a8e87eda7b07cfc4073"
EXTRA_RAW_CONTENT = (
    "# 缓存一致性协议\n"
    "\n"
    "缓存一致性协议保证多个缓存副本之间的一致性。常见协议包括 MESI 与目录协议。\n"
    "\n"
    "## 要点\n"
    "- MESI 使用四种状态：Modified、Exclusive、Shared、Invalid。\n"
    "- 目录协议在大规模多核系统中减少广播开销。\n"
)

ACCEPTANCE = {
    "scenario1": {
        "query": "全局排名与角色如何计算",
        "hub": "arch",
        "bridge": "bridge",
    },
    "scenario2": {
        "query": "精确符号与图扩散怎样互补",
        "seed_a": "bm25",
        "seed_b": "ppr",
        "bridge": "bridge",
    },
    "scenario3": {
        "query": "分层缓存如何配合 PPR 预取",
        "page": "cache",
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_n1(data: bytes) -> str:
    """SPEC section 2.3: strip BOM, decode UTF-8, normalize line endings."""

    text = data.decode("utf-8-sig")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def load_calibration() -> dict[str, Any]:
    with CALIBRATION_PATH.open("r", encoding="utf-8") as handle:
        calibration = json.load(handle)
    if not isinstance(calibration, dict):
        raise SystemExit(f"calibration fixture is not a mapping: {CALIBRATION_PATH}")
    return calibration


def verify_calibration(calibration: dict[str, Any]) -> None:
    """Fail fast if the authoritative fixture is internally inconsistent."""

    pages = calibration.get("pages")
    edges = calibration.get("edges")
    raws = calibration.get("raws")
    if (
        not isinstance(pages, list)
        or not isinstance(edges, list)
        or not isinstance(raws, dict)
    ):
        raise SystemExit("calibration fixture is missing pages/edges/raws")
    if len(pages) != 20:
        raise SystemExit(f"expected 20 pages, found {len(pages)}")
    if len(edges) != 74:
        raise SystemExit(f"expected 74 edges, found {len(edges)}")
    if len(raws) != 7:
        raise SystemExit(f"expected 7 raw files, found {len(raws)}")

    ids = [str(page["id"]) for page in pages]
    if len(set(ids)) != len(ids):
        raise SystemExit("calibration pages contain duplicate ids")
    if ids != sorted(ids):
        raise SystemExit("calibration pages are not ordered by id")

    raw_hashes: dict[str, str] = {}
    for raw_path, raw in sorted(raws.items()):
        content = raw.get("content")
        if not isinstance(content, str):
            raise SystemExit(f"raw {raw_path} has no string content")
        digest = sha256_bytes(content.encode("utf-8"))
        if digest != raw.get("sha256"):
            raise SystemExit(f"raw {raw_path} sha256 does not match its content")
        raw_hashes[str(raw.get("path", raw_path))] = digest

    expected_edges: set[tuple[str, str]] = set()
    for page in pages:
        page_id = str(page["id"])
        frontmatter = page.get("frontmatter")
        if not isinstance(frontmatter, dict):
            raise SystemExit(f"page {page_id} has no frontmatter mapping")
        if frontmatter.get("id") != page_id:
            raise SystemExit(f"page {page_id} frontmatter id mismatch")
        if frontmatter.get("title") != page.get("title"):
            raise SystemExit(f"page {page_id} title mismatch")
        if frontmatter.get("summary") != page.get("summary"):
            raise SystemExit(f"page {page_id} summary mismatch")
        if frontmatter.get("updated_at") != "2026-12-04":
            raise SystemExit(f"page {page_id} updated_at mismatch")
        if frontmatter.get("generator") != "mock-v1":
            raise SystemExit(f"page {page_id} generator mismatch")
        body = page.get("body")
        if not isinstance(body, str) or body.endswith("\n"):
            raise SystemExit(f"page {page_id} body must be verbatim and newline-free")
        for source in frontmatter.get("sources") or []:
            path = str(source.get("path"))
            if path not in raw_hashes:
                raise SystemExit(f"page {page_id} references unknown raw {path}")
            if source.get("sha256") != raw_hashes[path]:
                raise SystemExit(f"page {page_id} source sha256 mismatch for {path}")
        for target in page.get("links") or []:
            expected_edges.add((page_id, str(target)))

    if expected_edges != {(str(u), str(v)) for u, v in edges}:
        raise SystemExit("calibration page links do not match the edge list")


def ordered_frontmatter(page: dict[str, Any]) -> dict[str, Any]:
    source = dict(page["frontmatter"])
    ordered: dict[str, Any] = {}
    for key in FRONTMATTER_KEYS:
        if key in source and source[key] is not None:
            ordered[key] = source[key]
    for key in sorted(key for key in source if key not in FRONTMATTER_KEYS):
        if source[key] is not None:
            ordered[key] = source[key]
    return ordered


def page_links(body: str) -> list[str]:
    """Ordered link targets in ``body`` (the fixture only uses plain links)."""

    targets: list[str] = []
    for match in re.finditer(
        r"\[\[([^\[\]\|\n]*?)(?:#[^\[\]\|\n]*)?(?:\|[^\[\]\n]*)?\]\]", body
    ):
        target = match.group(1)
        if target and target not in targets:
            targets.append(target)
    return targets


def body_text(page: dict[str, Any]) -> str:
    """Calibrated body plus link-only markers for edges the prose lacks.

    The calibration fixture declares 74 directed edges, but 22 of them are
    topology-only: they do not appear in ``pages[].body``.  They are appended
    as an HTML comment so the link scanner builds the full graph while the
    BM25 body preprocessing (which replaces HTML tags with spaces) still sees
    exactly the calibrated prose.  See docs/adr/0001-demo-fixture-link-overlay.md
    for the contradiction and its consequences (including the L1 token count).
    """

    body = str(page["body"])
    missing = [target for target in page["links"] if target not in page_links(body)]
    if missing:
        # Link-overlay decision: docs/adr/0001-demo-fixture-link-overlay.md
        body = (
            f"{body}\n<!-- " + " ".join(f"[[{target}]]" for target in missing) + " -->"
        )
    if page["id"] == DEAD_LINK_PAGE:
        body = f"{body}\n{DEAD_LINK_LINE}"
    return body


def page_bytes(page: dict[str, Any]) -> bytes:
    body = body_text(page)
    frontmatter = yaml.safe_dump(
        ordered_frontmatter(page),
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )
    text = f"---\n{frontmatter}---\n{body}\n"
    return text.encode("utf-8")


def acceptance_bytes() -> bytes:
    return (json.dumps(ACCEPTANCE, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def write_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def seed(workspace: Path) -> tuple[int, int]:
    calibration = load_calibration()
    verify_calibration(calibration)

    extra_raw = EXTRA_RAW_CONTENT.encode("utf-8")
    if sha256_bytes(extra_raw) != EXTRA_RAW_SHA256:
        raise SystemExit("acceptance raw sha256 does not match its literal content")

    workspace.mkdir(parents=True, exist_ok=True)
    wiki_dir = workspace / "wiki"

    for page in calibration["pages"]:
        write_file(wiki_dir / f"{page['id']}.md", page_bytes(page))

    for raw_path, raw in sorted(calibration["raws"].items()):
        data = str(raw["content"]).encode("utf-8")
        if sha256_bytes(data) != raw["sha256"]:
            raise SystemExit(f"raw {raw_path} sha256 drift")
        write_file(workspace / raw_path, data)

    write_file(workspace / EXTRA_RAW_PATH, extra_raw)
    write_file(workspace / "acceptance.json", acceptance_bytes())
    return len(calibration["pages"]), len(calibration["raws"]) + 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace",
        required=True,
        type=Path,
        help="workspace directory to populate (created if missing)",
    )
    args = parser.parse_args(argv)
    pages, raws = seed(args.workspace)
    sys.stdout.write(f"seeded {pages} wiki pages, {raws} raw files, acceptance.json\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

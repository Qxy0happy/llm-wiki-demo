"""Fixtures for acceptance tests: one isolated workspace per test."""

from __future__ import annotations

from pathlib import Path

from support import cli as _support
import pytest


@pytest.fixture
def seeded(tmp_path: Path) -> Path:
    """A freshly generated demo workspace without ``.wikimem`` state."""

    return _support.seed_workspace(tmp_path)


@pytest.fixture
def indexed(seeded: Path) -> Path:
    """A demo workspace indexed with the deterministic mock pipeline."""

    report, _ = _support.run_json(
        ["index", "--workspace", str(seeded), "--mock", "--json"]
    )
    assert report["command"] == "index"
    assert report["status"] == "ok"
    return seeded

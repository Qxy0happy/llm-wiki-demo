"""Deterministic demo fixtures and seeding helpers (SPEC sections 9-10).

The helpers here own the fixed clock, the isolated subprocess environment, the
demo generator invocation, and byte-level fixture inspection.  They are shared
by unit and acceptance tests; neither layer imports ``wikimem`` internals from
this module.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR = REPO_ROOT / "seed_demo_wiki.py"
CALIBRATION = REPO_ROOT / "tests" / "fixtures" / "demo" / "demo-calibration.json"
ACCEPTANCE = REPO_ROOT / "tests" / "fixtures" / "demo" / "acceptance.json"

#: Fixed clock used by every ingest invocation.
NOW = "2026-12-04T00:00:00Z"

#: Never a real credential; the demo accepts must prove it never leaks.
CANARY_KEY = "sk-canary-DO-NOT-LEAK"

#: A discard port: any attempted HTTP call fails immediately instead of
#: reaching a network service, which makes mock-mode regressions observable.
DEAD_BASE_URL = "http://127.0.0.1:9/v1"


def base_env(**overrides: str | None) -> dict[str, str]:
    """Return an isolated environment for one generator/CLI subprocess.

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


def run_generator(workspace: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(GENERATOR), "--workspace", str(workspace)],
        cwd=str(REPO_ROOT),
        env=base_env(),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )


def seed_workspace(workspace: Path) -> Path:
    """Populate ``workspace`` with the deterministic demo fixture."""

    workspace = Path(workspace)
    result = run_generator(workspace)
    if result.returncode != 0:
        raise AssertionError(
            f"demo generator failed with exit {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return workspace


def load_calibration() -> dict[str, Any]:
    return json.loads(CALIBRATION.read_text(encoding="utf-8"))

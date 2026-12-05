from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.acceptance


def test_python_module_help_exits_zero(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "wikimem", "--help"],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "usage: wikimem" in result.stdout
    assert result.stderr == ""

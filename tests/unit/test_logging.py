from __future__ import annotations

import re

import pytest

from wikimem.cli import configure_logging, get_logger
from wikimem.errors import clear_secrets


def test_log_format_and_secret_redaction(monkeypatch, capsys) -> None:
    clear_secrets()
    canary = "sk-canary-log-12345"
    monkeypatch.setenv("OPENAI_API_KEY", canary)
    configure_logging(2)
    logger = get_logger("agent")
    logger.info("api key is %s", canary)
    logger.warning("plain warning")

    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.strip().splitlines()
    assert lines[0] == "info agent: api key is ***"
    assert lines[1] == "warning agent: plain warning"
    assert canary not in captured.err
    assert re.match(r"^[a-z]+ [a-z]+: ", lines[0])
    assert "2026-" not in captured.err
    configure_logging(0)
    clear_secrets()


def test_default_level_is_warning(capsys) -> None:
    configure_logging(0)
    logger = get_logger("cli")
    logger.info("hidden message")
    logger.warning("visible message")
    err = capsys.readouterr().err
    assert "hidden message" not in err
    assert "visible message" in err
    configure_logging(0)


def test_unknown_component_is_rejected() -> None:
    with pytest.raises(ValueError):
        get_logger("telemetry")

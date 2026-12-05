from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from wikimem.compiler import run_lint
from wikimem.config import load_config
from wikimem.llm import ChatResult, PromptCacheMetadata


class FakeAdapter:
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages, *, prefix_tokens_est=None) -> ChatResult:
        self.calls.append([dict(message) for message in messages])
        text = (
            self.payload if isinstance(self.payload, str) else json.dumps(self.payload)
        )
        return ChatResult(text, PromptCacheMetadata())


def source_workspace(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    source_text = "The cache is fast.\n"
    (raw / "alpha.txt").write_text(source_text, encoding="utf-8")
    digest = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "alpha.md").write_text(
        "---\n"
        "id: alpha\n"
        "title: Alpha\n"
        "summary: Alpha summary\n"
        "sources:\n"
        "  - path: raw/alpha.txt\n"
        f"    sha256: {digest}\n"
        "---\n"
        "The cache is fast.\n",
        encoding="utf-8",
    )
    return tmp_path


def test_semantic_adapter_findings_are_validated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = source_workspace(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-canary")
    monkeypatch.setenv("MODEL_NAME", "test-model")
    config = load_config(workspace, env={})
    adapter = FakeAdapter(
        [
            {
                "code": "semantic_drift",
                "claim": "The cache is fast.",
                "source_path": "raw/alpha.txt",
                "lines": "L1",
                "quote": "The cache is fast.",
                "rationale": "supported",
            },
            {
                "code": "semantic_drift",
                "claim": "not in the page",
                "source_path": "raw/alpha.txt",
                "quote": "The cache is fast.",
            },
        ]
    )

    report = run_lint(
        workspace=workspace,
        config=config,
        top_n=20,
        semantic=True,
        adapter=adapter,
    )

    assert report.params["semantic"] == "enabled"
    assert len(adapter.calls) == 1
    system, user = adapter.calls[0]
    assert "JSON" in system["content"]
    request = json.loads(user["content"])
    assert request["page"]["id"] == "alpha"
    assert request["source_texts"][0]["path"] == "raw/alpha.txt"
    drift = [finding for finding in report.findings if finding.code == "semantic_drift"]
    assert len(drift) == 1
    assert drift[0].page_id == "alpha"
    assert drift[0].details["quote"] == "The cache is fast."
    assert "sk-canary" not in json.dumps(
        [finding.to_dict() for finding in report.findings], ensure_ascii=False
    )


def test_semantic_adapter_invalid_json_is_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = source_workspace(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-canary")
    monkeypatch.setenv("MODEL_NAME", "test-model")
    config = load_config(workspace, env={})
    adapter = FakeAdapter("not json at all")

    report = run_lint(
        workspace=workspace,
        config=config,
        top_n=20,
        semantic=True,
        adapter=adapter,
    )

    failed = [
        finding
        for finding in report.findings
        if finding.code == "semantic_audit_failed"
    ]
    assert len(failed) == 1
    assert failed[0].severity == "warning"
    assert "invalid JSON" in failed[0].details["error"]

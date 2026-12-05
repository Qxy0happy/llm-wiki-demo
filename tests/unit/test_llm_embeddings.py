from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from wikimem.agent import run_query
from wikimem.compiler import run_index
from wikimem.config import load_config
from wikimem.llm import ChatResult, PromptCacheMetadata
from wikimem.models import Config, Page
from wikimem.retrieval import (
    ensure_mock_embeddings,
    ensure_real_embeddings,
    load_real_embeddings,
)


def page(node: str, summary: str = "summary") -> Page:
    return Page(
        id=node,
        title=f"Title {node}",
        summary=summary,
        body=f"Body for {node}.",
    )


class FakeEmbedAdapter:
    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        matrix = np.zeros((len(texts), self.dim), dtype=np.float64)
        for row, text in enumerate(texts):
            matrix[row, 0] = 1.0
            matrix[row, 1] = float(len(text))
        return matrix


class FakeChatAdapter:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, *, prefix_tokens_est=None) -> ChatResult:
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "prefix_tokens_est": prefix_tokens_est,
            }
        )
        return ChatResult(
            text="直接回答 [[a]]",
            prompt_cache=PromptCacheMetadata(mode="auto"),
        )


def real_config(tmp_path: Path, **embedding_overrides: Any) -> Config:
    config = load_config(tmp_path, env={})
    embedding = replace(
        config.embedding, model="text-embedding-3-small", dim=8, **embedding_overrides
    )
    return replace(config, mock=False, embedding=embedding)


def test_real_embeddings_reuse_incremental_rows(tmp_path: Path) -> None:
    config = real_config(tmp_path)
    pages = [page("a"), page("b"), page("c")]
    adapter = FakeEmbedAdapter()

    first = ensure_real_embeddings(tmp_path, pages, adapter, config)

    assert first.mode == "openai"
    assert first.model == "text-embedding-3-small"
    assert first.dim == 8
    assert first.ids == ["a", "b", "c"]
    assert first.rebuilt is True
    assert first.reason == "missing"
    assert len(adapter.calls) == 1 and len(adapter.calls[0]) == 3
    assert (tmp_path / ".wikimem" / "embeddings.npz").is_file()

    loaded = load_real_embeddings(tmp_path, pages, config)
    assert loaded.mode == "openai"
    np.testing.assert_allclose(loaded.vectors, first.vectors)

    second = ensure_real_embeddings(tmp_path, pages, adapter, config)
    assert second.rebuilt is False
    assert second.reason is None
    assert len(adapter.calls) == 1

    changed_pages = [page("a"), page("b", summary="new summary"), page("c")]
    third = ensure_real_embeddings(tmp_path, changed_pages, adapter, config)
    assert third.rebuilt is True
    assert third.reason == "stale"
    assert len(adapter.calls) == 2
    assert adapter.calls[1] == ["Title b\nnew summary"]
    np.testing.assert_allclose(third.vectors[0], first.vectors[0])
    np.testing.assert_allclose(third.vectors[2], first.vectors[2])


def test_real_embeddings_model_and_dim_change_rebuild_everything(
    tmp_path: Path,
) -> None:
    config = real_config(tmp_path)
    pages = [page("a"), page("b")]
    adapter = FakeEmbedAdapter()
    ensure_real_embeddings(tmp_path, pages, adapter, config)

    other_model = replace(
        config, embedding=replace(config.embedding, model="other-embedding")
    )
    model_table = ensure_real_embeddings(tmp_path, pages, adapter, other_model)
    assert model_table.reason == "incompatible"
    assert model_table.model == "other-embedding"
    assert len(adapter.calls[-1]) == 2

    other_dim = replace(config, embedding=replace(config.embedding, dim=16))
    dim_adapter = FakeEmbedAdapter(dim=16)
    dim_table = ensure_real_embeddings(tmp_path, pages, dim_adapter, other_dim)
    assert dim_table.reason == "incompatible"
    assert dim_table.dim == 16
    assert len(dim_adapter.calls[-1]) == 2


def test_mock_table_is_incompatible_with_real_identity(tmp_path: Path) -> None:
    config = real_config(tmp_path)
    pages = [page("a"), page("b")]
    ensure_mock_embeddings(tmp_path, pages)
    adapter = FakeEmbedAdapter()

    table = ensure_real_embeddings(tmp_path, pages, adapter, config)

    assert table.reason == "incompatible"
    assert len(adapter.calls) == 1
    assert len(adapter.calls[0]) == 2


def test_mock_index_and_query_construct_no_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    for node in ("a", "b"):
        (wiki / f"{node}.md").write_text(
            f"---\nid: {node}\ntitle: T{node}\nsummary: S{node}\n---\n"
            f"Body {node} [[{'b' if node == 'a' else 'a'}]]\n",
            encoding="utf-8",
        )
    config = load_config(tmp_path, env={}, mock=True)
    constructions: list[dict[str, Any]] = []
    fake = ModuleType("openai")

    class OpenAI:
        def __init__(self, **kwargs: Any) -> None:
            constructions.append(kwargs)
            raise AssertionError("mock mode must not construct a client")

    fake.OpenAI = OpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake)
    monkeypatch.delitem(sys.modules, "wikimem.llm", raising=False)

    report = run_index(workspace=tmp_path, config=config, top_n=10)
    assert report.embeddings["mode"] == "mock"
    result = run_query(workspace=tmp_path, config=config, query="Body", top_n=10)

    assert result.trace is not None
    assert result.trace.cache["mode"] == "mock"
    assert constructions == []
    assert "wikimem.llm" not in sys.modules


def test_real_index_and_query_use_injected_adapters(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    for node in ("a", "b"):
        (wiki / f"{node}.md").write_text(
            f"---\nid: {node}\ntitle: T{node}\nsummary: S{node}\n---\n"
            f"Body {node} [[{'b' if node == 'a' else 'a'}]]\n",
            encoding="utf-8",
        )
    config = real_config(tmp_path)
    embed = FakeEmbedAdapter()
    report = run_index(workspace=tmp_path, config=config, top_n=10, adapter=embed)

    assert report.embeddings == {
        "mode": "openai",
        "model": "text-embedding-3-small",
        "dim": 8,
        "rows": 2,
        "rebuilt": True,
        "reason": "missing",
    }

    chat = FakeChatAdapter()
    result = run_query(
        workspace=tmp_path,
        config=config,
        query="Body a?",
        top_n=10,
        adapter=chat,
        no_trace=False,
    )

    assert result.answer == "直接回答 [[a]]"
    assert result.trace is not None
    assert result.trace.mode == "real"
    assert result.trace.cache["mode"] == "auto"
    assert result.trace.cache["explicit"] is False
    assert result.trace.cache["degraded"] is False
    assert result.trace.cache["hit"] is None
    assert result.trace.cache["skipped"] is None
    assert chat.calls[0]["messages"][0]["role"] == "system"
    assert "## 1. L0 全局索引" in chat.calls[0]["messages"][0]["content"]
    assert chat.calls[0]["prefix_tokens_est"] > 0
    # Real mode now reports the real gate and the retrieval that ran before
    # the single chat; zero_hop is exactly (tool_calls.total == 0).
    assert result.trace.zero_hop_gate is not None
    assert result.trace.zero_hop_gate.eligible is False
    assert result.trace.seed_recall is not None
    assert result.trace.ppr_ranking is not None
    assert result.trace.cards
    assert result.trace.tool_calls["total"] == 0
    assert result.trace.zero_hop is True and result.trace.hop == 0


def test_real_query_gate_hit_answers_without_a_chat(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    for node in ("a", "b"):
        (wiki / f"{node}.md").write_text(
            f"---\nid: {node}\ntitle: T{node}\nsummary: S{node}\n---\n"
            f"Body {node} [[{'b' if node == 'a' else 'a'}]]\n",
            encoding="utf-8",
        )
    config = real_config(tmp_path)
    report = run_index(workspace=tmp_path, config=config, top_n=10, adapter=FakeEmbedAdapter())
    assert report.embeddings["mode"] == "openai"

    chat = FakeChatAdapter()
    result = run_query(
        workspace=tmp_path,
        config=config,
        query="Ta Sa Body a",
        top_n=10,
        adapter=chat,
    )

    assert chat.calls == []
    assert result.trace is not None
    assert result.trace.zero_hop_gate is not None
    assert result.trace.zero_hop_gate.eligible is True
    assert result.trace.zero_hop_gate.page_id == "a"
    assert result.trace.zero_hop is True and result.trace.hop == 0
    assert result.trace.tool_calls["total"] == 0
    assert result.trace.seed_recall is None
    assert result.trace.ppr_ranking is None
    assert result.trace.cards == []
    assert "[[a]]" in result.answer


def test_fresh_real_cache_never_constructs_a_client(tmp_path: Path) -> None:
    config = real_config(tmp_path)
    pages = [page("a"), page("b")]
    ensure_real_embeddings(tmp_path, pages, FakeEmbedAdapter(), config)

    constructions: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> Any:
        constructions.append(kwargs)
        raise AssertionError("fresh cache must not construct a client")

    from wikimem.llm import OpenAIAdapter

    adapter = OpenAIAdapter(
        api_key="sk-test",
        chat_model="m",
        embedding_dim=8,
        client_factory=factory,
    )
    table = ensure_real_embeddings(tmp_path, pages, adapter, config)

    assert table.rebuilt is False
    assert constructions == []

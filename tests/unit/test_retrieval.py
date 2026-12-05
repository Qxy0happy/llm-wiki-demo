from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from wikimem.models import Page
from wikimem.retrieval import (
    EMBEDDINGS_FORMAT_VERSION,
    MOCK_MODEL,
    embed_text,
    ensure_mock_embeddings,
)

EMBEDDINGS = Path(".wikimem") / "embeddings.npz"


def page(page_id: str, title: str = "", summary: str = "") -> Page:
    return Page(id=page_id, title=title, summary=summary)


def test_embed_text_is_title_newline_summary() -> None:
    assert embed_text(page("p", "A", "B")) == "A\nB"


def test_mock_vectors_are_sorted_tf_then_l2(tmp_path: Path) -> None:
    pages = [
        page("p1", "alpha beta", "beta gamma"),
        page("p2", "", ""),
    ]

    table = ensure_mock_embeddings(tmp_path, pages)

    assert table.vocab == ["alpha", "beta", "gamma"]
    assert table.dim == 3
    assert table.ids == ["p1", "p2"]
    expected = np.array([1.0, 2.0, 1.0])
    expected = expected / np.sqrt(float(np.dot(expected, expected)))
    assert table.vectors.shape == (2, 3)
    assert table.vectors[0] == pytest.approx(expected)
    assert table.vectors[1] == pytest.approx(np.zeros(3))
    assert table.rebuilt is True
    assert table.reason == "missing"


def test_second_identical_run_reports_not_rebuilt(tmp_path: Path) -> None:
    pages = [page("a", "alpha", "beta")]

    first = ensure_mock_embeddings(tmp_path, pages)
    second = ensure_mock_embeddings(tmp_path, pages)

    assert first.rebuilt is True
    assert second.rebuilt is False
    assert second.reason is None
    assert first.content_hash == second.content_hash
    assert second.to_dict()["rows"] == 1
    assert second.to_dict()["mode"] == "mock"
    assert second.to_dict()["model"] == MOCK_MODEL


def test_manifest_keys_and_hashes(tmp_path: Path) -> None:
    pages = [page("a", "alpha", "beta"), page("b", "beta", "")]
    ensure_mock_embeddings(tmp_path, pages)

    with np.load(tmp_path / EMBEDDINGS, allow_pickle=False) as data:
        assert set(data.files) == {
            "format_version",
            "mode",
            "model",
            "dim",
            "tokenizer_version",
            "ids",
            "hashes",
            "vocab",
            "vectors",
            "content_hash",
        }
        assert int(data["format_version"]) == EMBEDDINGS_FORMAT_VERSION
        assert str(data["mode"]) == "mock"
        assert str(data["model"]) == MOCK_MODEL
        assert str(data["tokenizer_version"]) == "mix-v1"
        assert int(data["dim"]) == len(data["vocab"])
        assert [str(item) for item in data["ids"].tolist()] == ["a", "b"]
        assert [str(item) for item in data["vocab"].tolist()] == sorted(
            str(item) for item in data["vocab"].tolist()
        )
        expected_hashes = [
            hashlib.sha256("alpha\nbeta".encode("utf-8")).hexdigest(),
            hashlib.sha256("beta\n".encode("utf-8")).hexdigest(),
        ]
        assert [str(item) for item in data["hashes"].tolist()] == expected_hashes
        assert data["vectors"].dtype == np.float64
        assert data["vectors"].shape == (2, 2)


def test_damaged_cache_rebuilds_silently(tmp_path: Path) -> None:
    pages = [page("a", "alpha", "")]
    (tmp_path / ".wikimem").mkdir()
    (tmp_path / EMBEDDINGS).write_bytes(b"not an npz archive")

    table = ensure_mock_embeddings(tmp_path, pages)

    assert table.rebuilt is True
    assert table.reason == "corrupt"
    assert table.ids == ["a"]


def test_incompatible_identity_rebuilds(tmp_path: Path) -> None:
    pages = [page("a", "alpha", "")]
    ensure_mock_embeddings(tmp_path, pages)
    with np.load(tmp_path / EMBEDDINGS, allow_pickle=False) as data:
        stored = {key: data[key] for key in data.files}
    stored["model"] = np.array("other-model")

    (tmp_path / ".wikimem").mkdir(exist_ok=True)
    with open(tmp_path / EMBEDDINGS, "wb") as handle:
        np.savez(handle, **stored)

    table = ensure_mock_embeddings(tmp_path, pages)

    assert table.rebuilt is True
    assert table.reason == "incompatible"
    assert table.model == MOCK_MODEL


def test_changed_embed_text_rebuilds_as_stale(tmp_path: Path) -> None:
    ensure_mock_embeddings(tmp_path, [page("a", "alpha", "beta")])
    table = ensure_mock_embeddings(tmp_path, [page("a", "beta", "alpha")])

    assert table.rebuilt is True
    assert table.reason == "stale"
    assert table.vocab == ["alpha", "beta"]


def test_changed_ids_rebuilds_as_stale(tmp_path: Path) -> None:
    ensure_mock_embeddings(tmp_path, [page("a", "alpha", "")])
    table = ensure_mock_embeddings(tmp_path, [page("b", "alpha", "")])

    assert table.rebuilt is True
    assert table.reason == "stale"
    assert table.ids == ["b"]


def test_changed_row_count_rebuilds_as_incompatible(tmp_path: Path) -> None:
    ensure_mock_embeddings(tmp_path, [page("a", "alpha", "")])
    table = ensure_mock_embeddings(
        tmp_path, [page("a", "alpha", ""), page("b", "beta", "")]
    )

    assert table.rebuilt is True
    assert table.reason == "incompatible"
    assert table.ids == ["a", "b"]
    assert table.vectors.shape == (2, 2)


def test_empty_wiki_writes_empty_vectors(tmp_path: Path) -> None:
    first = ensure_mock_embeddings(tmp_path, [])
    second = ensure_mock_embeddings(tmp_path, [])

    assert first.dim == 0 and first.ids == [] and first.vocab == []
    assert first.vectors.shape == (0, 0)
    assert second.rebuilt is False

from __future__ import annotations

import pytest

from wikimem.tokenizer import clip, estimate_tokens, is_cjk, norm, one_line


def test_norm_strips_leading_bom_and_normalizes_newlines() -> None:
    assert norm("\ufeffa\r\nb\rc\n") == "a\nb\nc\n"


def test_norm_leaves_other_characters_alone() -> None:
    text = "  spaced  \n"
    assert norm(text) == text


def test_one_line_collapses_all_whitespace() -> None:
    assert one_line("  a \t b\n\nc  ") == "a b c"
    assert one_line("") == ""


def test_clip_uses_code_points_and_ellipsis() -> None:
    assert clip("abcdef", 10) == "abcdef"
    assert clip("abcdef", 4) == "abc…"
    assert clip("系统架构", 3) == "系统…"
    assert clip("abcdef", 1) == "…"
    assert clip("abcdef", 0) == ""


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", 0),
        ("   \n\t", 0),
        ("L0", 1),
        ("abcd", 1),
        ("abcde", 2),
        ("!", 1),
        ("!!!", 2),
        ("图", 1),
        ("系统架构", 4),
        ("L0/L1，ＡＰＩ！", 4),
        ("a b c d", 1),
    ],
)
def test_estimate_tokens_charclass_v1(text: str, expected: int) -> None:
    assert estimate_tokens(text) == expected


def test_is_cjk_ranges() -> None:
    assert is_cjk("图")
    assert is_cjk("\U00020000")
    assert not is_cjk("a")
    assert not is_cjk("。")


def test_tokenize_golden_examples() -> None:
    from wikimem.tokenizer import tokenize

    assert tokenize("BM25 检索") == ["bm25", "检索"]
    assert tokenize("系统架构") == ["系统", "统架", "架构"]
    assert tokenize("图") == ["图"]
    assert tokenize("L0/L1，ＡＰＩ！") == ["l0", "l1", "api"]
    assert tokenize("，。") == []


def test_tokenize_keeps_repeats_and_skips_separators() -> None:
    from wikimem.tokenizer import tokenize

    assert tokenize("a_b a-b") == ["a", "b", "a", "b"]
    assert tokenize("") == []
    assert tokenize("!!! ???") == []


def test_tokenize_cjk_bigrams_do_not_cross_runs() -> None:
    from wikimem.tokenizer import tokenize

    assert tokenize("图 系统") == ["图", "系统"]

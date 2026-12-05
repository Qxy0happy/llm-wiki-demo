"""Text normalization, ``mix-v1`` tokenization, and ``charclass-v1`` estimation."""

from __future__ import annotations

import math
import unicodedata

#: CJK ideograph ranges shared by ``mix-v1`` and ``charclass-v1``.
CJK_RANGES: tuple[tuple[int, int], ...] = (
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x20000, 0x2EBEF),
    (0x2F800, 0x2FA1F),
    (0x30000, 0x3134F),
)

ESTIMATOR_VERSION = "charclass-v1"

_BOM = "\ufeff"


def norm(text: str) -> str:
    """Strip a leading BOM and normalize CRLF/CR to LF.  Nothing else changes."""

    if text.startswith(_BOM):
        text = text[1:]
    return text.replace("\r\n", "\n").replace("\r", "\n")


def one_line(text: str) -> str:
    """Collapse every whitespace run to one space and strip the ends."""

    return " ".join(text.split())


def clip(text: str, limit: int) -> str:
    """Clip by Unicode code point to ``limit`` characters, using ``…``."""

    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return "…"
    return text[: limit - 1] + "…"


def is_cjk(character: str) -> bool:
    code = ord(character)
    for start, end in CJK_RANGES:
        if start <= code <= end:
            return True
    return False


def estimate_tokens(text: str) -> int:
    """Estimate tokens as ``#CJK + ceil(#ascii_alnum/4) + ceil(#other_non_space/2)``."""

    cjk = 0
    ascii_alnum = 0
    other = 0
    for character in text:
        if is_cjk(character):
            cjk += 1
        elif character.isascii() and character.isalnum():
            ascii_alnum += 1
        elif character.isspace():
            continue
        else:
            other += 1
    return cjk + math.ceil(ascii_alnum / 4) + math.ceil(other / 2)


def tokenize(text: str) -> list[str]:
    """Tokenize with ``mix-v1``: ASCII alnum runs plus CJK unigrams/bigrams."""

    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens: list[str] = []
    index = 0
    length = len(normalized)
    while index < length:
        character = normalized[index]
        if character.isascii() and character.isalnum():
            end = index
            while (
                end < length and normalized[end].isascii() and normalized[end].isalnum()
            ):
                end += 1
            tokens.append(normalized[index:end])
            index = end
        elif is_cjk(character):
            end = index
            while end < length and is_cjk(normalized[end]):
                end += 1
            run = normalized[index:end]
            if len(run) == 1:
                tokens.append(run)
            else:
                tokens.extend(
                    run[offset : offset + 2] for offset in range(len(run) - 1)
                )
            index = end
        else:
            index += 1
    return tokens


def width(text: str) -> int:
    """Display width used only for diagnostics: one code point per column."""

    return len(unicodedata.normalize("NFC", text))

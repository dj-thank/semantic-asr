"""Dependency-free kana, mora and surface-key helpers shared by runtime and evaluation."""

from __future__ import annotations

import unicodedata

__all__ = [
    "SMALL_KANA",
    "contains_kanji",
    "is_kana",
    "lenient_key",
    "mora_sequence",
    "to_hiragana",
    "to_katakana",
]

SMALL_KANA = frozenset("ァィゥェォャュョヮ")
_STANDALONE_SPECIAL = frozenset("ッンー")


def to_katakana(value: str) -> str:
    """NFKC-normalise and map hiragana to katakana; other characters are kept."""

    normalized = unicodedata.normalize("NFKC", str(value or ""))
    return "".join(
        chr(ord(character) + 0x60) if 0x3041 <= ord(character) <= 0x3096 else character
        for character in normalized
    )


def to_hiragana(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(value or ""))
    return "".join(
        chr(ord(character) - 0x60) if 0x30A1 <= ord(character) <= 0x30F6 else character
        for character in normalized
    )


def is_kana(character: str) -> bool:
    if len(character) != 1:
        return False
    code = ord(character)
    return 0x3041 <= code <= 0x309F or 0x30A0 <= code <= 0x30FF


def contains_kanji(text: str) -> bool:
    return any(
        0x3400 <= ord(character) <= 0x9FFF or 0xF900 <= ord(character) <= 0xFAFF
        for character in str(text or "")
    )


def mora_sequence(value: str) -> list[str]:
    """Split kana text into morae; non-kana characters are ignored.

    A small ァィゥェォャュョヮ attaches to the preceding kana. ッ, ン and ー are
    separate morae. This is a lossless grouping of the written kana, not a
    pronunciation claim.
    """

    morae: list[str] = []
    attachable = False
    for character in to_katakana(value):
        if not is_kana(character) or character == "・":
            attachable = False
            continue
        if character in SMALL_KANA and attachable and morae:
            morae[-1] += character
            attachable = False
            continue
        morae.append(character)
        attachable = character not in _STANDALONE_SPECIAL and character not in SMALL_KANA
    return morae


def lenient_key(text: str) -> str:
    """Punctuation-, symbol- and whitespace-insensitive surface class (NFKC)."""

    value = unicodedata.normalize("NFKC", str(text or ""))
    return "".join(
        character
        for character in value
        if not character.isspace() and not unicodedata.category(character).startswith(("P", "S"))
    )

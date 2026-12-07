"""Flag normalizations that touch meaning-bearing spans.

Normalization is meant to change form, not content. Every region where the
normalized text differs from the observed text (after NFKC and with spaces and
punctuation ignored) is classified; a warning means a reader should check the
observed text for that kind of span. Warnings never block or undo anything.
"""

from __future__ import annotations

import re

from ..eval.text import align
from ..kana import lenient_key

__all__ = ["WARNING_KINDS", "semantic_change_warnings"]

_NUMBER = re.compile(r"[0-9〇一二三四五六七八九十百千万億兆]")
_DATE_TIME = re.compile(r"[年月日時分秒]|\d{1,2}:\d{2}")
_CURRENCY = re.compile(r"[¥$€£]|円|ドル|ユーロ|ポンド")
_PERCENT = re.compile(r"%|パーセント")
_NEGATION = re.compile(r"ない|なく|なかった|ません|ず|ぬ")
_MODALITY = re.compile(r"かもしれ|はず|べき|予定|つもり|と思")
_LATIN = re.compile(r"[A-Za-z]")
_KATAKANA = re.compile(r"[\u30a1-\u30fa]")
_KANJI = re.compile(r"[\u3400-\u9fff]")
_PARTICLES = frozenset("はがをにへとでのもやかねよぞさな")
_CONTEXT = 3

WARNING_KINDS = (
    "number-or-quantity",
    "date-or-time",
    "currency",
    "percentage",
    "negation",
    "modality",
    "entity-or-term",
    "particle",
    "other-content",
)


def _kinds(region: str, context: str) -> list[str]:
    """Classify a changed region; suffix-like kinds also look at nearby characters."""

    found = []
    if _NUMBER.search(region):
        found.append("number-or-quantity")
    if _DATE_TIME.search(context):
        found.append("date-or-time")
    if _CURRENCY.search(context):
        found.append("currency")
    if _PERCENT.search(context):
        found.append("percentage")
    if _NEGATION.search(context):
        found.append("negation")
    if _MODALITY.search(context):
        found.append("modality")
    words = _NUMBER.sub("", region)
    if _LATIN.search(words) or _KATAKANA.search(words) or _KANJI.search(words):
        found.append("entity-or-term")
    if region and all(character in _PARTICLES for character in region):
        found.append("particle")
    return found


def semantic_change_warnings(observed: str, normalized: str) -> tuple[str, ...]:
    left, right = lenient_key(observed), lenient_key(normalized)
    if left == right:
        return ()
    found: list[str] = []
    i = j = 0
    for region in align(list(left), list(right)):
        n, m = len(region.reference), len(region.hypothesis)
        if region.operation != "equal":
            kinds = []
            for text, start, size in ((left, i, n), (right, j, m)):
                context = text[max(0, start - _CONTEXT) : start + size + _CONTEXT]
                kinds += _kinds(text[start : start + size], context)
            found.extend(kinds or ["other-content"])
        i += n
        j += m
    return tuple(kind for kind in WARNING_KINDS if kind in found)

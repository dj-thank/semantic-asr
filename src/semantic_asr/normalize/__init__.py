"""The normalized layer: a readable derivative of the observed transcript.

v1 normalization is deterministic. ``tidy`` (always on) changes only Unicode
form, whitespace and punctuation runs. ``itn`` (opt-in) converts kanji numerals
to digits with the conservative rules of :mod:`semantic_asr.normalize.numbers`.
Anything that changes a meaning-bearing span is reported by
:func:`~semantic_asr.normalize.warnings.semantic_change_warnings`. No LLM, no
dictionary rewrite and no candidate swap happens here.
"""

from __future__ import annotations

from dataclasses import dataclass

from .japanese import (
    contains_japanese,
    deterministic_normalize,
    join_japanese_fragments,
    join_timed_fragments,
)
from .numbers import convert as inverse_text_normalize
from .warnings import semantic_change_warnings

__all__ = [
    "Normalization",
    "contains_japanese",
    "deterministic_normalize",
    "inverse_text_normalize",
    "join_japanese_fragments",
    "join_timed_fragments",
    "normalize",
    "semantic_change_warnings",
]


@dataclass(frozen=True, slots=True)
class Normalization:
    text: str
    steps: tuple[str, ...]
    warnings: tuple[str, ...]


def normalize(observed: str, *, itn: bool = False, language: str | None = "ja") -> Normalization:
    text = deterministic_normalize(observed)
    steps = ["tidy-v1"]
    if itn and language in {"ja", None}:
        converted = inverse_text_normalize(text, "ja")
        if converted != text:
            text = converted
        steps.append("itn-hayamimi-v1")
    return Normalization(
        text=text,
        steps=tuple(steps),
        warnings=semantic_change_warnings(observed, text),
    )

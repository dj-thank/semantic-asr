"""Deterministic Japanese text joining and clean-up (no meaning changes)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

__all__ = [
    "contains_japanese",
    "deterministic_normalize",
    "join_japanese_fragments",
    "join_timed_fragments",
]

_MULTI_SPACE = re.compile(r"[ \t]+")
_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([、。！？!?：:；;）\]】」』])")
_SPACE_AFTER_OPEN = re.compile(r"([（\[【「『])\s+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_REPEATED_PUNCTUATION = re.compile(r"([、。！？])\1{2,}")
_JAPANESE_RE = re.compile(r"[぀-ヿ㐀-鿿豈-﫿]")


def contains_japanese(text: str) -> bool:
    return bool(_JAPANESE_RE.search(str(text or "")))


def _ascii_boundary(left: str, right: str) -> bool:
    return bool(
        left
        and right
        and left[-1].isascii()
        and right[0].isascii()
        and (left[-1].isalnum() or left[-1] in "_+-/#@.%")
        and (right[0].isalnum() or right[0] in "_+-/#@.%")
    )


def join_japanese_fragments(fragments: Iterable[str], *, max_overlap: int = 160) -> str:
    """Concatenate fragments, removing a literal suffix/prefix overlap of >= 2 characters."""

    output = ""
    for raw in fragments:
        fragment = str(raw or "").strip()
        if not fragment:
            continue
        if not output:
            output = fragment
            continue
        overlap = 0
        for length in range(min(max_overlap, len(output), len(fragment)), 1, -1):
            if output[-length:] == fragment[:length]:
                overlap = length
                break
        suffix = fragment[overlap:]
        if not suffix:
            continue
        if max_overlap > 0 and output[-1:] in "、。！？!?" and suffix[:1] == output[-1:]:
            suffix = suffix[1:]
        output += (" " if _ascii_boundary(output, suffix) else "") + suffix
    return output


def join_timed_fragments(
    fragments: Iterable[tuple[int, int, str]], *, max_overlap: int = 160
) -> str:
    """Join ordered windows; text de-duplication is allowed only inside a time overlap.

    The same words in separate audio intervals are a repetition, not a duplicate.
    Inside overlapping windows this is a text heuristic, not an alignment; the
    per-window evidence is always kept by the caller.
    """

    if isinstance(max_overlap, bool) or not isinstance(max_overlap, int) or max_overlap < 0:
        raise ValueError("max_overlap must be a non-negative integer")
    output = ""
    previous_start = -1
    previous_end = 0
    previous_text = ""
    for start, end, text in fragments:
        if end <= start or start < previous_start:
            raise ValueError("timed fragments must have positive, ordered time ranges")
        allowed = min(max_overlap, len(previous_text)) if start < previous_end else 0
        output = join_japanese_fragments((output, text), max_overlap=allowed)
        previous_start, previous_end, previous_text = start, end, str(text or "").strip()
    return output


def deterministic_normalize(text: str) -> str:
    """NFKC, whitespace and punctuation tidy-up. Words are never changed."""

    value = unicodedata.normalize("NFKC", str(text or ""))
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = _MULTI_SPACE.sub(" ", value)
    value = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", value)
    value = _SPACE_AFTER_OPEN.sub(r"\1", value)
    if contains_japanese(value):
        value = value.replace("!", "！").replace("?", "？")
    value = _REPEATED_PUNCTUATION.sub(r"\1\1", value)
    value = _MULTI_NEWLINE.sub("\n\n", value)
    return value.strip()

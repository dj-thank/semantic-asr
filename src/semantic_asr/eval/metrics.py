"""Japanese recognition metrics: strict / lenient / flex / kana CER and critical errors.

Every metric is reported as an :class:`ErrorCount` so corpus scores can be
micro-averaged (summed errors over summed reference length) instead of
averaging per-utterance rates.

* **strict** – NFKC, whitespace removed, punctuation kept: the transcript as written.
* **lenient** – additionally drops punctuation and symbols.
* **flex** – lenient, but a differing region is forgiven when it is only a
  hiragana/katakana or width variant, or a kanji↔kana spelling of the same
  reading. Two different kanji spellings with the same reading (homophones) are
  still errors. Kanji↔kana checks need a reading function; without one they
  are counted as errors and ``reading_available`` is ``False``.
* **kana** – compares whole-utterance readings; undefined without a reading.
"""

from __future__ import annotations

import functools
import math
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ..kana import contains_kanji, is_kana, lenient_key, mora_sequence, to_katakana
from .text import (
    ReadingFunction,
    align,
    edit_distance,
    lenient_characters,
    strict_characters,
)

__all__ = [
    "ErrorCount",
    "TermScore",
    "brier_score",
    "context_term_scores",
    "critical_errors",
    "default_reading",
    "expected_calibration_error",
    "flex_errors",
    "kana_errors",
    "lenient_errors",
    "mora_errors",
    "strict_errors",
]


@dataclass(frozen=True, slots=True)
class ErrorCount:
    errors: int
    reference_length: int

    @property
    def rate(self) -> float | None:
        if self.reference_length == 0:
            return None
        return self.errors / self.reference_length

    def __add__(self, other: ErrorCount) -> ErrorCount:
        return ErrorCount(
            self.errors + other.errors, self.reference_length + other.reference_length
        )

    @staticmethod
    def total(values: Iterable[ErrorCount]) -> ErrorCount:
        result = ErrorCount(0, 0)
        for value in values:
            result = result + value
        return result


def strict_errors(reference: str, hypothesis: str) -> ErrorCount:
    expected = strict_characters(reference)
    return ErrorCount(edit_distance(expected, strict_characters(hypothesis)), len(expected))


def lenient_errors(reference: str, hypothesis: str) -> ErrorCount:
    expected = lenient_characters(reference)
    return ErrorCount(edit_distance(expected, lenient_characters(hypothesis)), len(expected))


@functools.lru_cache(maxsize=1)
def _pyopenjtalk() -> object | None:
    try:
        import pyopenjtalk
    except ImportError:
        return None
    return pyopenjtalk


@functools.lru_cache(maxsize=4096)
def _pyopenjtalk_reading(text: str) -> str | None:
    module = _pyopenjtalk()
    if module is None:
        return None
    try:
        reading = module.g2p(text, kana=True)  # type: ignore[attr-defined]
    except Exception:
        return None
    return reading or None


def default_reading(text: str) -> str | None:
    """Katakana reading of *text*; kana-only text needs no dictionary.

    Uses ``pyopenjtalk`` (the ``japanese`` extra) for kanji when installed and
    returns ``None`` otherwise. A reading is a pronunciation proposal for
    scoring, not an acoustic observation.
    """

    key = lenient_key(text)
    if not key:
        return ""
    if all(is_kana(character) for character in key):
        return to_katakana(key)
    reading = _pyopenjtalk_reading(key)
    return None if reading is None else lenient_key(to_katakana(reading))


def _kana_only(text: str) -> bool:
    return bool(text) and all(is_kana(character) for character in text)


def flex_errors(
    reference: str,
    hypothesis: str,
    *,
    reading: ReadingFunction | None = default_reading,
) -> tuple[ErrorCount, bool]:
    """Return lenient errors after forgiving valid spelling variants.

    The second value is ``False`` when a kanji↔kana region could not be checked
    because no reading was available.
    """

    expected = lenient_characters(reference)
    observed = lenient_characters(hypothesis)
    regions = align(expected, observed)
    reference_text = "".join(expected)
    reference_reading: str | None = None
    reading_available = True
    errors = 0
    offset = 0
    for region in regions:
        if region.operation == "equal":
            offset += len(region.reference)
            continue
        cost = edit_distance(list(region.reference), list(region.hypothesis))
        if region.operation == "replace":
            if to_katakana(region.reference) == to_katakana(region.hypothesis):
                cost = 0
            elif contains_kanji(region.reference) != contains_kanji(region.hypothesis) and (
                _kana_only(region.reference) or _kana_only(region.hypothesis)
            ):
                if reading is None:
                    reading_available = False
                else:
                    if reference_reading is None:
                        reference_reading = reading(reference_text)
                    variant = (
                        reference_text[:offset]
                        + region.hypothesis
                        + reference_text[offset + len(region.reference) :]
                    )
                    variant_reading = reading(variant)
                    if reference_reading is None or variant_reading is None:
                        reading_available = False
                    elif to_katakana(reference_reading) == to_katakana(variant_reading):
                        cost = 0
        errors += cost
        offset += len(region.reference)
    return ErrorCount(errors, len(expected)), reading_available


def kana_errors(
    reference: str,
    hypothesis: str,
    *,
    reading: ReadingFunction = default_reading,
) -> ErrorCount | None:
    """Character errors between whole-utterance katakana readings, or ``None``."""

    expected = reading(reference)
    observed = reading(hypothesis)
    if expected is None or observed is None:
        return None
    expected_characters = list(lenient_key(to_katakana(expected)))
    observed_characters = list(lenient_key(to_katakana(observed)))
    return ErrorCount(
        edit_distance(expected_characters, observed_characters), len(expected_characters)
    )


def mora_errors(
    reference: str,
    hypothesis: str,
    *,
    reading: ReadingFunction = default_reading,
) -> ErrorCount | None:
    expected = reading(reference)
    observed = reading(hypothesis)
    if expected is None or observed is None:
        return None
    expected_morae = mora_sequence(expected)
    return ErrorCount(edit_distance(expected_morae, mora_sequence(observed)), len(expected_morae))


NUMBER_PATTERN = re.compile(r"(?:\d[\d,.:/-]*|[〇一二三四五六七八九十百千万億兆]+)")
DATE_TIME_PATTERN = re.compile(
    r"(?:\d{1,4}[/-]\d{1,2}(?:[/-]\d{1,2})?|\d{1,2}:\d{2}|\d+(?:年|月|日|時|分|秒))"
)
CURRENCY_PATTERN = re.compile(r"(?:[¥￥$€£]\s*\d[\d,.]*|\d[\d,.]*(?:円|ドル|ユーロ|ポンド))")
NEGATION_PATTERN = re.compile(r"(?:ない|なく|なかった|ません|ませんでした|じゃない|ではない|ず)")
_CRITICAL_PATTERNS = {
    "number": NUMBER_PATTERN,
    "dateTime": DATE_TIME_PATTERN,
    "currency": CURRENCY_PATTERN,
    "negation": NEGATION_PATTERN,
}


def critical_errors(reference: str, hypothesis: str) -> dict[str, ErrorCount]:
    """Token-sequence errors for meaning-critical classes (numbers, dates, money, negation).

    A class absent from the reference is reported with ``reference_length == 0``
    and one error per inserted token, so insertions remain visible in totals.
    """

    left = unicodedata.normalize("NFKC", str(reference or ""))
    right = unicodedata.normalize("NFKC", str(hypothesis or ""))
    output: dict[str, ErrorCount] = {}
    for name, pattern in _CRITICAL_PATTERNS.items():
        expected = pattern.findall(left)
        observed = pattern.findall(right)
        output[name] = ErrorCount(edit_distance(expected, observed), len(expected))
    return output


@dataclass(frozen=True, slots=True)
class TermScore:
    """Context-term (entity / jargon) hits and over-biasing false alarms."""

    expected: int
    hits: int
    distractors_checked: int
    false_alarms: int

    @property
    def recall(self) -> float | None:
        return None if self.expected == 0 else self.hits / self.expected


def _occurrences(text: str, term: str) -> int:
    key = lenient_key(term)
    return 0 if not key else lenient_key(text).count(key)


def context_term_scores(
    reference: str,
    hypothesis: str,
    terms: Sequence[str],
    *,
    distractors: Sequence[str] = (),
) -> TermScore:
    """Count reference term occurrences recovered in the hypothesis.

    ``distractors`` are catalog entries that were offered to the recogniser but
    are not spoken; any occurrence in the hypothesis beyond the reference count
    is an over-biasing false alarm.
    """

    expected = hits = 0
    for term in dict.fromkeys(terms):
        wanted = _occurrences(reference, term)
        expected += wanted
        hits += min(wanted, _occurrences(hypothesis, term))
    false_alarms = 0
    unique_distractors = list(dict.fromkeys(distractors))
    for term in unique_distractors:
        false_alarms += max(0, _occurrences(hypothesis, term) - _occurrences(reference, term))
    return TermScore(expected, hits, len(unique_distractors), false_alarms)


def _probabilities(values: Sequence[float]) -> list[float]:
    output = []
    for value in values:
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError("confidence values must be probabilities in [0, 1]")
        output.append(number)
    return output


def brier_score(confidences: Sequence[float], correct: Sequence[bool]) -> float | None:
    values = _probabilities(confidences)
    if len(values) != len(correct):
        raise ValueError("confidences and outcomes differ in length")
    if not values:
        return None
    return math.fsum(
        (value - float(bool(label))) ** 2 for value, label in zip(values, correct, strict=True)
    ) / len(values)


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], *, bins: int = 10
) -> float | None:
    values = _probabilities(confidences)
    if len(values) != len(correct):
        raise ValueError("confidences and outcomes differ in length")
    if bins < 1:
        raise ValueError("bins must be positive")
    if not values:
        return None
    total = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [
            (value, bool(label))
            for value, label in zip(values, correct, strict=True)
            if low <= value < high or (index == bins - 1 and value == 1.0)
        ]
        if members:
            accuracy = sum(label for _, label in members) / len(members)
            confidence = math.fsum(value for value, _ in members) / len(members)
            total += len(members) / len(values) * abs(accuracy - confidence)
    return total

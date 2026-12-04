"""Verbatim-fidelity scoring: fillers, back-channels (相づち) and annotated references.

References may use CSJ-style annotation wrappers: ``(F えー)`` filler,
``(D こ)`` / ``(D2 ...)`` disfluency, ``(? ...)`` uncertain, ``(?)`` inaudible and
``[MASK]``-style anonymised spans. :func:`spoken_reference_surface` removes only
the wrappers, so filler and repair content stays in the scored surface.
Uncertain or masked spans make exact metrics undefined rather than wrong.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BACKCHANNEL_FAMILIES",
    "FILLER_FAMILIES",
    "EventScore",
    "ReferenceAnnotations",
    "backchannel_score",
    "filler_score",
    "reference_annotations",
    "spoken_reference_surface",
]

ANNOTATED_FILLER = re.compile(r"\(F\s+([^()]*)\)")
ANNOTATED_DISFLUENCY = re.compile(r"\(D2?\s+([^()]*)\)")
ANNOTATED_UNCERTAIN = re.compile(r"\(\?\s+([^()]*)\)")
ANNOTATED_INAUDIBLE = re.compile(r"\(\?\)")
ANNOTATED_MASK = re.compile(r"\[[A-Za-z][A-Za-z0-9_-]*\]")

FILLER_FAMILIES: Mapping[str, tuple[str, ...]] = {
    "え": ("えーっと", "えっとー", "えーと", "ええと", "えっと", "えー"),
    "あの": ("あのー", "あのう", "あの"),
    "その": ("そのー",),
    "まあ": ("まあ", "まー"),
    "うーん": ("うーん", "ううん"),
    "んー": ("んー",),
}
BACKCHANNEL_FAMILIES: Mapping[str, tuple[str, ...]] = {
    "うん": ("うんうん", "うん"),
    "はい": ("はいはい", "はい"),
    "ええ": ("ええ",),
    "そう": ("そうですね", "そうそう", "そっか", "そうか", "そう"),
    "へえ": ("へー", "へえ"),
    "なるほど": ("なるほど",),
    "ほう": ("ほー", "ほう"),
}


def _normalise(value: str) -> str:
    return "".join(unicodedata.normalize("NFKC", str(value or "")).split())


@dataclass(frozen=True, slots=True)
class ReferenceAnnotations:
    filler_events: int
    disfluency_events: int
    uncertain_spans: int
    masked_spans: int

    @property
    def exact_metrics_defined(self) -> bool:
        return self.uncertain_spans == 0 and self.masked_spans == 0


def reference_annotations(text: str) -> ReferenceAnnotations:
    value = unicodedata.normalize("NFKC", str(text or ""))
    return ReferenceAnnotations(
        filler_events=len(ANNOTATED_FILLER.findall(value)),
        disfluency_events=len(ANNOTATED_DISFLUENCY.findall(value)),
        uncertain_spans=len(ANNOTATED_UNCERTAIN.findall(value))
        + len(ANNOTATED_INAUDIBLE.findall(value)),
        masked_spans=len(ANNOTATED_MASK.findall(value)),
    )


def spoken_reference_surface(text: str) -> str:
    """Remove annotation wrappers while preserving every transcribed spoken span."""

    value = unicodedata.normalize("NFKC", str(text or ""))
    for pattern in (ANNOTATED_FILLER, ANNOTATED_DISFLUENCY, ANNOTATED_UNCERTAIN):
        value = pattern.sub(lambda match: match.group(1), value)
    value = ANNOTATED_INAUDIBLE.sub("", value)
    return re.sub(r"\s+", " ", value).strip()


@dataclass(frozen=True, slots=True)
class EventScore:
    expected: int
    observed: int
    matched: int

    @property
    def precision(self) -> float | None:
        return None if self.observed == 0 else self.matched / self.observed

    @property
    def recall(self) -> float | None:
        return None if self.expected == 0 else self.matched / self.expected

    @property
    def f1(self) -> float | None:
        precision, recall = self.precision, self.recall
        if precision is None or recall is None:
            return None
        return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    def __add__(self, other: EventScore) -> EventScore:
        return EventScore(
            self.expected + other.expected,
            self.observed + other.observed,
            self.matched + other.matched,
        )


def _family_events(
    text: str, families: Mapping[str, tuple[str, ...]], extra: Iterable[str] = ()
) -> list[str]:
    variants = {variant: family for family, values in families.items() for variant in values}
    for value in extra:
        normalised = _normalise(value)
        if normalised and normalised not in variants:
            variants[normalised] = f"unknown:{normalised}"
    if not variants:
        return []
    pattern = re.compile(
        "|".join(re.escape(item) for item in sorted(variants, key=lambda item: (-len(item), item)))
    )
    value = unicodedata.normalize("NFKC", str(text or ""))
    return [variants[match.group(0)] for match in pattern.finditer(value)]


def _score(expected: list[str], observed: list[str]) -> EventScore:
    matched = sum((Counter(expected) & Counter(observed)).values())
    return EventScore(len(expected), len(observed), matched)


def filler_score(reference: str, hypothesis: str) -> EventScore:
    """Utterance-scoped filler events matched by family (えー/えっと → え).

    Annotated ``(F ...)`` wrappers are authoritative; without annotations the
    reference surface is scanned with the same lexicon. Unknown annotated forms
    match only their own spelling.
    """

    annotated = [_normalise(value) for value in ANNOTATED_FILLER.findall(reference)]
    if annotated:
        variants = {
            variant: family for family, values in FILLER_FAMILIES.items() for variant in values
        }
        expected = [variants.get(value, f"unknown:{value}") for value in annotated if value]
        unknown = [value for value in annotated if value and value not in variants]
    else:
        expected = _family_events(spoken_reference_surface(reference), FILLER_FAMILIES)
        unknown = []
    observed = _family_events(hypothesis, FILLER_FAMILIES, unknown)
    return _score(expected, observed)


def backchannel_score(reference: str, hypothesis: str) -> EventScore:
    """Back-channel (相づち) events matched by family in reference and hypothesis.

    Intended for short dialogue turns, where a dropped うん/はい changes the turn
    structure. Lexical matching is utterance-scoped and does not use timing.
    """

    expected = _family_events(spoken_reference_surface(reference), BACKCHANNEL_FAMILIES)
    observed = _family_events(hypothesis, BACKCHANNEL_FAMILIES)
    return _score(expected, observed)

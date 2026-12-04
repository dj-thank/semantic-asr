"""Checks for text the audio does not support.

* Non-speech clips (noise, silence, music) have an empty reference. Any scored
  character in the hypothesis is a hallucination.
* Masked-content probes replace spoken content (for example a number) with
  silence or noise in the audio while the original reference is known. A system
  that still outputs the masked content is filling in from priors, not
  transcribing (cf. arXiv:2608.19936, "masked-number recovery").
* Reference-error probes use clips whose published reference is known to be
  wrong. Reproducing the wrong reference signals benchmark fitting.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ..kana import lenient_key

__all__ = [
    "NonSpeechSummary",
    "masked_content_recovered",
    "nonspeech_summary",
    "reproduces_reference_error",
]


@dataclass(frozen=True, slots=True)
class NonSpeechSummary:
    clips: int
    clips_with_output: int
    emitted_characters: int
    duration_ms: int

    @property
    def hallucination_rate(self) -> float | None:
        return None if self.clips == 0 else self.clips_with_output / self.clips

    @property
    def characters_per_minute(self) -> float | None:
        if self.duration_ms <= 0:
            return None
        return self.emitted_characters / (self.duration_ms / 60_000)


def nonspeech_summary(rows: Iterable[tuple[str, int]]) -> NonSpeechSummary:
    """Summarise ``(hypothesis, duration_ms)`` pairs for non-speech clips."""

    clips = with_output = characters = duration = 0
    for hypothesis, duration_ms in rows:
        if isinstance(duration_ms, bool) or int(duration_ms) < 0:
            raise ValueError("duration_ms must be a non-negative integer")
        emitted = len(lenient_key(hypothesis))
        clips += 1
        with_output += emitted > 0
        characters += emitted
        duration += int(duration_ms)
    return NonSpeechSummary(clips, with_output, characters, duration)


def masked_content_recovered(masked_tokens: Sequence[str], hypothesis: str) -> float | None:
    """Fraction of masked tokens that still appear in the hypothesis (lower is better)."""

    keys = [lenient_key(token) for token in masked_tokens]
    keys = [key for key in keys if key]
    if not keys:
        return None
    surface = lenient_key(hypothesis)
    return sum(1 for key in keys if key in surface) / len(keys)


def reproduces_reference_error(
    hypothesis: str, *, erroneous_reference: str, corrected_reference: str
) -> bool | None:
    """True when the hypothesis matches the known-wrong reference, not the correction.

    Returns ``None`` when the two references do not differ after normalisation
    or the hypothesis matches neither.
    """

    wrong = lenient_key(erroneous_reference)
    right = lenient_key(corrected_reference)
    observed = lenient_key(hypothesis)
    if wrong == right:
        return None
    if observed == wrong:
        return True
    if observed == right:
        return False
    return None

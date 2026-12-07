"""Observed and normalized transcripts as tamper-evident evidence.

The **observed** transcript of a window is exactly one engine hypothesis,
chosen by a fixed rule, together with everything the engine returned. Its
SHA-256 covers the text, the full hypothesis list, the engine identity and the
request, so any later change is detectable. The **normalized** transcript is a
readable derivative that names the observed hash it was made from; it never
feeds back into the observation.

Selection rule ``engine-top1-v1``: the engine's own first hypothesis that the
loop guard did not flag. This was the measured baseline that no reranker,
fusion, MBR or second-engine vote improved on in the v0.2 experiments; the
other hypotheses are kept as evidence only.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .engines.base import Hypothesis

__all__ = [
    "SELECTION_RULE",
    "Decision",
    "NormalizedTranscript",
    "ObservedTranscript",
    "canonical_json",
    "select_hypothesis",
    "sha256_json",
]

SELECTION_RULE = "engine-top1-v1"
Decision = Literal["accepted", "provisional"]


def _canonical(value: Any) -> Any:
    if hasattr(value, "as_dict"):
        return _canonical(value.as_dict())
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("evidence cannot contain NaN or infinity")
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        _canonical(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def select_hypothesis(
    hypotheses: Sequence[Hypothesis],
) -> tuple[Hypothesis | None, tuple[str, ...]]:
    """Apply :data:`SELECTION_RULE`; return the choice and any doubt reasons."""

    if not hypotheses:
        return None, ()
    ordered = sorted(hypotheses, key=lambda row: row.rank)
    for hypothesis in ordered:
        if not hypothesis.degenerate:
            return hypothesis, ()
    return ordered[0], ("all-paths-degenerate",)


@dataclass(frozen=True, slots=True)
class ObservedTranscript:
    """One window's observation. Build it with :meth:`create`."""

    text: str
    selected_rank: int | None
    hypotheses: tuple[Hypothesis, ...]
    engine: Mapping[str, Any]
    policy: Mapping[str, Any]
    window_start_ms: int
    window_end_ms: int
    source_audio_sha256: str
    decision: Decision
    reasons: tuple[str, ...]
    evidence_sha256: str
    selection_rule: str = SELECTION_RULE

    @classmethod
    def create(
        cls,
        *,
        hypotheses: Sequence[Hypothesis],
        engine: Mapping[str, Any],
        policy: Mapping[str, Any],
        window_start_ms: int,
        window_end_ms: int,
        source_audio_sha256: str,
        extra_reasons: Sequence[str] = (),
    ) -> ObservedTranscript:
        rows = tuple(sorted(hypotheses, key=lambda row: row.rank))
        selected, reasons = select_hypothesis(rows)
        all_reasons = tuple(dict.fromkeys((*reasons, *extra_reasons)))
        values: dict[str, Any] = {
            "text": "" if selected is None else selected.text,
            "selected_rank": None if selected is None else selected.rank,
            "hypotheses": rows,
            "engine": dict(engine),
            "policy": dict(policy),
            "window_start_ms": int(window_start_ms),
            "window_end_ms": int(window_end_ms),
            "source_audio_sha256": source_audio_sha256,
            "decision": "provisional" if all_reasons else "accepted",
            "reasons": all_reasons,
            "selection_rule": SELECTION_RULE,
        }
        observed = cls(**values, evidence_sha256=sha256_json(cls._payload(values)))
        observed.verify()
        return observed

    @staticmethod
    def _payload(values: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "schema": "semantic-asr-observed-v1",
            "text": values["text"],
            "selectedRank": values["selected_rank"],
            "hypotheses": [row.as_dict() for row in values["hypotheses"]],
            "engine": values["engine"],
            "policy": values["policy"],
            "windowStartMs": values["window_start_ms"],
            "windowEndMs": values["window_end_ms"],
            "sourceAudioSha256": values["source_audio_sha256"],
            "decision": values["decision"],
            "reasons": list(values["reasons"]),
            "selectionRule": values["selection_rule"],
        }

    def _values(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "selected_rank": self.selected_rank,
            "hypotheses": self.hypotheses,
            "engine": self.engine,
            "policy": self.policy,
            "window_start_ms": self.window_start_ms,
            "window_end_ms": self.window_end_ms,
            "source_audio_sha256": self.source_audio_sha256,
            "decision": self.decision,
            "reasons": self.reasons,
            "selection_rule": self.selection_rule,
        }

    @property
    def selected(self) -> Hypothesis | None:
        if self.selected_rank is None:
            return None
        return next(row for row in self.hypotheses if row.rank == self.selected_rank)

    def verify(self) -> None:
        if sha256_json(self._payload(self._values())) != self.evidence_sha256:
            raise ValueError("observed transcript evidence was modified")
        if self.selection_rule != SELECTION_RULE:
            raise ValueError("unknown selection rule")
        expected, reasons = select_hypothesis(self.hypotheses)
        if (None if expected is None else expected.rank) != self.selected_rank:
            raise ValueError("observed selection does not follow the selection rule")
        if self.text != ("" if expected is None else expected.text):
            raise ValueError("observed text is detached from the selected hypothesis")
        if not set(reasons) <= set(self.reasons):
            raise ValueError("observed decision omits a selection doubt")
        if self.decision != ("provisional" if self.reasons else "accepted"):
            raise ValueError("observed decision does not match its reasons")
        if len(self.source_audio_sha256) != 64:
            raise ValueError("source audio identity must be a SHA-256 digest")

    def as_dict(self) -> dict[str, Any]:
        payload = self._payload(self._values())
        payload["evidenceSha256"] = self.evidence_sha256
        return payload


@dataclass(frozen=True, slots=True)
class NormalizedTranscript:
    """A readable derivative bound to one observed hash."""

    text: str
    observed_evidence_sha256: str
    steps: tuple[str, ...] = ()
    semantic_change_warnings: tuple[str, ...] = ()
    mode: str = "deterministic"

    @classmethod
    def attach(
        cls,
        observed: ObservedTranscript,
        *,
        text: str,
        steps: Sequence[str] = (),
        semantic_change_warnings: Sequence[str] = (),
    ) -> NormalizedTranscript:
        result = cls(
            text=text,
            observed_evidence_sha256=observed.evidence_sha256,
            steps=tuple(steps),
            semantic_change_warnings=tuple(semantic_change_warnings),
        )
        result.verify(observed)
        return result

    def verify(self, observed: ObservedTranscript) -> None:
        observed.verify()
        if self.observed_evidence_sha256 != observed.evidence_sha256:
            raise ValueError("normalization is linked to different observed evidence")
        if self.mode != "deterministic":
            raise ValueError("only deterministic normalization is supported in v1")

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "observedEvidenceSha256": self.observed_evidence_sha256,
            "mode": self.mode,
            "steps": list(self.steps),
            "semanticChangeWarnings": list(self.semantic_change_warnings),
        }

"""Long-form transcription: windows in, verifiable observed/normalized evidence out.

Pipeline per recording::

    prepare audio (16 kHz mono WAV, SHA-256)
      -> optional VAD (speech regions; non-speech is recorded, not decoded)
      -> windows of at most 30 s with a small overlap
      -> engine.transcribe(window, policy)  -> ranked hypotheses (evidence)
      -> select the engine's top-1 non-degenerate hypothesis  -> ObservedTranscript
      -> deterministic normalization  -> NormalizedTranscript (bound to the observed hash)
      -> status: provisional when a rule fires (loop guard, second-engine
         disagreement, calibrated confidence below threshold), else accepted
      -> LongformResult with one evidence hash over every window

Wall-clock stage timings (``diagnostics["timing"]``: prepare, VAD, decode,
second engine, normalization, real-time factor and per-window decode p50 / p95)
are recorded for profiling. They are diagnostics only and never enter the
evidence hash, so the same audio and engine reproduce the same evidence.

``accepted`` means that no doubt rule fired. It is not a probability of being
correct; a probability exists only when a matching calibration is supplied.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from .audio import PreparedAudio, prepare_audio
from .confidence import PlattCalibration, calibration_scope, policy_digest
from .engines.base import (
    AudioWindow,
    Engine,
    TranscriptionPolicy,
    check_policy,
    validate_hypotheses,
)
from .eval.text import edit_distance
from .kana import lenient_key
from .normalize import join_timed_fragments, normalize
from .scores import class_posterior
from .transcript import NormalizedTranscript, ObservedTranscript, select_hypothesis, sha256_json
from .vad import VoiceActivityDetector

__all__ = [
    "EVIDENCE_SCHEMA",
    "LongformResult",
    "LongformSegment",
    "Transcriber",
    "Window",
    "lenient_disagreement",
    "percentile",
    "plan_windows",
]

EVIDENCE_SCHEMA = "semantic-asr-longform-evidence-v3"
TIMING_KIND = "wall-clock-ms-not-evidence"


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (``q`` in [0, 100]); ``None`` for no values."""

    if not 0 <= q <= 100:
        raise ValueError("q must be within [0, 100]")
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[rank - 1]


@dataclass(frozen=True, slots=True)
class Window:
    index: int
    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        for name in ("index", "start_ms", "end_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"window {name} must be a non-negative integer")
        if self.end_ms <= self.start_ms:
            raise ValueError("window end_ms must be greater than start_ms")


def plan_windows(
    duration_ms: int,
    *,
    window_ms: int = 28_000,
    overlap_ms: int = 1_200,
    regions: Sequence[tuple[int, int]] | None = None,
) -> list[Window]:
    """Cover each region (default: the whole recording) with overlapping windows."""

    if isinstance(duration_ms, bool) or not isinstance(duration_ms, int) or duration_ms < 1:
        raise ValueError("duration_ms must be a positive integer")
    if not 0 <= overlap_ms < window_ms:
        raise ValueError("window_ms must be positive and larger than overlap_ms")
    spans = [(0, duration_ms)] if regions is None else list(regions)
    windows: list[Window] = []
    previous_end = 0
    for region_start, region_end in spans:
        if not 0 <= region_start < region_end <= duration_ms or region_start < previous_end:
            raise ValueError("speech regions must be ordered, disjoint and inside the recording")
        previous_end = region_end
        start = region_start
        while True:
            end = min(region_end, start + window_ms)
            windows.append(Window(index=len(windows), start_ms=start, end_ms=end))
            if end >= region_end:
                break
            start = end - overlap_ms
    return windows


def lenient_disagreement(left: str, right: str) -> float:
    """Character edit distance over lenient keys, divided by the longer length."""

    a, b = lenient_key(left), lenient_key(right)
    if not a and not b:
        return 0.0
    return edit_distance(list(a), list(b)) / max(len(a), len(b))


@dataclass(frozen=True, slots=True)
class LongformSegment:
    window: Window
    observed: ObservedTranscript
    normalized: NormalizedTranscript
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def confidence(self) -> float | None:
        return self.diagnostics.get("confidence")


def _verify_confidence(diagnostics: dict[str, Any]) -> None:
    """A window's confidence is a probability or absent, and its status says which."""

    confidence = diagnostics.get("confidence")
    status = diagnostics.get("confidenceStatus")
    if confidence is None:
        if status not in (None, "uncalibrated"):
            raise ValueError("a window without confidence must be uncalibrated")
        return
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0.0 <= float(confidence) <= 1.0
    ):
        raise ValueError("a window confidence must be a probability")
    if status != "calibrated":
        raise ValueError("a window with confidence must be calibrated")


def join_segment_text(segments: Iterable[LongformSegment], *, normalized: bool = False) -> str:
    return join_timed_fragments(
        (
            segment.window.start_ms,
            segment.window.end_ms,
            segment.normalized.text if normalized else segment.observed.text,
        )
        for segment in segments
    )


@dataclass(frozen=True, slots=True)
class LongformResult:
    source_name: str
    source_audio_sha256: str
    duration_ms: int
    observed_text: str
    normalized_text: str
    segments: tuple[LongformSegment, ...]
    evidence_sha256: str
    diagnostics: dict[str, Any]
    evidence_schema: str = EVIDENCE_SCHEMA

    @classmethod
    def create(
        cls,
        *,
        source_name: str,
        source_audio_sha256: str,
        duration_ms: int,
        segments: Sequence[LongformSegment],
        diagnostics: dict[str, Any],
    ) -> LongformResult:
        rows = tuple(segments)
        result = cls(
            source_name=source_name,
            source_audio_sha256=source_audio_sha256,
            duration_ms=duration_ms,
            observed_text=join_segment_text(rows),
            normalized_text=join_segment_text(rows, normalized=True),
            segments=rows,
            evidence_sha256="",
            diagnostics=dict(diagnostics),
        )
        result = replace(result, evidence_sha256=sha256_json(result.evidence_payload()))
        result.verify()
        return result

    def evidence_payload(self) -> dict[str, Any]:
        return {
            "schema": self.evidence_schema,
            "sourceAudioSha256": self.source_audio_sha256,
            "durationMs": self.duration_ms,
            "observedText": self.observed_text,
            "normalizedText": self.normalized_text,
            "segments": [
                {
                    "window": asdict(segment.window),
                    "observedEvidenceSha256": segment.observed.evidence_sha256,
                    "normalized": segment.normalized.as_dict(),
                    # A calibrated confidence is a claim about this window: bind it.
                    "confidence": segment.diagnostics.get("confidence"),
                    "confidenceStatus": segment.diagnostics.get("confidenceStatus"),
                }
                for segment in self.segments
            ],
            "calibration": {
                "applied": self.diagnostics.get("calibrationApplied", False),
                "scopeDigest": self.diagnostics.get("calibrationScopeDigest"),
                "parameters": (self.diagnostics.get("settings") or {}).get("calibration"),
            },
        }

    def verify(self) -> None:
        if self.evidence_schema != EVIDENCE_SCHEMA:
            raise ValueError("unsupported long-form evidence schema")
        if len(self.source_audio_sha256) != 64:
            raise ValueError("source audio identity must be a SHA-256 digest")
        if self.duration_ms < 1:
            raise ValueError("duration_ms must be positive")
        previous_start = -1
        for index, segment in enumerate(self.segments):
            window = segment.window
            if (
                window.index != index
                or window.start_ms <= previous_start
                or window.end_ms > self.duration_ms
            ):
                raise ValueError("window sequence does not match the recording")
            previous_start = window.start_ms
            observed = segment.observed
            observed.verify()
            if observed.source_audio_sha256 != self.source_audio_sha256:
                raise ValueError("segment evidence belongs to a different recording")
            if (observed.window_start_ms, observed.window_end_ms) != (
                window.start_ms,
                window.end_ms,
            ):
                raise ValueError("segment evidence belongs to a different window")
            segment.normalized.verify(observed)
            _verify_confidence(segment.diagnostics)
        applied = self.diagnostics.get("calibrationApplied")
        if applied is not None and applied != any(
            segment.confidence is not None for segment in self.segments
        ):
            raise ValueError("calibrationApplied does not match the segment confidences")
        if self.observed_text != join_segment_text(self.segments):
            raise ValueError("observed text does not match its segments")
        if self.normalized_text != join_segment_text(self.segments, normalized=True):
            raise ValueError("normalized text does not match its segments")
        if sha256_json(self.evidence_payload()) != self.evidence_sha256:
            raise ValueError("long-form evidence hash mismatch")

    def as_dict(self) -> dict[str, Any]:
        self.verify()
        return {
            "schema": self.evidence_schema,
            "sourceName": self.source_name,
            "sourceAudioSha256": self.source_audio_sha256,
            "durationMs": self.duration_ms,
            "observedText": self.observed_text,
            "normalizedText": self.normalized_text,
            "evidenceSha256": self.evidence_sha256,
            "segments": [
                {
                    "window": asdict(segment.window),
                    "observed": segment.observed.as_dict(),
                    "normalized": segment.normalized.as_dict(),
                    "diagnostics": segment.diagnostics,
                }
                for segment in self.segments
            ],
            "diagnostics": self.diagnostics,
        }


ProgressCallback = Callable[[int, int], None]


class Transcriber:
    """Bind one engine (plus optional checks) to fixed windowing and decoding settings."""

    def __init__(
        self,
        engine: Engine,
        *,
        second_engine: Engine | None = None,
        vad: VoiceActivityDetector | None = None,
        calibration: PlattCalibration | None = None,
        window_ms: int = 28_000,
        overlap_ms: int = 1_200,
        beam_size: int = 5,
        hypotheses: int = 5,
        verbatim: bool = True,
        itn: bool = False,
        disagreement_threshold: float = 0.15,
    ) -> None:
        if window_ms > engine.capabilities.max_window_ms:
            raise ValueError("window_ms exceeds the engine's maximum window")
        if second_engine is not None and window_ms > second_engine.capabilities.max_window_ms:
            raise ValueError("window_ms exceeds the second engine's maximum window")
        plan_windows(1, window_ms=window_ms, overlap_ms=overlap_ms)
        TranscriptionPolicy(beam_size=beam_size, hypotheses=hypotheses)
        if not 0 <= disagreement_threshold < 1:
            raise ValueError("disagreement_threshold must lie in [0, 1)")
        self.engine = engine
        self.second_engine = second_engine
        self.vad = vad
        self.calibration = calibration
        self.window_ms = window_ms
        self.overlap_ms = overlap_ms
        self.beam_size = beam_size
        self.hypotheses = hypotheses
        self.verbatim = verbatim
        self.itn = itn
        self.disagreement_threshold = disagreement_threshold
        # Set by load_transcriber(): the runtime profile this transcriber is bound to.
        self.profile: Any = None

    def policy(
        self,
        *,
        language: str | None = "ja",
        initial_prompt: str | None = None,
        hotwords: Iterable[str] = (),
        context: str | None = None,
    ) -> TranscriptionPolicy:
        hypotheses = self.hypotheses if self.engine.capabilities.n_best else 1
        return TranscriptionPolicy(
            language=language,
            beam_size=max(self.beam_size, hypotheses),
            hypotheses=hypotheses,
            verbatim=self.verbatim,
            initial_prompt=initial_prompt,
            hotwords=tuple(hotwords),
            context=context,
        )

    def calibration_scope(self, policy: TranscriptionPolicy | None = None) -> dict[str, Any]:
        """The scope a calibration must match, besides the engine digest."""

        policy = self.policy() if policy is None else policy
        return calibration_scope(
            policy.identity(),
            window_ms=self.window_ms,
            overlap_ms=self.overlap_ms,
            vad=None if self.vad is None else self.vad.identity,
        )

    def calibration_scope_digest(self, policy: TranscriptionPolicy | None = None) -> str:
        """``PlattCalibration.scope_digest`` for runs of this transcriber under ``policy``."""

        return policy_digest(self.calibration_scope(policy))

    def settings(self) -> dict[str, Any]:
        return {
            "windowMs": self.window_ms,
            "overlapMs": self.overlap_ms,
            "beamSize": self.beam_size,
            "hypotheses": self.hypotheses,
            "verbatim": self.verbatim,
            "itn": self.itn,
            "disagreementThreshold": self.disagreement_threshold,
            "vad": None if self.vad is None else dict(self.vad.identity),
            "secondEngine": (
                None if self.second_engine is None else self.second_engine.identity.as_dict()
            ),
            "calibration": None if self.calibration is None else self.calibration.as_dict(),
        }

    def transcribe(
        self,
        audio: Any,
        *,
        duration_ms: int | None = None,
        language: str | None = "ja",
        initial_prompt: str | None = None,
        hotwords: Iterable[str] = (),
        context: str | None = None,
        on_window: ProgressCallback | None = None,
    ) -> LongformResult:
        policy = self.policy(
            language=language, initial_prompt=initial_prompt, hotwords=hotwords, context=context
        )
        engine_name = self.engine.identity.engine
        notes = check_policy(self.engine.capabilities, policy, engine=engine_name)
        second_policy = None
        if self.second_engine is not None:
            second_policy = TranscriptionPolicy(
                language=policy.language, beam_size=1, hypotheses=1, verbatim=policy.verbatim
            )
            check_policy(
                self.second_engine.capabilities,
                second_policy,
                engine=self.second_engine.identity.engine,
            )

        started = time.perf_counter()
        prepared = audio if isinstance(audio, PreparedAudio) else prepare_audio(audio)
        prepare_ms = 0.0 if prepared is audio else _elapsed_ms(started)
        try:
            return self._transcribe_prepared(
                prepared,
                policy=policy,
                notes=notes,
                second_policy=second_policy,
                duration_ms=duration_ms,
                on_window=on_window,
                prepare_ms=prepare_ms,
                started=started,
            )
        finally:
            if prepared is not audio:
                prepared.cleanup()

    def _transcribe_prepared(
        self,
        prepared: PreparedAudio,
        *,
        policy: TranscriptionPolicy,
        notes: tuple[str, ...],
        second_policy: TranscriptionPolicy | None,
        duration_ms: int | None,
        on_window: ProgressCallback | None,
        prepare_ms: float,
        started: float,
    ) -> LongformResult:
        duration = prepared.duration_ms
        if duration_ms is not None:
            if isinstance(duration_ms, bool) or not isinstance(duration_ms, int) or duration_ms < 1:
                raise ValueError("duration_ms must be a positive integer")
            if duration_ms > duration + 50:
                raise ValueError("duration_ms exceeds the recording")
            duration = min(duration_ms, duration)
        vad_started = time.perf_counter()
        regions = None if self.vad is None else self.vad.speech_regions(prepared.path, duration)
        vad_ms = _elapsed_ms(vad_started)
        windows = plan_windows(
            duration, window_ms=self.window_ms, overlap_ms=self.overlap_ms, regions=regions
        )
        identity = self.engine.identity
        policy_identity = policy.identity()
        calibration = self.calibration
        scope_digest = self.calibration_scope_digest(policy)
        calibrated = calibration is not None and calibration.eligible(
            engine_digest=identity.digest, scope_digest=scope_digest
        )

        segments = []
        decode_times: list[float] = []
        second_ms = 0.0
        normalize_ms = 0.0
        for window in windows:
            audio_window = AudioWindow(
                path=prepared.path,
                start_ms=window.start_ms,
                end_ms=window.end_ms,
                index=window.index,
            )
            decode_started = time.perf_counter()
            raw_hypotheses = self.engine.transcribe(audio_window, policy)
            decode_ms = _elapsed_ms(decode_started)
            decode_times.append(decode_ms)
            hypotheses = validate_hypotheses(
                raw_hypotheses,
                capabilities=self.engine.capabilities,
                window=audio_window,
            )
            selected, _ = select_hypothesis(hypotheses)
            posterior = class_posterior(hypotheses, selected)
            reasons: list[str] = []
            confidence = None
            if calibrated and posterior is not None and calibration is not None:
                confidence = calibration.apply(posterior.selected)
                threshold = calibration.accept_threshold
                if threshold is not None and confidence < threshold:
                    reasons.append("low-calibrated-confidence")
            second: dict[str, Any] | None = None
            if self.second_engine is not None and second_policy is not None:
                second_started = time.perf_counter()
                second_raw = self.second_engine.transcribe(audio_window, second_policy)
                second_ms += _elapsed_ms(second_started)
                second_rows = validate_hypotheses(
                    second_raw,
                    capabilities=self.second_engine.capabilities,
                    window=audio_window,
                )
                second_choice, _ = select_hypothesis(second_rows)
                second_text = "" if second_choice is None else second_choice.text
                disagreement = lenient_disagreement(
                    "" if selected is None else selected.text, second_text
                )
                if disagreement > self.disagreement_threshold:
                    reasons.append("second-engine-disagreement")
                second = {
                    "engine": self.second_engine.identity.engine,
                    "engineDigest": self.second_engine.identity.digest,
                    "text": second_text,
                    "disagreement": disagreement,
                }
            observed = ObservedTranscript.create(
                hypotheses=hypotheses,
                engine=identity.as_dict(),
                policy=policy_identity,
                window_start_ms=window.start_ms,
                window_end_ms=window.end_ms,
                source_audio_sha256=prepared.source_sha256,
                extra_reasons=reasons,
            )
            normalize_started = time.perf_counter()
            normalization = normalize(observed.text, itn=self.itn, language=policy.language)
            normalized = NormalizedTranscript.attach(
                observed,
                text=normalization.text,
                steps=normalization.steps,
                semantic_change_warnings=normalization.warnings,
            )
            normalize_ms += _elapsed_ms(normalize_started)
            segments.append(
                LongformSegment(
                    window=window,
                    observed=observed,
                    normalized=normalized,
                    diagnostics={
                        "hypothesisCount": len(hypotheses),
                        "selectedRank": observed.selected_rank,
                        "degenerateCount": sum(row.degenerate for row in hypotheses),
                        "classPosterior": None if posterior is None else posterior.as_dict(),
                        "confidence": confidence,
                        "confidenceStatus": "calibrated"
                        if confidence is not None
                        else ("uncalibrated"),
                        "secondEngine": second,
                        "decision": observed.decision,
                        "reasons": list(observed.reasons),
                        "decodeMs": decode_ms,
                    },
                )
            )
            if on_window is not None:
                on_window(window.index + 1, len(windows))

        speech_ms = sum(end - start for start, end in regions) if regions is not None else None
        total_ms = _elapsed_ms(started)
        timing = {
            "kind": TIMING_KIND,
            "prepareMs": prepare_ms,
            "vadMs": vad_ms,
            "decodeMs": round(sum(decode_times), 3),
            "secondEngineMs": round(second_ms, 3),
            "normalizeMs": round(normalize_ms, 3),
            "totalMs": total_ms,
            "realTimeFactor": total_ms / duration,
            "windowDecodeP50Ms": percentile(decode_times, 50),
            "windowDecodeP95Ms": percentile(decode_times, 95),
        }
        return LongformResult.create(
            source_name=prepared.source_name,
            source_audio_sha256=prepared.source_sha256,
            duration_ms=duration,
            segments=segments,
            diagnostics={
                "engine": identity.as_dict(),
                "engineDigest": identity.digest,
                "policy": policy_identity,
                "engineNotes": list(notes),
                "settings": self.settings(),
                "audioConversion": prepared.conversion,
                "windowCount": len(windows),
                "provisionalWindowCount": sum(
                    segment.observed.decision == "provisional" for segment in segments
                ),
                "vad": (
                    {"enabled": False}
                    if regions is None
                    else {
                        "enabled": True,
                        "regions": [list(region) for region in regions],
                        "speechMs": speech_ms,
                        "nonSpeechMs": duration - (speech_ms or 0),
                    }
                ),
                "calibrationScopeDigest": scope_digest,
                "calibrationScopeMatched": calibrated,
                # True only when a window actually received a calibrated confidence:
                # a matching scope with no path likelihood yields no probability.
                "calibrationApplied": any(
                    segment.diagnostics["confidence"] is not None for segment in segments
                ),
                "timing": timing,
            },
        )

"""Public entry points: :func:`transcribe`, :func:`transcribe_segments`, :func:`load_transcriber`.

These are the compatibility promises of v1.0 (together with the output file set
written by :meth:`TranscriptResult.write`). They run the engine-centred core in
:mod:`semantic_asr.transcriber` with a named, frozen runtime profile.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .context_catalog import ContextCatalog, ContextSelection, load_context_catalog
from .engines.base import Engine
from .kana import lenient_key
from .outputs import publish_output_documents, render_output_documents
from .profiles import PROFILES, RuntimeProfile, build_transcriber, runtime_profile
from .transcriber import LongformResult, Transcriber

__all__ = [
    "PROFILES",
    "RuntimeProfile",
    "TranscriptResult",
    "TranscriptSegment",
    "Utterance",
    "load_transcriber",
    "render_utterance_srt",
    "transcribe",
    "transcribe_segments",
    "utterances_from_segments",
]

ProgressCallback = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    index: int
    start_ms: int
    end_ms: int
    observed: str
    normalized: str
    status: str
    confidence: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def start_seconds(self) -> float:
        return self.start_ms / 1000.0

    @property
    def end_seconds(self) -> float:
        return self.end_ms / 1000.0


@dataclass(frozen=True, slots=True)
class Utterance:
    """A timed utterance inside a window, in absolute recording time."""

    index: int
    segment_index: int
    start_ms: int
    end_ms: int
    text: str
    status: str
    confidence: float | None = None

    @property
    def start_seconds(self) -> float:
        return self.start_ms / 1000.0

    @property
    def end_seconds(self) -> float:
        return self.end_ms / 1000.0


def _window_rows(raw: Any, observed_text: str) -> list[tuple[int, int, str]]:
    """Absolute ``(start, end, text)`` rows from the selected hypothesis's spans.

    Spans are window-relative. They are used only when, in order, they
    reconstruct the observed text (ignoring whitespace); otherwise the whole
    window is one row. Timestamps are never proof of a transcript.
    """

    window_start = int(raw.window.start_ms)
    window_end = max(window_start, int(raw.window.end_ms))
    duration = window_end - window_start
    selected = raw.observed.selected
    rows: list[tuple[int, int, str]] = []
    for span in () if selected is None else selected.spans:
        text = span.text.strip()
        start = min(max(int(span.start_ms), 0), duration)
        end = duration if span.end_ms is None else min(max(int(span.end_ms), 0), duration)
        if text and end > start:
            rows.append((window_start + start, window_start + end, text))
    rows.sort(key=lambda row: (row[0], row[1]))
    same_text = "".join("".join(text for *_, text in rows).split()) == "".join(
        observed_text.split()
    )
    ordered = all(left[1] <= right[0] for left, right in zip(rows, rows[1:], strict=False))
    if rows and same_text and ordered:
        return rows
    text = observed_text.strip()
    return [(window_start, window_end, text)] if text and window_end > window_start else []


def utterances_from_segments(
    longform: LongformResult,
    segments: Sequence[TranscriptSegment],
    *,
    overlap_tolerance_ms: int = 250,
) -> tuple[Utterance, ...]:
    """Positive-duration captions that never silently change the observation.

    Only rows from different, overlapping windows may deduplicate text: a row
    whose lenient key is a prefix of the previous row is dropped, a row that
    extends the previous one replaces it, and otherwise the later row starts
    where the earlier one ended.
    """

    if isinstance(overlap_tolerance_ms, bool) or not isinstance(overlap_tolerance_ms, int):
        raise TypeError("overlap_tolerance_ms must be an integer")
    output: list[Utterance] = []
    for segment, raw in zip(segments, longform.segments, strict=True):
        for start_ms, end_ms, text in _window_rows(raw, segment.observed):
            if (
                output
                and output[-1].segment_index != segment.index
                and start_ms < output[-1].end_ms - overlap_tolerance_ms
            ):
                previous = output[-1]
                previous_key = lenient_key(previous.text)
                current_key = lenient_key(text)
                if current_key and previous_key.startswith(current_key):
                    continue
                if (
                    previous_key
                    and current_key.startswith(previous_key)
                    and len(current_key) > len(previous_key)
                ):
                    output.pop()
                    start_ms = min(start_ms, previous.start_ms)
                elif end_ms > previous.end_ms:
                    start_ms = max(start_ms, previous.end_ms)
            output.append(
                Utterance(
                    index=len(output) + 1,
                    segment_index=segment.index,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=text,
                    status=segment.status,
                    confidence=segment.confidence,
                )
            )
    return tuple(output)


def _timecode(milliseconds: int) -> str:
    milliseconds = max(0, int(milliseconds))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def render_utterance_srt(utterances: Sequence[Utterance]) -> str:
    lines: list[str] = []
    for utterance in utterances:
        lines.extend(
            [
                str(utterance.index),
                f"{_timecode(utterance.start_ms)} --> {_timecode(utterance.end_ms)}",
                utterance.text,
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _segments(longform: LongformResult) -> tuple[TranscriptSegment, ...]:
    return tuple(
        TranscriptSegment(
            index=index,
            start_ms=int(segment.window.start_ms),
            end_ms=int(segment.window.end_ms),
            observed=segment.observed.text,
            normalized=segment.normalized.text,
            status=segment.observed.decision,
            confidence=segment.confidence,
            diagnostics=dict(segment.diagnostics),
        )
        for index, segment in enumerate(longform.segments, 1)
    )


@dataclass(frozen=True, slots=True)
class TranscriptResult:
    profile: RuntimeProfile | None
    source_name: str
    source_audio_sha256: str
    duration_ms: int
    observed_text: str
    normalized_text: str
    segments: tuple[TranscriptSegment, ...]
    evidence_sha256: str
    provenance: dict[str, Any]
    diagnostics: dict[str, Any]
    longform: LongformResult
    utterances: tuple[Utterance, ...] = ()

    @property
    def provisional_segment_count(self) -> int:
        return sum(1 for segment in self.segments if segment.status != "accepted")

    def verify(self) -> None:
        """Re-check every hash and that the facade matches the verified evidence."""

        self.longform.verify()
        for name in (
            "source_name",
            "source_audio_sha256",
            "duration_ms",
            "observed_text",
            "normalized_text",
            "evidence_sha256",
        ):
            if getattr(self, name) != getattr(self.longform, name):
                raise ValueError(f"facade {name} does not match verified long-form evidence")
        expected = _segments(self.longform)
        if tuple(
            (s.index, s.start_ms, s.end_ms, s.observed, s.normalized, s.status, s.confidence)
            for s in self.segments
        ) != tuple(
            (s.index, s.start_ms, s.end_ms, s.observed, s.normalized, s.status, s.confidence)
            for s in expected
        ):
            raise ValueError("facade segments do not match long-form evidence")
        if self.utterances != utterances_from_segments(self.longform, self.segments):
            raise ValueError("facade utterances do not match observed evidence")
        if self.provenance.get("calibrationApplied", False) != self.longform.diagnostics.get(
            "calibrationApplied", False
        ):
            raise ValueError("facade calibrationApplied does not match long-form evidence")

    def as_dict(self) -> dict[str, Any]:
        self.verify()
        return {
            "profile": None if self.profile is None else asdict(self.profile),
            "profileDigest": None if self.profile is None else self.profile.digest,
            "sourceName": self.source_name,
            "sourceAudioSha256": self.source_audio_sha256,
            "durationMs": self.duration_ms,
            "observedText": self.observed_text,
            "normalizedText": self.normalized_text,
            "segments": [asdict(segment) for segment in self.segments],
            "utterances": [asdict(utterance) for utterance in self.utterances],
            "evidenceSha256": self.evidence_sha256,
            "provenance": self.provenance,
            "diagnostics": self.diagnostics,
        }

    def write(
        self,
        output_dir: str | Path,
        *,
        overwrite: bool = False,
        formats: set[str] | None = None,
    ) -> dict[str, str]:
        """Write the standard file set, an utterance SRT and the facade JSON (no overwrite)."""

        self.verify()
        documents = render_output_documents(self.longform, output_dir, formats=formats)
        root = Path(output_dir)
        stem = Path(self.longform.source_name).stem
        if self.utterances and (formats is None or "srt" in formats):
            documents["utterances_srt"] = (
                root / f"{stem}.utterances.srt",
                render_utterance_srt(self.utterances),
            )
        if formats is None or "json" in formats:
            documents["transcript_json"] = (
                root / f"{stem}.transcript.json",
                json.dumps(self.as_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            )
        return publish_output_documents(documents, overwrite=overwrite)


def _require_engine(value: Any, *, name: str) -> Engine | None:
    if value is None:
        return None
    if isinstance(value, Engine):
        return value
    if hasattr(value, "decode"):
        raise TypeError(
            f"{name} is a v0.2 adapter (it has decode()); v1 takes an engine with identity, "
            "capabilities and transcribe(window, policy). See semantic_asr.engines."
        )
    raise TypeError(f"{name} must implement the semantic_asr.engines.Engine protocol")


def load_transcriber(
    profile: str | RuntimeProfile = "cpu-ja-v1",
    *,
    engine: Engine | None = None,
    second_engine: Engine | None = None,
    calibration: Any | None = None,
    adapter: Engine | None = None,
    second_ear: Engine | None = None,
    **engine_options: Any,
) -> Transcriber:
    """Load a warm transcriber bound to one runtime profile.

    ``engine`` replaces the profile's engine (it is not loaded then);
    ``engine_options`` (``model``, ``revision``, ``artifact_sha256``, ...) go to
    :func:`semantic_asr.profiles.build_engine`. ``adapter`` and ``second_ear``
    are the v0.2 names of ``engine`` and ``second_engine``.
    """

    if engine is not None and adapter is not None:
        raise ValueError("pass engine or adapter, not both")
    if second_engine is not None and second_ear is not None:
        raise ValueError("pass second_engine or second_ear, not both")
    resolved = runtime_profile(profile)
    primary = _require_engine(engine if engine is not None else adapter, name="engine")
    second = _require_engine(
        second_engine if second_engine is not None else second_ear, name="second_engine"
    )
    transcriber = build_transcriber(
        resolved,
        engine=primary,
        second_engine=second,
        calibration=calibration,
        **engine_options,
    )
    transcriber.profile = resolved
    return transcriber


def _digest_hotwords(values: Sequence[str]) -> str | None:
    if not values:
        return None
    payload = json.dumps(list(values), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _context_diagnostics(selection: ContextSelection | None) -> dict[str, Any]:
    if selection is None:
        return {"enabled": False}
    return {"enabled": True, **selection.receipt()}


def _progress(on_progress: ProgressCallback | None, message: str) -> None:
    if on_progress is not None:
        on_progress(message)


def transcribe(
    audio: Any,
    *,
    profile: str | RuntimeProfile = "cpu-ja-v1",
    language: str | None = None,
    hotwords: Iterable[str] = (),
    initial_prompt: str | None = None,
    catalog: ContextCatalog | str | os.PathLike[str] | None = None,
    context_query: str | None = None,
    context_limit: int = 8,
    context_min_score: float = 0.55,
    context_tags: Iterable[str] = (),
    on_progress: ProgressCallback | None = None,
    engine: Engine | None = None,
    second_engine: Engine | None = None,
    transcriber: Transcriber | None = None,
    duration_ms: int | None = None,
    adapter: Engine | None = None,
    second_ear: Engine | None = None,
    phone_observer: Any | None = None,
) -> TranscriptResult:
    """Transcribe one recording with a named runtime profile.

    ``audio`` is a path or a 16 kHz array (mono, samples-first or
    channels-first stereo). ``catalog`` is caller-frozen context, activated only
    by an explicit ``context_query`` match; no match is a recorded abstention.
    Hotwords, prompts and context are refused by engines that cannot use them.
    ``transcriber`` reuses a warm :func:`load_transcriber`; its profile must
    match ``profile``.
    """

    if phone_observer is not None:
        raise ValueError(
            "phone_observer was a v0.2 research diagnostic and is not part of v1; "
            "see docs/revamp/ARCHIVE.md"
        )
    if transcriber is not None and any(
        value is not None for value in (engine, adapter, second_engine, second_ear)
    ):
        raise ValueError("pass engines when loading the transcriber, not with transcriber=")
    resolved = runtime_profile(profile)
    manual_hotwords = tuple(
        dict.fromkeys(str(value).strip() for value in hotwords if str(value).strip())
    )
    loaded_catalog = load_context_catalog(catalog)
    selection = (
        None
        if loaded_catalog is None
        else loaded_catalog.select(
            context_query or "",
            limit=context_limit,
            minimum_score=context_min_score,
            required_tags=context_tags,
        )
    )
    catalog_hotwords = () if selection is None else selection.hotwords
    effective_hotwords = tuple(dict.fromkeys((*manual_hotwords, *catalog_hotwords)))
    # The catalog contributes hotwords only; its receipt (digests, no phrases)
    # goes into provenance. Engine-native context prompts arrive in PR-5.
    context_info = _context_diagnostics(selection)
    if selection is not None:
        _progress(
            on_progress,
            f"context catalog: {len(selection.matches)} selected"
            if selection.matches
            else f"context catalog abstained ({selection.reason})",
        )

    if transcriber is None:
        _progress(
            on_progress, f"loading {resolved.model} ({resolved.device}/{resolved.compute_type})"
        )
        transcriber = load_transcriber(
            resolved,
            engine=engine,
            adapter=adapter,
            second_engine=second_engine,
            second_ear=second_ear,
        )
    else:
        bound = getattr(transcriber, "profile", None)
        if bound is not None and bound.digest != resolved.digest:
            raise ValueError(
                f"warm transcriber is bound to profile {bound.name!r}, not {resolved.name!r}"
            )
    bound_profile = getattr(transcriber, "profile", None)

    _progress(on_progress, "transcribing")

    def on_window(done: int, total: int) -> None:
        _progress(on_progress, f"window {done}/{total}")

    longform = transcriber.transcribe(
        audio,
        duration_ms=duration_ms,
        language=language or resolved.language,
        initial_prompt=initial_prompt,
        hotwords=effective_hotwords,
        on_window=on_window if on_progress is not None else None,
    )
    segments = _segments(longform)
    identity = transcriber.engine.identity
    second = transcriber.second_engine
    provenance = {
        "profile": None if bound_profile is None else bound_profile.name,
        "profileDigest": None if bound_profile is None else bound_profile.digest,
        "engine": identity.as_dict(),
        "engineDigest": identity.digest,
        "secondEngine": None if second is None else second.identity.as_dict(),
        "settings": transcriber.settings(),
        "ompNumThreads": os.environ.get("OMP_NUM_THREADS"),
        "manualHotwordCount": len(manual_hotwords),
        "catalogHotwordCount": len(catalog_hotwords),
        "effectiveHotwordCount": len(effective_hotwords),
        "effectiveHotwordsSha256": _digest_hotwords(effective_hotwords),
        "contextCatalog": context_info,
        "calibrationApplied": longform.diagnostics.get("calibrationApplied", False),
    }
    _progress(on_progress, "done")
    return TranscriptResult(
        profile=bound_profile,
        source_name=longform.source_name,
        source_audio_sha256=longform.source_audio_sha256,
        duration_ms=longform.duration_ms,
        observed_text=longform.observed_text,
        normalized_text=longform.normalized_text,
        segments=segments,
        evidence_sha256=longform.evidence_sha256,
        provenance=provenance,
        diagnostics={**dict(longform.diagnostics), "contextCatalog": context_info},
        longform=longform,
        utterances=utterances_from_segments(longform, segments),
    )


def transcribe_segments(
    audio: Any,
    *,
    profile: str | RuntimeProfile = "cpu-ja-v1",
    language: str | None = None,
    normalized: bool = False,
    hotwords: Iterable[str] = (),
    initial_prompt: str | None = None,
    catalog: ContextCatalog | str | os.PathLike[str] | None = None,
    context_query: str | None = None,
    context_limit: int = 8,
    context_min_score: float = 0.55,
    context_tags: Iterable[str] = (),
    on_progress: ProgressCallback | None = None,
    transcriber: Transcriber | None = None,
) -> list[tuple[float, float, str]]:
    """Koemo-compatible ``[(start_seconds, end_seconds, text), ...]``.

    Rows are timed utterances when the engine produced spans that reconstruct
    the observed text, otherwise one row per window. The observed transcript is
    returned by default; ``normalized=True`` returns the readable derivative at
    window granularity.
    """

    result = transcribe(
        audio,
        profile=profile,
        language=language,
        hotwords=hotwords,
        initial_prompt=initial_prompt,
        catalog=catalog,
        context_query=context_query,
        context_limit=context_limit,
        context_min_score=context_min_score,
        context_tags=context_tags,
        on_progress=on_progress,
        transcriber=transcriber,
    )
    if not normalized and result.utterances:
        return [
            (utterance.start_seconds, utterance.end_seconds, utterance.text)
            for utterance in result.utterances
        ]
    rows = []
    for segment in result.segments:
        text = (segment.normalized if normalized else segment.observed).strip()
        if text:
            rows.append((segment.start_seconds, segment.end_seconds, text))
    return rows

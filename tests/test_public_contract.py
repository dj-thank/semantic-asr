"""Characterization of the public surface that the v1 revamp must keep.

Only ``transcribe()`` and the Koemo contract (``transcribe_segments`` and the
output file set) are compatibility promises. Everything else may change. When the
engine-centred core replaces the v0.2 transcriber, only ``_engine_fixture`` may
be rewritten; every assertion below must keep passing.
"""

from __future__ import annotations

import inspect
import json
import math
import wave
from pathlib import Path

import pytest

import semantic_asr
from semantic_asr.adapters import DecodeRequest
from semantic_asr.contracts import CandidateEvidence

SPOKEN = "昨日学校を行きました"
FLUENT = "昨日学校に行きました"


class _NBestFixture:
    """Two hypotheses: the engine's top-1 keeps the spoken (non-standard) particle."""

    name = "fixture-engine"
    model_name = "fixture"
    device = "cpu"
    compute_type = "int8"
    allow_legacy_cache_identity = True

    def __init__(self) -> None:
        self.requests: list[DecodeRequest] = []

    def decode(self, request: DecodeRequest) -> list[CandidateEvidence]:
        self.requests.append(request)
        return [
            CandidateEvidence(
                "spoken",
                SPOKEN,
                acoustic=0.9,
                mora=0.9,
                preservation=0.95,
                rank=1,
                hypothesis_count=2,
                avg_logprob=-0.05,
                source=self.name,
            ),
            CandidateEvidence(
                "fluent",
                FLUENT,
                acoustic=0.4,
                mora=0.4,
                preservation=0.3,
                rank=2,
                hypothesis_count=2,
                avg_logprob=-0.6,
                source=self.name,
            ),
        ]


def _engine_fixture() -> dict[str, object]:
    """Keyword arguments that make ``transcribe`` run on the fixture engine."""

    return {"adapter": _NBestFixture()}


def _warm_fixture() -> object:
    return semantic_asr.load_transcriber("cpu-ja-v1", adapter=_NBestFixture())


def _wav(path: Path, seconds: float) -> Path:
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(b"\x00\x00" * int(16_000 * seconds))
    return path


def test_top_level_exports_survive() -> None:
    for name in ("transcribe", "transcribe_segments", "load_transcriber"):
        assert callable(getattr(semantic_asr, name)), name


def test_transcribe_keeps_its_keyword_surface() -> None:
    parameters = inspect.signature(semantic_asr.transcribe).parameters
    assert list(parameters)[0] == "audio"
    for name in (
        "profile",
        "language",
        "hotwords",
        "initial_prompt",
        "catalog",
        "context_query",
        "on_progress",
        "transcriber",
    ):
        assert name in parameters, name
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY, name


def test_observed_transcript_is_the_engine_top_one_not_a_fluent_rewrite(tmp_path: Path) -> None:
    result = semantic_asr.transcribe(_wav(tmp_path / "clip.wav", 3.0), **_engine_fixture())
    assert result.observed_text == SPOKEN
    assert all(segment.observed != FLUENT for segment in result.segments)
    assert len(result.source_audio_sha256) == 64
    assert len(result.evidence_sha256) == 64


def test_segments_carry_time_text_status_and_optional_confidence(tmp_path: Path) -> None:
    result = semantic_asr.transcribe(_wav(tmp_path / "clip.wav", 3.0), **_engine_fixture())
    assert result.segments
    for segment in result.segments:
        assert 0 <= segment.start_ms < segment.end_ms <= result.duration_ms + 1
        assert isinstance(segment.observed, str) and isinstance(segment.normalized, str)
        assert segment.status in {"accepted", "provisional"}
        if segment.confidence is not None:
            assert 0.0 <= segment.confidence <= 1.0 and math.isfinite(segment.confidence)


def test_transcribe_segments_is_koemo_compatible(tmp_path: Path) -> None:
    audio = _wav(tmp_path / "clip.wav", 2.0)
    rows = semantic_asr.transcribe_segments(audio, transcriber=_warm_fixture())
    assert rows == [(0.0, 2.0, SPOKEN)]
    for start, end, text in rows:
        assert isinstance(start, float) and isinstance(end, float) and isinstance(text, str)
    parameters = inspect.signature(semantic_asr.transcribe_segments).parameters
    assert {"language", "on_progress", "normalized"} <= set(parameters)


def test_result_dict_is_json_with_stable_keys(tmp_path: Path) -> None:
    result = semantic_asr.transcribe(_wav(tmp_path / "clip.wav", 2.0), **_engine_fixture())
    payload = result.as_dict()
    assert {
        "sourceName",
        "sourceAudioSha256",
        "durationMs",
        "observedText",
        "normalizedText",
        "segments",
        "utterances",
        "evidenceSha256",
        "provenance",
    } <= set(payload)
    assert {"start_ms", "end_ms", "observed", "normalized", "status", "confidence"} <= set(
        payload["segments"][0]
    )
    json.dumps(payload, ensure_ascii=False, allow_nan=False)


def test_write_publishes_the_koemo_file_set_without_overwriting(tmp_path: Path) -> None:
    result = semantic_asr.transcribe(_wav(tmp_path / "meeting.wav", 2.0), **_engine_fixture())
    out = tmp_path / "out"
    written = result.write(out)
    names = {Path(path).name for path in written.values()}
    assert {
        "meeting.semantic-asr.json",
        "meeting.transcript.json",
        "meeting.observed.txt",
        "meeting.txt",
        "meeting.md",
        "meeting.srt",
        "meeting.vtt",
    } <= names
    assert (out / "meeting.observed.txt").read_text(encoding="utf-8").strip() == SPOKEN
    assert (out / "meeting.vtt").read_text(encoding="utf-8").startswith("WEBVTT")
    with pytest.raises(FileExistsError):
        result.write(out)
    assert result.write(out, overwrite=True)

"""Facade and calibration-scope regressions (ported from v0.2 ``test_integrity_adversarial``).

v0.2 decided confidence eligibility from the profile plus every pipeline knob
(fusion, evidence budget, teacher, ...). v1 has none of those knobs: a
:class:`~semantic_asr.confidence.PlattCalibration` is scoped to one engine
identity digest and one request-policy digest, and a calibration applies only
when both match. No model is instantiated here: the Whisper engine is built with
an injected loader that returns a placeholder.
"""

from __future__ import annotations

import wave
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from semantic_asr.api import (
    PROFILES,
    RuntimeProfile,
    TranscriptResult,
    load_transcriber,
    transcribe,
)
from semantic_asr.confidence import PlattCalibration
from semantic_asr.engines.base import EngineCapabilities, Hypothesis
from semantic_asr.engines.scripted import ScriptedEngine
from semantic_asr.engines.whisper import LoopGuard
from semantic_asr.profiles import runtime_profile
from semantic_asr.transcriber import Transcriber
from semantic_asr.vad import EnergyVAD

SCORED = EngineCapabilities(
    n_best=True, hotwords=True, score_kind="length-normalized-log-likelihood", languages=()
)


def _wav(path: Path, seconds: float) -> Path:
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(b"\x00\x00" * int(16_000 * seconds))
    return path


def _placeholder_model(*args: Any, **kwargs: Any) -> object:
    return object()


def _scored(text: str, rank: int, score: float) -> Hypothesis:
    return Hypothesis(
        text,
        rank,
        score=score,
        score_kind="length-normalized-log-likelihood",
        score_domain="fixture",
        details={"cumulativeLogLikelihood": score * 10},
    )


def _scored_engine() -> ScriptedEngine:
    """Two text classes with sequence log-likelihoods, so a class posterior exists."""

    return ScriptedEngine(
        [_scored("はい。", 1, -0.1), _scored("いいえ。", 2, -0.4)], capabilities=SCORED
    )


# --- facade integrity -----------------------------------------------------------------


def actual_result(tmp_path: Path) -> tuple[TranscriptResult, Path]:
    audio = _wav(tmp_path / "actual.wav", 2.0)
    profile = RuntimeProfile(name="test", description="fixture", window_ms=1000, overlap_ms=0)
    return transcribe(audio, profile=profile, engine=ScriptedEngine(["はい。"])), audio


@pytest.mark.parametrize(
    "change",
    [
        {"status": "invented"},
        {"index": 99},
        {"observed": "改変"},
        {"normalized": "改変"},
        {"start_ms": 1},
        {"end_ms": 999},
        {"confidence": 0.99},
    ],
)
def test_facade_cannot_relabel_verified_segment_state(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    result, _ = actual_result(tmp_path)
    result.verify()
    changed = replace(result.segments[0], **change)
    with pytest.raises(ValueError, match="facade segment"):
        replace(result, segments=(changed, *result.segments[1:])).verify()


def test_facade_source_name_must_match_longform(tmp_path: Path) -> None:
    result, _ = actual_result(tmp_path)
    with pytest.raises(ValueError, match="source_name"):
        replace(result, source_name="another.wav").verify()


# --- calibration scope ----------------------------------------------------------------


def measured_runtime(**engine_options: Any) -> Transcriber:
    """The cpu-ja-v1 configuration; the model loader is a placeholder, nothing decodes."""

    return load_transcriber("cpu-ja-v1", model_loader=_placeholder_model, **engine_options)


def scope_of(transcriber: Transcriber, **policy: Any) -> dict[str, str]:
    """The (engine digest, scope digest) a transcription with ``policy`` would run under."""

    return {
        "engine_digest": transcriber.engine.identity.digest,
        "scope_digest": transcriber.calibration_scope_digest(
            transcriber.policy(**{"language": "ja", **policy})
        ),
    }


def measured_calibration(transcriber: Transcriber) -> PlattCalibration:
    return PlattCalibration(1.0, 0.0, fitted_on="fixture", samples=2, **scope_of(transcriber))


def test_default_configuration_is_eligible_but_not_a_new_accuracy_measurement() -> None:
    transcriber = measured_runtime()
    calibration = measured_calibration(transcriber)
    assert calibration.eligible(**scope_of(transcriber))
    # The same configuration loaded again is the same scope.
    assert calibration.eligible(**scope_of(measured_runtime()))
    # No profile carries a measured calibration of its own.
    assert transcriber.calibration is None
    assert transcriber.settings()["calibration"] is None


@pytest.mark.parametrize(
    "name,value",
    [
        ("length_penalty", 0.7),
        ("repetition_penalty", 1.2),
        ("no_repeat_ngram_size", 3),
        ("timestamps", False),
        ("cpu_threads", 2),
        ("patience", 1.4),
        ("compute_type", "float32"),
        ("loop_guard", LoopGuard(fallback_samples=4)),
        ("loop_guard", LoopGuard(compression_ratio_threshold=3.0)),
        ("loop_guard", LoopGuard(enabled=False)),
    ],
)
def test_modified_decoder_cannot_inherit_measured_confidence(name: str, value: Any) -> None:
    calibration = measured_calibration(measured_runtime())
    modified = measured_runtime(**{name: value})
    assert not calibration.eligible(**scope_of(modified))


@pytest.mark.parametrize(
    "name,value",
    [
        ("beam_size", 12),
        ("hypotheses", 3),
        ("verbatim", False),
    ],
)
def test_modified_decoding_policy_cannot_inherit_measured_confidence(name: str, value: Any) -> None:
    transcriber = measured_runtime()
    calibration = measured_calibration(transcriber)
    setattr(transcriber, name, value)
    assert not calibration.eligible(**scope_of(transcriber))


@pytest.mark.parametrize(
    "policy",
    [
        {"language": "en"},
        {"language": None},
        {"initial_prompt": "会議の議事録"},
        {"hotwords": ("森脇",)},
        {"context": "社内会議"},
    ],
)
def test_modified_request_cannot_inherit_measured_confidence(policy: dict[str, Any]) -> None:
    transcriber = measured_runtime()
    calibration = measured_calibration(transcriber)
    assert not calibration.eligible(**scope_of(transcriber, **policy))


def test_registry_replacement_cannot_redefine_which_configuration_was_calibrated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = runtime_profile("cpu-ja-v1")
    calibration = measured_calibration(measured_runtime())
    replacement = replace(original, beam_size=12, hypotheses=12, patience=1.4)
    monkeypatch.setitem(PROFILES, "cpu-ja-v1", replacement)
    swapped = measured_runtime()
    assert swapped.profile == replacement and swapped.profile.digest != original.digest
    assert not calibration.eligible(**scope_of(swapped))


def test_calibration_applies_end_to_end_only_in_its_exact_scope(tmp_path: Path) -> None:
    audio = _wav(tmp_path / "clip.wav", 1.0)
    engine = _scored_engine()
    calibration = measured_calibration(load_transcriber(engine=engine))

    applied = transcribe(
        audio, transcriber=load_transcriber(engine=engine, calibration=calibration)
    )
    assert applied.provenance["calibrationApplied"] is True
    assert all(0.0 < segment.confidence < 1.0 for segment in applied.segments)
    assert {s.diagnostics["confidenceStatus"] for s in applied.segments} == {"calibrated"}

    # A changed request (hotwords) is a different policy digest.
    prompted = transcribe(
        audio,
        transcriber=load_transcriber(engine=engine, calibration=calibration),
        hotwords=["森脇"],
    )
    # A changed engine setting is a different engine digest.
    retuned = _scored_engine()
    retuned.identity = replace(retuned.identity, settings={"lengthPenalty": 0.7})
    changed_engine = transcribe(
        audio, transcriber=load_transcriber(engine=retuned, calibration=calibration)
    )
    for result in (prompted, changed_engine):
        assert result.provenance["calibrationApplied"] is False
        assert result.diagnostics["calibrationApplied"] is False
        assert [segment.confidence for segment in result.segments] == [None]
        assert {s.diagnostics["confidenceStatus"] for s in result.segments} == {"uncalibrated"}


@pytest.mark.parametrize(
    "name,value",
    [
        ("window_ms", 20_000),
        ("overlap_ms", 2_000),
        ("vad", "toggle"),
    ],
)
def test_modified_segmentation_cannot_inherit_measured_confidence(name: str, value: Any) -> None:
    """Window length, overlap and VAD decide which audio each window holds."""

    transcriber = measured_runtime()
    calibration = measured_calibration(transcriber)
    if value == "toggle":
        value = EnergyVAD() if transcriber.vad is None else None
    setattr(transcriber, name, value)
    assert not calibration.eligible(**scope_of(transcriber))


def test_matching_scope_without_a_path_likelihood_is_not_applied(tmp_path: Path) -> None:
    """A scored engine without a sequence log-likelihood has no posterior to calibrate."""

    audio = _wav(tmp_path / "clip.wav", 1.0)
    engine = ScriptedEngine(
        [
            Hypothesis(
                "はい。",
                1,
                score=-0.1,
                score_kind="length-normalized-log-likelihood",
                score_domain="fixture",
            )
        ],
        capabilities=SCORED,
    )
    calibration = measured_calibration(load_transcriber(engine=engine))
    result = transcribe(audio, transcriber=load_transcriber(engine=engine, calibration=calibration))
    assert result.diagnostics["calibrationScopeMatched"] is True
    assert result.diagnostics["calibrationApplied"] is False
    assert result.provenance["calibrationApplied"] is False
    assert [segment.confidence for segment in result.segments] == [None]
    result.verify()


def test_confidence_and_calibration_flag_are_bound_to_the_evidence(tmp_path: Path) -> None:
    audio = _wav(tmp_path / "clip.wav", 1.0)
    engine = _scored_engine()
    calibration = measured_calibration(load_transcriber(engine=engine))
    result = transcribe(audio, transcriber=load_transcriber(engine=engine, calibration=calibration))
    result.verify()
    longform = result.longform
    segment = longform.segments[0]

    def with_diagnostics(**changes: Any) -> Any:
        changed = replace(segment, diagnostics={**segment.diagnostics, **changes})
        return replace(longform, segments=(changed, *longform.segments[1:]))

    with pytest.raises(ValueError, match="hash"):
        with_diagnostics(confidence=0.999).verify()
    with pytest.raises(ValueError, match="probability"):
        with_diagnostics(confidence=1.5).verify()
    with pytest.raises(ValueError, match="calibrated"):
        with_diagnostics(confidenceStatus="uncalibrated").verify()
    with pytest.raises(ValueError, match="calibrationApplied"):
        with_diagnostics(confidence=None, confidenceStatus="uncalibrated").verify()
    with pytest.raises(ValueError, match="calibrationApplied"):
        replace(
            longform, diagnostics={**longform.diagnostics, "calibrationApplied": False}
        ).verify()
    with pytest.raises(ValueError, match="calibrationApplied"):
        replace(result, provenance={**result.provenance, "calibrationApplied": False}).verify()
    settings = {**longform.diagnostics["settings"], "calibration": None}
    with pytest.raises(ValueError, match="hash"):
        replace(longform, diagnostics={**longform.diagnostics, "settings": settings}).verify()

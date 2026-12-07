"""Koemo bridge evidence and result shape.

The meeting-evidence test is ported from v0.2
``test_v02_research_stack::test_koemo_bridge_keeps_live_observed_and_normalized_separate``.
The result-shape tests pin :meth:`KoemoTranscriber.bridge_result` to the product
API shape in ``docs/KOEMO_CORE_CONTRACT.md`` (plan section 3.10): exactly the keys
of its JSON example, ``selectedPosterior`` and ``selectedPosteriorKind`` only when
a matching calibration applied.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import semantic_asr
from semantic_asr.confidence import PlattCalibration, policy_digest
from semantic_asr.engines.base import EngineCapabilities, Hypothesis
from semantic_asr.engines.scripted import ScriptedEngine
from semantic_asr.koemo_bridge import (
    KoemoMeetingEvidence,
    KoemoTranscriber,
    channel_span_from_samples,
    live_event,
    normalized_event,
    observed_event,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_KEYS = frozenset(
    {
        "observedText",
        "normalizedText",
        "decision",
        "observedEvidenceSha256",
        "selectedPosterior",
        "selectedPosteriorKind",
        "segments",
        "diagnostics",
        "engine",
        "engineRevision",
        "asrEngine",
    }
)
CALIBRATED_ONLY = frozenset({"selectedPosterior", "selectedPosteriorKind"})
SCORED = EngineCapabilities(
    n_best=True, score_kind="length-normalized-log-likelihood", languages=()
)


def test_koemo_bridge_keeps_live_observed_and_normalized_separate() -> None:
    span = channel_span_from_samples(
        span_id="span-1",
        channel="microphone",
        start_ms=0,
        sample_rate=16_000,
        sample_count=32_000,
        audio_sha256="a" * 64,
        source_recording_sha256="b" * 64,
    )
    live = live_event(span_id=span.span_id, text="速報", backend="winrt")
    observed = observed_event(
        span_id=span.span_id,
        text="えっと東京へ",
        evidence_digest="evidence-1",
        backend="semantic-asr",
    )
    normalized = normalized_event(
        span_id=span.span_id,
        text="東京へ",
        observed_evidence_digest="evidence-1",
        normalizer="readability",
    )
    meeting = KoemoMeetingEvidence(
        meeting_id="meeting-1",
        spans=(span,),
        events=(live, observed, normalized),
        semantic_asr_revision="test",
        configuration_digest="config",
    )
    assert meeting.authoritative_events() == (observed,)
    assert meeting.normalized_events() == (normalized,)
    assert len(meeting.digest) == 64


def _wav(path: Path, seconds: float) -> Path:
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(b"\x00\x00" * int(16_000 * seconds))
    return path


def _hyp(text: str, rank: int, score: float) -> Hypothesis:
    return Hypothesis(
        text,
        rank,
        score=score,
        score_kind="length-normalized-log-likelihood",
        score_domain="fixture",
        details={"cumulativeLogLikelihood": score * 10},
    )


def _engine() -> ScriptedEngine:
    return ScriptedEngine(
        [_hyp("えーと、東京へ。", 1, -0.1), _hyp("えーと、京都へ。", 2, -0.3)],
        capabilities=SCORED,
    )


def _payloads(tmp_path: Path) -> tuple[dict, dict]:
    """Bridge payloads without and with a calibration in the exact engine/policy scope."""

    audio = _wav(tmp_path / "meeting.wav", 2.0)
    engine = _engine()
    uncalibrated = KoemoTranscriber.bridge_result(KoemoTranscriber(engine=engine).transcribe(audio))
    scope = semantic_asr.load_transcriber(engine=engine).policy(language="ja").identity()
    calibration = PlattCalibration(
        1.0, 0.0, engine_digest=engine.identity.digest, policy_digest=policy_digest(scope)
    )
    calibrated = KoemoTranscriber.bridge_result(
        KoemoTranscriber(engine=engine, calibration=calibration).transcribe(audio)
    )
    return uncalibrated, calibrated


def _documented_keys() -> set[str]:
    """The keys of the JSON shape in the contract document's Product API section."""

    text = (ROOT / "docs" / "KOEMO_CORE_CONTRACT.md").read_text(encoding="utf-8")
    section = text.split("## Product API shape", 1)[1].split("\n## ", 1)[0]
    block = section.split("```json", 1)[1].split("```", 1)[0]
    return set(json.loads(block))


def test_contract_document_lists_the_bridge_keys() -> None:
    assert _documented_keys() == CONTRACT_KEYS


def test_bridge_result_carries_the_contract_and_a_posterior_only_when_calibrated(
    tmp_path: Path,
) -> None:
    uncalibrated, calibrated = _payloads(tmp_path)

    assert set(uncalibrated) >= CONTRACT_KEYS - CALIBRATED_ONLY
    assert "selectedPosterior" not in uncalibrated  # uncalibrated: never a probability
    assert [s["confidence"] for s in uncalibrated["segments"]] == [None]
    assert set(calibrated) >= CONTRACT_KEYS
    assert 0.0 < calibrated["selectedPosterior"] < 1.0
    assert calibrated["selectedPosterior"] == min(s["confidence"] for s in calibrated["segments"])
    assert calibrated["selectedPosteriorKind"] == "calibrated-minimum-over-windows"

    for payload in (uncalibrated, calibrated):
        assert payload["observedText"] == "えーと、東京へ。"
        assert isinstance(payload["normalizedText"], str)
        assert payload["decision"] in {"accepted", "provisional"}
        assert len(payload["observedEvidenceSha256"]) == 64
        assert payload["engine"] == "semantic-asr"
        assert payload["engineRevision"] == semantic_asr.__version__
        assert isinstance(payload["segments"], list) and payload["segments"]
        assert set(payload["diagnostics"]) >= {"provisionalWindowCount", "engineDigest", "timing"}
        assert (payload["asrEngine"]["engine"], payload["asrEngine"]["model"]) == (
            "scripted",
            "scripted",
        )
        json.dumps(payload, ensure_ascii=False, allow_nan=False)


def test_bridge_result_has_exactly_the_contract_keys(tmp_path: Path) -> None:
    uncalibrated, calibrated = _payloads(tmp_path)
    # Keys missing from, or not documented in, the contract, for both payloads at once.
    mismatched = {
        "uncalibrated": sorted(set(uncalibrated) ^ (CONTRACT_KEYS - CALIBRATED_ONLY)),
        "calibrated": sorted(set(calibrated) ^ CONTRACT_KEYS),
    }
    assert mismatched == {"uncalibrated": [], "calibrated": []}

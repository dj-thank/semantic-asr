"""The v1 core must observe what the v0.2 default path observed on the same N-best.

v0.2's measured default (``cpu-ja-v1``) selected the engine's best path; v1 makes
that the rule. These fixtures replay identical hypothesis lists through both
pipelines. This file is removed together with the v0.2 code once v1 is the
only path.
"""

from __future__ import annotations

import wave
from pathlib import Path

import pytest

from semantic_asr.adapters import DecodeRequest
from semantic_asr.api import load_transcriber
from semantic_asr.contracts import CandidateEvidence
from semantic_asr.engines.base import EngineCapabilities, Hypothesis
from semantic_asr.engines.scripted import ScriptedEngine
from semantic_asr.transcriber import Transcriber

CASES = {
    "spoken-particle": [
        ("昨日学校を行きました", -0.05),
        ("昨日学校に行きました", -0.6),
    ],
    "filler-kept": [
        ("えーと明日は三時からです。", -0.08),
        ("明日は三時からです。", -0.3),
        ("えーと明日は3時からです。", -0.5),
    ],
    "punctuation-variants": [
        ("はい、そうです。", -0.1),
        ("はいそうです", -0.2),
        ("はい。そうです。", -0.25),
    ],
}


class _OldAdapter:
    name = "parity-fixture"
    model_name = "fixture"
    device = "cpu"
    compute_type = "int8"
    allow_legacy_cache_identity = True

    def __init__(self, rows: list[tuple[str, float]]) -> None:
        self.rows = rows

    def decode(self, request: DecodeRequest) -> list[CandidateEvidence]:
        return [
            CandidateEvidence(
                f"c{rank}",
                text,
                acoustic=score,
                rank=rank,
                hypothesis_count=len(self.rows),
                sequence_score=score,
                avg_logprob=score,
                source=self.name,
                metadata={"scoreDomain": "parity", "scoreKind": "avg-logprob"},
            )
            for rank, (text, score) in enumerate(self.rows, 1)
        ]


def _engine(rows: list[tuple[str, float]]) -> ScriptedEngine:
    return ScriptedEngine(
        [
            Hypothesis(
                text,
                rank,
                score=score,
                score_kind="length-normalized-log-likelihood",
                score_domain="parity",
                details={"cumulativeLogLikelihood": score * 10},
            )
            for rank, (text, score) in enumerate(rows, 1)
        ],
        capabilities=EngineCapabilities(
            n_best=True, score_kind="length-normalized-log-likelihood", languages=()
        ),
    )


def _wav(path: Path, seconds: float) -> Path:
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(b"\x00\x00" * int(16_000 * seconds))
    return path


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("seconds", [3.0, 45.0])
def test_v1_observes_what_v02_observed(case: str, seconds: float, tmp_path: Path) -> None:
    audio = _wav(tmp_path / "clip.wav", seconds)
    rows = CASES[case]
    old = load_transcriber("cpu-ja-v1", adapter=_OldAdapter(rows)).transcribe(audio)
    new = Transcriber(_engine(rows)).transcribe(audio)
    assert [segment.observed.text for segment in new.segments] == [
        segment.observed.text for segment in old.segments
    ]
    assert [(s.window.start_ms, s.window.end_ms) for s in new.segments] == [
        (s.window.start_ms, s.window.end_ms) for s in old.segments
    ]
    assert new.observed_text == old.observed_text
    assert new.source_audio_sha256 == old.source_audio_sha256

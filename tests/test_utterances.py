"""Timed utterances and Koemo rows (ported from v0.2 ``test_utterances``).

In v1 an engine reports utterance spans on :class:`Hypothesis.spans` as
:class:`TimedSpan` rows relative to the start of their window; the facade turns
them into absolute utterances. The v0.2 Whisper timestamp-group parser test is
covered by ``test_engine_whisper.py::test_utterance_spans_are_window_relative_and_leave_open_ends``.
"""

from __future__ import annotations

import wave
from pathlib import Path

from semantic_asr.api import (
    RuntimeProfile,
    Utterance,
    load_transcriber,
    transcribe,
    transcribe_segments,
    utterances_from_segments,
)
from semantic_asr.engines.base import (
    AudioWindow,
    EngineCapabilities,
    Hypothesis,
    TimedSpan,
    TranscriptionPolicy,
)
from semantic_asr.engines.scripted import ScriptedEngine

SPANNED = EngineCapabilities(
    n_best=True,
    timestamps=True,
    score_kind="length-normalized-log-likelihood",
    languages=(),
)


def _wav(path: Path, seconds: float) -> Path:
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(b"\x00\x00" * int(16_000 * seconds))
    return path


def _hyp(text: str, *spans: TimedSpan) -> Hypothesis:
    return Hypothesis(
        text,
        1,
        score=-0.05,
        score_kind="length-normalized-log-likelihood",
        score_domain="fixture",
        spans=spans,
    )


def span_engine() -> ScriptedEngine:
    return ScriptedEngine(
        [
            _hyp(
                "はいそうです いいえ",
                TimedSpan(0, 1000, "はいそうです"),
                TimedSpan(1000, 1600, "いいえ"),
            )
        ],
        capabilities=SPANNED,
        name="span-fake",
    )


def test_facade_exposes_absolute_utterances_and_koemo_rows(tmp_path: Path) -> None:
    audio = _wav(tmp_path / "clip.wav", 2.0)
    result = transcribe(audio, engine=span_engine())
    assert [u.text for u in result.utterances] == ["はいそうです", "いいえ"]
    assert (result.utterances[0].start_ms, result.utterances[0].end_ms) == (0, 1000)
    assert result.utterances[1].segment_index == 1
    outputs = result.write(tmp_path / "out")
    assert "utterances_srt" in outputs and "transcript_json" in outputs
    assert "はいそうです" in (tmp_path / "out" / "clip.utterances.srt").read_text("utf-8")


def test_window_relative_spans_become_absolute_utterances(tmp_path: Path) -> None:
    def script(window: AudioWindow, policy: TranscriptionPolicy) -> list[Hypothesis]:
        if window.index == 0:
            return [_hyp("はい", TimedSpan(200, 800, "はい"))]
        return [_hyp("そうです", TimedSpan(100, 700, "そうです"))]

    audio = _wav(tmp_path / "clip.wav", 2.0)
    profile = RuntimeProfile(name="test", description="fixture", window_ms=1000, overlap_ms=0)
    result = transcribe(audio, profile=profile, engine=ScriptedEngine(script, capabilities=SPANNED))
    assert [(u.segment_index, u.start_ms, u.end_ms, u.text) for u in result.utterances] == [
        (1, 200, 800, "はい"),
        (2, 1100, 1700, "そうです"),
    ]
    result.verify()


def test_transcribe_segments_prefers_utterances(tmp_path: Path) -> None:
    audio = _wav(tmp_path / "clip.wav", 2.0)
    warm = load_transcriber("cpu-ja-v1", engine=span_engine())
    rows = transcribe_segments(audio, transcriber=warm)
    assert rows == [(0.0, 1.0, "はいそうです"), (1.0, 1.6, "いいえ")]


def test_overlap_rows_complete_truncated_utterances(tmp_path: Path) -> None:
    truncated = "コートのすぐ隣にありおよそ"
    complete = "コートのすぐ隣にありおよそ15種類の最新器具がそろっている"

    def script(window: AudioWindow, policy: TranscriptionPolicy) -> list[Hypothesis]:
        if window.index == 0:
            # The first window ends mid-utterance.
            return [_hyp(truncated, TimedSpan(23_000, 28_000, truncated))]
        # The overlapping second window hears the whole utterance (spans are
        # relative to its start at 26.8 s).
        return [
            _hyp(
                complete + "次の発話",
                TimedSpan(200, 6_000, complete),
                TimedSpan(6_000, 9_000, "次の発話"),
            )
        ]

    # The default 28 s windows with 1.2 s overlap: [0, 28 s) and [26.8 s, 54.8 s).
    audio = _wav(tmp_path / "long.wav", 54.8)
    result = transcribe(audio, engine=ScriptedEngine(script, capabilities=SPANNED))
    assert [(s.start_ms, s.end_ms) for s in result.segments] == [(0, 28_000), (26_800, 54_800)]

    rows = utterances_from_segments(result.longform, result.segments)
    assert rows == result.utterances
    assert [row.text for row in rows] == [complete, "次の発話"]
    assert rows[0].start_ms == 23_000 and rows[0].end_ms == 32_800
    assert isinstance(rows[0], Utterance)
    result.verify()

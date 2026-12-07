"""Output publication and long-form evidence regressions on real v1 orchestration.

Ported from v0.2 ``test_runtime_reliability`` (and ``test_longform``'s source-path
redaction). Every result here comes from :func:`semantic_asr.transcribe` or
:class:`semantic_asr.transcriber.Transcriber` running a scripted engine, never
from hand-built evidence payloads.
"""

from __future__ import annotations

import json
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

import semantic_asr.outputs as outputs
from semantic_asr.api import RuntimeProfile, TranscriptResult, transcribe
from semantic_asr.engines.base import EngineCapabilities, Hypothesis
from semantic_asr.engines.scripted import ScriptedEngine
from semantic_asr.outputs import atomic_write, write_outputs
from semantic_asr.transcriber import EVIDENCE_SCHEMA, Transcriber

SPOKEN = "昨日学校を行きました。"
FLUENT = "昨日学校に行きました。"
SCORED = EngineCapabilities(
    n_best=True, score_kind="length-normalized-log-likelihood", languages=()
)


def _wav(path: Path, seconds: float) -> Path:
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(b"\x00\x00" * int(16_000 * seconds))
    return path


def _engine() -> ScriptedEngine:
    """Scored N-best whose top-1 keeps the spoken (non-standard) particle."""

    return ScriptedEngine(
        [
            Hypothesis(
                SPOKEN,
                1,
                score=-0.1,
                score_kind="length-normalized-log-likelihood",
                score_domain="fixture",
            ),
            Hypothesis(
                FLUENT,
                2,
                score=-0.12,
                score_kind="length-normalized-log-likelihood",
                score_domain="fixture",
            ),
        ],
        capabilities=SCORED,
    )


def actual_result(tmp_path: Path) -> tuple[TranscriptResult, Path]:
    """Two seconds of audio decoded in two real, non-overlapping one-second windows."""

    audio = _wav(tmp_path / "actual.wav", 2.0)
    profile = RuntimeProfile(name="test", description="fixture", window_ms=1000, overlap_ms=0)
    return transcribe(audio, profile=profile, engine=_engine()), audio


def test_real_nonoverlapping_windows_preserve_deliberate_repetition(tmp_path: Path) -> None:
    result, _ = actual_result(tmp_path)
    assert len(result.segments) == 2
    assert [(s.start_ms, s.end_ms) for s in result.segments] == [(0, 1000), (1000, 2000)]
    assert result.observed_text == SPOKEN + SPOKEN
    result.longform.verify()
    result.verify()
    assert result.longform.evidence_schema == "semantic-asr-longform-evidence-v3"
    assert EVIDENCE_SCHEMA == "semantic-asr-longform-evidence-v3"


@pytest.mark.parametrize(
    "field,value", [("observed_text", "改変"), ("normalized_text", "改変"), ("duration_ms", 3000)]
)
def test_evidence_root_binds_both_text_channels_and_time(
    tmp_path: Path, field: str, value: object
) -> None:
    result, _ = actual_result(tmp_path)
    tampered = replace(result.longform, **{field: value})
    with pytest.raises(ValueError):
        tampered.verify()


def test_export_rejects_tampered_facade_before_creating_files(tmp_path: Path) -> None:
    result, _ = actual_result(tmp_path)
    with pytest.raises(ValueError, match="facade"):
        replace(result, observed_text="創作した文章").write(tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_empty_formats_means_no_outputs(tmp_path: Path) -> None:
    result, _ = actual_result(tmp_path)
    assert result.write(tmp_path / "empty", formats=set()) == {}
    assert not (tmp_path / "empty").exists()


def test_all_destinations_are_preflighted_including_facade_json(tmp_path: Path) -> None:
    result, _ = actual_result(tmp_path)
    root = tmp_path / "out"
    root.mkdir()
    existing = root / "actual.transcript.json"
    existing.write_text("old content")
    with pytest.raises(FileExistsError):
        result.write(root)
    assert list(root.iterdir()) == [existing]
    assert existing.read_text() == "old content"


def test_json_failure_cannot_leave_half_an_export(tmp_path: Path) -> None:
    result, _ = actual_result(tmp_path)
    result.provenance["nonFinite"] = float("nan")
    with pytest.raises(ValueError):
        result.write(tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_concurrent_exclusive_writers_never_clobber_each_other(tmp_path: Path) -> None:
    target = tmp_path / "exclusive.txt"

    def write(index: int) -> int | None:
        try:
            atomic_write(target, str(index) * 10000)
            return index
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(write, range(16)))
    winners = [index for index in results if index is not None]
    assert len(winners) == 1
    assert target.read_text() == str(winners[0]) * 10000
    assert list(tmp_path.iterdir()) == [target]


def test_failed_atomic_publication_cleans_its_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object) -> None:
        raise OSError("injected link failure")

    monkeypatch.setattr(outputs.os, "link", fail)
    with pytest.raises(OSError, match="injected"):
        atomic_write(tmp_path / "failed.txt", "new content")
    assert list(tmp_path.iterdir()) == []


def test_outputs_redact_absolute_source_path(tmp_path: Path) -> None:
    root = tmp_path / "private-directory"
    root.mkdir()
    audio = _wav(root / "fixture.wav", 1.0)
    absolute = {
        str(tmp_path),
        str(tmp_path.resolve()),
        str(root),
        str(root.resolve()),
        str(audio),
        str(audio.resolve()),
    }

    longform = Transcriber(_engine()).transcribe(audio, duration_ms=1_000)
    written = write_outputs(longform, tmp_path / "out")
    payload_text = Path(written["json"]).read_text(encoding="utf-8")
    payload = json.loads(payload_text)
    assert payload["sourceName"] == "fixture.wav"
    assert payload["contract"]["observedImmutable"] is True
    assert payload["contract"]["sourcePathExported"] is False
    assert Path(written["srt"]).read_text(encoding="utf-8").startswith("1\n")
    assert Path(written["vtt"]).read_text(encoding="utf-8").startswith("WEBVTT")

    facade = transcribe(audio, engine=_engine())
    facade_written = facade.write(tmp_path / "facade")
    facade_payload = json.loads(Path(facade_written["transcript_json"]).read_text(encoding="utf-8"))
    assert facade_payload["sourceName"] == "fixture.wav"
    assert json.loads(Path(facade_written["json"]).read_text("utf-8"))["sourceName"] == (
        "fixture.wav"
    )

    standard = {"json", "observed", "normalized", "md", "srt", "vtt"}
    assert set(written) == standard
    assert set(facade_written) == standard | {"utterances_srt", "transcript_json"}
    files = [*written.values(), *facade_written.values()]
    for name in files:
        text = Path(name).read_text(encoding="utf-8")
        for path in absolute:
            assert path not in text, (name, path)
        assert "private-directory" not in text, name

"""v1 entry points beyond the pinned contract: facade rules, Koemo transcriber, CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import pytest

import semantic_asr
from semantic_asr import api, cli
from semantic_asr.confidence import PlattCalibration, policy_digest
from semantic_asr.engines.base import EngineCapabilities, Hypothesis, TimedSpan
from semantic_asr.engines.scripted import ScriptedEngine
from semantic_asr.koemo_bridge import KoemoTranscriber

SCORED = EngineCapabilities(
    n_best=True,
    timestamps=True,
    hotwords=True,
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


def _hyp(text: str, rank: int, score: float, spans: tuple[TimedSpan, ...] = ()) -> Hypothesis:
    return Hypothesis(
        text,
        rank,
        score=score,
        score_kind="length-normalized-log-likelihood",
        score_domain="fixture",
        spans=spans,
        details={"cumulativeLogLikelihood": score * 10},
    )


def _engine(*rows: Hypothesis) -> ScriptedEngine:
    return ScriptedEngine(list(rows), capabilities=SCORED)


def test_package_import_is_lazy() -> None:
    code = (
        "import sys, semantic_asr\n"
        "print(sorted(m for m in sys.modules if m.startswith('semantic_asr')))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "['semantic_asr']"
    assert set(semantic_asr.__all__) == {"__version__", *semantic_asr._EXPORTS}
    with pytest.raises(AttributeError):
        semantic_asr.cascade  # noqa: B018 - archived v0.2 name


def test_cli_help_loads_only_the_cli() -> None:
    code = (
        "import sys\n"
        "from semantic_asr.cli import build_parser\n"
        "try:\n    build_parser().parse_args(['run', '--help'])\n"
        "except SystemExit:\n    pass\n"
        "print(sorted(m for m in sys.modules if m.startswith('semantic_asr')), file=sys.stderr)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stderr.strip().splitlines()[-1] == "['semantic_asr', 'semantic_asr.cli']"


def test_utterances_follow_spans_that_reconstruct_the_observation(tmp_path: Path) -> None:
    spans = (TimedSpan(0, 900, "はい、"), TimedSpan(1_000, 2_400, "そうです。"))
    result = semantic_asr.transcribe(
        _wav(tmp_path / "clip.wav", 3.0), engine=_engine(_hyp("はい、そうです。", 1, -0.1, spans))
    )
    assert [(u.start_ms, u.end_ms, u.text) for u in result.utterances] == [
        (0, 900, "はい、"),
        (1_000, 2_400, "そうです。"),
    ]
    rows = semantic_asr.transcribe_segments(
        _wav(tmp_path / "clip2.wav", 3.0),
        transcriber=semantic_asr.load_transcriber(
            engine=_engine(_hyp("はい、そうです。", 1, -0.1, spans))
        ),
    )
    assert rows == [(0.0, 0.9, "はい、"), (1.0, 2.4, "そうです。")]


def test_spans_that_do_not_reconstruct_fall_back_to_the_window(tmp_path: Path) -> None:
    spans = (TimedSpan(0, 900, "はい"),)  # aligner dropped words
    result = semantic_asr.transcribe(
        _wav(tmp_path / "clip.wav", 3.0), engine=_engine(_hyp("はい、そうです。", 1, -0.1, spans))
    )
    assert [(u.start_ms, u.end_ms, u.text) for u in result.utterances] == [
        (0, 3_000, "はい、そうです。")
    ]


def test_facade_refuses_v02_arguments_and_mismatched_profiles(tmp_path: Path) -> None:
    audio = _wav(tmp_path / "clip.wav", 1.0)

    class OldAdapter:
        def decode(self, request):  # pragma: no cover - never called
            return []

    with pytest.raises(TypeError, match="v0.2 adapter"):
        semantic_asr.transcribe(audio, adapter=OldAdapter())
    with pytest.raises(ValueError, match="phone_observer"):
        semantic_asr.transcribe(audio, engine=_engine(_hyp("あ", 1, -0.1)), phone_observer=object())
    warm = semantic_asr.load_transcriber("cpu-ja-v1", engine=_engine(_hyp("あ", 1, -0.1)))
    with pytest.raises(ValueError, match="bound to profile"):
        semantic_asr.transcribe(audio, profile="gpu-ja-v1", transcriber=warm)
    with pytest.raises(ValueError, match="not with transcriber"):
        semantic_asr.transcribe(audio, transcriber=warm, engine=_engine(_hyp("あ", 1, -0.1)))


def test_hotwords_reach_the_engine_and_only_their_digest_is_recorded(tmp_path: Path) -> None:
    engine = _engine(_hyp("森脇です", 1, -0.1))
    result = semantic_asr.transcribe(
        _wav(tmp_path / "clip.wav", 1.0), engine=engine, hotwords=["森脇", "森脇", " "]
    )
    assert engine.calls[0][1].hotwords == ("森脇",)
    provenance = result.provenance
    assert provenance["effectiveHotwordCount"] == 1
    assert len(provenance["effectiveHotwordsSha256"]) == 64
    assert "森脇" not in json.dumps(provenance, ensure_ascii=False)
    assert provenance["profile"] == "cpu-ja-v1"
    assert provenance["engine"]["engine"] == "scripted"


def test_engine_that_cannot_take_hotwords_is_refused(tmp_path: Path) -> None:
    plain = ScriptedEngine(["はい"], capabilities=EngineCapabilities(languages=()))
    with pytest.raises(ValueError):
        semantic_asr.transcribe(_wav(tmp_path / "clip.wav", 1.0), engine=plain, hotwords=["森脇"])


def test_progress_reports_windows(tmp_path: Path) -> None:
    messages: list[str] = []
    semantic_asr.transcribe(
        _wav(tmp_path / "clip.wav", 45.0),
        engine=_engine(_hyp("はい", 1, -0.1)),
        on_progress=messages.append,
    )
    assert messages[-3:] == ["window 1/2", "window 2/2", "done"]
    assert "transcribing" in messages


def test_koemo_transcriber_is_warm_releasable_and_bridges(tmp_path: Path) -> None:
    engine = _engine(_hyp("はい、そうです。", 1, -0.1), _hyp("はいそうです", 2, -0.3))
    koemo = KoemoTranscriber(engine=engine)
    assert not koemo.loaded
    audio = _wav(tmp_path / "clip.wav", 2.0)
    assert koemo.transcribe_segments(audio, language="ja", on_progress=None) == [
        (0.0, 2.0, "はい、そうです。")
    ]
    assert koemo.loaded
    first = koemo.load()
    koemo.transcribe_segments(audio)
    assert koemo.load() is first
    koemo.release()
    assert not koemo.loaded

    payload = KoemoTranscriber.bridge_result(koemo.transcribe(audio))
    assert payload["decision"] == "accepted"
    assert payload["engine"] == "semantic-asr"
    assert len(payload["observedEvidenceSha256"]) == 64
    assert "selectedPosterior" not in payload  # uncalibrated: never a probability

    transcriber = semantic_asr.load_transcriber(engine=engine)
    calibration = PlattCalibration(
        1.0,
        0.0,
        engine_digest=engine.identity.digest,
        policy_digest=policy_digest(transcriber.policy(language="ja").identity()),
    )
    calibrated = KoemoTranscriber(engine=engine, calibration=calibration)
    payload = KoemoTranscriber.bridge_result(calibrated.transcribe(audio))
    assert 0.0 < payload["selectedPosterior"] < 1.0
    assert payload["selectedPosteriorKind"] == "calibrated-minimum-over-windows"


def test_cli_demo_engines_and_eval_report(tmp_path: Path, capsys) -> None:
    out = tmp_path / "demo.json"
    assert cli.main(["demo", "--output", str(out)]) == 0
    demo = json.loads(out.read_text(encoding="utf-8"))
    assert demo["observedText"] == "えーと、明日は三時からです。"
    assert demo["segments"][0]["classPosterior"]["kind"] == "uncalibrated-class-posterior"

    assert cli.main(["engines", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert {row["engine"] for row in listing["engines"]} >= {"whisper", "haas", "llmjp-speech"}
    assert {row["name"] for row in listing["profiles"]} >= {"cpu-ja-v1", "haas-ja-gpu-v1"}

    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False)
            for row in (
                {
                    "id": "a",
                    "reference": "明日は三時",
                    "hypotheses": {"x": "明日は三時", "y": "明日は"},
                },
                {"id": "b", "reference": "はい", "hypotheses": {"x": "はい", "y": "はい"}},
            )
        )
        + "\n",
        encoding="utf-8",
    )
    report = tmp_path / "report.json"
    assert (
        cli.main(["eval", "report", str(rows), "--iterations", "50", "--output", str(report)]) == 0
    )
    assert set(json.loads(report.read_text(encoding="utf-8"))["systems"]) == {"x", "y"}


def test_cli_run_writes_the_file_set(tmp_path: Path, monkeypatch, capsys) -> None:
    calls: list[dict] = []

    def fake_loader(profile, **options):
        calls.append(options)
        return semantic_asr.load_transcriber(profile, engine=_engine(_hyp("はい", 1, -0.1)))

    monkeypatch.setattr(api, "load_transcriber", fake_loader)
    audio = _wav(tmp_path / "meeting.wav", 2.0)
    code = cli.main(
        [
            "run",
            str(audio),
            "--model",
            "local-turbo",
            "--artifact-sha256",
            "a" * 64,
            "--output-dir",
            str(tmp_path / "out"),
            "--quiet",
        ]
    )
    assert code == 0
    assert calls == [{"model": "local-turbo", "artifact_sha256": "a" * 64}]
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "ok" and summary["segments"] == 1
    assert (tmp_path / "out" / "meeting.observed.txt").read_text(encoding="utf-8") == "はい\n"
    assert cli.main(["run", str(audio), "--output-dir", str(tmp_path / "out"), "--quiet"]) == 2


def test_cli_bench_reports_rtf(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        api,
        "load_transcriber",
        lambda profile, **options: semantic_asr.load_transcriber(
            profile, engine=_engine(_hyp("はい", 1, -0.1))
        ),
    )
    audio = _wav(tmp_path / "clip.wav", 1.0)
    assert cli.main(["eval", "bench", str(audio), "--repeats", "2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["realTimeFactor"] > 0
    assert len(report["runs"]) == 2


def test_written_json_matches_the_published_schema(tmp_path: Path) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(
        (
            Path(__file__).resolve().parents[1] / "schemas" / "transcript-result.schema.json"
        ).read_text(encoding="utf-8")
    )
    jsonschema.Draft202012Validator.check_schema(schema)
    result = semantic_asr.transcribe(
        _wav(tmp_path / "meeting.wav", 45.0),
        engine=_engine(_hyp("はい、そうです。", 1, -0.1), _hyp("はいそうです", 2, -0.3)),
    )
    written = result.write(tmp_path / "out")
    document = json.loads(Path(written["json"]).read_text(encoding="utf-8"))
    jsonschema.validate(document, schema)
    document["segments"][0]["observed"]["decision"] = "probably-right"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(document, schema)

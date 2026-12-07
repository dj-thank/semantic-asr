"""Stage timings, the benchmark report, and the import cost of the v1 core."""

from __future__ import annotations

import subprocess
import sys
import wave
from pathlib import Path

import pytest

from semantic_asr.engines.base import EngineCapabilities, Hypothesis
from semantic_asr.engines.scripted import ScriptedEngine
from semantic_asr.eval.bench import BENCH_SCHEMA, STAGES, benchmark
from semantic_asr.transcriber import TIMING_KIND, Transcriber, percentile


def _wav(path: Path, seconds: float) -> Path:
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(b"\x00\x00" * int(16_000 * seconds))
    return path


def _engine() -> ScriptedEngine:
    return ScriptedEngine(
        [
            Hypothesis(
                "はい、そうです。",
                1,
                score=-0.1,
                score_kind="length-normalized-log-likelihood",
                score_domain="fixture",
            ),
            Hypothesis(
                "はいそうです",
                2,
                score=-0.4,
                score_kind="length-normalized-log-likelihood",
                score_domain="fixture",
            ),
        ],
        capabilities=EngineCapabilities(
            n_best=True, score_kind="length-normalized-log-likelihood", languages=()
        ),
    )


def test_percentile_is_nearest_rank() -> None:
    assert percentile([], 50) is None
    assert percentile([5.0], 95) == 5.0
    values = [float(value) for value in range(1, 101)]
    assert percentile(values, 50) == 50.0
    assert percentile(values, 95) == 95.0
    assert percentile(values, 0) == 1.0
    assert percentile(values, 100) == 100.0
    with pytest.raises(ValueError):
        percentile(values, 101)


def test_timings_are_diagnostics_and_never_evidence(tmp_path: Path) -> None:
    audio = _wav(tmp_path / "clip.wav", 45.0)
    first = Transcriber(_engine()).transcribe(audio)
    second = Transcriber(_engine()).transcribe(audio)
    timing = first.diagnostics["timing"]
    assert timing["kind"] == TIMING_KIND
    for stage in STAGES:
        assert timing[stage] >= 0.0
    assert timing["totalMs"] >= timing["decodeMs"]
    assert timing["realTimeFactor"] == pytest.approx(timing["totalMs"] / first.duration_ms)
    assert timing["windowDecodeP50Ms"] <= timing["windowDecodeP95Ms"]
    assert [segment.diagnostics["decodeMs"] >= 0.0 for segment in first.segments] == [True, True]
    # Wall-clock time differs between runs; the evidence must not.
    assert first.evidence_sha256 == second.evidence_sha256
    assert "timing" not in str(first.evidence_payload())
    first.verify()


def test_benchmark_reports_stages_rtf_and_latency(tmp_path: Path) -> None:
    short = _wav(tmp_path / "short.wav", 3.0)
    long = _wav(tmp_path / "long.wav", 45.0)
    report = benchmark(Transcriber(_engine()), [short, long], repeats=2, label="fixture")
    assert report["schema"] == BENCH_SCHEMA
    assert report["label"] == "fixture"
    assert report["engine"] == "scripted"
    assert report["warmup"]["repeat"] == -1
    assert [(row["recording"], row["repeat"]) for row in report["runs"]] == [
        ("short.wav", 0),
        ("short.wav", 1),
        ("long.wav", 0),
        ("long.wav", 1),
    ]
    summary = report["summary"]
    assert summary["audioMs"] == 2 * (3_000 + 45_000)
    assert summary["windowCount"] == 2 * (1 + 2)
    assert set(summary["stageMs"]) == set(STAGES)
    assert summary["realTimeFactor"] > 0
    assert summary["runP50Ms"] <= summary["runP95Ms"]
    assert set(report["memory"]) == {"peakRssMiB", "peakCudaMiB"}
    assert all("_windowDecodeMs" not in row for row in report["runs"])


def test_benchmark_rejects_bad_arguments(tmp_path: Path) -> None:
    audio = _wav(tmp_path / "clip.wav", 1.0)
    with pytest.raises(ValueError):
        benchmark(Transcriber(_engine()), [audio], repeats=0)
    with pytest.raises(ValueError):
        benchmark(Transcriber(_engine()), [])


HEAVY_MODULES = (
    "av",
    "ctranslate2",
    "faster_whisper",
    "haas_asr",
    "huggingface_hub",
    "nemo",
    "numpy",
    "onnxruntime",
    "qwen_asr",
    "scipy",
    "sherpa_onnx",
    "speech_llm_ja",
    "torch",
    "transformers",
)


def test_core_imports_no_runtime_or_model_library() -> None:
    """Importing the v1 core, registry and profiles must stay cheap (no ML runtime)."""

    code = (
        "import sys\n"
        "import semantic_asr.transcriber, semantic_asr.profiles, semantic_asr.vad\n"
        "import semantic_asr.engines, semantic_asr.engines.registry, semantic_asr.eval.bench\n"
        "from semantic_asr.engines.registry import engine_status\n"
        "engine_status()\n"
        f"print(','.join(m for m in {HEAVY_MODULES!r} if m in sys.modules))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60
    )
    assert completed.stdout.strip() == ""

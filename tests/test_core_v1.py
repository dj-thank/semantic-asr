from __future__ import annotations

import json
import math
import wave
from dataclasses import replace
from pathlib import Path

import pytest

from semantic_asr.audio import is_native_wav, prepare_audio, read_pcm16_window
from semantic_asr.confidence import PlattCalibration, fit_platt
from semantic_asr.engines.base import (
    AudioWindow,
    EngineCapabilities,
    EngineIdentity,
    Hypothesis,
    TimedSpan,
    TranscriptionPolicy,
    UnsupportedPolicy,
    check_policy,
    validate_hypotheses,
)
from semantic_asr.engines.registry import ENGINES, engine_status, load_engine
from semantic_asr.engines.scripted import ScriptedEngine
from semantic_asr.normalize import normalize, semantic_change_warnings
from semantic_asr.profiles import PROFILES, RuntimeProfile, build_engine, runtime_profile
from semantic_asr.scores import class_posterior
from semantic_asr.transcriber import (
    LongformResult,
    Transcriber,
    lenient_disagreement,
    plan_windows,
)
from semantic_asr.transcript import NormalizedTranscript, ObservedTranscript, select_hypothesis
from semantic_asr.vad import EnergyVAD, merge_regions

SCORED = EngineCapabilities(
    n_best=True,
    timestamps=True,
    initial_prompt=True,
    hotwords=True,
    score_kind="length-normalized-log-likelihood",
    languages=(),
)
SHA = "a" * 64


def _wav(path: Path, seconds: float, *, tone_from: float | None = None) -> Path:
    np = pytest.importorskip("numpy")
    samples = np.zeros(int(16_000 * seconds), dtype=np.float32)
    if tone_from is not None:
        start = int(16_000 * tone_from)
        t = np.arange(len(samples) - start) / 16_000
        samples[start:] = 0.3 * np.sin(2 * math.pi * 220 * t)
    pcm = (samples * 32767).astype("<i2")
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(pcm.tobytes())
    return path


def _hyp(text: str, rank: int, score: float, *, degenerate: bool = False, **details) -> Hypothesis:
    return Hypothesis(
        text=text,
        rank=rank,
        score=score,
        score_kind="length-normalized-log-likelihood",
        score_domain="domain-a",
        degenerate=degenerate,
        degenerate_reasons=("compression-ratio",) if degenerate else (),
        details={"cumulativeLogLikelihood": score * 10, **details},
    )


def test_hypothesis_contract_rejects_mixed_semantics() -> None:
    with pytest.raises(ValueError):
        Hypothesis(text="", rank=1)
    with pytest.raises(ValueError):
        Hypothesis(text="a", rank=1, score=-1.0)  # unscored text cannot carry a score
    with pytest.raises(ValueError):
        Hypothesis(text="a", rank=1, score=-1.0, score_kind="log-likelihood")  # no domain
    with pytest.raises(ValueError):
        Hypothesis(text="a", rank=1, details={"x": float("nan")})
    window = AudioWindow("x.wav", 0, 1000)
    with pytest.raises(ValueError):
        validate_hypotheses(
            [Hypothesis("a", 1), Hypothesis("b", 3)], capabilities=SCORED, window=window
        )
    with pytest.raises(ValueError):
        validate_hypotheses(
            [Hypothesis("a", 1), Hypothesis("b", 2)],
            capabilities=EngineCapabilities(),
            window=window,
        )
    with pytest.raises(ValueError):
        validate_hypotheses(
            [Hypothesis("a", 1, spans=(TimedSpan(0, 5_000, "a"),))],
            capabilities=SCORED,
            window=window,
        )


def test_identity_is_pinned_and_path_free() -> None:
    identity = EngineIdentity(engine="whisper", model="large-v3-turbo", revision="0" * 40)
    assert identity.pinned and len(identity.digest) == 64
    assert not EngineIdentity(engine="scripted", model="scripted").pinned
    with pytest.raises(ValueError):
        EngineIdentity(engine="whisper", model="/home/someone/models/turbo")
    with pytest.raises(ValueError):
        EngineIdentity(engine="whisper", model="m", revision="main")


def test_policy_refuses_conditioning_an_engine_cannot_honour() -> None:
    one_best = EngineCapabilities(languages=("ja",))
    assert check_policy(one_best, TranscriptionPolicy()) == (
        "n-best-unavailable",
        "verbatim-not-controllable",
    )
    with pytest.raises(UnsupportedPolicy):
        check_policy(one_best, TranscriptionPolicy(hotwords=("森脇",)))
    with pytest.raises(UnsupportedPolicy):
        check_policy(one_best, TranscriptionPolicy(initial_prompt="会議"))
    with pytest.raises(UnsupportedPolicy):
        check_policy(one_best, TranscriptionPolicy(language="en"))
    with pytest.raises(UnsupportedPolicy):
        check_policy(one_best, TranscriptionPolicy(language=None))
    policy = TranscriptionPolicy(initial_prompt="秘密の議題", hotwords=(" 森脇 ", "森脇", ""))
    assert policy.hotwords == ("森脇",)
    assert "秘密" not in json.dumps(policy.identity(), ensure_ascii=False)
    assert TranscriptionPolicy(language="auto").language is None


def test_selection_is_engine_top_one_skipping_degenerate_paths() -> None:
    clean = _hyp("昨日学校に行きました", 2, -0.5)
    loop = _hyp("昨日昨日昨日昨日", 1, -0.1, degenerate=True)
    assert select_hypothesis([clean, loop]) == (clean, ())
    selected, reasons = select_hypothesis(
        [replace(clean, degenerate=True, degenerate_reasons=("x",)), loop]
    )
    assert selected is loop and reasons == ("all-paths-degenerate",)
    assert select_hypothesis([]) == (None, ())


def test_observed_evidence_is_tamper_evident_and_normalized_is_bound() -> None:
    rows = [_hyp("えー昨日学校を行きました", 1, -0.1), _hyp("昨日学校に行きました", 2, -0.4)]
    observed = ObservedTranscript.create(
        hypotheses=rows,
        engine={"engine": "x"},
        policy={"language": "ja"},
        window_start_ms=0,
        window_end_ms=1000,
        source_audio_sha256=SHA,
    )
    assert observed.text == "えー昨日学校を行きました"
    assert observed.decision == "accepted"
    with pytest.raises(ValueError):
        replace(observed, text="昨日学校に行きました").verify()
    with pytest.raises(ValueError):
        replace(observed, selected_rank=2, text="昨日学校に行きました").verify()
    with pytest.raises(ValueError):
        replace(observed, decision="provisional").verify()
    normalized = NormalizedTranscript.attach(observed, text="えー昨日学校を行きました")
    other = ObservedTranscript.create(
        hypotheses=rows[1:],
        engine={"engine": "x"},
        policy={},
        window_start_ms=0,
        window_end_ms=1000,
        source_audio_sha256=SHA,
        extra_reasons=("second-engine-disagreement",),
    )
    assert other.decision == "provisional"
    with pytest.raises(ValueError):
        normalized.verify(other)


def test_class_posterior_is_uncalibrated_and_domain_bound() -> None:
    rows = [
        _hyp("明日は三時です。", 1, -0.1, cumulativeLogLikelihoods=[-1.0, -2.0]),
        _hyp("明日は三時です", 2, -0.2),
        _hyp("明日は四時です", 3, -0.3),
        Hypothesis("明日は三時", 4, score=-9.0, score_kind="log-likelihood", score_domain="b"),
    ]
    posterior = class_posterior(rows, rows[0])
    assert posterior is not None and posterior.kind == "uncalibrated-class-posterior"
    assert posterior.paths == 4
    expected = (math.exp(-1) + math.exp(-2) + math.exp(-2)) / (
        math.exp(-1) + math.exp(-2) + math.exp(-2) + math.exp(-3)
    )
    assert posterior.selected == pytest.approx(expected)
    assert class_posterior([Hypothesis("a", 1)], Hypothesis("a", 1)) is None


def test_platt_calibration_fits_and_only_applies_in_scope() -> None:
    features = [0.95, 0.9, 0.85, 0.8, 0.4, 0.3, 0.2, 0.6, 0.7, 0.35]
    labels = [True, True, True, True, False, False, False, True, False, False]
    slope, intercept = fit_platt(features, labels)
    assert slope > 0
    calibration = PlattCalibration(slope, intercept, engine_digest=SHA, scope_digest="b" * 64)
    assert calibration.apply(0.95) > calibration.apply(0.3)
    assert calibration.eligible(engine_digest=SHA, scope_digest="b" * 64)
    assert not calibration.eligible(engine_digest="c" * 64, scope_digest="b" * 64)
    assert not calibration.eligible(engine_digest=SHA, scope_digest="c" * 64)
    with pytest.raises(TypeError):
        calibration.apply(True)  # a bool is not a posterior
    with pytest.raises(ValueError):
        fit_platt([0.1, 0.2], [True, True])


def test_plan_windows_covers_regions_with_overlap() -> None:
    windows = plan_windows(61_000)
    assert [(w.start_ms, w.end_ms) for w in windows] == [
        (0, 28_000),
        (26_800, 54_800),
        (53_600, 61_000),
    ]
    regional = plan_windows(100_000, regions=[(1_000, 5_000), (40_000, 70_000)])
    assert [(w.start_ms, w.end_ms) for w in regional] == [
        (1_000, 5_000),
        (40_000, 68_000),
        (66_800, 70_000),
    ]
    with pytest.raises(ValueError):
        plan_windows(10_000, regions=[(5_000, 6_000), (1_000, 2_000)])


def test_merge_regions_pads_clips_and_merges() -> None:
    assert merge_regions([(100, 200), (300, 400)], duration_ms=350, padding_ms=50) == [(50, 350)]
    assert merge_regions([(0, 100), (700, 800)], duration_ms=1000, gap_ms=500) == [
        (0, 100),
        (700, 800),
    ]


def test_normalization_never_changes_words_silently() -> None:
    plain = normalize("明日は 三時 です !")
    assert plain.text == "明日は 三時 です！" and plain.warnings == ()
    itn = normalize("三千円は払わない", itn=True)
    assert itn.text == "3000円は払わない"
    assert itn.warnings == ("number-or-quantity", "currency")
    assert semantic_change_warnings("森脇さん", "守脇さん") == ("entity-or-term",)
    assert "negation" in semantic_change_warnings("行きます", "行きません")


def test_transcriber_end_to_end_with_scripted_engine(tmp_path: Path) -> None:
    audio = _wav(tmp_path / "meeting.wav", 3.0)
    engine = ScriptedEngine(
        [_hyp("えー昨日学校を行きました", 1, -0.1), _hyp("昨日学校に行きました", 2, -0.5)],
        capabilities=SCORED,
    )
    progress: list[tuple[int, int]] = []
    result = Transcriber(engine).transcribe(
        audio, hotwords=["学校"], initial_prompt="授業", on_window=lambda *a: progress.append(a)
    )
    assert isinstance(result, LongformResult)
    assert result.observed_text == "えー昨日学校を行きました"
    assert result.segments[0].observed.decision == "accepted"
    assert result.segments[0].diagnostics["confidenceStatus"] == "uncalibrated"
    assert result.segments[0].diagnostics["confidence"] is None
    assert result.diagnostics["engineNotes"] == ["verbatim-not-controllable"]
    assert progress == [(1, 1)]
    policy = engine.calls[0][1]
    assert policy.hotwords == ("学校",) and policy.hypotheses == 5
    payload = json.dumps(result.as_dict(), ensure_ascii=False)
    assert "授業" not in payload
    with pytest.raises(ValueError):
        replace(result, observed_text="改ざん").verify()


def test_degenerate_only_output_and_second_engine_disagreement_are_provisional(
    tmp_path: Path,
) -> None:
    audio = _wav(tmp_path / "clip.wav", 2.0)
    looping = ScriptedEngine([_hyp("ああああ", 1, -0.1, degenerate=True)], capabilities=SCORED)
    result = Transcriber(looping).transcribe(audio)
    assert result.segments[0].observed.reasons == ("all-paths-degenerate",)
    assert result.diagnostics["provisionalWindowCount"] == 1

    primary = ScriptedEngine([_hyp("明日は三時です", 1, -0.1)], capabilities=SCORED)
    second = ScriptedEngine(["明日は四時です"], capabilities=EngineCapabilities(languages=("ja",)))
    agree = ScriptedEngine(["明日は三時です。"], capabilities=EngineCapabilities(languages=("ja",)))
    flagged = Transcriber(primary, second_engine=second, disagreement_threshold=0.1).transcribe(
        audio
    )
    assert flagged.segments[0].observed.reasons == ("second-engine-disagreement",)
    assert flagged.observed_text == "明日は三時です"  # the second engine never rewrites
    calm = Transcriber(primary, second_engine=agree).transcribe(audio)
    assert calm.segments[0].observed.decision == "accepted"
    assert lenient_disagreement("明日は三時です", "明日は三時です。") == 0.0


def test_matching_calibration_yields_confidence_and_threshold_status(tmp_path: Path) -> None:
    audio = _wav(tmp_path / "clip.wav", 2.0)
    engine = ScriptedEngine([_hyp("明日", 1, -0.1), _hyp("あした", 2, -0.12)], capabilities=SCORED)
    transcriber = Transcriber(engine)
    digest = transcriber.calibration_scope_digest()
    calibration = PlattCalibration(
        1.0, 0.0, engine_digest=engine.identity.digest, scope_digest=digest, accept_threshold=0.9
    )
    result = Transcriber(engine, calibration=calibration).transcribe(audio)
    segment = result.segments[0]
    assert segment.diagnostics["confidenceStatus"] == "calibrated"
    assert 0 < segment.confidence < 0.9
    assert segment.observed.reasons == ("low-calibrated-confidence",)
    other = replace(calibration, scope_digest="f" * 64)
    unscoped = Transcriber(engine, calibration=other).transcribe(audio)
    assert unscoped.segments[0].confidence is None


def test_energy_vad_skips_silence_and_records_it(tmp_path: Path) -> None:
    audio = _wav(tmp_path / "half.wav", 4.0, tone_from=2.0)
    regions = EnergyVAD().speech_regions(str(audio), 4_000)
    assert len(regions) == 1 and 1_600 <= regions[0][0] <= 2_000 and regions[0][1] == 4_000
    engine = ScriptedEngine(["はい"], capabilities=EngineCapabilities(languages=("ja",)))
    result = Transcriber(engine, vad=EnergyVAD()).transcribe(audio)
    assert result.diagnostics["vad"]["enabled"] is True
    assert result.diagnostics["vad"]["nonSpeechMs"] >= 1_600
    assert len(engine.calls) == 1 and engine.calls[0][0].start_ms >= 1_600
    silent = Transcriber(engine, vad=EnergyVAD()).transcribe(_wav(tmp_path / "s.wav", 2.0))
    assert silent.segments == () and silent.observed_text == ""


def test_prepare_audio_arrays_and_conversion(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    stereo = np.zeros((16_000, 2), dtype=np.float32)
    with prepare_audio(stereo) as prepared:
        assert is_native_wav(prepared.path) and prepared.duration_ms == 1_000
        path = prepared.path
        assert read_pcm16_window(path, start_ms=0, end_ms=500).shape == (8_000,)
    assert not Path(path).exists()
    with pytest.raises(ValueError):
        prepare_audio(np.array([np.nan], dtype=np.float32))
    native = _wav(tmp_path / "n.wav", 1.0)
    prepared = prepare_audio(native)
    assert prepared.path == str(native.resolve()) and prepared.conversion is None
    prepared.cleanup()
    assert native.exists()

    other = tmp_path / "eight-k.wav"
    with wave.open(str(other), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(8_000)
        writer.writeframes(b"\x00\x00" * 8_000)
    import importlib.util
    import shutil

    if shutil.which("ffmpeg") is not None or importlib.util.find_spec("faster_whisper"):
        with prepare_audio(other) as converted:
            assert converted.conversion.startswith(("ffmpeg", "pyav"))
            assert is_native_wav(converted.path)
            assert abs(converted.duration_ms - 1_000) <= 5
    else:
        # Without a decoder the call fails instead of guessing one.
        with pytest.raises(RuntimeError, match="needs ffmpeg"):
            prepare_audio(other)


def test_prepare_audio_refuses_without_a_decoder(tmp_path: Path, monkeypatch) -> None:
    from semantic_asr import audio as audio_module

    monkeypatch.setattr(audio_module, "_convert_with_ffmpeg", lambda source, target: False)
    monkeypatch.setattr(audio_module, "_convert_with_pyav", lambda source, target: False)
    other = tmp_path / "eight-k.wav"
    with wave.open(str(other), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(8_000)
        writer.writeframes(b"\x00\x00" * 800)
    before = set(tmp_path.iterdir())
    with pytest.raises(RuntimeError, match="needs ffmpeg"):
        prepare_audio(other)
    assert set(tmp_path.iterdir()) == before


def test_registry_and_profiles_load_nothing() -> None:
    names = {row["engine"] for row in engine_status()}
    assert names == set(ENGINES)
    assert {"whisper", "reazon", "parakeet", "qwen3-asr", "haas", "llmjp-speech"} <= names
    with pytest.raises(ValueError):
        load_engine("nope")
    assert set(PROFILES) >= {
        "cpu-ja-v1",
        "cpu-ja-quality-v1",
        "gpu-ja-v1",
        "whisper-native-cpu-v1",
        "reazon-ja-v1",
        "qwen-ja-cpu-v1",
    }
    profile = runtime_profile("cpu-ja-v1")
    assert profile.engine == "whisper" and len(profile.model_revision or "") == 40
    assert len(profile.digest) == 64
    with pytest.raises(ValueError):
        RuntimeProfile(name="bad", description="", window_ms=40_000)
    with pytest.raises(ValueError):
        RuntimeProfile(name="bad", description="", engine="nope")
    with pytest.raises(ValueError, match="local model directory"):
        build_engine("reazon-ja-v1")


def test_profiles_build_pinned_engines_without_touching_the_network() -> None:
    from semantic_asr.profiles import build_transcriber

    calls: list[tuple[tuple, dict]] = []

    def loader(*args, **kwargs):
        calls.append((args, kwargs))
        return object()

    engine = build_engine("cpu-ja-v1", model_loader=loader)
    assert engine.identity.engine == "whisper"
    assert engine.identity.revision == runtime_profile("cpu-ja-v1").model_revision
    assert calls[0][1]["revision"] == engine.identity.revision
    quality = build_transcriber("cpu-ja-quality-v1", model_loader=loader)
    assert (quality.beam_size, quality.hypotheses) == (12, 12)
    assert quality.engine.identity.settings["patience"] == 1.4
    with pytest.raises(ValueError, match="40-character revision"):
        build_engine("haas-ja-gpu-v1", runtime=object())

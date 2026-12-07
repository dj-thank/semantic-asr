"""WhisperEngine / NativeWhisperEngine against a faked faster-whisper runtime."""

from __future__ import annotations

import json
import sys
import types
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from semantic_asr.engines.base import (
    AudioWindow,
    TimedSpan,
    TranscriptionPolicy,
    UnsupportedPolicy,
    validate_hypotheses,
)
from semantic_asr.engines.whisper import (
    NATIVE_TEMPERATURES,
    SCORE_DOMAIN_PREFIX,
    LoopGuard,
    NativeWhisperEngine,
    WhisperEngine,
    compression_ratio,
    pad_features_to_window,
    repeated_ngram_fraction,
    utterance_spans,
    window_frames,
)
from semantic_asr.revisions import FASTER_WHISPER_MODEL_REVISIONS, sha256_artifact

np = pytest.importorskip("numpy")

TS = 1000  # fake timestamp_begin: token TS + k marks k * 20 ms
VOCAB = {1: "こんにちは", 2: "世界", 3: "。", 4: "ここで", 5: "、", 6: "はい", 7: "どうも"}
HEALTHY = [TS + 0, 1, 2, 3, TS + 50]  # "こんにちは世界。" over 0-1000 ms
OTHER = [TS + 0, 6, 3, TS + 40]  # "はい。"
LOOP = [TS + 0, *([4, 5] * 30)]  # "ここで、" x 30: compresses, repeats, over budget
PROMPT_TEXT = "会議の議事録"
HOTWORDS = ("東京", "大阪")


# --- fake runtime ----------------------------------------------------------------------


class FakeTokenizer:
    def __init__(self, hf_tokenizer: Any, multilingual: bool, *, task: str, language: str):
        self.task = task
        self.language = language
        self.timestamp_begin = TS

    def encode(self, text: str) -> list[int]:
        return [500 + index for index, _ in enumerate(text)]

    def decode(self, tokens: Any) -> str:
        return "".join(VOCAB.get(int(token), "") for token in tokens)


class FakeCTranslate2:
    is_multilingual = True

    def __init__(self, script: dict[float, list[tuple[list[int], float]]]) -> None:
        self.script = script
        self.calls: list[dict[str, Any]] = []

    def generate(self, encoded: Any, prompts: list[list[int]], **kwargs: Any) -> list[Any]:
        self.calls.append(kwargs)
        paths = self.script.get(kwargs["sampling_temperature"], [])
        return [
            SimpleNamespace(
                sequences_ids=[list(tokens) for tokens, _ in paths],
                scores=[score for _, score in paths],
                no_speech_prob=0.02,
            )
        ]


class FakeExtractor:
    nb_max_frames = 3000

    def __call__(self, samples: Any) -> Any:
        return np.ones((80, len(samples) // 160 + 1), dtype=np.float32)


class FakeWhisperModel:
    max_length = 448

    def __init__(
        self,
        load_from: str,
        *,
        script: dict[float, list[tuple[list[int], float]]] | None = None,
        segments: tuple[Any, ...] = (),
        detected: str = "ja",
        **load_kwargs: Any,
    ) -> None:
        self.load_from = load_from
        self.load_kwargs = load_kwargs
        self.hf_tokenizer = object()
        self.model = FakeCTranslate2(script or {})
        self.feature_extractor = FakeExtractor()
        self.segments = segments
        self.detected = detected
        self.encoded_shapes: list[tuple[int, ...]] = []
        self.prompt_calls: list[dict[str, Any]] = []
        self.transcribe_calls: list[dict[str, Any]] = []

    def encode(self, features: Any) -> str:
        self.encoded_shapes.append(tuple(features.shape))
        return "encoded"

    def get_prompt(
        self,
        tokenizer: Any,
        previous_tokens: list[int],
        without_timestamps: bool = False,
        prefix: str | None = None,
        hotwords: str | None = None,
    ) -> list[int]:
        self.prompt_calls.append(
            {
                "previous_tokens": list(previous_tokens),
                "without_timestamps": without_timestamps,
                "hotwords": hotwords,
                "language": tokenizer.language,
            }
        )
        return [50258, *previous_tokens]

    def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Any, Any]:
        self.transcribe_calls.append({"samples": len(audio), **kwargs})
        info = SimpleNamespace(language=self.detected, language_probability=0.875)
        return iter(self.segments), info


@pytest.fixture(autouse=True)
def fake_faster_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    package = types.ModuleType("faster_whisper")
    tokenizer_module = types.ModuleType("faster_whisper.tokenizer")
    tokenizer_module.Tokenizer = FakeTokenizer  # type: ignore[attr-defined]
    package.tokenizer = tokenizer_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", package)
    monkeypatch.setitem(sys.modules, "faster_whisper.tokenizer", tokenizer_module)


def loader_for(**model_kwargs: Any) -> tuple[Any, list[FakeWhisperModel]]:
    created: list[FakeWhisperModel] = []

    def loader(load_from: str, **kwargs: Any) -> FakeWhisperModel:
        model = FakeWhisperModel(load_from, **model_kwargs, **kwargs)
        created.append(model)
        return model

    return loader, created


def whisper(script: dict[float, list[tuple[list[int], float]]], **kwargs: Any):
    loader, created = loader_for(script=script)
    engine = WhisperEngine(model_loader=loader, **kwargs)
    return engine, created[0]


def native(segments: tuple[Any, ...], **kwargs: Any):
    loader, created = loader_for(segments=segments)
    engine = NativeWhisperEngine(model_loader=loader, **kwargs)
    return engine, created[0]


@pytest.fixture
def wav(tmp_path: Path) -> Path:
    """Five seconds of a quiet tone, mono 16 kHz PCM16."""

    path = tmp_path / "speech.wav"
    samples = (np.sin(np.arange(5 * 16_000) * 0.05) * 1000).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(samples.tobytes())
    return path


@pytest.fixture
def window(wav: Path) -> AudioWindow:
    return AudioWindow(str(wav), 1000, 3000)  # 2 s, starting 1 s into the file


def run(engine: Any, window: AudioWindow, policy: TranscriptionPolicy | None = None):
    rows = engine.transcribe(window, policy or TranscriptionPolicy())
    validate_hypotheses(rows, capabilities=engine.capabilities, window=window)
    for row in rows:
        json.dumps(row.as_dict(), allow_nan=False)
    return rows


# --- helpers ported from the old adapters ----------------------------------------------


def test_compression_ratio_flags_repetition_loops() -> None:
    assert compression_ratio("そこで木行きしたのは、" * 20) > 2.4
    assert compression_ratio("そこで目撃したのは。") < 2.4
    assert compression_ratio("") == 1.0


def test_repeated_ngram_fraction() -> None:
    assert repeated_ngram_fraction([1, 2, 3, 4, 5, 6, 7, 8]) == 0.0
    assert repeated_ngram_fraction([1, 2, 3, 4] * 6) > 0.8
    assert repeated_ngram_fraction([1, 2, 3]) == 0.0
    with pytest.raises(ValueError):
        repeated_ngram_fraction([1, 2], order=0)


def test_features_are_padded_or_trimmed_to_one_window() -> None:
    padded = pad_features_to_window(np.ones((128, 80), dtype=np.float32), 3000)
    assert padded.shape == (1, 128, 3000)
    assert padded[0, :, :80].sum() == 128 * 80
    assert padded[0, :, 80:].sum() == 0
    assert pad_features_to_window(np.ones((1, 128, 3500)), 3000).shape == (1, 128, 3000)
    exact = np.ones((1, 128, 3000), dtype=np.float32)
    assert pad_features_to_window(exact, 3000) is exact
    with pytest.raises(ValueError):
        pad_features_to_window(np.ones((128, 10)), 0)
    extractor = SimpleNamespace(nb_max_frames=1500)
    assert window_frames(SimpleNamespace(feature_extractor=extractor)) == 1500
    assert window_frames(object()) == 3000


# --- loop guard ------------------------------------------------------------------------


def test_loop_guard_budget_and_stages() -> None:
    guard = LoopGuard()
    assert guard.max_new_tokens(1.4) == 32 + int(1.4 * 14.0)
    assert guard.max_new_tokens(60.0) == 440
    assert guard.character_budget(1.0) == 8 + 12
    assert [stage for stage, _ in guard.stages] == [
        "beam",
        "sample-t0.2",
        "sample-t0.4",
        "sample-t0.6",
        "sample-t0.8",
        "sample-t1",
    ]
    off = LoopGuard(enabled=False)
    assert off.max_new_tokens(1.4) is None
    assert off.stages == (("beam", 0.0),)


def test_loop_guard_degeneracy_reasons_and_features() -> None:
    guard = LoopGuard()
    loop = "ここで、" * 30
    reasons, features = guard.degeneracy(loop, list(range(4)) * 30, -0.05)
    assert "compression-ratio" in reasons and "repeated-ngram" in reasons
    assert features["compressionRatio"] > 2.4 and features["characterBudget"] is None
    assert guard.degeneracy("そこで目撃したのは。", [1, 2, 3, 4, 5, 6], -0.05)[0] == ()
    assert guard.degeneracy("短い", [1, 2], -3.0)[0] == ("low-logprob",)
    assert guard.degeneracy("短い", [1, 2], None)[0] == ()  # unscored: no logprob rule
    over = "".join(chr(0x3042 + index) for index in range(40))
    reasons, features = guard.degeneracy(over, list(range(40)), -0.1, duration_seconds=1.0)
    assert reasons == ("character-budget",)
    assert features["characterBudget"] == 20 and features["characterCount"] == 40
    assert LoopGuard(enabled=False).degeneracy(loop, [1] * 40, -5.0)[0] == ()


def test_loop_guard_validation_and_serialisation() -> None:
    for bad in (
        {"fallback_samples": 0},
        {"compression_ratio_threshold": 1.0},
        {"repeated_ngram_threshold": 1.5},
        {"fallback_temperatures": (0.0,)},
        {"max_tokens_floor": 0},
        {"character_floor": 0},
        {"log_prob_threshold": float("nan")},
    ):
        with pytest.raises(ValueError):
            LoopGuard(**bad)
    guard = LoopGuard(fallback_temperatures=[0.5, 1])  # type: ignore[arg-type]
    assert guard.fallback_temperatures == (0.5, 1.0)
    hash(guard)
    payload = guard.as_dict()
    assert payload["fallbackTemperatures"] == [0.5, 1.0]
    assert "extraSamples" not in payload and "dropDegenerate" not in payload
    json.dumps(payload, allow_nan=False)


def test_utterance_spans_are_window_relative_and_leave_open_ends() -> None:
    decode = FakeTokenizer(None, True, task="transcribe", language="ja").decode
    spans = utterance_spans([TS + 10, 1, TS + 40, TS + 40, 2, 3], timestamp_begin=TS, decode=decode)
    assert spans == (TimedSpan(200, 800, "こんにちは"), TimedSpan(800, None, "世界。"))
    assert utterance_spans([1, TS + 5], timestamp_begin=TS, decode=decode) == (
        TimedSpan(0, 100, "こんにちは"),
    )
    # A closing timestamp before the opening one leaves the end unknown, not negative.
    assert utterance_spans([TS + 50, 1, TS + 10], timestamp_begin=TS, decode=decode) == (
        TimedSpan(1000, None, "こんにちは"),
    )
    assert utterance_spans([TS, TS + 5], timestamp_begin=TS, decode=decode) == ()


# --- WhisperEngine ---------------------------------------------------------------------


def test_features_are_padded_and_budget_is_duration_aware(window: AudioWindow) -> None:
    engine, model = whisper({0.0: [(HEALTHY, -0.1)]})
    rows = run(engine, window, TranscriptionPolicy(beam_size=4, hypotheses=2))
    assert model.encoded_shapes == [(1, 80, 3000)]
    (call,) = model.model.calls
    assert call["max_length"] == 1 + 32 + 28  # prompt length + floor + 2 s * 14
    assert call["beam_size"] == 4 and call["num_hypotheses"] == 2 and call["patience"] == 1.0
    assert call["return_scores"] and call["return_no_speech_prob"]
    assert rows[0].details["maxNewTokens"] == 60
    assert rows[0].details["noSpeechProbability"] == 0.02


def test_beam_stage_only_when_best_path_is_healthy(window: AudioWindow) -> None:
    engine, model = whisper({0.0: [(HEALTHY, -0.1), (LOOP, -0.5)], 0.2: [(OTHER, -0.1)]})
    rows = run(engine, window)
    assert [call["sampling_temperature"] for call in model.model.calls] == [0.0]
    assert [row.text for row in rows] == ["こんにちは世界。", "ここで、" * 30]
    # The degenerate path is kept as flagged evidence, ranked where the engine put it.
    loop = rows[1]
    assert loop.degenerate and {"compression-ratio", "repeated-ngram", "character-budget"} <= set(
        loop.degenerate_reasons
    )
    assert not rows[0].degenerate and rows[0].degenerate_reasons == ()


def test_fallback_stages_run_while_stage_best_is_degenerate(window: AudioWindow) -> None:
    engine, model = whisper(
        {
            0.0: [(LOOP, -0.05), (HEALTHY, -0.3)],
            0.2: [(LOOP, -0.1)],
            0.4: [(OTHER, -0.2), (LOOP, -0.4)],
            0.6: [(HEALTHY, -0.1)],
        }
    )
    rows = run(engine, window)
    calls = model.model.calls
    assert [call["sampling_temperature"] for call in calls] == [0.0, 0.2, 0.4]
    assert calls[1]["beam_size"] == 1 and calls[1]["num_hypotheses"] == 5
    assert calls[1]["sampling_topk"] == 0 and "patience" not in calls[1]
    assert [(row.details["stage"], row.text[:4]) for row in rows] == [
        ("beam", "ここで、"),
        ("beam", "こんにち"),
        ("sample-t0.2", "ここで、"),
        ("sample-t0.4", "はい。"),
        ("sample-t0.4", "ここで、"),
    ]
    assert [row.rank for row in rows] == [1, 2, 3, 4, 5]
    assert [row.degenerate for row in rows] == [True, False, True, False, True]
    assert rows[3].details["temperature"] == 0.4


def test_every_stage_runs_and_every_path_survives_when_all_degenerate(
    window: AudioWindow,
) -> None:
    script = {temperature: [(LOOP, -0.1)] for temperature in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)}
    engine, model = whisper(script)
    rows = run(engine, window)
    assert len(model.model.calls) == 6
    assert len(rows) == 6 and all(row.degenerate for row in rows)
    assert len({row.score_domain for row in rows}) == 6


def test_disabled_guard_runs_one_stage_without_budget(window: AudioWindow) -> None:
    engine, model = whisper({0.0: [(LOOP, -0.1)]}, loop_guard=LoopGuard(enabled=False))
    rows = run(engine, window)
    assert len(model.model.calls) == 1 and model.model.calls[0]["max_length"] == 448
    assert rows[0].degenerate is False and rows[0].details["maxNewTokens"] is None


def test_identical_texts_merge_within_a_stage(window: AudioWindow) -> None:
    same_text_later_end = [TS + 0, 1, 2, 3, TS + 60]
    engine, _model = whisper(
        {0.0: [(same_text_later_end, -0.2), (OTHER, -0.15), (HEALTHY, -0.1), (OTHER, -0.9)]}
    )
    rows = run(engine, window)
    assert [row.text for row in rows] == ["こんにちは世界。", "はい。"]
    first, second = rows
    assert first.score == -0.1 and first.rank == 1 and second.rank == 2
    assert first.details["pathCount"] == 2 and second.details["pathCount"] == 2
    assert first.spans == (TimedSpan(0, 1000, "こんにちは世界。"),)  # best path's spans
    assert first.details["cumulativeLogLikelihoods"] == pytest.approx([-0.1 * 5, -0.2 * 5])
    assert first.details["cumulativeLogLikelihood"] == pytest.approx(-0.5)
    assert first.details["avgLogprob"] == pytest.approx(-0.5 / 6)
    assert first.details["tokenCount"] == 5
    assert first.score_kind == "length-normalized-log-likelihood"


def test_score_domains_are_per_stage_and_bind_the_request(window: AudioWindow) -> None:
    script = {0.0: [(LOOP, -0.05), (HEALTHY, -0.3)], 0.2: [(HEALTHY, -0.1)]}
    engine, _model = whisper(script)
    rows = run(engine, window)
    assert all(row.score_domain.startswith(SCORE_DOMAIN_PREFIX) for row in rows)
    assert rows[0].score_domain == rows[1].score_domain
    assert rows[2].score_domain != rows[0].score_domain
    # Identical text in two stages stays two hypotheses: scores are not comparable.
    assert rows[1].text == rows[2].text
    again = run(engine, window)
    assert [row.score_domain for row in again] == [row.score_domain for row in rows]
    prompted = run(engine, window, TranscriptionPolicy(hotwords=("はい",)))
    assert prompted[0].score_domain != rows[0].score_domain
    lp_engine, _ = whisper(script, length_penalty=0.8)
    assert run(lp_engine, window)[0].score_domain != rows[0].score_domain


def test_spans_are_relative_to_the_window_and_clamped_to_its_audio(
    window: AudioWindow,
) -> None:
    into_padding = [TS + 10, 6, TS + 40, TS + 40, 7, TS + 1400]
    engine, _model = whisper({0.0: [(into_padding, -0.1)]})
    (row,) = run(engine, window)
    assert row.text == "はいどうも"
    assert row.spans == (TimedSpan(200, 800, "はい"), TimedSpan(800, 2000, "どうも"))
    assert row.details["clampedSpanCount"] == 1


def test_timestamps_off_requests_no_timestamp_prompt(window: AudioWindow) -> None:
    engine, model = whisper({0.0: [([1, 2, 3], -0.1)]}, timestamps=False)
    (row,) = run(engine, window)
    assert model.prompt_calls[0]["without_timestamps"] is True
    assert row.spans == () and engine.capabilities.timestamps is False


def test_prompt_and_hotwords_reach_get_prompt_but_not_details(window: AudioWindow) -> None:
    engine, model = whisper({0.0: [(HEALTHY, -0.1)]})
    policy = TranscriptionPolicy(initial_prompt=PROMPT_TEXT, hotwords=HOTWORDS)
    (row,) = run(engine, window, policy)
    (prompt_call,) = model.prompt_calls
    assert prompt_call["hotwords"] == "東京、大阪"
    assert prompt_call["previous_tokens"] == [500 + index for index in range(len(PROMPT_TEXT))]
    assert prompt_call["without_timestamps"] is False
    assert model.model.calls[0]["max_length"] == 1 + len(PROMPT_TEXT) + 60
    serialised = json.dumps(row.as_dict(), ensure_ascii=False)
    for secret in (PROMPT_TEXT, *HOTWORDS):
        assert secret not in serialised


def test_language_forced_or_detected(window: AudioWindow) -> None:
    engine, model = whisper({0.0: [(HEALTHY, -0.1)]})
    (forced,) = run(engine, window, TranscriptionPolicy(language="en"))
    assert model.transcribe_calls == []
    assert model.prompt_calls[-1]["language"] == "en"
    assert forced.details["languagePolicy"] == "forced"
    assert forced.details["languageProbability"] is None
    (auto,) = run(engine, window, TranscriptionPolicy(language=None))
    (detect,) = model.transcribe_calls
    assert detect["language"] is None and detect["samples"] == 32_000
    assert model.prompt_calls[-1]["language"] == "ja"
    assert auto.details["language"] == "ja"
    assert auto.details["languageProbability"] == 0.875
    assert auto.details["languagePolicy"] == "auto"


def test_silence_returns_no_hypotheses_and_no_fallback(window: AudioWindow) -> None:
    engine, model = whisper({0.0: [([TS, TS + 50], -0.1)], 0.2: [(HEALTHY, -0.1)]})
    assert run(engine, window) == []
    assert len(model.model.calls) == 1


def test_window_bounds_and_policy_refusals(wav: Path) -> None:
    engine, model = whisper({0.0: [(HEALTHY, -0.1)]})
    with pytest.raises(ValueError, match="no samples"):
        engine.transcribe(AudioWindow(str(wav), 6000, 7000), TranscriptionPolicy())
    with pytest.raises(ValueError, match="at most"):
        engine.transcribe(AudioWindow(str(wav), 0, 30_001), TranscriptionPolicy())
    with pytest.raises(UnsupportedPolicy):
        engine.transcribe(AudioWindow(str(wav), 0, 1000), TranscriptionPolicy(context="議題"))
    assert model.model.calls == []
    # languages=() accepts any code and automatic detection.
    for language in ("fr", None):
        run(engine, AudioWindow(str(wav), 0, 1000), TranscriptionPolicy(language=language))


def test_policy_notes_are_recorded(window: AudioWindow) -> None:
    engine, _model = whisper({0.0: [(HEALTHY, -0.1)]})
    (row,) = run(engine, window)
    assert row.details["policyNotes"] == ["verbatim-not-controllable"]


def test_details_carry_the_documented_fields(window: AudioWindow) -> None:
    engine, _model = whisper({0.0: [(HEALTHY, -0.1)]})
    (row,) = run(engine, window)
    assert {
        "stage",
        "temperature",
        "cumulativeLogLikelihood",
        "avgLogprob",
        "tokenCount",
        "noSpeechProbability",
        "compressionRatio",
        "repeatedNgramFraction",
        "characterCount",
        "characterBudget",
        "language",
        "languageProbability",
        "languagePolicy",
        "pathCount",
        "cumulativeLogLikelihoods",
        "maxNewTokens",
    } <= set(row.details)


# --- identity and pinning --------------------------------------------------------------


def test_identity_and_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    engine, model = whisper({}, cpu_threads=2, patience=2.0)
    identity = engine.identity
    assert identity.engine == "whisper" and identity.model == "large-v3-turbo"
    assert identity.revision == FASTER_WHISPER_MODEL_REVISIONS["large-v3-turbo"]
    assert identity.pinned and identity.device == "cpu" and identity.compute_type == "int8"
    assert identity.runtime.startswith("faster-whisper==") and ";ctranslate2==" in identity.runtime
    settings = identity.settings
    assert settings["ompNumThreads"] == "4" and settings["cpuThreads"] == 2
    assert settings["patience"] == 2.0 and settings["loopGuard"] == LoopGuard().as_dict()
    assert model.load_from == "large-v3-turbo"
    assert model.load_kwargs == {
        "device": "cpu",
        "compute_type": "int8",
        "revision": identity.revision,
        "cpu_threads": 2,
    }
    capabilities = engine.capabilities
    assert capabilities.n_best and capabilities.languages == ()
    assert capabilities.score_kind == "length-normalized-log-likelihood"
    assert not capabilities.context_prompt and not capabilities.verbatim_control


def test_unknown_hub_model_requires_a_revision() -> None:
    loader, created = loader_for()
    with pytest.raises(ValueError, match="revision"):
        WhisperEngine("someone/unknown-whisper", model_loader=loader)
    assert created == []
    engine = WhisperEngine("someone/unknown-whisper", revision="b" * 40, model_loader=loader)
    assert engine.identity.revision == "b" * 40 and created[0].load_kwargs["revision"] == "b" * 40


def test_local_model_requires_matching_sha256_and_keeps_only_its_name(tmp_path: Path) -> None:
    artifact = tmp_path / "my-whisper-ct2"
    artifact.mkdir()
    (artifact / "model.bin").write_bytes(b"weights")
    digest = sha256_artifact(artifact)
    loader, created = loader_for()
    with pytest.raises(ValueError, match="SHA-256"):
        WhisperEngine(str(artifact), model_loader=loader)
    with pytest.raises(ValueError, match="mismatch"):
        WhisperEngine(str(artifact), artifact_sha256="0" * 64, model_loader=loader)
    with pytest.raises(ValueError, match="revision"):
        WhisperEngine(str(artifact), revision="a" * 40, artifact_sha256=digest, model_loader=loader)
    assert created == []
    for engine_class in (WhisperEngine, NativeWhisperEngine):
        engine = engine_class(artifact, artifact_sha256=digest, model_loader=loader)
        assert engine.identity.model == "my-whisper-ct2"
        assert engine.identity.artifact_sha256 == digest and engine.identity.revision is None
        assert str(tmp_path) not in json.dumps(engine.identity.as_dict())
        assert created[-1].load_from == str(artifact.resolve())
        assert created[-1].load_kwargs["revision"] is None


def test_default_loader_needs_the_asr_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    for engine_class in (WhisperEngine, NativeWhisperEngine):
        with pytest.raises(RuntimeError, match="'asr' extra"):
            engine_class()


def test_constructor_validation() -> None:
    loader, _ = loader_for()
    for bad in (
        {"cpu_threads": -1},
        {"patience": 0.0},
        {"repetition_penalty": 0.0},
        {"no_repeat_ngram_size": -1},
        {"length_penalty": float("inf")},
    ):
        with pytest.raises(ValueError):
            WhisperEngine(model_loader=loader, **bad)


# --- NativeWhisperEngine ---------------------------------------------------------------


def segment(text: str, start: float, end: float, **scores: float) -> SimpleNamespace:
    values = {"avg_logprob": -0.3, "no_speech_prob": 0.01, "compression_ratio": 1.1, **scores}
    return SimpleNamespace(text=text, start=start, end=end, **values)


def test_native_engine_returns_one_unscored_hypothesis_with_relative_spans(
    window: AudioWindow,
) -> None:
    engine, model = native(
        (segment(" あの、", 0.0, 0.5), segment("VPNではありません。", 0.5, 1.8, avg_logprob=-0.2))
    )
    policy = TranscriptionPolicy(initial_prompt=PROMPT_TEXT, hotwords=HOTWORDS)
    (row,) = run(engine, window, policy)
    assert row.text == "あの、VPNではありません。"
    assert row.rank == 1 and row.score is None and row.score_kind == "unscored"
    assert row.score_domain is None and not row.degenerate
    assert row.spans == (TimedSpan(0, 500, "あの、"), TimedSpan(500, 1800, "VPNではありません。"))
    (call,) = model.transcribe_calls
    assert call["samples"] == 32_000 and call["language"] == "ja" and call["beam_size"] == 5
    assert call["temperature"] == NATIVE_TEMPERATURES
    assert call["condition_on_previous_text"] is False and call["vad_filter"] is False
    assert call["initial_prompt"] == PROMPT_TEXT and call["hotwords"] == "東京、大阪"
    assert row.details["nativeSegments"] == [
        {"avgLogprob": -0.3, "noSpeechProbability": 0.01, "compressionRatio": 1.1},
        {"avgLogprob": -0.2, "noSpeechProbability": 0.01, "compressionRatio": 1.1},
    ]
    assert row.details["language"] == "ja"
    assert "n-best-unavailable" in row.details["policyNotes"]
    serialised = json.dumps(row.as_dict(), ensure_ascii=False)
    for secret in (PROMPT_TEXT, *HOTWORDS):
        assert secret not in serialised


def test_native_engine_flags_loops_without_a_logprob_rule(window: AudioWindow) -> None:
    engine, _model = native((segment("ここで、" * 30, 0.0, 2.6, avg_logprob=-5.0),))
    (row,) = run(engine, window, TranscriptionPolicy(language=None))
    assert row.degenerate
    assert set(row.degenerate_reasons) == {"compression-ratio", "character-budget"}
    assert row.spans == (TimedSpan(0, 2000, "ここで、" * 30),)
    assert row.details["clampedSpanCount"] == 1
    assert row.details["language"] == "ja" and row.details["languagePolicy"] == "auto"


def test_native_engine_silence_and_identity(window: AudioWindow) -> None:
    engine, _model = native(())
    assert run(engine, window) == []
    assert engine.identity.engine == "whisper-native"
    assert engine.identity.model == "large-v3-turbo" and engine.identity.pinned
    capabilities = engine.capabilities
    assert not capabilities.n_best and capabilities.timestamps
    assert capabilities.score_kind == "unscored" and capabilities.languages == ()
    with pytest.raises(UnsupportedPolicy):
        engine.transcribe(window, TranscriptionPolicy(context="議題"))

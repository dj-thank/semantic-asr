"""Qwen3-ASR engine and forced aligner against the v1 contract, with fake runtimes."""

from __future__ import annotations

import hashlib
import json
import sys
import types
import wave
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="engine audio windows are read with NumPy")

from semantic_asr.engines.base import (  # noqa: E402
    AudioWindow,
    Engine,
    TranscriptionPolicy,
    digest_text,
    validate_hypotheses,
)
from semantic_asr.engines.qwen import (  # noqa: E402
    Qwen3ASREngine,
    Qwen3ForcedAligner,
    qwen_language_name,
)
from semantic_asr.revisions import (  # noqa: E402
    QWEN_ASR_MODEL_REVISIONS,
    QWEN_FORCED_ALIGNER_REVISIONS,
    sha256_artifact,
)


class FakeQwenModel:
    def __init__(self, rows: object) -> None:
        self.rows = rows
        self.calls: list[dict] = []

    def transcribe(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return self.rows


class FakeLoader:
    def __init__(self, runtime: object) -> None:
        self.runtime = runtime
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, source: str, **kwargs: object) -> object:
        self.calls.append((source, kwargs))
        return self.runtime


class FakeAlignerModel:
    def __init__(self, tokens: list) -> None:
        self.tokens = tokens
        self.calls: list[dict] = []

    def align(self, **kwargs: object) -> list:
        self.calls.append(kwargs)
        return [self.tokens]


def _row(text: str, language: str | None = "Japanese") -> types.SimpleNamespace:
    return types.SimpleNamespace(text=text, language=language, time_stamps=None)


def _engine(text: str = "学校へ行く", **kwargs: object) -> tuple[Qwen3ASREngine, FakeQwenModel]:
    model = FakeQwenModel([_row(text)])
    loader = FakeLoader(model)
    return Qwen3ASREngine(model_loader=loader, **kwargs), model


def _aligner(tokens: list | None = None) -> tuple[Qwen3ForcedAligner, FakeAlignerModel]:
    runtime = FakeAlignerModel(
        tokens
        if tokens is not None
        else [
            types.SimpleNamespace(text="学校", start_time=0.1, end_time=0.35),
            types.SimpleNamespace(text="へ", start_time=0.35, end_time=0.5),
            {"text": "行く", "start_time": 0.5, "end_time": 0.82},
        ]
    )
    return Qwen3ForcedAligner(aligner_loader=FakeLoader(runtime)), runtime


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    count = 3 * 16000
    ramp = ((np.arange(count) % 1600) - 800).astype("<i2")
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(ramp.tobytes())
    return path


@pytest.fixture
def local_model(tmp_path: Path) -> Path:
    folder = tmp_path / "qwen3-asr-lora-fixture"
    folder.mkdir()
    (folder / "config.json").write_text('{"model_type": "qwen3_asr"}', encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"weights")
    return folder


@pytest.mark.parametrize(
    ("code", "name"),
    [
        ("ja", "Japanese"),
        (" JA ", "Japanese"),
        ("jpn", "Japanese"),
        ("jp", "Japanese"),
        ("Japanese", "Japanese"),
        ("日本語", "Japanese"),
        ("English", "English"),
        (None, None),
        ("", None),
        ("auto", None),
        ("AUTO", None),
    ],
)
def test_language_mapping(code: str | None, name: str | None) -> None:
    assert qwen_language_name(code) == name


def test_hub_model_is_pinned_and_loaded_at_one_revision() -> None:
    model = FakeQwenModel([_row("学校")])
    loader = FakeLoader(model)
    engine = Qwen3ASREngine(model_loader=loader)
    revision = QWEN_ASR_MODEL_REVISIONS["Qwen/Qwen3-ASR-1.7B"]
    assert loader.calls == [
        (
            "Qwen/Qwen3-ASR-1.7B",
            {
                "revision": revision,
                "dtype": "float16",
                "device_map": "cuda:0",
                "max_new_tokens": 512,
            },
        )
    ]
    identity = engine.identity
    assert isinstance(engine, Engine)
    assert identity.engine == "qwen3-asr"
    assert identity.model == "Qwen/Qwen3-ASR-1.7B"
    assert identity.revision == revision and identity.artifact_sha256 is None
    assert identity.runtime.split(";")[0].startswith("qwen-asr==")
    assert [part.split("==")[0] for part in identity.runtime.split(";")] == [
        "qwen-asr",
        "transformers",
        "torch",
    ]
    assert identity.device == "cuda:0" and identity.compute_type == "float16"
    assert identity.settings["maxNewTokens"] == 512
    assert identity.settings["aligner"] is None
    capabilities = engine.capabilities
    assert capabilities.initial_prompt and capabilities.hotwords and capabilities.context_prompt
    assert not capabilities.n_best and not capabilities.timestamps
    assert not capabilities.verbatim_control
    assert capabilities.score_kind == "unscored"
    assert capabilities.languages == ()


def test_unknown_hub_id_without_revision_is_rejected() -> None:
    loader = FakeLoader(FakeQwenModel([]))
    with pytest.raises(ValueError, match="40-character revision"):
        Qwen3ASREngine("someone/qwen3-asr-finetune", model_loader=loader)
    with pytest.raises(ValueError, match="40-character"):
        Qwen3ASREngine("someone/qwen3-asr-finetune", revision="main", model_loader=loader)
    assert loader.calls == []
    engine = Qwen3ASREngine("someone/qwen3-asr-finetune", revision="a" * 40, model_loader=loader)
    assert engine.identity.revision == "a" * 40
    assert loader.calls[0][1]["revision"] == "a" * 40


def test_local_model_is_verified_and_named_by_base_name(local_model: Path) -> None:
    loader = FakeLoader(FakeQwenModel([]))
    digest = sha256_artifact(local_model)
    engine = Qwen3ASREngine(local_model, artifact_sha256=digest, model_loader=loader, dtype="bf16")
    source, kwargs = loader.calls[0]
    assert Path(source) == local_model.resolve()
    assert kwargs["revision"] is None and kwargs["dtype"] == "bfloat16"
    identity = engine.identity
    assert identity.model == "qwen3-asr-lora-fixture"
    assert str(local_model) not in json.dumps(identity.as_dict(), ensure_ascii=False)
    assert identity.artifact_sha256 == digest and identity.revision is None
    assert identity.compute_type == "bfloat16"


def test_local_model_digest_mismatch_or_hub_revision_is_rejected(local_model: Path) -> None:
    loader = FakeLoader(FakeQwenModel([]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        Qwen3ASREngine(local_model, artifact_sha256="0" * 64, model_loader=loader)
    with pytest.raises(ValueError, match="requires its SHA-256"):
        Qwen3ASREngine(local_model, model_loader=loader)
    with pytest.raises(ValueError, match="cannot claim a Hub revision"):
        Qwen3ASREngine(
            local_model,
            revision="a" * 40,
            artifact_sha256=sha256_artifact(local_model),
            model_loader=loader,
        )
    assert loader.calls == []


@pytest.mark.parametrize(
    "options",
    [{"dtype": "int4"}, {"max_new_tokens": 0}, {"max_new_tokens": True}],
)
def test_invalid_runtime_options_are_rejected(options: dict) -> None:
    loader = FakeLoader(FakeQwenModel([]))
    with pytest.raises((TypeError, ValueError)):
        Qwen3ASREngine(model_loader=loader, **options)
    assert loader.calls == []


def test_context_composition_never_leaks_raw_conditioning(audio: Path) -> None:
    engine, model = _engine()
    policy = TranscriptionPolicy(
        context="会議: 来年度予算",
        initial_prompt="前回の議事録より",
        hotwords=("山田太郎", "鈴木花子"),
    )
    window = AudioWindow(str(audio), 250, 1250)
    (row,) = validate_hypotheses(
        engine.transcribe(window, policy), capabilities=engine.capabilities, window=window
    )
    expected = "会議: 来年度予算\n前回の議事録より\n固有名詞候補: 山田太郎、鈴木花子"
    (call,) = model.calls
    assert call["context"] == expected
    assert call["language"] == "Japanese"
    assert call["return_time_stamps"] is False
    samples, rate = call["audio"]
    assert rate == 16000
    assert np.array_equal(samples, window.samples())
    assert row.text == "学校へ行く" and row.rank == 1 and row.score is None
    assert row.spans == ()
    assert row.details == {
        "detectedLanguage": "Japanese",
        "contextSha256": digest_text(expected),
        "alignerUsed": False,
        "sampleCount": 16000,
        "audioWindowSha256": hashlib.sha256(samples.astype("<f4").tobytes()).hexdigest(),
    }
    stored = json.dumps(row.as_dict(), ensure_ascii=False) + json.dumps(
        engine.identity.as_dict(), ensure_ascii=False
    )
    for raw in ("来年度予算", "前回の議事録", "山田太郎", "鈴木花子", "固有名詞候補"):
        assert raw not in stored


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        (TranscriptionPolicy(), ""),
        (TranscriptionPolicy(hotwords=("山田",)), "固有名詞候補: 山田"),
        (TranscriptionPolicy(initial_prompt="議事録"), "議事録"),
        (TranscriptionPolicy(context="背景", hotwords=("A", "B")), "背景\n固有名詞候補: A、B"),
    ],
)
def test_context_includes_only_non_empty_parts(
    audio: Path, policy: TranscriptionPolicy, expected: str
) -> None:
    engine, model = _engine()
    (row,) = engine.transcribe(AudioWindow(str(audio), 0, 1000), policy)
    assert model.calls[0]["context"] == expected
    assert row.details["contextSha256"] == digest_text(expected)


def test_automatic_language_detection(audio: Path) -> None:
    model = FakeQwenModel({"text": "hello", "language": "English"})
    engine = Qwen3ASREngine(model_loader=FakeLoader(model))
    (row,) = engine.transcribe(AudioWindow(str(audio), 0, 1000), TranscriptionPolicy(language=None))
    assert model.calls[0]["language"] is None
    assert row.details["detectedLanguage"] == "English"


@pytest.mark.parametrize("text", ["", "  \n"])
def test_empty_transcript_returns_no_hypothesis(audio: Path, text: str) -> None:
    engine, _ = _engine(text)
    assert engine.transcribe(AudioWindow(str(audio), 0, 1000), TranscriptionPolicy()) == []


def test_several_transcripts_for_one_window_are_an_error(audio: Path) -> None:
    model = FakeQwenModel([_row("一"), _row("二")])
    engine = Qwen3ASREngine(model_loader=FakeLoader(model))
    with pytest.raises(RuntimeError, match="2 transcripts"):
        engine.transcribe(AudioWindow(str(audio), 0, 1000), TranscriptionPolicy())


def test_windows_over_30_seconds_or_without_audio_are_refused(audio: Path) -> None:
    engine, model = _engine()
    with pytest.raises(ValueError, match="at most 30000 ms"):
        engine.transcribe(AudioWindow(str(audio), 0, 30_001), TranscriptionPolicy())
    with pytest.raises(ValueError, match="empty"):
        engine.transcribe(AudioWindow(str(audio), 4_000, 5_000), TranscriptionPolicy())
    assert model.calls == []


def test_aligner_is_pinned_and_recorded_in_the_engine_identity() -> None:
    aligner, _ = _aligner()
    assert aligner.identity.engine == "qwen3-forced-aligner"
    assert aligner.identity.model == "Qwen/Qwen3-ForcedAligner-0.6B"
    assert aligner.identity.revision == QWEN_FORCED_ALIGNER_REVISIONS[aligner.identity.model]
    engine, _ = _engine(aligner=aligner)
    assert engine.capabilities.timestamps
    assert engine.identity.settings["aligner"] == aligner.identity.as_dict()


def test_aligner_spans_are_window_relative(audio: Path) -> None:
    aligner, runtime = _aligner()
    engine, _ = _engine(aligner=aligner)
    window = AudioWindow(str(audio), 1_000, 2_000)
    (row,) = validate_hypotheses(
        engine.transcribe(window, TranscriptionPolicy()),
        capabilities=engine.capabilities,
        window=window,
    )
    assert [(span.start_ms, span.end_ms, span.text) for span in row.spans] == [
        (100, 350, "学校"),
        (350, 500, "へ"),
        (500, 820, "行く"),
    ]
    assert row.details["alignerUsed"] is True
    (call,) = runtime.calls
    assert call["text"] == "学校へ行く"
    assert call["language"] == "Japanese"
    samples, rate = call["audio"]
    assert rate == 16000 and np.array_equal(samples, window.samples())


def test_aligner_falls_back_to_the_detected_language(audio: Path) -> None:
    aligner, runtime = _aligner()
    engine, _ = _engine(aligner=aligner)
    engine.transcribe(AudioWindow(str(audio), 0, 1000), TranscriptionPolicy(language=None))
    assert runtime.calls[0]["language"] == "Japanese"


def test_aligner_accepts_result_objects_with_items(audio: Path) -> None:
    item = types.SimpleNamespace(text="学校", start_time=0.0, end_time=0.25)
    runtime = types.SimpleNamespace(
        align=lambda **kwargs: [types.SimpleNamespace(items=[item])],
    )
    aligner = Qwen3ForcedAligner(aligner_loader=FakeLoader(runtime))
    spans = aligner.align(AudioWindow(str(audio), 0, 1000), "学校", language="ja")
    assert [(span.start_ms, span.end_ms, span.text) for span in spans] == [(0, 250, "学校")]


def test_aligner_refuses_empty_text_unknown_language_and_no_tokens(audio: Path) -> None:
    window = AudioWindow(str(audio), 0, 1000)
    aligner, runtime = _aligner()
    with pytest.raises(ValueError, match="text"):
        aligner.align(window, "  ", language="ja")
    with pytest.raises(ValueError, match="language"):
        aligner.align(window, "学校", language=None)
    assert runtime.calls == []
    empty, _ = _aligner([types.SimpleNamespace(text=None, start_time=0.0, end_time=0.1)])
    with pytest.raises(RuntimeError, match="no tokens"):
        empty.align(window, "学校", language="ja")


def test_local_aligner_requires_its_digest(tmp_path: Path) -> None:
    folder = tmp_path / "aligner-fixture"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"aligner")
    loader = FakeLoader(FakeAlignerModel([]))
    with pytest.raises(ValueError, match="SHA-256"):
        Qwen3ForcedAligner(folder, aligner_loader=loader)
    aligner = Qwen3ForcedAligner(
        folder, artifact_sha256=sha256_artifact(folder), aligner_loader=loader
    )
    assert aligner.identity.model == "aligner-fixture"
    assert loader.calls[0][1]["revision"] is None


def test_missing_qwen_runtime_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "qwen_asr", None)
    with pytest.raises(RuntimeError, match="'qwen' extra"):
        Qwen3ASREngine()
    with pytest.raises(RuntimeError, match="'qwen' extra"):
        Qwen3ForcedAligner()


def test_default_loader_downloads_the_pinned_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[tuple[str, dict]] = []
    downloads: list[dict] = []

    class FakeRuntime:
        @staticmethod
        def from_pretrained(path: str, **kwargs: object) -> FakeQwenModel:
            loaded.append((path, kwargs))
            return FakeQwenModel([])

    def snapshot_download(**kwargs: object) -> str:
        downloads.append(kwargs)
        return "/snapshots/qwen"

    monkeypatch.setitem(sys.modules, "qwen_asr", types.SimpleNamespace(Qwen3ASRModel=FakeRuntime))
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download)
    )
    Qwen3ASREngine(dtype="auto", device_map="cpu")
    assert downloads == [
        {
            "repo_id": "Qwen/Qwen3-ASR-1.7B",
            "revision": QWEN_ASR_MODEL_REVISIONS["Qwen/Qwen3-ASR-1.7B"],
        }
    ]
    assert loaded == [
        (
            "/snapshots/qwen",
            {"device_map": "cpu", "max_inference_batch_size": 1, "max_new_tokens": 512},
        )
    ]

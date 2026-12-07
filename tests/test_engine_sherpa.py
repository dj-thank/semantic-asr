"""sherpa-onnx engines against the v1 contract; a fake recognizer, so no accuracy claim."""

from __future__ import annotations

import hashlib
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
    UnsupportedPolicy,
    validate_hypotheses,
)
from semantic_asr.engines.sherpa import (  # noqa: E402
    ParakeetJapaneseEngine,
    ReazonSpeechK2Engine,
    decode_samples,
)
from semantic_asr.revisions import sha256_artifact  # noqa: E402

REAZON_FILES = (
    "encoder-epoch-99-avg-1.int8.onnx",
    "decoder-epoch-99-avg-1.int8.onnx",
    "joiner-epoch-99-avg-1.int8.onnx",
)


class FakeStream:
    def __init__(self, text: str) -> None:
        self.result = types.SimpleNamespace(text=text)
        self.waveforms: list[tuple[int, object]] = []

    def accept_waveform(self, rate: int, samples: object) -> None:
        self.waveforms.append((rate, samples))


class FakeRecognizer:
    def __init__(self, text: str) -> None:
        self.text = text
        self.streams: list[FakeStream] = []
        self.decoded: list[FakeStream] = []

    def create_stream(self) -> FakeStream:
        stream = FakeStream(self.text)
        self.streams.append(stream)
        return stream

    def decode_stream(self, stream: FakeStream) -> None:
        self.decoded.append(stream)


class FakeFactory:
    def __init__(self, text: str = "えー、えー学校を行く") -> None:
        self.recognizer = FakeRecognizer(text)
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, constructor: str, /, **kwargs: object) -> FakeRecognizer:
        self.calls.append((constructor, kwargs))
        return self.recognizer


def _write_wav(path: Path, seconds: float = 2.0) -> Path:
    count = int(seconds * 16000)
    ramp = ((np.arange(count) % 2000) - 1000).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(ramp.tobytes())
    return path


def _model_dir(root: Path, names: tuple[str, ...]) -> Path:
    folder = root / "sherpa-model-fixture"
    folder.mkdir(parents=True)
    for name in names:
        (folder / name).write_bytes(name.encode("utf-8"))
    (folder / "tokens.txt").write_text("<blk> 0\nあ 1\n", encoding="utf-8")
    return folder


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    return _write_wav(tmp_path / "audio.wav")


@pytest.fixture
def reazon_dir(tmp_path: Path) -> Path:
    return _model_dir(tmp_path, REAZON_FILES)


def _reazon(folder: Path, factory: FakeFactory, **kwargs: object) -> ReazonSpeechK2Engine:
    return ReazonSpeechK2Engine(
        folder,
        artifact_sha256=sha256_artifact(folder),
        recognizer_factory=factory,
        **kwargs,
    )


def test_reazon_recognizer_settings_match_the_hayamimi_route(reazon_dir: Path) -> None:
    factory = FakeFactory()
    _reazon(reazon_dir, factory, cpu_threads=3)
    assert len(factory.calls) == 1
    constructor, kwargs = factory.calls[0]
    assert constructor == "from_transducer"
    assert {key: Path(kwargs[key]).name for key in ("encoder", "decoder", "joiner")} == {
        "encoder": REAZON_FILES[0],
        "decoder": REAZON_FILES[1],
        "joiner": REAZON_FILES[2],
    }
    assert Path(kwargs["tokens"]).name == "tokens.txt"
    assert kwargs["num_threads"] == 3
    assert kwargs["decoding_method"] == "modified_beam_search"
    assert kwargs["max_active_paths"] == 4
    assert kwargs["modeling_unit"] == "cjkchar"
    assert kwargs["hotwords_score"] == 2.0
    assert kwargs["provider"] == "cpu"


def test_reazon_identity_is_pinned_and_path_free(reazon_dir: Path) -> None:
    engine = _reazon(reazon_dir, FakeFactory())
    identity = engine.identity
    assert isinstance(engine, Engine)
    assert identity.engine == "reazon"
    assert identity.model == "sherpa-model-fixture"
    assert str(reazon_dir) not in str(identity.as_dict())
    assert identity.artifact_sha256 == sha256_artifact(reazon_dir)
    assert identity.revision is None and identity.pinned
    assert identity.runtime.startswith("sherpa-onnx==")
    assert identity.device == "cpu" and identity.compute_type == "int8"
    assert identity.settings == {
        "decodingMethod": "modified_beam_search",
        "maxActivePaths": 4,
        "modelingUnit": "cjkchar",
        "cpuThreads": 2,
        "labelSetSha256": hashlib.sha256((reazon_dir / "tokens.txt").read_bytes()).hexdigest(),
    }
    capabilities = engine.capabilities
    assert capabilities.languages == ("ja",)
    assert capabilities.score_kind == "unscored"
    assert not any(
        (
            capabilities.n_best,
            capabilities.timestamps,
            capabilities.initial_prompt,
            capabilities.hotwords,
            capabilities.context_prompt,
            capabilities.verbatim_control,
        )
    )


def test_reazon_one_best_window_output_passes_the_contract(reazon_dir: Path, audio: Path) -> None:
    factory = FakeFactory()
    engine = _reazon(reazon_dir, factory)
    window = AudioWindow(str(audio), 250, 750)
    hypotheses = engine.transcribe(window, TranscriptionPolicy())
    rows = validate_hypotheses(hypotheses, capabilities=engine.capabilities, window=window)
    assert len(rows) == 1
    row = rows[0]
    assert row.text == "えー、えー学校を行く"
    assert row.rank == 1 and row.score is None and row.score_kind == "unscored"
    assert row.spans == ()
    samples = window.samples()
    assert row.details == {
        "decodingMethod": "modified_beam_search",
        "sampleCount": 8000,
        "audioWindowSha256": hashlib.sha256(samples.astype("<f4").tobytes()).hexdigest(),
    }
    (stream,) = factory.recognizer.decoded
    ((rate, fed),) = stream.waveforms
    assert rate == 16000
    assert np.array_equal(fed, samples)


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_decode_is_not_invented_speech(reazon_dir: Path, audio: Path, text: str) -> None:
    engine = _reazon(reazon_dir, FakeFactory(text))
    assert engine.transcribe(AudioWindow(str(audio), 0, 1000), TranscriptionPolicy()) == []


@pytest.mark.parametrize("missing", [*REAZON_FILES, "tokens.txt"])
def test_reazon_missing_asset_is_rejected(tmp_path: Path, missing: str) -> None:
    folder = _model_dir(tmp_path, REAZON_FILES)
    (folder / missing).unlink()
    factory = FakeFactory()
    with pytest.raises(ValueError):
        _reazon(folder, factory)
    assert factory.calls == []


def test_reazon_duplicate_or_empty_assets_are_rejected(tmp_path: Path) -> None:
    folder = _model_dir(tmp_path, (*REAZON_FILES, "encoder-epoch-10-avg-1.int8.onnx"))
    with pytest.raises(ValueError, match="exactly one encoder"):
        _reazon(folder, FakeFactory())
    (folder / "encoder-epoch-10-avg-1.int8.onnx").unlink()
    (folder / "tokens.txt").write_bytes(b"")
    with pytest.raises(ValueError, match="tokens"):
        _reazon(folder, FakeFactory())


def test_sha256_mismatch_is_rejected_before_the_recognizer_loads(reazon_dir: Path) -> None:
    factory = FakeFactory()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ReazonSpeechK2Engine(reazon_dir, artifact_sha256="0" * 64, recognizer_factory=factory)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ParakeetJapaneseEngine(reazon_dir, artifact_sha256="0" * 64, recognizer_factory=factory)
    assert factory.calls == []


def test_missing_model_directory_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ReazonSpeechK2Engine(
            tmp_path / "absent", artifact_sha256="0" * 64, recognizer_factory=FakeFactory()
        )


@pytest.mark.parametrize("threads", [0, -1, True, 1.5])
def test_cpu_threads_must_be_a_positive_integer(reazon_dir: Path, threads: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        _reazon(reazon_dir, FakeFactory(), cpu_threads=threads)


def test_missing_sherpa_runtime_names_the_extra(
    reazon_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "sherpa_onnx", None)
    with pytest.raises(RuntimeError, match="'sherpa' extra"):
        ReazonSpeechK2Engine(reazon_dir, artifact_sha256=sha256_artifact(reazon_dir))


def test_default_factory_uses_the_offline_recognizer(
    reazon_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict] = []
    recognizer = FakeRecognizer("学校")

    def from_transducer(**kwargs: object) -> FakeRecognizer:
        calls.append(kwargs)
        return recognizer

    fake = types.SimpleNamespace(
        OfflineRecognizer=types.SimpleNamespace(from_transducer=from_transducer)
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake)
    ReazonSpeechK2Engine(reazon_dir, artifact_sha256=sha256_artifact(reazon_dir))
    assert len(calls) == 1 and calls[0]["decoding_method"] == "modified_beam_search"


POLICY_REFUSALS = [
    {"hotwords": ("学校",)},
    {"initial_prompt": "前回の会議"},
    {"context": "会議の議事録"},
    {"language": "en"},
    {"language": None},
]


@pytest.mark.parametrize("options", POLICY_REFUSALS)
def test_sherpa_engines_refuse_conditioning_they_cannot_honour(
    tmp_path: Path, audio: Path, options: dict
) -> None:
    reazon_factory = FakeFactory()
    parakeet_factory = FakeFactory()
    engines = [
        _reazon(_model_dir(tmp_path / "reazon", REAZON_FILES), reazon_factory),
        _parakeet(_model_dir(tmp_path / "parakeet", ("model.int8.onnx",)), parakeet_factory),
    ]
    window = AudioWindow(str(audio), 0, 1000)
    for engine in engines:
        with pytest.raises(UnsupportedPolicy):
            engine.transcribe(window, TranscriptionPolicy(**options))
    assert reazon_factory.recognizer.streams == []
    assert parakeet_factory.recognizer.streams == []


def test_soft_limits_are_not_refused(reazon_dir: Path, audio: Path) -> None:
    engine = _reazon(reazon_dir, FakeFactory())
    policy = TranscriptionPolicy(beam_size=8, hypotheses=5, verbatim=True)
    assert len(engine.transcribe(AudioWindow(str(audio), 0, 1000), policy)) == 1


def test_windows_over_30_seconds_or_without_audio_are_refused(
    reazon_dir: Path, audio: Path
) -> None:
    factory = FakeFactory()
    engine = _reazon(reazon_dir, factory)
    with pytest.raises(ValueError, match="at most 30000 ms"):
        engine.transcribe(AudioWindow(str(audio), 0, 30_001), TranscriptionPolicy())
    with pytest.raises(ValueError, match="empty"):
        engine.transcribe(AudioWindow(str(audio), 5_000, 6_000), TranscriptionPolicy())
    assert factory.recognizer.streams == []


def test_decode_samples_feeds_16khz_and_strips() -> None:
    recognizer = FakeRecognizer("  学校  ")
    samples = np.zeros(160, dtype=np.float32)
    assert decode_samples(recognizer, samples) == "学校"
    assert recognizer.streams[0].waveforms[0][0] == 16000
    assert recognizer.decoded == recognizer.streams


# --- Parakeet --------------------------------------------------------------------------


def _parakeet(folder: Path, factory: FakeFactory, **kwargs: object) -> ParakeetJapaneseEngine:
    return ParakeetJapaneseEngine(
        folder,
        artifact_sha256=sha256_artifact(folder),
        recognizer_factory=factory,
        **kwargs,
    )


def test_parakeet_single_model_file_is_nemo_ctc(tmp_path: Path, audio: Path) -> None:
    folder = _model_dir(tmp_path, ("model.int8.onnx",))
    factory = FakeFactory("今日は")
    engine = _parakeet(folder, factory)
    ((constructor, kwargs),) = factory.calls
    assert constructor == "from_nemo_ctc"
    assert Path(kwargs["model"]).name == "model.int8.onnx"
    assert Path(kwargs["tokens"]).name == "tokens.txt"
    assert kwargs["num_threads"] == 2
    assert kwargs["decoding_method"] == "greedy_search"
    assert kwargs["provider"] == "cpu"
    identity = engine.identity
    assert identity.engine == "parakeet"
    assert identity.model == "sherpa-model-fixture"
    assert identity.compute_type == "int8"
    assert identity.settings["modelKind"] == "nemo-ctc"
    assert identity.settings["decodingMethod"] == "greedy_search"
    window = AudioWindow(str(audio), 1000, 2000)
    rows = validate_hypotheses(
        engine.transcribe(window, TranscriptionPolicy()),
        capabilities=engine.capabilities,
        window=window,
    )
    assert [row.text for row in rows] == ["今日は"]
    assert rows[0].details["decodingMethod"] == "greedy_search"
    assert rows[0].details["sampleCount"] == 16000


def test_parakeet_encoder_decoder_joiner_is_nemo_transducer(tmp_path: Path) -> None:
    folder = _model_dir(tmp_path, ("encoder.onnx", "decoder.onnx", "joiner.onnx"))
    factory = FakeFactory()
    engine = _parakeet(folder, factory, cpu_threads=4)
    ((constructor, kwargs),) = factory.calls
    assert constructor == "from_transducer"
    assert {key: Path(kwargs[key]).name for key in ("encoder", "decoder", "joiner")} == {
        "encoder": "encoder.onnx",
        "decoder": "decoder.onnx",
        "joiner": "joiner.onnx",
    }
    assert kwargs["model_type"] == "nemo_transducer"
    assert kwargs["decoding_method"] == "greedy_search"
    assert kwargs["num_threads"] == 4
    assert engine.identity.settings["modelKind"] == "nemo-transducer"
    assert engine.identity.settings["cpuThreads"] == 4
    assert engine.identity.compute_type is None


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (("model.onnx", "encoder.onnx", "decoder.onnx", "joiner.onnx"), "ambiguous"),
        (("model.onnx", "joiner.onnx"), "ambiguous"),
        (("model.onnx", "model.int8.onnx"), "exactly one Parakeet CTC model"),
        (("encoder.onnx", "decoder.onnx"), "exactly one Parakeet joiner"),
        (("encoder.onnx", "encoder.int8.onnx", "decoder.onnx", "joiner.onnx"), "encoder"),
        ((), "no Parakeet model"),
    ],
)
def test_parakeet_layout_must_be_unambiguous(
    tmp_path: Path, names: tuple[str, ...], message: str
) -> None:
    folder = _model_dir(tmp_path, names)
    factory = FakeFactory()
    with pytest.raises(ValueError, match=message):
        _parakeet(folder, factory)
    assert factory.calls == []


def test_parakeet_requires_tokens(tmp_path: Path) -> None:
    folder = _model_dir(tmp_path, ("model.onnx",))
    (folder / "tokens.txt").unlink()
    with pytest.raises(ValueError, match="tokens"):
        _parakeet(folder, FakeFactory())

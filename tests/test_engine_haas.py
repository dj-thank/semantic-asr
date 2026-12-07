"""Haas engine against the v1 contract; a fake haas_asr runtime, so no accuracy claim."""

from __future__ import annotations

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
    UnsupportedPolicy,
    validate_hypotheses,
)
from semantic_asr.engines.haas import HAAS_MODEL_REVISIONS, HaasEngine  # noqa: E402
from semantic_asr.revisions import sha256_artifact  # noqa: E402

COMMIT = "0123456789abcdef0123456789abcdef01234567"


class FakeVocabulary:
    """Like ``haas_asr.Vocabulary(words, *, alpha=2.0)``: written form -> readings."""

    def __init__(self, words, *, alpha=2.0):
        self.words = {text: tuple(readings) for text, readings in words.items()}
        self.alpha = alpha

    def __bool__(self) -> bool:
        return bool(self.words)


class FakeHaas:
    """Stands in for the ``haas_asr`` module: ``load_model``, ``transcribe``, ``Vocabulary``."""

    Vocabulary = FakeVocabulary

    def __init__(self, text: str = "haasの新しいモデルです") -> None:
        self.text = text
        self.model = object()
        self.loads: list[dict] = []
        self.calls: list[dict] = []

    def load_model(self, model, *, device="cuda", dtype="auto"):
        self.loads.append({"model": model, "device": device, "dtype": dtype})
        return self.model

    def transcribe(self, model, audios, *, batch_size=64, vocabulary=None, guard=True):
        assert model is self.model
        audios = list(audios)
        self.calls.append(
            {"audios": audios, "batch_size": batch_size, "vocabulary": vocabulary, "guard": guard}
        )
        return [self.text for _ in audios]


def _write_wav(path: Path, seconds: float = 2.0) -> Path:
    count = int(seconds * 16000)
    ramp = ((np.arange(count) % 2000) - 1000).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(ramp.tobytes())
    return path


def _local_model(tmp_path: Path) -> tuple[Path, str]:
    directory = tmp_path / "Haas-ja-v1.0"
    directory.mkdir()
    (directory / "Haas-ja-v1.0.nemo").write_bytes(b"not a real checkpoint")
    return directory, sha256_artifact(directory)


def _engine(tmp_path: Path, runtime: FakeHaas, **kwargs) -> HaasEngine:
    directory, digest = _local_model(tmp_path)
    return HaasEngine(directory, artifact_sha256=digest, runtime=runtime, **kwargs)


def _window(tmp_path: Path, seconds: float = 2.0) -> AudioWindow:
    path = _write_wav(tmp_path / "clip.wav", seconds)
    return AudioWindow(str(path), 0, int(seconds * 1000))


def test_no_hub_revision_is_known_offline() -> None:
    assert HAAS_MODEL_REVISIONS == {}


def test_hub_id_without_revision_is_rejected_before_loading() -> None:
    runtime = FakeHaas()
    with pytest.raises(ValueError, match="revision"):
        HaasEngine(runtime=runtime)
    with pytest.raises(ValueError, match="revision"):
        HaasEngine("dena-ai/Haas-ja-v1.0-dialogue", runtime=runtime)
    assert runtime.loads == []


def test_hub_id_loads_the_nemo_file_of_the_exact_commit(tmp_path: Path, monkeypatch) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "Haas-ja-v1.0.nemo").write_bytes(b"checkpoint")
    downloads: list[dict] = []

    def snapshot_download(**kwargs):
        downloads.append(kwargs)
        return str(snapshot)

    hub = types.SimpleNamespace(snapshot_download=snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    runtime = FakeHaas()
    engine = HaasEngine(revision=COMMIT, runtime=runtime)

    assert downloads == [
        {
            "repo_id": "third-intelligence/Haas-ja-v1.0",
            "revision": COMMIT,
            "allow_patterns": ["*.nemo"],
        }
    ]
    assert runtime.loads == [
        {"model": str(snapshot / "Haas-ja-v1.0.nemo"), "device": "cuda", "dtype": "auto"}
    ]
    assert engine.identity.model == "third-intelligence/Haas-ja-v1.0"
    assert engine.identity.revision == COMMIT
    assert engine.identity.pinned


def test_local_directory_needs_its_matching_sha256(tmp_path: Path) -> None:
    directory, digest = _local_model(tmp_path)
    runtime = FakeHaas()
    with pytest.raises(ValueError, match="SHA-256"):
        HaasEngine(directory, runtime=runtime)
    with pytest.raises(ValueError, match="mismatch"):
        HaasEngine(directory, artifact_sha256="0" * 64, runtime=runtime)
    with pytest.raises(ValueError, match="Hub revision"):
        HaasEngine(directory, revision=COMMIT, artifact_sha256=digest, runtime=runtime)
    assert runtime.loads == []

    engine = HaasEngine(directory, artifact_sha256=digest, device="cuda:1", runtime=runtime)
    assert runtime.loads == [
        {
            "model": str(directory.resolve() / "Haas-ja-v1.0.nemo"),
            "device": "cuda:1",
            "dtype": "auto",
        }
    ]
    identity = engine.identity
    assert identity.model == "Haas-ja-v1.0"
    assert str(tmp_path) not in json.dumps(identity.as_dict(), ensure_ascii=False)
    assert identity.artifact_sha256 == digest
    assert identity.revision is None
    assert identity.engine == "haas"
    assert identity.device == "cuda:1"
    assert identity.compute_type == "auto"
    assert identity.runtime is not None and identity.runtime.startswith("haas-asr==")
    assert "nemo-toolkit==" in identity.runtime and "torch==" in identity.runtime


def test_local_directory_must_hold_exactly_one_nemo_file(tmp_path: Path) -> None:
    directory, _ = _local_model(tmp_path)
    (directory / "other.nemo").write_bytes(b"second checkpoint")
    with pytest.raises(ValueError, match="exactly one .nemo"):
        HaasEngine(directory, artifact_sha256=sha256_artifact(directory), runtime=FakeHaas())


def test_capabilities_and_settings(tmp_path: Path) -> None:
    engine = _engine(tmp_path, FakeHaas(), batch_size=8, vocabulary_alpha=3.0, guard=False)
    assert isinstance(engine, Engine)
    capabilities = engine.capabilities
    assert capabilities.hotwords
    assert not (capabilities.n_best or capabilities.timestamps or capabilities.initial_prompt)
    assert not (capabilities.context_prompt or capabilities.verbatim_control)
    assert capabilities.score_kind == "unscored"
    assert capabilities.languages == ("ja",)
    assert engine.identity.settings == {
        "batchSize": 8,
        "vocabularyAlpha": 3.0,
        "guard": False,
        "decoding": "greedy",
        "readingsSha256": None,
    }


def test_named_dtype_is_passed_as_a_torch_dtype(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(float32="torch.float32"))
    runtime = FakeHaas()
    engine = _engine(tmp_path, runtime, dtype="float32")
    assert runtime.loads[0]["dtype"] == "torch.float32"
    assert engine.identity.compute_type == "float32"
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="dtype"):
        _engine(other, runtime, dtype="int8")


def test_missing_runtime_names_the_extra(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "haas_asr", None)
    directory, digest = _local_model(tmp_path)
    with pytest.raises(RuntimeError, match="'haas' extra"):
        HaasEngine(directory, artifact_sha256=digest)


def test_one_best_text_is_returned_unchanged_and_batch_size_passed_through(
    tmp_path: Path,
) -> None:
    runtime = FakeHaas(text="haasの新しいモデル、えー、です")
    engine = _engine(tmp_path, runtime, batch_size=4)
    window = _window(tmp_path)
    rows = validate_hypotheses(
        engine.transcribe(window, TranscriptionPolicy()),
        capabilities=engine.capabilities,
        window=window,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row.text == "haasの新しいモデル、えー、です"  # no case or punctuation changes
    assert row.rank == 1
    assert row.score is None and row.score_kind == "unscored"
    assert row.spans == ()
    assert row.details["hotwordCount"] == 0
    assert row.details["vocabularySha256"] is None
    assert row.details["guardRedecode"] is False
    assert row.details["sampleCount"] == 32000
    (call,) = runtime.calls
    assert call["batch_size"] == 4
    assert call["vocabulary"] is None
    assert call["guard"] is True
    (audio,) = call["audios"]
    assert audio.dtype == np.float32 and audio.shape == (32000,)


def test_empty_output_is_no_hypothesis(tmp_path: Path) -> None:
    engine = _engine(tmp_path, FakeHaas(text=""))
    assert engine.transcribe(_window(tmp_path), TranscriptionPolicy()) == []


def test_hotwords_become_a_vocabulary_with_readings(tmp_path: Path) -> None:
    runtime = FakeHaas(text="Haasさん、有難う")
    readings = {"Haas": ["ハース", "ハウス"], "AIモデル": [], "有難う": "ありがとう"}
    engine = _engine(tmp_path, runtime, readings=readings, vocabulary_alpha=2.5)
    policy = TranscriptionPolicy(hotwords=("Haas", "ありがとう", "サード", "AIモデル", "有難う"))
    (row,) = engine.transcribe(_window(tmp_path), policy)

    vocabulary = runtime.calls[0]["vocabulary"]
    assert isinstance(vocabulary, FakeVocabulary)
    assert vocabulary.alpha == 2.5
    assert vocabulary.words == {
        "Haas": ("ハース", "ハウス"),
        "ありがとう": ("アリガトウ",),  # kana is its own reading, in katakana
        "サード": ("サード",),
        "AIモデル": (),  # declared as written as listed
        "有難う": ("ありがとう",),
    }
    assert runtime.calls[0]["guard"] is True
    assert row.text == "Haasさん、有難う"
    assert row.details["hotwordCount"] == 5
    assert row.details["surfaceOnlyHotwordCount"] == 1
    assert row.details["guardRedecode"] is True
    assert len(row.details["vocabularySha256"]) == 64
    assert len(engine.identity.settings["readingsSha256"]) == 64

    # The model is named Haas-ja-v1.0, so check what the hotwords could reach.
    provenance = json.dumps([row.details, engine.identity.settings], ensure_ascii=False)
    for word in ("Haas", "ハース", "ありがとう", "アリガトウ", "サード", "AIモデル", "有難う"):
        assert word not in provenance

    reordered = TranscriptionPolicy(hotwords=("有難う", "AIモデル", "サード", "ありがとう", "Haas"))
    (again,) = engine.transcribe(_window(tmp_path), reordered)
    assert again.details["vocabularySha256"] == row.details["vocabularySha256"]


def test_guard_off_is_recorded(tmp_path: Path) -> None:
    runtime = FakeHaas()
    engine = _engine(tmp_path, runtime, guard=False)
    (row,) = engine.transcribe(_window(tmp_path), TranscriptionPolicy(hotwords=("ハース",)))
    assert runtime.calls[0]["guard"] is False
    assert row.details["guardRedecode"] is False


def test_hotword_without_a_reading_is_refused_before_decoding(tmp_path: Path) -> None:
    runtime = FakeHaas()
    engine = _engine(tmp_path, runtime, readings={"Haas": ["ハース"]})
    policy = TranscriptionPolicy(hotwords=("Haas", "東京", "OpenAI"))
    with pytest.raises(UnsupportedPolicy, match="東京") as raised:
        engine.transcribe(_window(tmp_path), policy)
    assert "OpenAI" in str(raised.value)
    assert "'Haas'" not in str(raised.value)
    assert runtime.calls == []


def test_blank_readings_are_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="blank"):
        _engine(tmp_path, FakeHaas(), readings={"Haas": [" ", ""]})


def test_window_longer_than_30_s_is_refused(tmp_path: Path) -> None:
    runtime = FakeHaas()
    engine = _engine(tmp_path, runtime)
    path = _write_wav(tmp_path / "long.wav", 31.0)
    with pytest.raises(ValueError, match="30000 ms"):
        engine.transcribe(AudioWindow(str(path), 0, 30_001), TranscriptionPolicy())
    (row,) = engine.transcribe(AudioWindow(str(path), 0, 30_000), TranscriptionPolicy())
    assert row.details["sampleCount"] == 480_000
    assert len(runtime.calls) == 1


def test_window_past_the_end_of_the_audio_is_refused(tmp_path: Path) -> None:
    runtime = FakeHaas()
    engine = _engine(tmp_path, runtime)
    path = _write_wav(tmp_path / "short.wav", 1.0)
    with pytest.raises(ValueError, match="empty"):
        engine.transcribe(AudioWindow(str(path), 2_000, 3_000), TranscriptionPolicy())
    assert runtime.calls == []


@pytest.mark.parametrize("language", ["en", None])
def test_non_japanese_language_is_refused(tmp_path: Path, language: str | None) -> None:
    runtime = FakeHaas()
    engine = _engine(tmp_path, runtime)
    with pytest.raises(UnsupportedPolicy):
        engine.transcribe(_window(tmp_path), TranscriptionPolicy(language=language))
    assert runtime.calls == []


@pytest.mark.parametrize(
    "policy",
    [TranscriptionPolicy(initial_prompt="会議"), TranscriptionPolicy(context="前の文")],
)
def test_prompts_are_refused(tmp_path: Path, policy: TranscriptionPolicy) -> None:
    runtime = FakeHaas()
    with pytest.raises(UnsupportedPolicy):
        _engine(tmp_path, runtime).transcribe(_window(tmp_path), policy)
    assert runtime.calls == []

"""LLM-jp-4 speech LLM engine against the v1 contract; fake runtime, so no accuracy claim."""

from __future__ import annotations

import contextlib
import sys
import types
import wave
from collections.abc import Iterator
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="engine audio windows are read with NumPy")

from semantic_asr.engines.base import (  # noqa: E402
    AudioWindow,
    Engine,
    TranscriptionPolicy,
    UnsupportedPolicy,
    digest_text,
    validate_hypotheses,
)
from semantic_asr.engines.speechllm import (  # noqa: E402
    CARD_PROMPT,
    LEGACY_EVAL_PROMPT,
    LLMJP_SPEECH_REVISIONS,
    LlmJpSpeechEngine,
)
from semantic_asr.revisions import sha256_artifact  # noqa: E402

MODEL = "Atotti/llm-jp-4-8b-speech-asr"
ENCODER = "openai/whisper-large-v3"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
ENCODER_COMMIT = "fedcba9876543210fedcba9876543210fedcba98"
EOS = 2
SNAPSHOT = "/snapshots/whisper-large-v3"

# Copied from ja-speech-llm b04d506: validate.py:37-43 and tools/eval_jsut.py:55.
REFERENCE_CARD_PROMPT = """あなたは音声を理解できるAIアシスタントです。

<|reserved_343|><|reserved_342|>### 指示:
音声を書き起こしてください。

### 応答:
"""
REFERENCE_EVAL_PROMPT = "### 指示:\n音声を書き起こしてください。\n\n### 応答:\n"


class FakeBatch:
    """A ``BatchEncoding``/``BatchFeature`` stand-in that records ``.to(device)``."""

    def __init__(self, **fields: object) -> None:
        self.__dict__.update(fields)
        self.devices: list[str] = []

    def to(self, device: str) -> FakeBatch:
        self.devices.append(device)
        return self


class FakeProcessor:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple, dict]] = []
        self.batch = FakeBatch(input_features="mel", attention_mask="mel-mask")

    def __call__(self, *args: object, **kwargs: object) -> FakeBatch:
        self.calls.append((args, kwargs))
        return self.batch


class FakeTokenizer:
    def __init__(self, text: str) -> None:
        self.text = text
        self.eos_token = "<|eos|>"
        self.eos_token_id = EOS
        self.pad_token: str | None = None
        self.calls: list[tuple[tuple, dict]] = []
        self.decoded: list[tuple[object, dict]] = []
        self.batch = FakeBatch(input_ids="prompt-ids", attention_mask="prompt-mask")

    def __call__(self, *args: object, **kwargs: object) -> FakeBatch:
        self.calls.append((args, kwargs))
        return self.batch

    def batch_decode(self, sequences: object, **kwargs: object) -> list[str]:
        self.decoded.append((sequences, kwargs))
        return [self.text]


class FakeModel:
    def __init__(self, tokens: list[int]) -> None:
        self.tokens = tokens
        self.calls: list[dict] = []
        self.evaluated = False
        self.generation_config = types.SimpleNamespace(eos_token_id=EOS)

    def eval(self) -> FakeModel:
        self.evaluated = True
        return self

    def generate(self, **kwargs: object) -> list[list[int]]:
        self.calls.append(kwargs)
        return [list(self.tokens)]


class FakeLoader:
    """``Cls.from_pretrained(source, **kwargs)``; records the call and returns *product*."""

    def __init__(self, product: object, *, snapshot: str | None = None) -> None:
        self.product = product
        self.snapshot = snapshot
        self.calls: list[tuple[str, dict]] = []

    def from_pretrained(self, source: object, **kwargs: object) -> object:
        self.calls.append((str(source), dict(kwargs)))
        if "config" in kwargs:
            # What LlamaForSpeechLM.__init__ hands to WhisperForConditionalGeneration.
            self.snapshot = kwargs["config"].encoder_id  # type: ignore[attr-defined]
        return self.product


class FakeTorch:
    bfloat16 = "torch.bfloat16"
    float16 = "torch.float16"
    float32 = "torch.float32"

    def __init__(self) -> None:
        self.inference_calls = 0

    @contextlib.contextmanager
    def inference_mode(self) -> Iterator[None]:
        self.inference_calls += 1
        yield


class FakeRuntime(types.SimpleNamespace):
    pass


def _config(**overrides: object) -> types.SimpleNamespace:
    fields = {
        "encoder_id": ENCODER,
        "encoder_type": "whisper",
        "decoder_id": None,
        "decoder_config": {"model_type": "llama", "hidden_size": 4096},
        "adapter_kernel_size": 4,
    }
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


def _runtime(
    text: str = "１週間してそのニュースは本当になった。",
    tokens: list[int] | None = None,
    config: types.SimpleNamespace | None = None,
) -> FakeRuntime:
    snapshots: list[dict] = []

    def snapshot_download(**kwargs: object) -> str:
        snapshots.append(kwargs)
        return SNAPSHOT

    model = FakeModel([11, 12, 13, EOS] if tokens is None else tokens)
    return FakeRuntime(
        torch=FakeTorch(),
        LlamaForSpeechLM=FakeLoader(model),
        LlamaForSpeechLMConfig=FakeLoader(config or _config()),
        AutoProcessor=FakeLoader(FakeProcessor()),
        AutoTokenizer=FakeLoader(FakeTokenizer(text)),
        snapshot_download=snapshot_download,
        snapshots=snapshots,
        model=model,
    )


def _hub_engine(rt: FakeRuntime, **kwargs: object) -> LlmJpSpeechEngine:
    options: dict[str, object] = {"revision": COMMIT, "encoder_revision": ENCODER_COMMIT}
    options.update(kwargs)
    return LlmJpSpeechEngine(runtime=rt, **options)


def _loads(rt: FakeRuntime) -> int:
    return sum(
        len(loader.calls)
        for loader in (
            rt.LlamaForSpeechLM,
            rt.LlamaForSpeechLMConfig,
            rt.AutoProcessor,
            rt.AutoTokenizer,
        )
    ) + len(rt.snapshots)


def _write_wav(path: Path, seconds: float = 2.0) -> Path:
    count = int(seconds * 16000)
    ramp = ((np.arange(count) % 2000) - 1000).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(ramp.tobytes())
    return path


def _artifact(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(f'{{"model_type": "{name}"}}', encoding="utf-8")
    (folder / "model.safetensors").write_bytes(name.encode("utf-8"))
    return folder


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    return _write_wav(tmp_path / "audio.wav")


# --- pinning -------------------------------------------------------------------------


def test_no_speech_llm_revision_is_known() -> None:
    assert LLMJP_SPEECH_REVISIONS == {}


def test_hub_speech_llm_without_revision_is_rejected_before_loading() -> None:
    rt = _runtime()
    with pytest.raises(ValueError, match="revision"):
        LlmJpSpeechEngine(MODEL, encoder_revision=ENCODER_COMMIT, runtime=rt)
    with pytest.raises(ValueError, match="revision"):
        LlmJpSpeechEngine("someone/other-speech-llm", encoder_revision=ENCODER_COMMIT, runtime=rt)
    assert _loads(rt) == 0


def test_hub_revisions_reach_every_loader_and_the_identity() -> None:
    rt = _runtime()
    engine = _hub_engine(rt)
    assert isinstance(engine, Engine)
    assert rt.LlamaForSpeechLMConfig.calls == [(MODEL, {"revision": COMMIT})]
    ((source, kwargs),) = rt.LlamaForSpeechLM.calls
    assert source == MODEL
    assert kwargs["revision"] == COMMIT
    assert kwargs["device_map"] == "cuda"
    assert kwargs["torch_dtype"] == FakeTorch.bfloat16
    assert kwargs["low_cpu_mem_usage"] is True
    assert rt.model.evaluated
    assert rt.AutoTokenizer.calls == [(MODEL, {"revision": COMMIT})]
    tokenizer = rt.AutoTokenizer.product
    assert tokenizer.pad_token == tokenizer.eos_token  # gradio_demo.py:102

    identity = engine.identity
    assert identity.engine == "llmjp-speech"
    assert identity.model == MODEL
    assert identity.revision == COMMIT and identity.artifact_sha256 is None and identity.pinned
    assert identity.runtime.split(";")[0].startswith("ja-speech-llm==")
    assert identity.device == "cuda" and identity.compute_type == "bfloat16"
    assert identity.settings == {
        "maxNewTokens": 256,
        "decoding": "greedy",
        "promptFormat": "card",
        "promptSha256": digest_text(REFERENCE_CARD_PROMPT),
        "encoder": {"name": ENCODER, "revision": ENCODER_COMMIT},
    }


def test_local_speech_llm_requires_its_matching_sha256(tmp_path: Path) -> None:
    folder = _artifact(tmp_path / "models", "llm-jp-4-8b-speech-asr")
    rt = _runtime()
    with pytest.raises(ValueError, match="SHA-256"):
        LlmJpSpeechEngine(folder, encoder_revision=ENCODER_COMMIT, runtime=rt)
    with pytest.raises(ValueError, match="mismatch"):
        LlmJpSpeechEngine(
            folder, artifact_sha256="0" * 64, encoder_revision=ENCODER_COMMIT, runtime=rt
        )
    with pytest.raises(ValueError, match="cannot claim a Hub revision"):
        LlmJpSpeechEngine(
            folder,
            revision=COMMIT,
            artifact_sha256=sha256_artifact(folder),
            encoder_revision=ENCODER_COMMIT,
            runtime=rt,
        )
    assert _loads(rt) == 0

    digest = sha256_artifact(folder)
    engine = LlmJpSpeechEngine(
        folder, artifact_sha256=digest, encoder_revision=ENCODER_COMMIT, runtime=rt
    )
    assert engine.identity.model == "llm-jp-4-8b-speech-asr"
    assert engine.identity.artifact_sha256 == digest and engine.identity.revision is None
    assert str(tmp_path) not in str(engine.identity.as_dict())
    ((source, kwargs),) = rt.LlamaForSpeechLM.calls
    assert source == str(folder.resolve()) and "revision" not in kwargs
    assert rt.AutoTokenizer.calls == [(str(folder.resolve()), {})]


def test_encoder_must_be_pinned_too() -> None:
    rt = _runtime()
    with pytest.raises(ValueError, match="encoder must be pinned"):
        LlmJpSpeechEngine(MODEL, revision=COMMIT, runtime=rt)
    assert _loads(rt) == 0
    with pytest.raises(ValueError, match="revision"):
        _hub_engine(rt, encoder_revision="main")
    with pytest.raises(ValueError, match="needs an existing local"):
        _hub_engine(rt, encoder_revision=None, encoder_artifact_sha256="0" * 64)
    assert rt.LlamaForSpeechLM.calls == [] and rt.snapshots == []


def test_hub_encoder_is_a_commit_exact_snapshot_wired_into_the_constructor() -> None:
    rt = _runtime()
    _hub_engine(rt)
    (snapshot,) = rt.snapshots
    assert snapshot["repo_id"] == ENCODER
    assert snapshot["revision"] == ENCODER_COMMIT
    assert "*.safetensors" in snapshot["allow_patterns"]
    # model.py:89 builds the encoder from config.encoder_id: it must be the snapshot.
    assert rt.LlamaForSpeechLM.snapshot == SNAPSHOT
    assert rt.AutoProcessor.calls == [(SNAPSHOT, {})]


def test_hub_encoder_must_be_the_one_the_model_was_trained_with() -> None:
    rt = _runtime()
    with pytest.raises(ValueError, match="trained with"):
        _hub_engine(rt, encoder="openai/whisper-large-v2")
    assert rt.LlamaForSpeechLM.calls == [] and rt.snapshots == []


def test_local_encoder_requires_its_matching_sha256(tmp_path: Path) -> None:
    folder = _artifact(tmp_path / "encoders", "whisper-large-v3-local")
    rt = _runtime()
    with pytest.raises(ValueError, match="mismatch"):
        _hub_engine(rt, encoder=folder, encoder_revision=None, encoder_artifact_sha256="0" * 64)
    with pytest.raises(ValueError, match="cannot claim a Hub revision"):
        _hub_engine(rt, encoder=folder)
    assert rt.LlamaForSpeechLM.calls == []

    digest = sha256_artifact(folder)
    engine = _hub_engine(rt, encoder=folder, encoder_revision=None, encoder_artifact_sha256=digest)
    assert rt.snapshots == []
    assert rt.LlamaForSpeechLM.snapshot == str(folder.resolve())
    assert rt.AutoProcessor.calls == [(str(folder.resolve()), {})]
    assert engine.identity.settings["encoder"] == {
        "name": "whisper-large-v3-local",
        "artifactSha256": digest,
    }
    assert str(tmp_path) not in str(engine.identity.as_dict())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"encoder_type": "afwhisper"}, "Whisper encoder variant"),
        ({"decoder_config": None}, "unpinned decoder"),
    ],
)
def test_checkpoints_that_would_load_unpinned_parts_are_refused(
    overrides: dict, message: str
) -> None:
    rt = _runtime(config=_config(**overrides))
    with pytest.raises(ValueError, match=message):
        _hub_engine(rt)
    assert rt.LlamaForSpeechLM.calls == [] and rt.snapshots == []


@pytest.mark.parametrize(
    "kwargs",
    [{"dtype": "int8"}, {"max_new_tokens": 0}, {"prompt_format": "chat"}, {"device": " "}],
)
def test_invalid_settings_are_rejected(kwargs: dict) -> None:
    rt = _runtime()
    with pytest.raises(ValueError):
        _hub_engine(rt, **kwargs)
    assert _loads(rt) == 0


def test_missing_runtime_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "speech_llm_ja", None)
    with pytest.raises(RuntimeError, match="'llmjp-speech' extra"):
        LlmJpSpeechEngine(MODEL, revision=COMMIT, encoder_revision=ENCODER_COMMIT)


# --- decoding ------------------------------------------------------------------------


def test_prompts_match_the_reference() -> None:
    assert CARD_PROMPT == REFERENCE_CARD_PROMPT
    assert LEGACY_EVAL_PROMPT == REFERENCE_EVAL_PROMPT


@pytest.mark.parametrize(
    ("prompt_format", "prompt"),
    [("card", REFERENCE_CARD_PROMPT), ("legacy-eval", REFERENCE_EVAL_PROMPT)],
)
def test_inputs_and_greedy_settings_follow_the_reference(
    audio: Path, prompt_format: str, prompt: str
) -> None:
    rt = _runtime()
    engine = _hub_engine(rt, prompt_format=prompt_format)
    assert engine.identity.settings["promptSha256"] == digest_text(prompt)
    window = AudioWindow(str(audio), 250, 1250)
    engine.transcribe(window, TranscriptionPolicy())

    processor = rt.AutoProcessor.product
    ((args, kwargs),) = processor.calls
    (fed,) = args
    assert len(fed) == 1 and np.array_equal(fed[0], window.samples())
    assert kwargs == {"return_tensors": "pt", "return_attention_mask": True, "sampling_rate": 16000}
    assert processor.batch.devices == ["cuda"]

    tokenizer = rt.AutoTokenizer.product
    assert tokenizer.calls == [((prompt,), {"return_tensors": "pt"})]
    assert tokenizer.batch.devices == ["cuda"]

    assert rt.model.calls == [
        {
            "input_ids": "prompt-ids",
            "decoder_attention_mask": "prompt-mask",
            "input_features": "mel",
            "encoder_attention_mask": "mel-mask",
            "max_new_tokens": 256,
            "do_sample": False,
            "num_beams": 1,
        }
    ]
    assert rt.torch.inference_calls == 1
    ((sequences, decode_kwargs),) = tokenizer.decoded
    assert sequences == [[11, 12, 13, EOS]]
    assert decode_kwargs == {"skip_special_tokens": True}


def test_one_best_is_unscored_unrewritten_and_passes_the_contract(audio: Path) -> None:
    rt = _runtime(text=" ４回、フランスの授業があります。\n")
    engine = _hub_engine(rt)
    window = AudioWindow(str(audio), 0, 2000)
    hypotheses = engine.transcribe(window, TranscriptionPolicy())
    rows = validate_hypotheses(hypotheses, capabilities=engine.capabilities, window=window)
    assert len(rows) == 1
    row = rows[0]
    assert row.text == "４回、フランスの授業があります。"  # full-width digits stay
    assert row.rank == 1 and row.score is None and row.score_kind == "unscored"
    assert row.spans == () and not row.degenerate and row.degenerate_reasons == ()
    assert row.details == {"generatedTokens": 4, "truncated": False, "sampleCount": 32000}


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_output_is_no_hypothesis(audio: Path, text: str) -> None:
    rt = _runtime(text=text, tokens=[EOS])
    engine = _hub_engine(rt)
    assert engine.transcribe(AudioWindow(str(audio), 0, 1000), TranscriptionPolicy()) == []


def test_hitting_max_new_tokens_is_flagged_degenerate(audio: Path) -> None:
    rt = _runtime(text="ああああ", tokens=[7, 7, 7, 7])
    engine = _hub_engine(rt, max_new_tokens=4)
    (row,) = engine.transcribe(AudioWindow(str(audio), 0, 1000), TranscriptionPolicy())
    assert rt.model.calls[0]["max_new_tokens"] == 4
    assert engine.identity.settings["maxNewTokens"] == 4
    assert row.degenerate and row.degenerate_reasons == ("max-new-tokens",)
    assert row.details["truncated"] is True and row.details["generatedTokens"] == 4


def test_eos_on_the_last_allowed_token_is_not_truncation(audio: Path) -> None:
    rt = _runtime(text="はい", tokens=[7, 8, 9, EOS])
    engine = _hub_engine(rt, max_new_tokens=4)
    (row,) = engine.transcribe(AudioWindow(str(audio), 0, 1000), TranscriptionPolicy())
    assert not row.degenerate and row.details["truncated"] is False


@pytest.mark.parametrize(
    "policy",
    [
        TranscriptionPolicy(hotwords=("ReazonSpeech",)),
        TranscriptionPolicy(initial_prompt="会議の議事録"),
        TranscriptionPolicy(context="前の発話: こんにちは"),
        TranscriptionPolicy(language="en"),
    ],
)
def test_conditioning_is_refused_not_ignored(audio: Path, policy: TranscriptionPolicy) -> None:
    rt = _runtime()
    engine = _hub_engine(rt)
    with pytest.raises(UnsupportedPolicy):
        engine.transcribe(AudioWindow(str(audio), 0, 1000), policy)
    assert rt.model.calls == []


def test_capabilities_claim_nothing_the_model_cannot_do() -> None:
    capabilities = _hub_engine(_runtime()).capabilities
    assert capabilities.languages == ("ja",)
    assert capabilities.score_kind == "unscored"
    assert capabilities.max_window_ms == 30_000
    assert not any(
        (
            capabilities.n_best,
            capabilities.timestamps,
            capabilities.initial_prompt,
            capabilities.hotwords,
            capabilities.context_prompt,
            capabilities.verbatim_control,
            capabilities.streaming,
        )
    )


def test_windows_longer_than_30_seconds_are_refused(tmp_path: Path) -> None:
    long_audio = _write_wav(tmp_path / "long.wav", seconds=31.0)
    rt = _runtime()
    engine = _hub_engine(rt)
    with pytest.raises(ValueError, match="at most 30000 ms"):
        engine.transcribe(AudioWindow(str(long_audio), 0, 30_001), TranscriptionPolicy())
    (row,) = engine.transcribe(AudioWindow(str(long_audio), 1000, 31_000), TranscriptionPolicy())
    assert row.details["sampleCount"] == 480_000
    assert len(rt.model.calls) == 1


def test_empty_window_is_refused(audio: Path) -> None:
    rt = _runtime()
    engine = _hub_engine(rt)
    with pytest.raises(ValueError, match="empty audio window"):
        engine.transcribe(AudioWindow(str(audio), 5000, 6000), TranscriptionPolicy())
    assert rt.model.calls == []

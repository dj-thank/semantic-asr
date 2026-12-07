"""LLM-jp-4 8B speech LLM (``Atotti/llm-jp-4-8b-speech-asr``) as a one-best Japanese engine.

Architecture
    A frozen Whisper-large-v3 encoder (1280-d frames) feeds a trainable adapter
    (4-frame average pooling, then a bias-free 2-layer GELU MLP 1280 -> 8192 -> 4096)
    whose outputs are spliced into the prompt of the LLM-jp-4 8B decoder. With the
    card prompt the audio embeddings go right after ``<|reserved_343|>`` (token 351),
    before ``<|reserved_342|>`` (350); the audio attention mask covers only the
    encoder frames of the real, unpadded audio. Decoding is greedy
    (``do_sample=False, num_beams=1, max_new_tokens=256``), one window of at most
    30 s at 16 kHz per call. Reference code: github.com/Atotti/ja-speech-llm
    (MIT), commit b04d5061e4ccb68f8955a2af9483c143a860d6d0 --
    ``src/speech_llm_ja/model.py`` and ``tools/eval_jsut.py``.

Pinning
    The speech LLM is pinned like every engine: a Hub commit or a verified local
    SHA-256 (no commit is known here, so :data:`LLMJP_SPEECH_REVISIONS` is empty).
    The Whisper encoder is a separate Hub model: ``LlamaForSpeechLM.__init__`` calls
    ``WhisperForConditionalGeneration.from_pretrained(config.encoder_id)`` with no
    revision (model.py:89), and the reference loads the log-mel processor with
    ``AutoProcessor.from_pretrained(model.config.encoder_id)``. Neither call takes a
    revision, so the engine first resolves the encoder to a local directory -- a
    commit-exact Hub snapshot (``snapshot_download(revision=...)``) or a local
    directory verified against ``encoder_artifact_sha256`` -- and writes that path
    into ``config.encoder_id`` before the model is built. No reference code is
    patched. The checkpoint must embed ``decoder_config`` (otherwise the
    constructor fetches an unpinned decoder from ``decoder_id``) and use the
    Whisper encoder type.

Prompt
    ``prompt_format="card"`` (default) is the template of the reference training
    and validation code (train.py, validate.py) and, reportedly, of the model card.
    ``"legacy-eval"`` is the marker-less prompt of ``tools/eval_jsut.py``, for which
    ``model.py`` prepends the audio instead. The published CERs (normalized:
    ReazonSpeech 7.15, JSUT 7.85, CommonVoice 8 8.36; checkpoint
    ``...-Full-20260115-224911-step200000`` in ``eval_results/metric.jsonl``) were
    measured with that legacy prompt, and the run started before the marker
    template existed. Which format the released weights expect has not been
    verified on a GPU here. ``promptSha256`` records the exact prompt.

Runtime
    ``ja-speech-llm`` (import ``speech_llm_ja``, installed from Git) pins
    ``transformers==4.51.0`` and Python >= 3.12. That conflicts with the
    ``rerank`` (Transformers 5) and ``phonetic`` (>= 4.52) extras, so the engine
    needs its own ``llmjp-speech`` extra and its own environment. Plan for about
    19 GB of GPU memory in bfloat16 (about 16 GB decoder, 1.3 GB encoder, the
    adapter, the KV cache and the CUDA context). Construction also briefly holds
    the full Whisper-large-v3 (encoder and decoder) in host memory.

Licenses
    Reference code: MIT (Ayuto Tsutsumi). The license of the speech-LLM weights
    was not verified (the author reportedly aimed for Apache-2.0); LLM-jp-4 is
    Apache-2.0; Whisper-large-v3 is published as Apache-2.0 (not re-checked here).
    The training data (ReazonSpeech among others) carry their own terms.

Output style
    This is the engine's observed output and is never rewritten (only
    surrounding whitespace is stripped): punctuation is kept, digits are
    FULL-WIDTH (``１週間``), kanji numerals become full-width digits (``四回`` ->
    ``４回``), and fillers are reportedly mostly dropped, so verbatim output
    cannot be requested.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ..audio import require_integer
from ._pinning import pin_model, runtime_versions
from .base import (
    AudioWindow,
    EngineCapabilities,
    EngineIdentity,
    Hypothesis,
    TranscriptionPolicy,
    check_policy,
    digest_text,
)

__all__ = [
    "CARD_PROMPT",
    "DEFAULT_MODEL",
    "LEGACY_EVAL_PROMPT",
    "LLMJP_SPEECH_REVISIONS",
    "PROMPT_FORMATS",
    "LlmJpSpeechEngine",
]

DEFAULT_MODEL = "Atotti/llm-jp-4-8b-speech-asr"

LLMJP_SPEECH_REVISIONS: dict[str, str] = {}
"""Verified Hub commits of the speech LLM: none yet, so callers pass ``revision=``."""

CARD_PROMPT = (
    "あなたは音声を理解できるAIアシスタントです。\n\n"
    "<|reserved_343|><|reserved_342|>### 指示:\n"
    "音声を書き起こしてください。\n\n"
    "### 応答:\n"
)
"""validate.py:37-43; audio is inserted after ``<|reserved_343|>`` (model.py:288-308)."""

LEGACY_EVAL_PROMPT = "### 指示:\n音声を書き起こしてください。\n\n### 応答:\n"
"""tools/eval_jsut.py:55; with no marker the audio is prepended (model.py:309-321)."""

PROMPT_FORMATS: Mapping[str, str] = {"card": CARD_PROMPT, "legacy-eval": LEGACY_EVAL_PROMPT}

_SAMPLE_RATE = 16_000
_DTYPES = ("bfloat16", "float16", "float32")
_RUNTIME_PACKAGES = ("ja-speech-llm", "transformers", "torch")
_EXTRA = "install semantic-asr with the 'llmjp-speech' extra (it pins transformers 4.51)"
# What WhisperForConditionalGeneration and WhisperProcessor read from a snapshot.
_ENCODER_FILES = ("*.json", "*.txt", "*.safetensors")

_CAPABILITIES = EngineCapabilities(
    n_best=False,
    timestamps=False,
    initial_prompt=False,
    hotwords=False,
    # The model was trained on one fixed instruction, not for context biasing.
    context_prompt=False,
    verbatim_control=False,
    streaming=False,
    score_kind="unscored",
    languages=("ja",),
)


def _default_runtime() -> Any:
    """The real runtime: ``speech_llm_ja``, Transformers 4.51, torch, huggingface_hub."""

    try:
        import torch
        import transformers
        from huggingface_hub import snapshot_download
        from speech_llm_ja import LlamaForSpeechLM, LlamaForSpeechLMConfig
        from transformers import AutoProcessor, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(_EXTRA) from exc
    version = str(getattr(transformers, "__version__", ""))
    if not version.startswith("4.51."):
        raise RuntimeError(f"{_EXTRA}; found transformers {version or 'unknown'}")
    return SimpleNamespace(
        torch=torch,
        LlamaForSpeechLM=LlamaForSpeechLM,
        LlamaForSpeechLMConfig=LlamaForSpeechLMConfig,
        AutoProcessor=AutoProcessor,
        AutoTokenizer=AutoTokenizer,
        snapshot_download=snapshot_download,
    )


def _token_ids(value: Any) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        return {int(item) for item in value}
    return {int(value)}


def _first_row(generated: Any) -> list[int]:
    row = generated[0]
    values = row.tolist() if hasattr(row, "tolist") else list(row)
    return [int(value) for value in values]


class LlmJpSpeechEngine:
    """``Atotti/llm-jp-4-8b-speech-asr``: one unscored, greedy transcript per window.

    ``runtime`` replaces the real runtime (tests inject fakes). It provides
    ``torch`` (dtype attributes and ``inference_mode``), ``LlamaForSpeechLM`` and
    ``LlamaForSpeechLMConfig`` (``speech_llm_ja``), ``AutoProcessor`` and
    ``AutoTokenizer`` (Transformers) and ``snapshot_download`` (huggingface_hub).

    The speech LLM is pinned by ``revision`` (Hub) or ``artifact_sha256`` (local
    directory). The Whisper encoder is pinned separately: ``encoder_revision`` for
    the Hub encoder named in the model config, or ``encoder`` (a local directory)
    with ``encoder_artifact_sha256``. A Hub encoder must be the one the speech LLM
    was trained with. The model is placed on ``device`` as a whole
    (``device_map=device``) rather than with the reference's ``"auto"``, so it is
    never silently offloaded to the CPU.
    """

    capabilities: EngineCapabilities = _CAPABILITIES

    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL,
        *,
        revision: str | None = None,
        artifact_sha256: str | None = None,
        encoder: str | Path | None = None,
        encoder_revision: str | None = None,
        encoder_artifact_sha256: str | None = None,
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_new_tokens: int = 256,
        prompt_format: str = "card",
        runtime: Any = None,
    ) -> None:
        require_integer(max_new_tokens, name="max_new_tokens", minimum=1)
        if dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {list(_DTYPES)}, not {dtype!r}")
        if prompt_format not in PROMPT_FORMATS:
            raise ValueError(f"prompt_format must be one of {sorted(PROMPT_FORMATS)}")
        device = str(device).strip()
        if not device:
            raise ValueError("device must name a torch device")
        if encoder_revision is None and encoder_artifact_sha256 is None:
            raise ValueError(
                "the Whisper encoder must be pinned too: pass encoder_revision for the Hub "
                "encoder, or encoder=<local directory> with encoder_artifact_sha256"
            )
        pinned = pin_model(
            model,
            revision=revision,
            artifact_sha256=artifact_sha256,
            known_revisions=LLMJP_SPEECH_REVISIONS,
            identifier="speech LLM artifact",
        )
        rt = runtime if runtime is not None else _default_runtime()
        hub = {"revision": pinned.revision} if pinned.revision else {}

        config = rt.LlamaForSpeechLMConfig.from_pretrained(pinned.load_from, **hub)
        encoder_type = getattr(config, "encoder_type", "whisper")
        if encoder_type != "whisper":
            raise ValueError(f"only the Whisper encoder variant is supported, not {encoder_type!r}")
        if getattr(config, "decoder_config", None) is None:
            raise ValueError(
                "the speech LLM config has no decoder_config; building it would load an "
                "unpinned decoder from decoder_id"
            )
        trained_encoder = str(config.encoder_id)
        pinned_encoder = pin_model(
            trained_encoder if encoder is None else encoder,
            revision=encoder_revision,
            artifact_sha256=encoder_artifact_sha256,
            identifier="Whisper encoder artifact",
        )
        if not pinned_encoder.local and pinned_encoder.name != trained_encoder:
            raise ValueError(
                f"the speech LLM was trained with {trained_encoder!r}, not {pinned_encoder.name!r}"
            )
        if pinned_encoder.local:
            encoder_dir = pinned_encoder.load_from
        else:
            encoder_dir = str(
                rt.snapshot_download(
                    repo_id=pinned_encoder.name,
                    revision=pinned_encoder.revision,
                    allow_patterns=list(_ENCODER_FILES),
                )
            )
        # model.py:89 builds the encoder from config.encoder_id with no revision.
        config.encoder_id = encoder_dir

        self._model = rt.LlamaForSpeechLM.from_pretrained(
            pinned.load_from,
            config=config,
            device_map=device,
            torch_dtype=getattr(rt.torch, dtype),
            low_cpu_mem_usage=True,
            **hub,
        ).eval()
        self._processor = rt.AutoProcessor.from_pretrained(encoder_dir)
        self._tokenizer = rt.AutoTokenizer.from_pretrained(pinned.load_from, **hub)
        self._tokenizer.pad_token = self._tokenizer.eos_token
        self._torch = rt.torch
        self._device = device
        self._max_new_tokens = max_new_tokens
        self._prompt = PROMPT_FORMATS[prompt_format]
        generation_config = getattr(self._model, "generation_config", None)
        self._eos_ids = _token_ids(getattr(self._tokenizer, "eos_token_id", None)) | _token_ids(
            getattr(generation_config, "eos_token_id", None)
        )

        encoder_pin: dict[str, str] = {"name": pinned_encoder.name}
        if pinned_encoder.revision is not None:
            encoder_pin["revision"] = pinned_encoder.revision
        else:
            encoder_pin["artifactSha256"] = str(pinned_encoder.artifact_sha256)
        self.identity = EngineIdentity(
            engine="llmjp-speech",
            model=pinned.name,
            revision=pinned.revision,
            artifact_sha256=pinned.artifact_sha256,
            runtime=runtime_versions(*_RUNTIME_PACKAGES),
            device=device,
            compute_type=dtype,
            settings={
                "maxNewTokens": max_new_tokens,
                "decoding": "greedy",
                "promptFormat": prompt_format,
                "promptSha256": digest_text(self._prompt),
                "encoder": encoder_pin,
            },
        )

    def transcribe(self, window: AudioWindow, policy: TranscriptionPolicy) -> list[Hypothesis]:
        engine = self.identity.engine
        check_policy(self.capabilities, policy, engine=engine)
        limit_ms = self.capabilities.max_window_ms
        if window.duration_ms > limit_ms:
            raise ValueError(f"{engine} decodes windows of at most {limit_ms} ms")
        samples = window.samples()
        count = len(samples)
        if count == 0:
            raise ValueError(f"{engine} received an empty audio window")
        if count > limit_ms * _SAMPLE_RATE // 1000:
            raise ValueError(f"{engine} decodes windows of at most {limit_ms} ms")

        # Inputs as in tools/eval_jsut.py:69-92 and gradio_demo.py:189-253, batch of one.
        encoder_inputs = self._processor(
            [samples],
            return_tensors="pt",
            return_attention_mask=True,
            sampling_rate=_SAMPLE_RATE,
        ).to(self._device)
        decoder_inputs = self._tokenizer(self._prompt, return_tensors="pt").to(self._device)
        with self._torch.inference_mode():
            generated = self._model.generate(
                input_ids=decoder_inputs.input_ids,
                decoder_attention_mask=decoder_inputs.attention_mask,
                input_features=encoder_inputs.input_features,
                encoder_attention_mask=encoder_inputs.attention_mask,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                num_beams=1,
            )
        # Generating from inputs_embeds returns only the new tokens.
        token_ids = _first_row(generated)
        text = str(self._tokenizer.batch_decode(generated, skip_special_tokens=True)[0]).strip()
        # The length limit stopped generation unless its last token was an EOS.
        truncated = len(token_ids) >= self._max_new_tokens and token_ids[-1] not in self._eos_ids
        if not text:
            return []
        return [
            Hypothesis(
                text=text,
                rank=1,
                degenerate=truncated,
                degenerate_reasons=("max-new-tokens",) if truncated else (),
                details={
                    "generatedTokens": len(token_ids),
                    "truncated": truncated,
                    "sampleCount": int(count),
                },
            )
        ]

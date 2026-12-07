"""Qwen3-ASR engine and Qwen3-ForcedAligner through the official ``qwen-asr`` wrapper.

Qwen3-ASR is a speech LLM: one transcript per window, no native score that is
comparable with other engines, but it accepts free-text context in its system
prompt (used here for context, an initial prompt and hotwords). Utterance timing
comes only from an explicitly attached forced aligner, which localises the text
the ASR model returned; it does not observe speech on its own.

Audio reaches ``qwen-asr`` as ``(float32 samples, 16000)`` for exactly the window,
so the whole recording is never sent when only a window was requested.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..revisions import QWEN_ASR_MODEL_REVISIONS, QWEN_FORCED_ALIGNER_REVISIONS
from ._pinning import pin_model, runtime_versions
from .base import (
    AudioWindow,
    EngineCapabilities,
    EngineIdentity,
    Hypothesis,
    TimedSpan,
    TranscriptionPolicy,
    check_policy,
    digest_text,
)

__all__ = [
    "AlignerLoader",
    "ModelLoader",
    "Qwen3ASREngine",
    "Qwen3ForcedAligner",
    "qwen_language_name",
]

_SAMPLE_RATE = 16_000
_RUNTIME_PACKAGES = ("qwen-asr", "transformers", "torch")
_CONTEXT_FORMAT = "semantic-asr-qwen-context-v1"
_HOTWORD_PREFIX = "固有名詞候補: "
_HOTWORD_SEPARATOR = "、"

_QWEN_LANGUAGE = {
    "ja": "Japanese",
    "jpn": "Japanese",
    "jp": "Japanese",
    "japanese": "Japanese",
    "日本語": "Japanese",
}

_DTYPES = {
    "auto": "auto",
    "float16": "float16",
    "fp16": "float16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float32": "float32",
    "fp32": "float32",
}

ModelLoader = Callable[..., Any]
"""``loader(source, *, revision, dtype, device_map, max_new_tokens)`` returns an
object with qwen-asr's ``Qwen3ASRModel.transcribe`` interface. ``source`` is a Hub
id (with its pinned ``revision``) or a verified local directory (``revision`` None).
"""

AlignerLoader = Callable[..., Any]
"""``loader(source, *, revision, dtype, device_map)`` returns an object with
qwen-asr's ``Qwen3ForcedAligner.align`` interface."""


def qwen_language_name(language: str | None) -> str | None:
    """Map a language code to the name qwen-asr expects; ``None``/``auto`` mean detect."""

    if language is None or not str(language).strip():
        return None
    value = str(language).strip()
    if value.lower() == "auto":
        return None
    return _QWEN_LANGUAGE.get(value.lower(), value)


def _dtype_name(value: str) -> str:
    try:
        return _DTYPES[str(value).strip().lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype: {value}") from exc


def _torch_dtype(name: str) -> Any:
    if name == "auto":
        return None
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional runtime
        raise RuntimeError("qwen-asr requires torch") from exc
    return getattr(torch, name)


def _hub_snapshot(source: str, revision: str | None) -> str:
    """Return a local path for *source*, downloading the pinned Hub snapshot if needed."""

    if revision is None:
        return source
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - qwen-asr dependency boundary
        raise RuntimeError("Qwen revision pinning requires huggingface-hub") from exc
    # qwen-asr forwards kwargs only to AutoModel, not AutoProcessor. Resolving one
    # immutable local snapshot first binds model and processor to the same revision.
    return snapshot_download(repo_id=source, revision=revision)


def _load_qwen_asr(
    source: str, *, revision: str | None, dtype: str, device_map: str, max_new_tokens: int
) -> Any:
    try:
        from qwen_asr import Qwen3ASRModel
    except ImportError as exc:
        raise RuntimeError("install semantic-asr with the 'qwen' extra") from exc
    kwargs: dict[str, Any] = {
        "device_map": device_map,
        "max_inference_batch_size": 1,
        "max_new_tokens": max_new_tokens,
    }
    torch_dtype = _torch_dtype(dtype)
    if torch_dtype is not None:
        kwargs["dtype"] = torch_dtype
    return Qwen3ASRModel.from_pretrained(_hub_snapshot(source, revision), **kwargs)


def _load_forced_aligner(source: str, *, revision: str | None, dtype: str, device_map: str) -> Any:
    try:
        from qwen_asr import Qwen3ForcedAligner as Runtime
    except ImportError as exc:
        raise RuntimeError("install semantic-asr with the 'qwen' extra") from exc
    kwargs: dict[str, Any] = {"device_map": device_map}
    torch_dtype = _torch_dtype(dtype)
    if torch_dtype is not None:
        kwargs["dtype"] = torch_dtype
    return Runtime.from_pretrained(_hub_snapshot(source, revision), **kwargs)


def _field(row: Any, name: str) -> Any:
    if isinstance(row, Mapping):
        return row.get(name)
    return getattr(row, name, None)


def _window_samples(window: AudioWindow, *, engine: str, limit_ms: int | None) -> Any:
    if limit_ms is not None and window.duration_ms > limit_ms:
        raise ValueError(f"{engine} decodes windows of at most {limit_ms} ms")
    samples = window.samples()
    if len(samples) == 0:
        raise ValueError(f"{engine} received an empty audio window")
    if limit_ms is not None and len(samples) > limit_ms * _SAMPLE_RATE // 1000:
        raise ValueError(f"{engine} decodes windows of at most {limit_ms} ms")
    return samples


def _compose_context(policy: TranscriptionPolicy) -> str:
    """Context, initial prompt and hotwords, one non-empty part per line."""

    hotwords = (
        _HOTWORD_PREFIX + _HOTWORD_SEPARATOR.join(policy.hotwords) if policy.hotwords else None
    )
    return "\n".join(part for part in (policy.context, policy.initial_prompt, hotwords) if part)


class Qwen3ForcedAligner:
    """Localise known text inside one window; spans are window-relative milliseconds.

    A Hub id is pinned to an exact commit (explicit ``revision`` or the known
    table); a local directory must come with ``artifact_sha256``.
    """

    def __init__(
        self,
        model: str | Path = "Qwen/Qwen3-ForcedAligner-0.6B",
        *,
        revision: str | None = None,
        artifact_sha256: str | None = None,
        dtype: str = "float16",
        device_map: str = "cuda:0",
        aligner_loader: AlignerLoader | None = None,
    ) -> None:
        dtype_name = _dtype_name(dtype)
        pinned = pin_model(
            model,
            revision=revision,
            artifact_sha256=artifact_sha256,
            known_revisions=QWEN_FORCED_ALIGNER_REVISIONS,
            identifier="forced aligner artifact",
        )
        loader = aligner_loader or _load_forced_aligner
        self._model = loader(
            pinned.load_from,
            revision=pinned.revision,
            dtype=dtype_name,
            device_map=str(device_map),
        )
        self.identity = EngineIdentity(
            engine="qwen3-forced-aligner",
            model=pinned.name,
            revision=pinned.revision,
            artifact_sha256=pinned.artifact_sha256,
            runtime=runtime_versions(*_RUNTIME_PACKAGES),
            device=str(device_map),
            compute_type=dtype_name,
        )

    def align(
        self, window: AudioWindow, text: str, *, language: str | None
    ) -> tuple[TimedSpan, ...]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("alignment text must not be empty")
        language_name = qwen_language_name(language)
        if language_name is None:
            raise ValueError("the forced aligner needs an explicit language")
        samples = _window_samples(window, engine=self.identity.engine, limit_ms=None)
        result: Any = self._model.align(
            audio=(samples, _SAMPLE_RATE),
            text=text,
            language=language_name,
        )
        rows = result[0] if isinstance(result, (list, tuple)) else result
        items = getattr(rows, "items", None)
        if items is not None and not callable(items):
            rows = items
        spans: list[TimedSpan] = []
        for row in rows:
            raw_text = _field(row, "text")
            start = _field(row, "start_time")
            end = _field(row, "end_time")
            if raw_text is None or start is None or end is None:
                continue
            spans.append(
                TimedSpan(
                    start_ms=round(float(start) * 1000),
                    end_ms=round(float(end) * 1000),
                    text=str(raw_text),
                )
            )
        if not spans:
            raise RuntimeError("Qwen3 Forced Aligner returned no tokens")
        return tuple(spans)


class Qwen3ASREngine:
    """Qwen3-ASR, one unscored transcript per window, optionally force-aligned.

    Context, initial prompt and hotwords are composed into qwen-asr's ``context``
    string; provenance keeps only its SHA-256. With ``aligner`` the returned text
    is aligned against the same window and attached as spans.
    """

    def __init__(
        self,
        model: str | Path = "Qwen/Qwen3-ASR-1.7B",
        *,
        revision: str | None = None,
        artifact_sha256: str | None = None,
        dtype: str = "float16",
        device_map: str = "cuda:0",
        max_new_tokens: int = 512,
        aligner: Qwen3ForcedAligner | None = None,
        model_loader: ModelLoader | None = None,
    ) -> None:
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise TypeError("max_new_tokens must be an integer")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if aligner is not None and not isinstance(aligner, Qwen3ForcedAligner):
            raise TypeError("aligner must be a Qwen3ForcedAligner")
        dtype_name = _dtype_name(dtype)
        pinned = pin_model(
            model,
            revision=revision,
            artifact_sha256=artifact_sha256,
            known_revisions=QWEN_ASR_MODEL_REVISIONS,
            identifier="Qwen3-ASR model artifact",
        )
        loader = model_loader or _load_qwen_asr
        self._model = loader(
            pinned.load_from,
            revision=pinned.revision,
            dtype=dtype_name,
            device_map=str(device_map),
            max_new_tokens=max_new_tokens,
        )
        self._aligner = aligner
        self.identity = EngineIdentity(
            engine="qwen3-asr",
            model=pinned.name,
            revision=pinned.revision,
            artifact_sha256=pinned.artifact_sha256,
            runtime=runtime_versions(*_RUNTIME_PACKAGES),
            device=str(device_map),
            compute_type=dtype_name,
            settings={
                "maxNewTokens": max_new_tokens,
                "maxInferenceBatchSize": 1,
                "contextFormat": _CONTEXT_FORMAT,
                "aligner": None if aligner is None else aligner.identity.as_dict(),
            },
        )
        self.capabilities = EngineCapabilities(
            n_best=False,
            timestamps=aligner is not None,
            initial_prompt=True,
            hotwords=True,
            context_prompt=True,
            verbatim_control=False,
            streaming=False,
            score_kind="unscored",
            languages=(),
        )

    def transcribe(self, window: AudioWindow, policy: TranscriptionPolicy) -> list[Hypothesis]:
        engine = self.identity.engine
        check_policy(self.capabilities, policy, engine=engine)
        samples = _window_samples(window, engine=engine, limit_ms=self.capabilities.max_window_ms)
        context = _compose_context(policy)
        results: Any = self._model.transcribe(
            audio=(samples, _SAMPLE_RATE),
            context=context,
            language=qwen_language_name(policy.language),
            return_time_stamps=False,
        )
        rows = list(results) if isinstance(results, (list, tuple)) else [results]
        if len(rows) != 1:
            raise RuntimeError(f"Qwen3-ASR returned {len(rows)} transcripts for one window")
        text = str(_field(rows[0], "text") or "").strip()
        if not text:
            return []
        detected = str(_field(rows[0], "language") or "").strip() or None
        spans: tuple[TimedSpan, ...] = ()
        if self._aligner is not None:
            spans = self._aligner.align(window, text, language=policy.language or detected)
        return [
            Hypothesis(
                text=text,
                rank=1,
                spans=spans,
                details={
                    "detectedLanguage": detected,
                    "contextSha256": digest_text(context),
                    "alignerUsed": self._aligner is not None,
                    "sampleCount": int(len(samples)),
                    "audioWindowSha256": hashlib.sha256(
                        samples.astype("<f4", copy=False).tobytes()
                    ).hexdigest(),
                },
            )
        ]

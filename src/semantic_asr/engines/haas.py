"""Haas-ja-v1.0 (Third Intelligence) through the official ``haas_asr`` package.

Verified against third-intelligence/Haas-ASR at commit
acc614f68769dcbfae9dba96b48439c4a66295af (package ``haas-asr`` 0.1.0):

- Haas-ja-v1.0 is a Japanese FastConformer encoder with a Token-and-Duration
  Transducer (Parakeet-TDT) decoder whose prediction network uses Kimi Delta
  Attention, run on NeMo (``nemo-toolkit[asr]>=2.7.3,<2.8``). Code and weights
  are Apache-2.0.
- Linux with an NVIDIA GPU only: the attention kernels come from
  flash-linear-attention (pinned to 0.5.2), which needs Triton and CUDA.
- ``haas_asr.load_model(model, *, device="cuda", dtype="auto")`` restores a
  ``.nemo`` file, or calls ``ASRModel.from_pretrained`` for a Hub id, which
  takes no revision. This engine therefore never hands it a Hub id: it
  downloads the ``.nemo`` file of an exact Hub commit, or verifies a local
  ``.nemo`` file or directory, and loads that file. ``"auto"`` is bfloat16 on
  CUDA and float32 elsewhere; the published results were measured in bfloat16.
- ``haas_asr.transcribe(model, audios, *, batch_size=64, vocabulary=None,
  guard=True)`` takes mono float32 16 kHz arrays of up to about 30 s and returns
  one stripped string per audio: greedy decoding, so one-best text with no score
  and no timing. The model was trained on utterances of at most 30 s; long-form
  cutting is the caller's job here, so longer windows are refused.
- Haas writes no capital letters (Latin text comes out lower-case), and a
  different ``batch_size`` can flip near-tie tokens, so it is fixed per engine
  and recorded. This engine decodes one window per call, so each NeMo batch
  holds one audio.
- ``haas_asr.Vocabulary({written: [readings]}, alpha=2.0)`` boosts each word's
  spellings with NeMo's GPU phrase boosting and rewrites every spelling found
  in the transcript to the written form. A word with no readings is boosted as
  written, which haas_asr documents as valid only where Haas already writes it
  that way. Boosting can write a listed word where none was said, so
  ``guard=True`` (the default here, as in haas_asr) also decodes without the
  words and keeps a boosted change only where it contains a whole listed word.
  It cannot catch a whole listed word written where it was not said.

Hotwords become vocabulary entries without inventing readings: a word uses
``readings[word]`` when configured (an empty list declares that Haas writes it
as listed), a word written entirely in kana is its own reading in katakana, and
any other word is refused with :class:`UnsupportedPolicy`. The text is returned
exactly as haas_asr produced it.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import threading
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..audio import require_integer
from ..kana import is_kana
from ._pinning import PinnedModel, pin_model, runtime_versions
from .base import (
    AudioWindow,
    EngineCapabilities,
    EngineIdentity,
    Hypothesis,
    TranscriptionPolicy,
    UnsupportedPolicy,
    check_policy,
    digest_text,
)

__all__ = ["HAAS_MODEL_REVISIONS", "HaasEngine"]

# Exact Hub commits verified from a trustworthy source. None is known offline, so
# a Hub id needs ``revision=`` (or use a local artifact with ``artifact_sha256``).
HAAS_MODEL_REVISIONS: dict[str, str] = {}

_INSTALL_HINT = "install semantic-asr with the 'haas' extra (Linux + NVIDIA GPU)"
_SAMPLE_RATE = 16_000
_DTYPES = frozenset({"auto", "bfloat16", "float16", "float32"})

_CAPABILITIES = EngineCapabilities(
    n_best=False,
    timestamps=False,
    initial_prompt=False,
    hotwords=True,
    context_prompt=False,
    verbatim_control=False,
    streaming=False,
    score_kind="unscored",
    languages=("ja",),
)


def _import_runtime() -> Any:
    try:
        return importlib.import_module("haas_asr")
    except ImportError as exc:
        raise RuntimeError(_INSTALL_HINT) from exc


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _word(value: str) -> str:
    return unicodedata.normalize("NFC", str(value).strip())


def _katakana(text: str) -> str:
    """Hiragana as katakana; other characters unchanged (as haas_asr folds kana)."""

    return "".join(chr(ord(c) + 0x60) if 0x3041 <= ord(c) <= 0x3096 else c for c in text)


def _readings_table(readings: Mapping[str, Sequence[str]] | None) -> dict[str, tuple[str, ...]]:
    """Clean the configured readings; an empty list means "written as listed"."""

    table: dict[str, tuple[str, ...]] = {}
    for raw_word, raw_values in (readings or {}).items():
        word = _word(raw_word)
        if not word:
            raise ValueError("readings keys must be non-empty words")
        values = (raw_values,) if isinstance(raw_values, str) else tuple(raw_values)
        cleaned = tuple(dict.fromkeys(_word(value) for value in values))
        kept = tuple(value for value in cleaned if value)
        if values and not kept:
            raise ValueError(f"readings for {word!r} are all blank")
        table[word] = kept
    return table


def _nemo_file(source: Path) -> Path:
    if source.is_file():
        return source
    matches = sorted(source.glob("*.nemo"))
    if len(matches) != 1:
        raise ValueError(
            f"exactly one .nemo file is required in {source.name}, found {len(matches)}"
        )
    return matches[0]


def _hub_nemo_file(repo_id: str, revision: str) -> Path:
    """Download the ``.nemo`` file of one exact Hub commit; return its local path."""

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(_INSTALL_HINT) from exc
    snapshot = snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=["*.nemo"])
    return _nemo_file(Path(snapshot))


def _runtime_dtype(dtype: str | None) -> Any:
    if dtype is None or dtype == "auto":
        return dtype
    import torch

    return getattr(torch, dtype)


class HaasEngine:
    """Haas-ja-v1.0 or a fine-tune of it, one-best and unscored, on a CUDA GPU.

    ``model`` is a Hub id (pinned by ``revision`` or :data:`HAAS_MODEL_REVISIONS`)
    or a local ``.nemo`` file or directory holding exactly one ``.nemo`` file,
    verified against ``artifact_sha256`` before loading. ``readings`` maps a
    hotword's written form to the spellings Haas would write for it (usually
    kana); an empty list declares that Haas writes it as listed.

    ``runtime`` stands in for the ``haas_asr`` module (``load_model``,
    ``transcribe``, ``Vocabulary``); ``model_loader`` is called like
    ``haas_asr.load_model(path, device=..., dtype=...)`` with the verified local
    ``.nemo`` path and defaults to ``runtime.load_model``. One engine decodes one
    window at a time.
    """

    capabilities: EngineCapabilities = _CAPABILITIES

    def __init__(
        self,
        model: str | Path = "third-intelligence/Haas-ja-v1.0",
        *,
        revision: str | None = None,
        artifact_sha256: str | None = None,
        device: str = "cuda",
        dtype: str | None = "auto",
        batch_size: int = 1,
        vocabulary_alpha: float = 2.0,
        guard: bool = True,
        readings: Mapping[str, Sequence[str]] | None = None,
        model_loader: Callable[..., Any] | None = None,
        runtime: Any = None,
    ) -> None:
        require_integer(batch_size, name="batch_size", minimum=1)
        if (
            isinstance(vocabulary_alpha, bool)
            or not isinstance(vocabulary_alpha, int | float)
            or not math.isfinite(vocabulary_alpha)
            or vocabulary_alpha <= 0
        ):
            raise ValueError("vocabulary_alpha must be a finite positive number")
        if not isinstance(guard, bool):
            raise TypeError("guard must be a bool")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string such as 'cuda'")
        if dtype is not None and dtype not in _DTYPES:
            raise ValueError(f"dtype must be None or one of {sorted(_DTYPES)}")
        self.batch_size = batch_size
        self.vocabulary_alpha = float(vocabulary_alpha)
        self.guard = guard
        self.readings = _readings_table(readings)
        pinned = pin_model(
            model,
            revision=revision,
            artifact_sha256=artifact_sha256,
            known_revisions=HAAS_MODEL_REVISIONS,
            identifier="Haas model artifact",
        )
        self._runtime = runtime if runtime is not None else _import_runtime()
        loader = model_loader if model_loader is not None else self._runtime.load_model
        self._model = loader(
            str(self._nemo_path(pinned)), device=device, dtype=_runtime_dtype(dtype)
        )
        self._lock = threading.Lock()
        settings: dict[str, Any] = {
            "batchSize": batch_size,
            "vocabularyAlpha": self.vocabulary_alpha,
            "guard": guard,
            "decoding": "greedy",
            "readingsSha256": digest_text(
                _canonical_json({word: list(values) for word, values in self.readings.items()})
                if self.readings
                else None
            ),
        }
        self.identity = EngineIdentity(
            engine="haas",
            model=pinned.name,
            revision=pinned.revision,
            artifact_sha256=pinned.artifact_sha256,
            runtime=runtime_versions("haas-asr", "nemo-toolkit", "torch"),
            device=device,
            compute_type=dtype,
            settings=settings,
        )

    @staticmethod
    def _nemo_path(pinned: PinnedModel) -> Path:
        if pinned.local:
            return _nemo_file(Path(pinned.load_from))
        if pinned.revision is None:  # pin_model already guarantees a commit for Hub ids
            raise ValueError(f"an exact revision is required for {pinned.name!r}")
        return _hub_nemo_file(pinned.load_from, pinned.revision)

    def _vocabulary_words(self, hotwords: Sequence[str]) -> tuple[dict[str, list[str]], int]:
        """Hotwords as ``Vocabulary`` entries, and how many are boosted as written."""

        words: dict[str, list[str]] = {}
        missing: list[str] = []
        surface_only = 0
        for hotword in hotwords:
            word = _word(hotword)
            if not word or word in words:
                continue
            if word in self.readings:
                words[word] = list(self.readings[word])
                if all(reading == word for reading in words[word]):
                    surface_only += 1  # boosted only as written, as the caller declared
            elif all(is_kana(character) for character in word):
                words[word] = [_katakana(word)]
            else:
                missing.append(word)
        if missing:
            raise UnsupportedPolicy(
                "haas needs a reading for each non-kana hotword (configure readings=); "
                f"missing: {missing}"
            )
        return words, surface_only

    def transcribe(self, window: AudioWindow, policy: TranscriptionPolicy) -> list[Hypothesis]:
        engine = self.identity.engine
        check_policy(self.capabilities, policy, engine=engine)
        words, surface_only = self._vocabulary_words(policy.hotwords)
        limit_ms = self.capabilities.max_window_ms
        if window.duration_ms > limit_ms:
            raise ValueError(f"{engine} decodes windows of at most {limit_ms} ms")
        samples = window.samples()
        count = len(samples)
        if count == 0:
            raise ValueError(f"{engine} received an empty audio window")
        if count > limit_ms * _SAMPLE_RATE // 1000:
            raise ValueError(f"{engine} decodes windows of at most {limit_ms} ms")
        vocabulary = self._runtime.Vocabulary(words, alpha=self.vocabulary_alpha) if words else None
        with self._lock:
            texts = list(
                self._runtime.transcribe(
                    self._model,
                    [samples],
                    batch_size=self.batch_size,
                    vocabulary=vocabulary,
                    guard=self.guard,
                )
            )
        if len(texts) != 1 or not isinstance(texts[0], str):
            raise RuntimeError(f"{engine} expected one text for one window, got {texts!r}")
        text = texts[0]
        if not text.strip():
            return []
        vocabulary_sha256 = (
            digest_text(_canonical_json({"alpha": self.vocabulary_alpha, "words": words}))
            if words
            else None
        )
        return [
            Hypothesis(
                text=text,
                rank=1,
                details={
                    "sampleCount": int(count),
                    "audioWindowSha256": hashlib.sha256(
                        samples.astype("<f4", copy=False).tobytes()
                    ).hexdigest(),
                    "hotwordCount": len(words),
                    "surfaceOnlyHotwordCount": surface_only,
                    "vocabularySha256": vocabulary_sha256,
                    "guardRedecode": bool(words) and self.guard,
                },
            )
        ]

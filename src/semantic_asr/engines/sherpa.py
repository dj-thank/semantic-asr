# MIT License
#
# Copyright (c) 2026 oboroge0
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# ---
#
# This license covers the source code of this repository only. Pretrained
# models downloaded into `models/` by `scripts/download_models.py` are
# third-party artifacts distributed under their own licenses -- see
# THIRD_PARTY_NOTICES.md. In particular, the ja->en translation model
# (FuguMT / mojicast-fugumt-ja-en-ct2) is CC BY-SA 4.0 (share-alike), not MIT.

"""Japanese sherpa-onnx engines: ReazonSpeech k2 and NeMo Parakeet.

Both engines return the recognizer's one native transcript per window, unscored
and unrewritten. sherpa-onnx's offline route exposes no score comparable with
other engines and no reliable utterance timing, so hypotheses carry neither.

The ReazonSpeech recognizer settings follow hayamimi's MIT-licensed Japanese
route (oboroge0, commit 35a4d9712dd77bdd9833dbc97eb8209d273af773); the MIT notice
above covers those settings. See LICENSES/hayamimi-MIT.txt. The model weights
retain their separate publisher licenses.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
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
)

__all__ = [
    "ParakeetJapaneseEngine",
    "ReazonSpeechK2Engine",
    "RecognizerFactory",
    "decode_samples",
]

_SAMPLE_RATE = 16_000

RecognizerFactory = Callable[..., Any]
"""``factory(constructor, **kwargs)`` returns a sherpa-onnx ``OfflineRecognizer``.

``constructor`` names the ``OfflineRecognizer`` class method to call
(``"from_transducer"`` or ``"from_nemo_ctc"``); ``kwargs`` are its arguments.
"""

_CAPABILITIES = EngineCapabilities(
    n_best=False,
    timestamps=False,
    initial_prompt=False,
    hotwords=False,
    context_prompt=False,
    verbatim_control=False,
    streaming=False,
    score_kind="unscored",
    languages=("ja",),
)


def _sherpa_recognizer(constructor: str, /, **kwargs: Any) -> Any:
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise RuntimeError("install semantic-asr with the 'sherpa' extra") from exc
    return getattr(sherpa_onnx.OfflineRecognizer, constructor)(**kwargs)


def decode_samples(recognizer: Any, samples: Any) -> str:
    """Decode one window of 16 kHz float32 samples; return the stripped text."""

    stream = recognizer.create_stream()
    stream.accept_waveform(_SAMPLE_RATE, samples)
    recognizer.decode_stream(stream)
    return str(stream.result.text or "").strip()


def _model_directory(model_dir: str | Path) -> Path:
    directory = Path(model_dir).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f"model directory not found: {model_dir}")
    return directory


def _label_set_sha256(directory: Path) -> tuple[Path, str]:
    tokens = directory / "tokens.txt"
    if not tokens.is_file() or not tokens.stat().st_size:
        raise ValueError("non-empty model token labels (tokens.txt) are required")
    return tokens, hashlib.sha256(tokens.read_bytes()).hexdigest()


def _exactly_one(directory: Path, pattern: str, label: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"exactly one {label} ({pattern}) is required, found {len(matches)}")
    return matches[0]


def _compute_type(files: Sequence[Path]) -> str | None:
    return "int8" if all(path.name.endswith(".int8.onnx") for path in files) else None


class _SherpaJapaneseEngine:
    """Shared one-window decode for the sherpa-onnx offline recognizers."""

    identity: EngineIdentity
    capabilities: EngineCapabilities = _CAPABILITIES
    _recognizer: Any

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
        text = decode_samples(self._recognizer, samples)
        if not text:
            return []
        return [
            Hypothesis(
                text=text,
                rank=1,
                details={
                    "decodingMethod": self.identity.settings["decodingMethod"],
                    "sampleCount": int(count),
                    "audioWindowSha256": hashlib.sha256(
                        samples.astype("<f4", copy=False).tobytes()
                    ).hexdigest(),
                },
            )
        ]


class ReazonSpeechK2Engine(_SherpaJapaneseEngine):
    """ReazonSpeech k2 (Zipformer transducer, INT8) through sherpa-onnx on CPU.

    ``model_dir`` must hold exactly one ``encoder-*.int8.onnx``,
    ``decoder-*.int8.onnx`` and ``joiner-*.int8.onnx`` plus a non-empty
    ``tokens.txt``; the directory is verified against ``artifact_sha256`` before
    the recognizer is created.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        artifact_sha256: str,
        cpu_threads: int = 2,
        recognizer_factory: RecognizerFactory | None = None,
    ) -> None:
        require_integer(cpu_threads, name="cpu_threads", minimum=1)
        directory = _model_directory(model_dir)
        pinned = pin_model(directory, artifact_sha256=artifact_sha256)
        source = Path(pinned.load_from)
        files = {
            key: _exactly_one(source, f"{key}-*.int8.onnx", f"{key} INT8 model")
            for key in ("encoder", "decoder", "joiner")
        }
        tokens, label_sha256 = _label_set_sha256(source)
        settings = {
            "decodingMethod": "modified_beam_search",
            "maxActivePaths": 4,
            "modelingUnit": "cjkchar",
            "cpuThreads": cpu_threads,
            "labelSetSha256": label_sha256,
        }
        factory = recognizer_factory or _sherpa_recognizer
        self._recognizer = factory(
            "from_transducer",
            **{key: str(path) for key, path in files.items()},
            tokens=str(tokens),
            num_threads=cpu_threads,
            decoding_method="modified_beam_search",
            max_active_paths=4,
            modeling_unit="cjkchar",
            hotwords_score=2.0,
            provider="cpu",
        )
        self.identity = EngineIdentity(
            engine="reazon",
            model=pinned.name,
            artifact_sha256=pinned.artifact_sha256,
            runtime=runtime_versions("sherpa-onnx"),
            device="cpu",
            compute_type=_compute_type(list(files.values())),
            settings=settings,
        )


def _parakeet_layout(directory: Path) -> tuple[str, dict[str, Path]]:
    """Detect a NeMo CTC (``model*.onnx``) or TDT (encoder/decoder/joiner) layout."""

    single = sorted(directory.glob("model*.onnx"))
    parts = {
        key: sorted(directory.glob(f"{key}*.onnx")) for key in ("encoder", "decoder", "joiner")
    }
    transducer = any(parts.values())
    if single and transducer:
        raise ValueError(
            "ambiguous Parakeet layout: both model*.onnx and encoder/decoder/joiner files exist"
        )
    if single:
        return "nemo-ctc", {"model": _exactly_one(directory, "model*.onnx", "Parakeet CTC model")}
    if transducer:
        return "nemo-transducer", {
            key: _exactly_one(directory, f"{key}*.onnx", f"Parakeet {key}") for key in parts
        }
    raise ValueError(
        "no Parakeet model found: expected model*.onnx (CTC) or "
        "encoder*.onnx, decoder*.onnx and joiner*.onnx (TDT)"
    )


class ParakeetJapaneseEngine(_SherpaJapaneseEngine):
    """NeMo Parakeet Japanese through sherpa-onnx on CPU, CTC or TDT export.

    The layout is detected from the files present: a single ``model*.onnx`` is a
    NeMo CTC export; ``encoder*.onnx``, ``decoder*.onnx`` and ``joiner*.onnx`` are
    a NeMo TDT (transducer) export. Both layouts at once is an error. Decoding is
    greedy in both cases.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        artifact_sha256: str,
        cpu_threads: int = 2,
        recognizer_factory: RecognizerFactory | None = None,
    ) -> None:
        require_integer(cpu_threads, name="cpu_threads", minimum=1)
        directory = _model_directory(model_dir)
        pinned = pin_model(directory, artifact_sha256=artifact_sha256)
        source = Path(pinned.load_from)
        kind, files = _parakeet_layout(source)
        tokens, label_sha256 = _label_set_sha256(source)
        settings = {
            "modelKind": kind,
            "decodingMethod": "greedy_search",
            "cpuThreads": cpu_threads,
            "labelSetSha256": label_sha256,
        }
        factory = recognizer_factory or _sherpa_recognizer
        common = {
            "tokens": str(tokens),
            "num_threads": cpu_threads,
            "decoding_method": "greedy_search",
            "provider": "cpu",
        }
        if kind == "nemo-ctc":
            self._recognizer = factory("from_nemo_ctc", model=str(files["model"]), **common)
        else:
            self._recognizer = factory(
                "from_transducer",
                **{key: str(path) for key, path in files.items()},
                model_type="nemo_transducer",
                **common,
            )
        self.identity = EngineIdentity(
            engine="parakeet",
            model=pinned.name,
            artifact_sha256=pinned.artifact_sha256,
            runtime=runtime_versions("sherpa-onnx"),
            device="cpu",
            compute_type=_compute_type(list(files.values())),
            settings=settings,
        )

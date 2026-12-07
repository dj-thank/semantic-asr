"""Named, frozen runtime profiles.

A profile fixes the engine, model, device and decoding settings. Backend knobs
never leak into the call signature: a new combination is a new profile, and its
digest is recorded in every result. v1.0 is a major release, so profile digests
differ from v0.2 even where the names are the same.

No profile carries a confidence calibration: the v0.2 calibration was fitted on
a different selection rule and score, so it is not eligible. Calibrations are
supplied explicitly (see :mod:`semantic_asr.confidence`) after measuring them.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

from .engines.base import Engine
from .engines.registry import ENGINES, load_engine
from .revisions import FASTER_WHISPER_MODEL_REVISIONS, QWEN_ASR_MODEL_REVISIONS

__all__ = ["PROFILES", "RuntimeProfile", "build_engine", "build_transcriber", "runtime_profile"]

VadName = Literal["none", "energy"]


@dataclass(frozen=True, slots=True)
class RuntimeProfile:
    name: str
    description: str
    engine: str = "whisper"
    model: str = "large-v3-turbo"
    model_revision: str | None = None
    device: str = "cpu"
    compute_type: str = "int8"
    beam_size: int = 5
    hypotheses: int = 5
    patience: float = 1.0
    window_ms: int = 28_000
    overlap_ms: int = 1_200
    loop_guard: bool = True
    language: str = "ja"
    vad: VadName = "none"
    itn: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("profile name is required")
        if self.engine not in ENGINES:
            raise ValueError(f"unknown engine {self.engine!r}")
        for name in ("beam_size", "hypotheses", "window_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.hypotheses > self.beam_size:
            raise ValueError("hypotheses cannot exceed beam_size")
        if not 0 <= self.overlap_ms < self.window_ms <= 30_000:
            raise ValueError("windows must be at most 30 s and longer than their overlap")
        if self.vad not in {"none", "energy"}:
            raise ValueError("vad must be 'none' or 'energy'")
        if (
            isinstance(self.patience, bool)
            or not isinstance(self.patience, (int, float))
            or not math.isfinite(self.patience)
            or self.patience <= 0
        ):
            raise ValueError("patience must be a positive, finite number")

    @property
    def digest(self) -> str:
        payload = json.dumps(asdict(self), ensure_ascii=False, sort_keys=True, allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def local_artifact_only(self) -> bool:
        return ENGINES[self.engine].local_artifact_only


_TURBO = FASTER_WHISPER_MODEL_REVISIONS["large-v3-turbo"]

PROFILES: dict[str, RuntimeProfile] = {
    profile.name: profile
    for profile in (
        RuntimeProfile(
            name="cpu-ja-v1",
            description=(
                "Japanese, Whisper large-v3-turbo on CPU (int8), beam 5, 30 s padded windows, "
                "loop guard; the measured default for machines without a supported GPU."
            ),
            model_revision=_TURBO,
        ),
        RuntimeProfile(
            name="cpu-ja-quality-v1",
            description="As cpu-ja-v1 with beam 12, patience 1.4 and 12 hypotheses (batch jobs).",
            model_revision=_TURBO,
            beam_size=12,
            hypotheses=12,
            patience=1.4,
        ),
        RuntimeProfile(
            name="gpu-ja-v1",
            description="Whisper large-v3-turbo on CUDA (float16), beam 12. Not measured here.",
            model_revision=_TURBO,
            device="cuda",
            compute_type="float16",
            beam_size=12,
            hypotheses=12,
            patience=1.4,
        ),
        RuntimeProfile(
            name="whisper-native-cpu-v1",
            description="faster-whisper's own one-best pipeline on CPU (int8), beam 5.",
            engine="whisper-native",
            model_revision=_TURBO,
            hypotheses=1,
        ),
        RuntimeProfile(
            name="reazon-ja-v1",
            description="ReazonSpeech k2 (int8, sherpa-onnx) on CPU; needs a verified local model.",
            engine="reazon",
            model="reazon-research/reazonspeech-k2-v2",
            beam_size=1,
            hypotheses=1,
        ),
        RuntimeProfile(
            name="parakeet-ja-v1",
            description=(
                "Parakeet Japanese (sherpa-onnx export) on CPU; needs a verified local model."
            ),
            engine="parakeet",
            model="nvidia/parakeet-tdt_ctc-0.6b-ja",
            beam_size=1,
            hypotheses=1,
        ),
        RuntimeProfile(
            name="qwen-ja-cpu-v1",
            description="Qwen3-ASR 0.6B on CPU (float32); slow, one-best, context-prompt capable.",
            engine="qwen3-asr",
            model="Qwen/Qwen3-ASR-0.6B",
            model_revision=QWEN_ASR_MODEL_REVISIONS["Qwen/Qwen3-ASR-0.6B"],
            compute_type="float32",
            beam_size=1,
            hypotheses=1,
        ),
        RuntimeProfile(
            name="haas-ja-gpu-v1",
            description=(
                "Haas-ja-v1.0 on an NVIDIA GPU; needs an explicit revision or a verified local "
                "model. Strongest open strict CER reported by its authors (not measured here)."
            ),
            engine="haas",
            model="third-intelligence/Haas-ja-v1.0",
            device="cuda",
            compute_type="auto",
            beam_size=1,
            hypotheses=1,
        ),
        RuntimeProfile(
            name="haas-ja-dialogue-gpu-v1",
            description=(
                "DeNA's dialogue fine-tune of Haas-ja (keeps back-channels, quieter on noise); "
                "NVIDIA GPU; explicit revision or verified local model."
            ),
            engine="haas",
            model="dena-ai/Haas-ja-v1.0-dialogue",
            device="cuda",
            compute_type="auto",
            beam_size=1,
            hypotheses=1,
        ),
        RuntimeProfile(
            name="llmjp-speech-gpu-v1",
            description=(
                "llm-jp-4-8b speech LLM (Whisper encoder + LLM-jp-4 8B) on a GPU; explicit "
                "revisions or verified local models."
            ),
            engine="llmjp-speech",
            model="Atotti/llm-jp-4-8b-speech-asr",
            device="cuda",
            compute_type="bfloat16",
            beam_size=1,
            hypotheses=1,
        ),
    )
}


def runtime_profile(name: str | RuntimeProfile) -> RuntimeProfile:
    if isinstance(name, RuntimeProfile):
        return name
    try:
        return PROFILES[name]
    except KeyError as exc:
        raise ValueError(f"unknown runtime profile {name!r}; known: {sorted(PROFILES)}") from exc


def build_engine(
    profile: str | RuntimeProfile,
    *,
    model: str | None = None,
    revision: str | None = None,
    artifact_sha256: str | None = None,
    **options: Any,
) -> Engine:
    """Construct the profile's engine. Loading a model may download pinned weights.

    ``model`` replaces the profile's model (a Hub id or a local directory);
    ``revision`` pins a Hub id, ``artifact_sha256`` pins a local directory.
    Engines that only run from local artifacts need ``model`` and
    ``artifact_sha256``. Extra ``options`` go to the engine constructor.
    """

    resolved = runtime_profile(profile)
    source = model or resolved.model
    pin = {"revision": revision, "artifact_sha256": artifact_sha256}
    if model is None and revision is None and artifact_sha256 is None:
        pin["revision"] = resolved.model_revision
    if resolved.local_artifact_only:
        if model is None or artifact_sha256 is None:
            raise ValueError(
                f"profile {resolved.name} needs a local model directory and its SHA-256 "
                "(model=..., artifact_sha256=...)"
            )
        return load_engine(
            resolved.engine, model_dir=source, artifact_sha256=artifact_sha256, **options
        )
    kwargs: dict[str, Any] = {"model": source, **pin, **options}
    if resolved.engine in {"whisper", "whisper-native"}:
        kwargs.setdefault("device", resolved.device)
        kwargs.setdefault("compute_type", resolved.compute_type)
        if resolved.engine == "whisper":
            kwargs.setdefault("patience", resolved.patience)
            if not resolved.loop_guard:
                from .engines.whisper import LoopGuard

                kwargs.setdefault("loop_guard", LoopGuard(enabled=False))
    elif resolved.engine == "qwen3-asr":
        kwargs.setdefault("dtype", resolved.compute_type)
        kwargs.setdefault("device_map", "cpu" if resolved.device == "cpu" else "cuda:0")
    elif resolved.engine in {"haas", "llmjp-speech"}:
        kwargs.setdefault("device", resolved.device)
        kwargs.setdefault("dtype", resolved.compute_type)
    return load_engine(resolved.engine, **kwargs)


def build_transcriber(
    profile: str | RuntimeProfile,
    *,
    engine: Engine | None = None,
    second_engine: Engine | None = None,
    calibration: Any | None = None,
    **engine_options: Any,
) -> Any:
    """A :class:`~semantic_asr.transcriber.Transcriber` bound to the profile's settings."""

    from .transcriber import Transcriber
    from .vad import EnergyVAD

    resolved = runtime_profile(profile)
    return Transcriber(
        engine if engine is not None else build_engine(resolved, **engine_options),
        second_engine=second_engine,
        vad=EnergyVAD() if resolved.vad == "energy" else None,
        calibration=calibration,
        window_ms=resolved.window_ms,
        overlap_ms=resolved.overlap_ms,
        beam_size=resolved.beam_size,
        hypotheses=resolved.hypotheses,
        itn=resolved.itn,
    )

"""Known engines, their extras and whether their runtime is installed.

Nothing here imports a runtime or loads a model: availability is checked with
``importlib.util.find_spec`` only.
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from typing import Any

from .base import Engine

__all__ = ["ENGINES", "EngineSpec", "engine_status", "load_engine"]


@dataclass(frozen=True, slots=True)
class EngineSpec:
    name: str
    module: str
    cls: str
    extra: str
    packages: tuple[str, ...]
    default_model: str
    summary: str
    local_artifact_only: bool = False
    gpu_required: bool = False


ENGINES: dict[str, EngineSpec] = {
    spec.name: spec
    for spec in (
        EngineSpec(
            "whisper",
            "semantic_asr.engines.whisper",
            "WhisperEngine",
            "asr",
            ("faster_whisper", "ctranslate2", "numpy"),
            "large-v3-turbo",
            "faster-whisper / CTranslate2 N-best with a loop guard; the measured default",
        ),
        EngineSpec(
            "whisper-native",
            "semantic_asr.engines.whisper",
            "NativeWhisperEngine",
            "asr",
            ("faster_whisper", "ctranslate2", "numpy"),
            "large-v3-turbo",
            "faster-whisper's own one-best pipeline",
        ),
        EngineSpec(
            "reazon",
            "semantic_asr.engines.sherpa",
            "ReazonSpeechK2Engine",
            "sherpa",
            ("sherpa_onnx", "numpy"),
            "reazon-research/reazonspeech-k2-v2",
            "ReazonSpeech k2 transducer on CPU (sherpa-onnx, int8)",
            local_artifact_only=True,
        ),
        EngineSpec(
            "parakeet",
            "semantic_asr.engines.sherpa",
            "ParakeetJapaneseEngine",
            "sherpa",
            ("sherpa_onnx", "numpy"),
            "nvidia/parakeet-tdt_ctc-0.6b-ja",
            "Parakeet Japanese (NeMo CTC or TDT export) on CPU via sherpa-onnx",
            local_artifact_only=True,
        ),
        EngineSpec(
            "qwen3-asr",
            "semantic_asr.engines.qwen",
            "Qwen3ASREngine",
            "qwen",
            ("qwen_asr", "torch"),
            "Qwen/Qwen3-ASR-1.7B",
            "Qwen3-ASR with context prompts; optional Qwen3 forced aligner",
        ),
        EngineSpec(
            "haas",
            "semantic_asr.engines.haas",
            "HaasEngine",
            "haas",
            ("haas_asr", "nemo", "torch"),
            "third-intelligence/Haas-ja-v1.0",
            "Haas-ja (Parakeet-TDT + Kimi Delta Attention); vocabulary boosting; NVIDIA GPU",
            gpu_required=True,
        ),
        EngineSpec(
            "llmjp-speech",
            "semantic_asr.engines.speechllm",
            "LlmJpSpeechEngine",
            "llmjp-speech",
            ("speech_llm_ja", "transformers", "torch"),
            "Atotti/llm-jp-4-8b-speech-asr",
            "Whisper encoder + LLM-jp-4 8B speech LLM; GPU recommended",
            gpu_required=True,
        ),
    )
}


def _installed(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def engine_status() -> list[dict[str, Any]]:
    """One row per engine: extra to install, missing packages, constraints."""

    rows = []
    for spec in ENGINES.values():
        missing = [package for package in spec.packages if not _installed(package)]
        rows.append(
            {
                "engine": spec.name,
                "available": not missing,
                "missing": missing,
                "extra": spec.extra,
                "defaultModel": spec.default_model,
                "localArtifactOnly": spec.local_artifact_only,
                "gpuRequired": spec.gpu_required,
                "summary": spec.summary,
            }
        )
    return rows


def load_engine(name: str, **kwargs: Any) -> Engine:
    """Construct an engine by registry name (imports its module, which loads the model)."""

    try:
        spec = ENGINES[name]
    except KeyError as exc:
        raise ValueError(f"unknown engine {name!r}; known: {sorted(ENGINES)}") from exc
    module = importlib.import_module(spec.module)
    return getattr(module, spec.cls)(**kwargs)

"""Semantic ASR: evidence-preserving Japanese speech recognition.

The public entry points are :func:`transcribe`, :func:`transcribe_segments`
and :func:`load_transcriber`. Names are imported on first use, so
``import semantic_asr`` loads no engine, model or optional dependency.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.2.0"

_EXPORTS: dict[str, str] = {
    # Entry points (compatibility promise)
    "transcribe": "api",
    "transcribe_segments": "api",
    "load_transcriber": "api",
    "TranscriptResult": "api",
    "TranscriptSegment": "api",
    "Utterance": "api",
    # Profiles and engines
    "PROFILES": "profiles",
    "RuntimeProfile": "profiles",
    "build_engine": "profiles",
    "build_transcriber": "profiles",
    "runtime_profile": "profiles",
    "Engine": "engines.base",
    "EngineCapabilities": "engines.base",
    "EngineIdentity": "engines.base",
    "Hypothesis": "engines.base",
    "TranscriptionPolicy": "engines.base",
    "engine_status": "engines.registry",
    # Core
    "Transcriber": "transcriber",
    "LongformResult": "transcriber",
    "ObservedTranscript": "transcript",
    "NormalizedTranscript": "transcript",
    "PlattCalibration": "confidence",
    "EnergyVAD": "vad",
    # Caller-frozen context
    "ContextCatalog": "context_catalog",
    "ContextEntry": "context_catalog",
    "ContextMatch": "context_catalog",
    "ContextSelection": "context_catalog",
    "load_context_catalog": "context_catalog",
}

__all__ = [
    "__version__",
    "ContextCatalog",
    "ContextEntry",
    "ContextMatch",
    "ContextSelection",
    "EnergyVAD",
    "Engine",
    "EngineCapabilities",
    "EngineIdentity",
    "Hypothesis",
    "LongformResult",
    "NormalizedTranscript",
    "ObservedTranscript",
    "PROFILES",
    "PlattCalibration",
    "RuntimeProfile",
    "Transcriber",
    "TranscriptResult",
    "TranscriptSegment",
    "TranscriptionPolicy",
    "Utterance",
    "build_engine",
    "build_transcriber",
    "engine_status",
    "load_context_catalog",
    "load_transcriber",
    "runtime_profile",
    "transcribe",
    "transcribe_segments",
]


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'semantic_asr' has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})


if TYPE_CHECKING:  # pragma: no cover - static analysers only
    from .api import (
        TranscriptResult,
        TranscriptSegment,
        Utterance,
        load_transcriber,
        transcribe,
        transcribe_segments,
    )
    from .confidence import PlattCalibration
    from .context_catalog import (
        ContextCatalog,
        ContextEntry,
        ContextMatch,
        ContextSelection,
        load_context_catalog,
    )
    from .engines.base import (
        Engine,
        EngineCapabilities,
        EngineIdentity,
        Hypothesis,
        TranscriptionPolicy,
    )
    from .engines.registry import engine_status
    from .profiles import PROFILES, RuntimeProfile, build_engine, build_transcriber, runtime_profile
    from .transcriber import LongformResult, Transcriber
    from .transcript import NormalizedTranscript, ObservedTranscript
    from .vad import EnergyVAD

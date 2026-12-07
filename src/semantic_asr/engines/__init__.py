"""ASR engines behind one contract (see :mod:`semantic_asr.engines.base`).

Importing this package loads no runtime and no model. Concrete engines live in
submodules and import their runtime only when constructed.
"""

from .base import (
    AudioWindow,
    Engine,
    EngineCapabilities,
    EngineIdentity,
    Hypothesis,
    ScoreKind,
    TimedSpan,
    TranscriptionPolicy,
    UnsupportedPolicy,
    check_policy,
    validate_hypotheses,
)

__all__ = [
    "AudioWindow",
    "Engine",
    "EngineCapabilities",
    "EngineIdentity",
    "Hypothesis",
    "ScoreKind",
    "TimedSpan",
    "TranscriptionPolicy",
    "UnsupportedPolicy",
    "check_policy",
    "validate_hypotheses",
]

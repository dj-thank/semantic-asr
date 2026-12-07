"""The engine contract: one audio window (at most 30 s) in, ranked hypotheses out.

An engine is an ASR model plus its runtime. It never sees more than one window and
never rewrites its own output. Everything an engine returns is *evidence*: text in
the engine's own preference order, the engine's native score when it has one (and
the score domain that score is comparable within), utterance spans relative to the
window, and loop-guard flags. Selection, normalization, confidence and status are
decided outside the engine.

Engines import their heavy runtime (faster-whisper, sherpa-onnx, NeMo, qwen-asr,
transformers) inside ``__init__`` so ``import semantic_asr`` stays dependency-free.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Literal, Protocol, runtime_checkable

__all__ = [
    "looks_like_absolute_path",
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
    "digest_text",
    "validate_hypotheses",
]

ScoreKind = Literal[
    # Cumulative sequence log-likelihood under the engine's own model.
    "log-likelihood",
    # The engine's ranking score, e.g. CTranslate2's length-penalised log-likelihood.
    "length-normalized-log-likelihood",
    # Text only; there is no native score to compare.
    "unscored",
]
SCORE_KINDS: frozenset[str] = frozenset(
    {"log-likelihood", "length-normalized-log-likelihood", "unscored"}
)

_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
MAX_WINDOW_MS = 30_000


def looks_like_absolute_path(value: str) -> bool:
    """True for an absolute path on any OS (POSIX, Windows drive or UNC, or ``~``).

    Checked independently of the running OS, so a POSIX path recorded on
    Windows (or a Windows path on Linux) is still refused as provenance.
    """

    text = str(value)
    return (
        PurePosixPath(text).is_absolute()
        or PureWindowsPath(text).is_absolute()
        or text.startswith(("\\", "~"))
    )


def digest_text(value: str | None) -> str | None:
    """SHA-256 of prompt-like text, so provenance never stores the text itself."""

    if not value:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _jsonable(value: Any, *, name: str) -> Any:
    """Return *value* if it round-trips through strict JSON, else raise."""

    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be JSON-serialisable without NaN or infinity") from exc
    return value


@dataclass(frozen=True, slots=True)
class EngineIdentity:
    """Everything that pins which model and runtime produced a hypothesis.

    ``model`` is a Hub id or the *name* of a local artifact directory, never an
    absolute path (paths can be private). A model is pinned by an exact Hub
    commit (``revision``) or by the SHA-256 of its local bytes
    (``artifact_sha256``); an unpinned identity is allowed only for test and demo
    engines, and is reported as such.
    """

    engine: str
    model: str
    revision: str | None = None
    artifact_sha256: str | None = None
    runtime: str | None = None
    device: str = "cpu"
    compute_type: str | None = None
    settings: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.engine or not self.model:
            raise ValueError("engine and model names are required")
        if looks_like_absolute_path(self.model):
            raise ValueError("model must be a Hub id or artifact name, not an absolute path")
        if self.revision is not None and not _COMMIT.fullmatch(self.revision):
            raise ValueError("revision must be an exact 40-character lowercase commit SHA")
        if self.artifact_sha256 is not None and not _SHA256.fullmatch(self.artifact_sha256):
            raise ValueError("artifact_sha256 must be a 64-character lowercase SHA-256")
        object.__setattr__(self, "settings", dict(self.settings))
        _jsonable(self.settings, name="engine settings")

    @property
    def pinned(self) -> bool:
        return self.revision is not None or self.artifact_sha256 is not None

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["settings"] = dict(self.settings)
        payload["pinned"] = self.pinned
        return payload

    @property
    def digest(self) -> str:
        return hashlib.sha256(_canonical(self.as_dict()).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class EngineCapabilities:
    """What an engine can honour. Requests outside these are refused, not ignored."""

    n_best: bool = False
    timestamps: bool = False
    initial_prompt: bool = False
    hotwords: bool = False
    context_prompt: bool = False
    verbatim_control: bool = False
    streaming: bool = False
    score_kind: ScoreKind = "unscored"
    max_window_ms: int = MAX_WINDOW_MS
    # Empty means the engine accepts any language code (and automatic detection).
    languages: tuple[str, ...] = ("ja",)

    def __post_init__(self) -> None:
        if self.score_kind not in SCORE_KINDS:
            raise ValueError(f"unknown score kind: {self.score_kind!r}")
        if not 0 < self.max_window_ms <= MAX_WINDOW_MS:
            raise ValueError("max_window_ms must lie in (0, 30000]")


@dataclass(frozen=True, slots=True)
class TranscriptionPolicy:
    """Per-call request. ``verbatim`` keeps fillers, back-channels and restarts."""

    language: str | None = "ja"
    beam_size: int = 5
    hypotheses: int = 5
    verbatim: bool = True
    initial_prompt: str | None = None
    hotwords: tuple[str, ...] = ()
    context: str | None = None

    def __post_init__(self) -> None:
        for name in ("beam_size", "hypotheses"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.hypotheses > self.beam_size:
            raise ValueError("hypotheses cannot exceed beam_size")
        if self.language is not None and not str(self.language).strip():
            raise ValueError("language must be a code or None for automatic detection")
        if self.language in {"auto"}:
            object.__setattr__(self, "language", None)
        cleaned = tuple(dict.fromkeys(str(word).strip() for word in self.hotwords))
        object.__setattr__(self, "hotwords", tuple(word for word in cleaned if word))
        if self.initial_prompt is not None and not self.initial_prompt.strip():
            object.__setattr__(self, "initial_prompt", None)
        if self.context is not None and not self.context.strip():
            object.__setattr__(self, "context", None)

    def identity(self) -> dict[str, Any]:
        """Score-changing request controls, with prompt text replaced by digests."""

        return {
            "language": self.language,
            "beamSize": self.beam_size,
            "hypotheses": self.hypotheses,
            "verbatim": self.verbatim,
            "initialPromptSha256": digest_text(self.initial_prompt),
            "hotwordsSha256": digest_text("\n".join(self.hotwords) or None),
            "hotwordCount": len(self.hotwords),
            "contextSha256": digest_text(self.context),
        }


class UnsupportedPolicy(ValueError):
    """The engine cannot honour a requested control; nothing was decoded."""


def check_policy(
    capabilities: EngineCapabilities, policy: TranscriptionPolicy, *, engine: str = "engine"
) -> tuple[str, ...]:
    """Refuse controls the engine cannot honour; return notes for soft limits.

    Conditioning the caller asked for (prompt, hotwords, context, language) is a
    hard error, because silently dropping it would change what the output means.
    Asking for N-best from a one-best engine, or for verbatim output from an engine
    without verbatim control, is recorded as a note instead.
    """

    if policy.initial_prompt and not capabilities.initial_prompt:
        raise UnsupportedPolicy(f"{engine} does not support an initial prompt")
    if policy.hotwords and not capabilities.hotwords:
        raise UnsupportedPolicy(f"{engine} does not support hotwords")
    if policy.context and not capabilities.context_prompt:
        raise UnsupportedPolicy(f"{engine} does not support a context prompt")
    if capabilities.languages:
        if policy.language is None:
            raise UnsupportedPolicy(f"{engine} requires an explicit language")
        if policy.language not in capabilities.languages:
            raise UnsupportedPolicy(
                f"{engine} supports {list(capabilities.languages)}, not {policy.language!r}"
            )
    notes: list[str] = []
    if policy.hypotheses > 1 and not capabilities.n_best:
        notes.append("n-best-unavailable")
    if policy.verbatim and not capabilities.verbatim_control:
        notes.append("verbatim-not-controllable")
    return tuple(notes)


@dataclass(frozen=True, slots=True)
class TimedSpan:
    """Utterance text with times relative to the start of its window."""

    start_ms: int
    end_ms: int | None
    text: str

    def __post_init__(self) -> None:
        if isinstance(self.start_ms, bool) or not isinstance(self.start_ms, int):
            raise TypeError("span start_ms must be an integer")
        if self.start_ms < 0:
            raise ValueError("span start_ms must be non-negative")
        if self.end_ms is not None:
            if isinstance(self.end_ms, bool) or not isinstance(self.end_ms, int):
                raise TypeError("span end_ms must be an integer or None")
            if self.end_ms < self.start_ms:
                raise ValueError("span end_ms must be >= start_ms")


@dataclass(frozen=True, slots=True)
class Hypothesis:
    """One engine output for one window, in the engine's own preference order."""

    text: str
    rank: int
    score: float | None = None
    score_kind: ScoreKind = "unscored"
    score_domain: str | None = None
    spans: tuple[TimedSpan, ...] = ()
    degenerate: bool = False
    degenerate_reasons: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("hypothesis text must be non-empty; return no hypothesis instead")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError("hypothesis rank is a positive, one-based integer")
        if self.score_kind not in SCORE_KINDS:
            raise ValueError(f"unknown score kind: {self.score_kind!r}")
        if self.score_kind == "unscored":
            if self.score is not None:
                raise ValueError("an unscored hypothesis cannot carry a score")
        else:
            if self.score is None or not math.isfinite(float(self.score)):
                raise ValueError("a scored hypothesis needs a finite score")
            if not self.score_domain:
                raise ValueError("a scored hypothesis must name its score domain")
        if self.degenerate_reasons and not self.degenerate:
            raise ValueError("degenerate reasons require degenerate=True")
        object.__setattr__(self, "spans", tuple(self.spans))
        object.__setattr__(self, "degenerate_reasons", tuple(self.degenerate_reasons))
        object.__setattr__(self, "details", dict(self.details))
        _jsonable(self.details, name="hypothesis details")

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "rank": self.rank,
            "score": self.score,
            "scoreKind": self.score_kind,
            "scoreDomain": self.score_domain,
            "spans": [asdict(span) for span in self.spans],
            "degenerate": self.degenerate,
            "degenerateReasons": list(self.degenerate_reasons),
            "details": dict(self.details),
        }


@dataclass(frozen=True, slots=True)
class AudioWindow:
    """A slice of a prepared 16 kHz mono PCM16 WAV file."""

    path: str
    start_ms: int
    end_ms: int
    index: int = 0

    def __post_init__(self) -> None:
        for name in ("start_ms", "end_ms", "index"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"window {name} must be a non-negative integer")
        if self.end_ms <= self.start_ms:
            raise ValueError("window end_ms must be greater than start_ms")

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    def samples(self) -> Any:
        """Float32 samples in [-1, 1) for exactly this window (requires NumPy)."""

        from ..audio import read_pcm16_window

        return read_pcm16_window(self.path, start_ms=self.start_ms, end_ms=self.end_ms)


@runtime_checkable
class Engine(Protocol):
    identity: EngineIdentity
    capabilities: EngineCapabilities

    def transcribe(
        self, window: AudioWindow, policy: TranscriptionPolicy
    ) -> Sequence[Hypothesis]: ...


def validate_hypotheses(
    hypotheses: Sequence[Hypothesis],
    *,
    capabilities: EngineCapabilities,
    window: AudioWindow,
) -> tuple[Hypothesis, ...]:
    """Check an engine's output against its declared contract.

    Ranks must be exactly ``1..n``; scored engines must return scores of their
    declared kind; span times must lie inside the window (a small 500 ms
    tolerance covers Whisper's 20 ms timestamp grid at the window end).
    """

    rows = tuple(hypotheses)
    if not all(isinstance(row, Hypothesis) for row in rows):
        raise TypeError("engines must return Hypothesis objects")
    if sorted(row.rank for row in rows) != list(range(1, len(rows) + 1)):
        raise ValueError("hypothesis ranks must be exactly 1..n")
    rows = tuple(sorted(rows, key=lambda row: row.rank))
    if len(rows) > 1 and not capabilities.n_best:
        raise ValueError("a one-best engine returned several hypotheses")
    limit = window.duration_ms + 500
    for row in rows:
        if row.score_kind not in {"unscored", capabilities.score_kind}:
            raise ValueError("hypothesis score kind differs from the engine's declaration")
        for span in row.spans:
            if span.start_ms > limit or (span.end_ms is not None and span.end_ms > limit):
                raise ValueError("utterance span lies outside its window")
    return rows

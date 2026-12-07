"""Whisper engines on faster-whisper / CTranslate2.

Two engines share one pinned model loader:

* :class:`WhisperEngine` calls CTranslate2's ``generate`` directly so every beam path
  survives as N-best evidence, and restores the protections that direct generation
  bypasses (30 s feature padding, a duration-aware token budget, degeneracy checks and
  a sampled temperature fallback) as explicit, auditable evidence.
* :class:`NativeWhisperEngine` runs faster-whisper's own ``transcribe`` pipeline and
  returns its one-best transcript, unscored.

Neither engine rewrites or drops what the model produced: degenerate paths stay in the
output with their flags. Span times are relative to the start of the window.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..revisions import FASTER_WHISPER_MODEL_REVISIONS
from ._pinning import PinnedModel, pin_model, runtime_versions
from .base import (
    AudioWindow,
    EngineCapabilities,
    EngineIdentity,
    Hypothesis,
    TimedSpan,
    TranscriptionPolicy,
    check_policy,
)

__all__ = [
    "HOTWORD_SEPARATOR",
    "NATIVE_TEMPERATURES",
    "SCORE_DOMAIN_PREFIX",
    "WHISPER_TIMESTAMP_STEP_MS",
    "LoopGuard",
    "NativeWhisperEngine",
    "WhisperEngine",
    "compression_ratio",
    "pad_features_to_window",
    "repeated_ngram_fraction",
    "utterance_spans",
    "window_frames",
]

SAMPLE_RATE = 16_000
WHISPER_TIMESTAMP_STEP_MS = 20
SCORE_DOMAIN_PREFIX = "whisper-score-domain-v1:"
# Hotwords are joined into one prompt string; Japanese text has no word spaces.
HOTWORD_SEPARATOR = "、"
# Deterministic beam search only, as in v0.2's measured native profile. faster-whisper's
# sampled fallback (0.2 ... 1.0) is not enabled until an evaluation shows it helps.
NATIVE_TEMPERATURES: tuple[float, ...] = (0.0,)
_MAX_NEW_TOKENS_CAP = 440
_DEFAULT_MODEL_MAX_LENGTH = 448
_RUNTIME_PACKAGES = ("faster-whisper", "ctranslate2")

ModelLoader = Callable[..., Any]


# --- degeneracy features ---------------------------------------------------------------


def compression_ratio(text: str) -> float:
    """Whisper-style zlib compression ratio; repetition loops compress far above 2.4."""

    data = text.encode("utf-8")
    if not data:
        return 1.0
    return len(data) / len(zlib.compress(data))


def repeated_ngram_fraction(token_ids: Sequence[int], *, order: int = 4) -> float:
    """Fraction of token n-grams that repeat an earlier n-gram in the same sequence."""

    if order < 1:
        raise ValueError("order must be positive")
    if len(token_ids) < order * 2:
        return 0.0
    grams = [tuple(token_ids[index : index + order]) for index in range(len(token_ids) - order + 1)]
    return 1.0 - len(set(grams)) / len(grams)


# --- feature padding -------------------------------------------------------------------


def pad_features_to_window(features: Any, nb_max_frames: int) -> Any:
    """Zero-pad (or trim) log-mel features to one full Whisper window.

    Whisper was trained on 30 s windows. ``faster_whisper.transcribe`` pads every segment
    with ``pad_or_trim`` before encoding; calling the encoder on an unpadded short clip makes
    the decoder hallucinate and loop until ``max_length``. Direct ``generate`` bypasses that
    padding, so every direct-generate engine must pad before ``encode``.
    """

    import numpy as np

    array = np.asarray(features)
    if array.ndim == 2:
        array = np.expand_dims(array, 0)
    if nb_max_frames < 1:
        raise ValueError("nb_max_frames must be positive")
    frames = array.shape[-1]
    if frames == nb_max_frames:
        return array
    if frames > nb_max_frames:
        return array[..., :nb_max_frames]
    padding = [(0, 0)] * (array.ndim - 1) + [(0, nb_max_frames - frames)]
    return np.pad(array, padding, mode="constant")


def window_frames(model: Any) -> int:
    """Feature frames in one Whisper window (3000 = 30 s at 10 ms hops by default)."""

    extractor = getattr(model, "feature_extractor", None)
    frames = getattr(extractor, "nb_max_frames", None)
    return int(frames) if frames else 3000


# --- loop guard ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LoopGuard:
    """Degenerate-decode guard for direct CTranslate2 N-best generation.

    ``faster_whisper.transcribe`` protects single-best decoding with a duration-independent
    token budget, a compression-ratio check, and a temperature fallback. Calling the raw
    ``generate`` path bypasses all three, so every beam can inherit one repetition loop and the
    whole N-best list becomes useless. This guard restores those protections as explicit,
    auditable evidence: a duration-aware token budget, per-path degeneracy features, and a
    sampled fallback whose scores stay in their own score domain. Degenerate paths are
    flagged, never dropped.
    """

    enabled: bool = True
    max_tokens_per_second: float = 14.0
    max_tokens_floor: int = 32
    compression_ratio_threshold: float = 2.4
    log_prob_threshold: float = -1.0
    repeated_ngram_threshold: float = 0.35
    max_characters_per_second: float = 12.0
    character_floor: int = 8
    fallback_temperatures: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
    fallback_samples: int = 5

    def __post_init__(self) -> None:
        temperatures = tuple(float(value) for value in self.fallback_temperatures)
        object.__setattr__(self, "fallback_temperatures", temperatures)
        numbers = (
            self.max_tokens_per_second,
            self.compression_ratio_threshold,
            self.log_prob_threshold,
            self.repeated_ngram_threshold,
            self.max_characters_per_second,
            *temperatures,
        )
        if not all(math.isfinite(float(value)) for value in numbers):
            raise ValueError("loop-guard thresholds must be finite")
        if self.max_tokens_per_second <= 0 or self.max_tokens_floor < 1:
            raise ValueError("token budget must be positive")
        if self.compression_ratio_threshold <= 1.0:
            raise ValueError("compression_ratio_threshold must exceed 1.0")
        if not 0.0 <= self.repeated_ngram_threshold <= 1.0:
            raise ValueError("repeated_ngram_threshold must lie in [0, 1]")
        if any(value <= 0 for value in temperatures):
            raise ValueError("fallback temperatures must be positive")
        if self.fallback_samples < 1:
            raise ValueError("fallback_samples must be positive")
        if self.max_characters_per_second <= 0 or self.character_floor < 1:
            raise ValueError("character budget must be positive")

    def max_new_tokens(self, duration_seconds: float) -> int | None:
        """Duration-aware token budget, or ``None`` when the guard is off."""

        if not self.enabled:
            return None
        budget = self.max_tokens_floor + duration_seconds * self.max_tokens_per_second
        return int(max(self.max_tokens_floor, min(_MAX_NEW_TOKENS_CAP, budget)))

    def character_budget(self, duration_seconds: float) -> int:
        """Most non-space characters a window of this length can plausibly hold."""

        return int(self.character_floor + duration_seconds * self.max_characters_per_second)

    def degeneracy(
        self,
        text: str,
        token_ids: Sequence[int] = (),
        avg_logprob: float | None = None,
        *,
        duration_seconds: float | None = None,
    ) -> tuple[tuple[str, ...], dict[str, Any]]:
        """Return ``(reasons, features)`` for one decoded path.

        Features are always measured; reasons are empty when the guard is disabled.
        ``avg_logprob=None`` (an unscored decode) skips the log-probability rule, and
        ``duration_seconds=None`` skips the character-budget rule.
        """

        ratio = compression_ratio(text)
        repeated = repeated_ngram_fraction(token_ids)
        characters = sum(1 for character in text if not character.isspace())
        budget = None if duration_seconds is None else self.character_budget(duration_seconds)
        reasons: list[str] = []
        if self.enabled:
            if ratio > self.compression_ratio_threshold:
                reasons.append("compression-ratio")
            if repeated > self.repeated_ngram_threshold:
                reasons.append("repeated-ngram")
            if avg_logprob is not None and avg_logprob < self.log_prob_threshold:
                reasons.append("low-logprob")
            if budget is not None and characters > budget:
                reasons.append("character-budget")
        features = {
            "compressionRatio": ratio,
            "repeatedNgramFraction": repeated,
            "characterCount": characters,
            "characterBudget": budget,
        }
        return tuple(reasons), features

    @property
    def stages(self) -> tuple[tuple[str, float], ...]:
        """``(stage id, temperature)``: beam search first, then sampled fallbacks."""

        if not self.enabled:
            return (("beam", 0.0),)
        return (
            ("beam", 0.0),
            *(
                (f"sample-t{temperature:g}", temperature)
                for temperature in self.fallback_temperatures
            ),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "maxTokensPerSecond": self.max_tokens_per_second,
            "maxTokensFloor": self.max_tokens_floor,
            "compressionRatioThreshold": self.compression_ratio_threshold,
            "logProbThreshold": self.log_prob_threshold,
            "repeatedNgramThreshold": self.repeated_ngram_threshold,
            "maxCharactersPerSecond": self.max_characters_per_second,
            "characterFloor": self.character_floor,
            "fallbackTemperatures": list(self.fallback_temperatures),
            "fallbackSamples": self.fallback_samples,
        }


# --- utterance spans -------------------------------------------------------------------


def utterance_spans(
    token_ids: Sequence[int],
    *,
    timestamp_begin: int,
    decode: Callable[[Sequence[int]], str],
    step_ms: int = WHISPER_TIMESTAMP_STEP_MS,
) -> tuple[TimedSpan, ...]:
    """Recover utterance spans from Whisper timestamp tokens.

    Whisper emits ``<|t0|> text <|t1|>`` groups; a timestamp token whose value is
    ``timestamp_begin + k`` marks ``k * 20 ms``. Text between two timestamps is one
    utterance. Text before any timestamp starts at 0; text without a closing timestamp is
    left open (``end_ms=None``), as is a span whose closing timestamp precedes its opening
    one. Times are relative to the decoded window.
    """

    spans: list[TimedSpan] = []
    start: int | None = None
    buffer: list[int] = []
    for raw in token_ids:
        token = int(raw)
        if token >= timestamp_begin:
            moment = (token - timestamp_begin) * step_ms
            if buffer:
                text = decode(buffer).strip()
                if text:
                    opened = start if start is not None else 0
                    spans.append(TimedSpan(opened, moment if moment >= opened else None, text))
                buffer = []
            start = moment
        else:
            buffer.append(token)
    if buffer:
        text = decode(buffer).strip()
        if text:
            spans.append(TimedSpan(start if start is not None else 0, None, text))
    return tuple(spans)


def _clamp_spans(spans: Sequence[TimedSpan], limit_ms: int) -> tuple[tuple[TimedSpan, ...], int]:
    """Clamp span times to the audio that exists; return the spans and how many changed.

    Whisper sees 30 s of padded features and can place timestamps in the padding.
    Times past the end of the window's audio carry no information beyond "at the end".
    """

    clamped: list[TimedSpan] = []
    changed = 0
    for span in spans:
        start = min(span.start_ms, limit_ms)
        end = None if span.end_ms is None else min(max(span.end_ms, start), limit_ms)
        if (start, end) != (span.start_ms, span.end_ms):
            changed += 1
            span = TimedSpan(start, end, span.text)
        clamped.append(span)
    return tuple(clamped), changed


# --- shared runtime helpers ------------------------------------------------------------


def _default_model_loader(load_from: str, **kwargs: Any) -> Any:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover - exercised through a sys.modules stub
        raise RuntimeError("install semantic-asr with the 'asr' extra") from exc
    return WhisperModel(load_from, **kwargs)


def _tokenizer_class() -> Any:
    try:
        from faster_whisper.tokenizer import Tokenizer
    except ImportError as exc:  # pragma: no cover - optional runtime
        raise RuntimeError("install semantic-asr with the 'asr' extra") from exc
    return Tokenizer


def _pin_whisper(
    model: str | os.PathLike[str], revision: str | None, artifact_sha256: str | None
) -> PinnedModel:
    return pin_model(
        model,
        revision=revision,
        artifact_sha256=artifact_sha256,
        known_revisions=FASTER_WHISPER_MODEL_REVISIONS,
        identifier="Whisper model artifact",
    )


def _load_whisper(
    pinned: PinnedModel,
    *,
    device: str,
    compute_type: str,
    cpu_threads: int,
    model_loader: ModelLoader | None,
) -> Any:
    loader = _default_model_loader if model_loader is None else model_loader
    return loader(
        pinned.load_from,
        device=device,
        compute_type=compute_type,
        revision=pinned.revision,
        cpu_threads=cpu_threads,
    )


def _check_cpu_threads(cpu_threads: int) -> int:
    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 0:
        raise ValueError("cpu_threads must be a non-negative integer")
    return cpu_threads


def _window_samples(window: AudioWindow, *, max_window_ms: int) -> Any:
    """Read exactly the window's samples; refuse empty or over-long windows."""

    if window.duration_ms > max_window_ms:
        raise ValueError(f"a Whisper window is at most {max_window_ms} ms")
    samples = window.samples()
    count = len(samples)
    if count == 0:
        raise ValueError("audio window contains no samples")
    if count > max_window_ms * SAMPLE_RATE // 1000:
        raise ValueError("audio window exceeds one Whisper window")
    return samples


def _finite_or_none(value: Any) -> float | None:
    try:
        number = None if value is None else float(value)
    except (TypeError, ValueError):
        return None
    return number if number is not None and math.isfinite(number) else None


def _resolve_language(
    model: Any, samples: Any, requested: str | None
) -> tuple[str, float | None, str]:
    """Forced language, or faster-whisper's public detector (``language=None``)."""

    if requested is not None:
        return str(requested), None, "forced"
    # The public high-level path detects eagerly; its lazy segments are never consumed.
    _segments, info = model.transcribe(
        samples,
        language=None,
        beam_size=1,
        best_of=1,
        temperature=0.0,
        vad_filter=False,
        word_timestamps=False,
        condition_on_previous_text=False,
    )
    language = getattr(info, "language", None)
    if not language:
        raise RuntimeError("faster-whisper returned no detected language")
    return str(language), _finite_or_none(getattr(info, "language_probability", None)), "auto"


def _sha256_json(payload: Any) -> str:
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _single_result(generated: Any) -> Any:
    """Require one utterance wrapper from a direct CTranslate2 ``generate`` call."""

    results = list(generated)
    if len(results) != 1:
        raise RuntimeError("expected exactly one generated utterance")
    return results[0]


@dataclass(frozen=True, slots=True)
class _Path:
    index: int
    text: str
    score: float
    cumulative: float
    avg_logprob: float
    token_count: int
    reasons: tuple[str, ...]
    features: dict[str, Any]
    spans: tuple[TimedSpan, ...]
    clamped_spans: int


def _merge_same_text(paths: Sequence[_Path]) -> list[list[_Path]]:
    """Group identical texts; each group and the group list are best-score first."""

    groups: dict[str, list[_Path]] = {}
    for path in paths:
        groups.setdefault(path.text, []).append(path)
    ordered = [
        sorted(group, key=lambda path: (-path.score, path.index)) for group in groups.values()
    ]
    return sorted(ordered, key=lambda group: (-group[0].score, group[0].index))


# --- direct N-best engine --------------------------------------------------------------


class WhisperEngine:
    """Whisper N-best through direct CTranslate2 generation, every path preserved.

    One window (at most 30 s) is padded to Whisper's 30 s features and decoded with beam
    search. When the beam's best path is degenerate, sampled fallback stages run until one
    stage's best path is healthy. Each stage is its own score domain: CTranslate2 scores
    are comparable only within the stage that produced them.
    """

    def __init__(
        self,
        model: str | os.PathLike[str] = "large-v3-turbo",
        *,
        revision: str | None = None,
        artifact_sha256: str | None = None,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 0,
        length_penalty: float = 1.0,
        patience: float = 1.0,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        loop_guard: LoopGuard | None = None,
        timestamps: bool = True,
        model_loader: ModelLoader | None = None,
    ) -> None:
        self.cpu_threads = _check_cpu_threads(cpu_threads)
        self.length_penalty = float(length_penalty)
        if not math.isfinite(self.length_penalty):
            raise ValueError("length_penalty must be finite")
        self.patience = float(patience)
        if not (math.isfinite(self.patience) and self.patience > 0):
            raise ValueError("patience must be positive")
        self.repetition_penalty = float(repetition_penalty)
        if not (math.isfinite(self.repetition_penalty) and self.repetition_penalty > 0):
            raise ValueError("repetition_penalty must be positive")
        if (
            isinstance(no_repeat_ngram_size, bool)
            or not isinstance(no_repeat_ngram_size, int)
            or no_repeat_ngram_size < 0
        ):
            raise ValueError("no_repeat_ngram_size must be a non-negative integer")
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.loop_guard = LoopGuard() if loop_guard is None else loop_guard
        # Whisper decodes a short clip padded to 30 s far more stably with timestamp tokens:
        # the decoder can close the segment instead of looping to max_length.
        self.timestamps = bool(timestamps)

        pinned = _pin_whisper(model, revision, artifact_sha256)
        self.identity = EngineIdentity(
            engine="whisper",
            model=pinned.name,
            revision=pinned.revision,
            artifact_sha256=pinned.artifact_sha256,
            runtime=runtime_versions(*_RUNTIME_PACKAGES),
            device=str(device),
            compute_type=str(compute_type),
            settings={
                "lengthPenalty": self.length_penalty,
                "patience": self.patience,
                "repetitionPenalty": self.repetition_penalty,
                "noRepeatNgramSize": self.no_repeat_ngram_size,
                "timestamps": self.timestamps,
                "cpuThreads": self.cpu_threads,
                # int8 CPU kernels are not bit-identical across thread counts; near-tie
                # beams can flip between runs, so the thread setting is provenance.
                "ompNumThreads": os.environ.get("OMP_NUM_THREADS"),
                "loopGuard": self.loop_guard.as_dict(),
            },
        )
        self.capabilities = EngineCapabilities(
            n_best=True,
            timestamps=self.timestamps,
            initial_prompt=True,
            hotwords=True,
            context_prompt=False,
            verbatim_control=False,
            score_kind="length-normalized-log-likelihood",
            languages=(),
        )
        self._model = _load_whisper(
            pinned,
            device=str(device),
            compute_type=str(compute_type),
            cpu_threads=self.cpu_threads,
            model_loader=model_loader,
        )

    def transcribe(self, window: AudioWindow, policy: TranscriptionPolicy) -> list[Hypothesis]:
        notes = check_policy(self.capabilities, policy, engine=self.identity.engine)
        samples = _window_samples(window, max_window_ms=self.capabilities.max_window_ms)
        duration_seconds = len(samples) / SAMPLE_RATE
        limit_ms = len(samples) * 1000 // SAMPLE_RATE
        model = self._model

        tokenizer_class = _tokenizer_class()
        language, language_probability, language_policy = _resolve_language(
            model, samples, policy.language
        )
        tokenizer = tokenizer_class(
            model.hf_tokenizer,
            model.model.is_multilingual,
            task="transcribe",
            language=language,
        )
        features = model.feature_extractor(samples)
        if isinstance(features, tuple):
            features = features[0]
        encoded = model.encode(pad_features_to_window(features, window_frames(model)))

        initial_tokens = (
            list(tokenizer.encode(policy.initial_prompt)) if policy.initial_prompt else []
        )
        prompt = model.get_prompt(
            tokenizer,
            previous_tokens=initial_tokens,
            without_timestamps=not self.timestamps,
            hotwords=HOTWORD_SEPARATOR.join(policy.hotwords) or None,
        )

        guard = self.loop_guard
        max_new_tokens = guard.max_new_tokens(duration_seconds)
        model_max_length = int(getattr(model, "max_length", _DEFAULT_MODEL_MAX_LENGTH))
        max_length = (
            model_max_length
            if max_new_tokens is None
            else min(model_max_length, len(prompt) + max_new_tokens)
        )
        shared = {
            "language": language,
            "languageProbability": language_probability,
            "languagePolicy": language_policy,
            "maxNewTokens": max_new_tokens,
            "policyNotes": list(notes),
        }

        hypotheses: list[Hypothesis] = []
        for stage, temperature in guard.stages:
            generate_kwargs = self._generate_kwargs(policy, temperature, max_length=max_length)
            result = _single_result(model.model.generate(encoded, [prompt], **generate_kwargs))
            domain = self._score_domain(
                policy,
                stage=stage,
                temperature=temperature,
                generate_kwargs=generate_kwargs,
                max_length=max_length,
                language=language,
            )
            groups = _merge_same_text(
                self._paths(
                    result,
                    tokenizer=tokenizer,
                    duration_seconds=duration_seconds,
                    limit_ms=limit_ms,
                )
            )
            no_speech = _finite_or_none(getattr(result, "no_speech_prob", None))
            for group in groups:
                best = group[0]
                hypotheses.append(
                    Hypothesis(
                        text=best.text,
                        rank=len(hypotheses) + 1,
                        score=best.score,
                        score_kind="length-normalized-log-likelihood",
                        score_domain=domain,
                        spans=best.spans,
                        degenerate=bool(best.reasons),
                        degenerate_reasons=best.reasons,
                        details={
                            "stage": stage,
                            "temperature": temperature,
                            "cumulativeLogLikelihood": best.cumulative,
                            "avgLogprob": best.avg_logprob,
                            "tokenCount": best.token_count,
                            "noSpeechProbability": no_speech,
                            **best.features,
                            **shared,
                            "pathCount": len(group),
                            "cumulativeLogLikelihoods": [path.cumulative for path in group],
                            "clampedSpanCount": best.clamped_spans,
                        },
                    )
                )
            # An empty stage is Whisper reporting silence; sampling it only invites
            # hallucination. Fall back only while the stage's best path is degenerate.
            if not groups or not groups[0][0].reasons:
                break
        return hypotheses

    def _generate_kwargs(
        self, policy: TranscriptionPolicy, temperature: float, *, max_length: int
    ) -> dict[str, Any]:
        """Every keyword passed to ``generate``; the score domain hashes exactly these."""

        if temperature > 0:
            stage_kwargs: dict[str, Any] = {
                "beam_size": 1,
                "num_hypotheses": self.loop_guard.fallback_samples,
                "sampling_topk": 0,
                "sampling_temperature": temperature,
            }
        else:
            stage_kwargs = {
                "beam_size": max(policy.beam_size, policy.hypotheses),
                "num_hypotheses": policy.hypotheses,
                "patience": self.patience,
                "sampling_temperature": 0.0,
            }
        return {
            "return_scores": True,
            "return_no_speech_prob": True,
            "length_penalty": self.length_penalty,
            "repetition_penalty": self.repetition_penalty,
            "no_repeat_ngram_size": self.no_repeat_ngram_size,
            "max_length": max_length,
            **stage_kwargs,
        }

    def _score_domain(
        self,
        policy: TranscriptionPolicy,
        *,
        stage: str,
        temperature: float,
        generate_kwargs: dict[str, Any],
        max_length: int,
        language: str,
    ) -> str:
        """Bind every control that can change one stage's score distribution."""

        return SCORE_DOMAIN_PREFIX + _sha256_json(
            {
                "identity": self.identity.as_dict(),
                "policy": policy.identity(),
                "stage": stage,
                "temperature": temperature,
                "generate": generate_kwargs,
                "maxLength": max_length,
                "language": language,
            }
        )

    def _paths(
        self,
        result: Any,
        *,
        tokenizer: Any,
        duration_seconds: float,
        limit_ms: int,
    ) -> list[_Path]:
        sequences = list(result.sequences_ids)
        scores = list(result.scores)
        if len(sequences) != len(scores):
            raise RuntimeError("CTranslate2 returned mismatched hypotheses and scores")
        timestamp_begin = int(tokenizer.timestamp_begin)
        paths: list[_Path] = []
        for index, (tokens, raw_score) in enumerate(zip(sequences, scores, strict=True)):
            token_ids = tuple(int(token) for token in tokens)
            text = tokenizer.decode([token for token in token_ids if token < timestamp_begin])
            text = text.strip()
            if not text:
                continue
            score = float(raw_score)
            if not math.isfinite(score):
                raise RuntimeError("CTranslate2 returned a non-finite path score")
            token_count = max(1, len(token_ids))
            cumulative = score * (token_count**self.length_penalty)
            avg_logprob = cumulative / (token_count + 1)
            reasons, features = self.loop_guard.degeneracy(
                text, token_ids, avg_logprob, duration_seconds=duration_seconds
            )
            spans: tuple[TimedSpan, ...] = ()
            clamped = 0
            if self.timestamps:
                spans, clamped = _clamp_spans(
                    utterance_spans(
                        token_ids, timestamp_begin=timestamp_begin, decode=tokenizer.decode
                    ),
                    limit_ms,
                )
            paths.append(
                _Path(
                    index=index,
                    text=text,
                    score=score,
                    cumulative=cumulative,
                    avg_logprob=avg_logprob,
                    token_count=token_count,
                    reasons=reasons,
                    features=features,
                    spans=spans,
                    clamped_spans=clamped,
                )
            )
        return paths


# --- native pipeline engine ------------------------------------------------------------


class NativeWhisperEngine:
    """faster-whisper's own ``transcribe`` pipeline: one unscored hypothesis per window.

    Deterministic beam search (no sampled temperature fallback), no conditioning on
    previous text, no VAD. Native segment scores are kept as diagnostics only; they are
    not turned into a window score. The loop guard flags compression-ratio and
    character-budget degeneracy (there is no score, so no log-probability rule).
    """

    def __init__(
        self,
        model: str | os.PathLike[str] = "large-v3-turbo",
        *,
        revision: str | None = None,
        artifact_sha256: str | None = None,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 0,
        loop_guard: LoopGuard | None = None,
        model_loader: ModelLoader | None = None,
    ) -> None:
        self.cpu_threads = _check_cpu_threads(cpu_threads)
        self.loop_guard = LoopGuard() if loop_guard is None else loop_guard
        pinned = _pin_whisper(model, revision, artifact_sha256)
        self.identity = EngineIdentity(
            engine="whisper-native",
            model=pinned.name,
            revision=pinned.revision,
            artifact_sha256=pinned.artifact_sha256,
            runtime=runtime_versions(*_RUNTIME_PACKAGES),
            device=str(device),
            compute_type=str(compute_type),
            settings={
                "temperatures": list(NATIVE_TEMPERATURES),
                "conditionOnPreviousText": False,
                "vadFilter": False,
                "cpuThreads": self.cpu_threads,
                "ompNumThreads": os.environ.get("OMP_NUM_THREADS"),
                "loopGuard": self.loop_guard.as_dict(),
            },
        )
        self.capabilities = EngineCapabilities(
            n_best=False,
            timestamps=True,
            initial_prompt=True,
            hotwords=True,
            context_prompt=False,
            verbatim_control=False,
            score_kind="unscored",
            languages=(),
        )
        self._model = _load_whisper(
            pinned,
            device=str(device),
            compute_type=str(compute_type),
            cpu_threads=self.cpu_threads,
            model_loader=model_loader,
        )

    def transcribe(self, window: AudioWindow, policy: TranscriptionPolicy) -> list[Hypothesis]:
        notes = check_policy(self.capabilities, policy, engine=self.identity.engine)
        samples = _window_samples(window, max_window_ms=self.capabilities.max_window_ms)
        duration_seconds = len(samples) / SAMPLE_RATE
        limit_ms = len(samples) * 1000 // SAMPLE_RATE
        segments, info = self._model.transcribe(
            samples,
            language=policy.language,
            beam_size=policy.beam_size,
            temperature=NATIVE_TEMPERATURES,
            condition_on_previous_text=False,
            vad_filter=False,
            word_timestamps=False,
            initial_prompt=policy.initial_prompt,
            hotwords=HOTWORD_SEPARATOR.join(policy.hotwords) or None,
        )
        segments = list(segments)
        text = "".join(str(segment.text) for segment in segments).strip()
        if not text:
            return []

        spans: list[TimedSpan] = []
        for segment in segments:
            segment_text = str(segment.text).strip()
            if not segment_text:
                continue
            start = max(0, round(float(segment.start) * 1000))
            end = max(start, round(float(segment.end) * 1000))
            spans.append(TimedSpan(start, end, segment_text))
        clamped_spans, clamped = _clamp_spans(spans, limit_ms)

        reasons, features = self.loop_guard.degeneracy(text, duration_seconds=duration_seconds)
        detected = getattr(info, "language", None)
        language = policy.language or (str(detected) if detected else None)
        return [
            Hypothesis(
                text=text,
                rank=1,
                score=None,
                score_kind="unscored",
                score_domain=None,
                spans=clamped_spans,
                degenerate=bool(reasons),
                degenerate_reasons=reasons,
                details={
                    "nativeSegments": [
                        {
                            "avgLogprob": _finite_or_none(getattr(segment, "avg_logprob", None)),
                            "noSpeechProbability": _finite_or_none(
                                getattr(segment, "no_speech_prob", None)
                            ),
                            "compressionRatio": _finite_or_none(
                                getattr(segment, "compression_ratio", None)
                            ),
                        }
                        for segment in segments
                    ],
                    "language": language,
                    "languageProbability": _finite_or_none(
                        getattr(info, "language_probability", None)
                    ),
                    "languagePolicy": "forced" if policy.language else "auto",
                    "compressionRatio": features["compressionRatio"],
                    "characterCount": features["characterCount"],
                    "characterBudget": features["characterBudget"],
                    "clampedSpanCount": clamped,
                    "policyNotes": list(notes),
                },
            )
        ]

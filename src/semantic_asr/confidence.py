"""Calibrated confidence: a probability only where one has been measured.

A :class:`PlattCalibration` maps the uncalibrated class posterior of
:mod:`semantic_asr.scores` to ``P(label)`` for one exact engine identity and
request policy, fitted on held-out data. Anything else gets ``confidence=None``
and the status ``"uncalibrated"``. A calibration that does not match the engine
digest and policy digest is never applied, so a different model, runtime,
decoding setting or prompt cannot silently reuse it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

__all__ = ["PlattCalibration", "fit_platt", "policy_digest"]

_EPSILON = 1e-6


def policy_digest(policy_identity: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(policy_identity), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _logit(value: float) -> float:
    clipped = min(1 - _EPSILON, max(_EPSILON, float(value)))
    return math.log(clipped / (1 - clipped))


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1 + exponential)


@dataclass(frozen=True, slots=True)
class PlattCalibration:
    """``P(label) = sigmoid(slope * logit(feature) + intercept)`` for one scope."""

    slope: float
    intercept: float
    engine_digest: str
    policy_digest: str
    label: str = "lenient-cer-zero"
    feature: str = "class-posterior"
    fitted_on: str = ""
    samples: int = 0
    accept_threshold: float | None = None

    def __post_init__(self) -> None:
        for name in ("slope", "intercept"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number")
        if len(self.engine_digest) != 64 or len(self.policy_digest) != 64:
            raise ValueError("calibration scope needs SHA-256 engine and policy digests")
        if self.accept_threshold is not None and not 0 < self.accept_threshold < 1:
            raise ValueError("accept_threshold must lie in (0, 1)")

    def eligible(self, *, engine_digest: str, policy_digest: str) -> bool:
        return engine_digest == self.engine_digest and policy_digest == self.policy_digest

    def apply(self, feature: float) -> float:
        if not math.isfinite(float(feature)):
            raise ValueError("calibration feature must be finite")
        return _sigmoid(self.slope * _logit(feature) + self.intercept)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_platt(
    features: Sequence[float],
    labels: Sequence[bool],
    *,
    iterations: int = 100,
    l2: float = 1e-3,
) -> tuple[float, float]:
    """Fit ``(slope, intercept)`` by Newton's method on logit features.

    A small L2 penalty keeps the fit finite on separable data. Use held-out
    data only: features from the evaluation split must never be refit here.
    """

    if len(features) != len(labels) or len(features) < 2:
        raise ValueError("need at least two paired features and labels")
    if len(set(bool(label) for label in labels)) < 2:
        raise ValueError("calibration needs both positive and negative labels")
    xs = [_logit(value) for value in features]
    ys = [1.0 if label else 0.0 for label in labels]
    slope, intercept = 1.0, 0.0
    for _ in range(iterations):
        g_slope = l2 * slope
        g_intercept = 0.0
        h_ss = l2
        h_si = 0.0
        h_ii = 0.0
        for x, y in zip(xs, ys, strict=True):
            p = _sigmoid(slope * x + intercept)
            weight = max(p * (1 - p), 1e-12)
            g_slope += (p - y) * x
            g_intercept += p - y
            h_ss += weight * x * x
            h_si += weight * x
            h_ii += weight
        determinant = h_ss * h_ii - h_si * h_si
        if determinant <= 0:
            break
        step_slope = (h_ii * g_slope - h_si * g_intercept) / determinant
        step_intercept = (h_ss * g_intercept - h_si * g_slope) / determinant
        slope -= step_slope
        intercept -= step_intercept
        if max(abs(step_slope), abs(step_intercept)) < 1e-10:
            break
    return slope, intercept

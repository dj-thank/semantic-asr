"""What engine scores mean, and the one diagnostic derived from them.

Engine scores are log-likelihoods inside one *score domain* (one model, runtime,
request and decoding stage). They are never probabilities of being correct and
are never compared across domains. The only quantity derived here is the
**class posterior**: hypotheses whose text is identical after
:func:`~semantic_asr.kana.lenient_key` form a class, and the softmax over each
class's pooled path likelihood says how concentrated the engine's own N-best
mass is. It is an *uncalibrated* diagnostic; a probability of correctness exists
only after :mod:`semantic_asr.confidence` fits a calibration on held-out data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .engines.base import Hypothesis
from .kana import lenient_key

__all__ = ["ClassPosterior", "class_posterior", "logsumexp"]


def logsumexp(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("logsumexp of an empty sequence")
    peak = max(values)
    if peak == -math.inf:
        return -math.inf
    return peak + math.log(sum(math.exp(value - peak) for value in values))


@dataclass(frozen=True, slots=True)
class ClassPosterior:
    """Uncalibrated share of path likelihood held by each lenient text class."""

    score_domain: str
    classes: tuple[tuple[str, float], ...]
    selected_key: str
    selected: float
    paths: int

    kind: str = "uncalibrated-class-posterior"

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "scoreDomain": self.score_domain,
            "selected": self.selected,
            "classes": [{"key": key, "posterior": value} for key, value in self.classes],
            "paths": self.paths,
        }


def _path_log_likelihoods(hypothesis: Hypothesis) -> list[float] | None:
    details = hypothesis.details
    pooled = details.get("cumulativeLogLikelihoods")
    if isinstance(pooled, list) and pooled:
        values = [float(value) for value in pooled]
    elif "cumulativeLogLikelihood" in details:
        values = [float(details["cumulativeLogLikelihood"])]
    elif hypothesis.score_kind == "log-likelihood" and hypothesis.score is not None:
        values = [float(hypothesis.score)]
    else:
        return None
    return values if all(math.isfinite(value) for value in values) else None


def class_posterior(
    hypotheses: Sequence[Hypothesis], selected: Hypothesis | None
) -> ClassPosterior | None:
    """Pool path likelihoods by lenient text class within the selected path's domain.

    Returns ``None`` when the selected hypothesis is unscored or carries no
    sequence log-likelihood: an unscored engine has no posterior, and none is
    invented for it.
    """

    if selected is None or selected.score_domain is None:
        return None
    if _path_log_likelihoods(selected) is None:
        return None
    domain = selected.score_domain
    mass: dict[str, list[float]] = {}
    paths = 0
    for hypothesis in hypotheses:
        if hypothesis.score_domain != domain:
            continue
        values = _path_log_likelihoods(hypothesis)
        if values is None:
            continue
        key = lenient_key(hypothesis.text) or hypothesis.text
        mass.setdefault(key, []).extend(values)
        paths += len(values)
    pooled = {key: logsumexp(values) for key, values in mass.items()}
    total = logsumexp(list(pooled.values()))
    if not math.isfinite(total):
        return None
    classes = tuple(
        sorted(
            ((key, math.exp(value - total)) for key, value in pooled.items()),
            key=lambda row: (-row[1], row[0]),
        )
    )
    selected_key = lenient_key(selected.text) or selected.text
    return ClassPosterior(
        score_domain=domain,
        classes=classes,
        selected_key=selected_key,
        selected=dict(classes)[selected_key],
        paths=paths,
    )

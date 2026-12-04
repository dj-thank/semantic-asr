"""Paired, group-clustered bootstrap for system comparisons."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = ["MINIMUM_GROUPS_FOR_SIGNIFICANCE", "PairedComparison", "paired_bootstrap"]

# Fewer resampling units make the percentile interval degenerate (one group gives a
# zero-width interval), so significance flags stay False below this many groups.
MINIMUM_GROUPS_FOR_SIGNIFICANCE = 10


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """Difference ``candidate - baseline`` of a corpus error rate (lower is better)."""

    baseline_rate: float
    candidate_rate: float
    difference: float
    lower: float
    upper: float
    confidence: float
    iterations: int
    groups: int
    samples: int
    improved: int
    tied: int
    harmed: int

    @property
    def significant_improvement(self) -> bool:
        return self.groups >= MINIMUM_GROUPS_FOR_SIGNIFICANCE and self.upper < 0

    @property
    def significant_harm(self) -> bool:
        return self.groups >= MINIMUM_GROUPS_FOR_SIGNIFICANCE and self.lower > 0


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def paired_bootstrap(
    rows: Sequence[tuple[str, int, int, int]],
    *,
    iterations: int = 2000,
    confidence: float = 0.95,
    seed: int = 17,
) -> PairedComparison | None:
    """Bootstrap the difference of micro-averaged error rates.

    Each row is ``(group_id, reference_length, baseline_errors, candidate_errors)``.
    Groups (for example speakers or recordings) are resampled as units so
    correlated utterances are not treated as independent. Rows with zero
    reference length are ignored. Returns ``None`` when nothing is scoreable.
    """

    if iterations < 1 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap configuration")
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    improved = tied = harmed = samples = 0
    for group_id, length, baseline, candidate in rows:
        if not str(group_id):
            raise ValueError("group_id is required")
        if min(length, baseline, candidate) < 0:
            raise ValueError("counts must be non-negative")
        if length == 0:
            continue
        samples += 1
        total = groups[str(group_id)]
        total[0] += length
        total[1] += baseline
        total[2] += candidate
        if candidate < baseline:
            improved += 1
        elif candidate > baseline:
            harmed += 1
        else:
            tied += 1
    if not groups:
        return None
    totals = [tuple(value) for _, value in sorted(groups.items())]

    def rates(selection: Sequence[tuple[int, ...]]) -> tuple[float, float]:
        length = sum(item[0] for item in selection)
        return (
            sum(item[1] for item in selection) / length,
            sum(item[2] for item in selection) / length,
        )

    baseline_rate, candidate_rate = rates(totals)
    generator = random.Random(seed)
    differences = []
    for _ in range(iterations):
        drawn = [generator.choice(totals) for _ in totals]
        left, right = rates(drawn)
        differences.append(right - left)
    alpha = (1 - confidence) / 2
    return PairedComparison(
        baseline_rate=baseline_rate,
        candidate_rate=candidate_rate,
        difference=candidate_rate - baseline_rate,
        lower=_percentile(differences, alpha),
        upper=_percentile(differences, 1 - alpha),
        confidence=confidence,
        iterations=iterations,
        groups=len(totals),
        samples=samples,
        improved=improved,
        tied=tied,
        harmed=harmed,
    )

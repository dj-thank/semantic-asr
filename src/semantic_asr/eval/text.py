"""Character sequences, edit distance and alignment for Japanese scoring."""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from ..kana import lenient_key

ReadingFunction = Callable[[str], "str | None"]
Operation = Literal["equal", "replace", "insert", "delete"]


def strict_characters(text: str) -> list[str]:
    """Scored characters for strict CER: NFKC, whitespace removed, punctuation kept."""

    value = unicodedata.normalize("NFKC", str(text or ""))
    return [character for character in value if not character.isspace()]


def lenient_characters(text: str) -> list[str]:
    """Scored characters for lenient CER: NFKC without whitespace, punctuation or symbols."""

    return list(lenient_key(text))


def edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, expected in enumerate(reference, 1):
        current = [row]
        for column, observed in enumerate(hypothesis, 1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (expected != observed),
                )
            )
        previous = current
    return previous[-1]


@dataclass(frozen=True, slots=True)
class AlignedRegion:
    """One maximal region of an optimal Levenshtein alignment."""

    operation: Operation
    reference: str
    hypothesis: str


def align(reference: Sequence[str], hypothesis: Sequence[str]) -> list[AlignedRegion]:
    """Return an optimal alignment grouped into maximal equal / non-equal regions.

    Ties prefer substitution, then deletion, then insertion, so the result is
    deterministic. Adjacent non-equal operations are merged into one ``replace``
    region (or a pure ``insert``/``delete`` region) so that spelling-variant
    checks see the whole differing span.
    """

    rows, columns = len(reference), len(hypothesis)
    table = [[0] * (columns + 1) for _ in range(rows + 1)]
    for row in range(rows + 1):
        table[row][0] = row
    for column in range(columns + 1):
        table[0][column] = column
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            table[row][column] = min(
                table[row - 1][column] + 1,
                table[row][column - 1] + 1,
                table[row - 1][column - 1] + (reference[row - 1] != hypothesis[column - 1]),
            )
    steps: list[tuple[str, str, str]] = []
    row, column = rows, columns
    while row or column:
        if (
            row
            and column
            and table[row][column]
            == table[row - 1][column - 1] + (reference[row - 1] != hypothesis[column - 1])
        ):
            same = reference[row - 1] == hypothesis[column - 1]
            steps.append(("equal" if same else "edit", reference[row - 1], hypothesis[column - 1]))
            row, column = row - 1, column - 1
        elif row and table[row][column] == table[row - 1][column] + 1:
            steps.append(("edit", reference[row - 1], ""))
            row -= 1
        else:
            steps.append(("edit", "", hypothesis[column - 1]))
            column -= 1
    steps.reverse()

    regions: list[AlignedRegion] = []
    kind: str | None = None
    left: list[str] = []
    right: list[str] = []

    def flush() -> None:
        if kind is None:
            return
        ref, hyp = "".join(left), "".join(right)
        if kind == "equal":
            operation: Operation = "equal"
        elif ref and hyp:
            operation = "replace"
        elif ref:
            operation = "delete"
        else:
            operation = "insert"
        regions.append(AlignedRegion(operation, ref, hyp))

    for step_kind, ref_part, hyp_part in steps:
        if step_kind != kind:
            flush()
            kind, left, right = step_kind, [], []
        left.append(ref_part)
        right.append(hyp_part)
    flush()
    return regions

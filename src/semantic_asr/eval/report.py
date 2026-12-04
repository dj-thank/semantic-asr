"""Evaluate one or more systems on a fixed set of rows and compare them pairwise.

Input rows (JSON objects, one per line in a JSONL file)::

    {
      "id": "utt-0001",                 # required, unique
      "group": "speaker-07",             # optional clustering unit for the bootstrap
      "kind": "speech" | "nonspeech",    # default "speech"
      "reference": "(F えー)明日は三時です",  # may carry CSJ-style annotations
      "durationMs": 2310,                # required for non-speech rows
      "terms": ["Semantic ASR"],         # optional context terms spoken in the clip
      "distractors": ["Koemo"],          # optional terms offered but not spoken
      "maskedTokens": ["三時"],           # optional masked-content probe
      "erroneousReference": "...",       # optional reference-error probe
      "correctedReference": "...",
      "hypotheses": {"whisper": "...", "haas": "..."}
    }

Every system must have a hypothesis for every row (an empty string is a valid
hypothesis). The report contains corpus (micro-averaged) metrics per system and
paired bootstrap comparisons of every system against the baseline.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .bootstrap import paired_bootstrap
from .hallucination import masked_content_recovered, nonspeech_summary, reproduces_reference_error
from .metrics import (
    ErrorCount,
    context_term_scores,
    critical_errors,
    default_reading,
    flex_errors,
    kana_errors,
    lenient_errors,
    strict_errors,
)
from .text import ReadingFunction
from .verbatim import (
    EventScore,
    backchannel_score,
    filler_score,
    reference_annotations,
    spoken_reference_surface,
)

__all__ = ["REPORT_SCHEMA", "EvaluationRow", "evaluate_rows", "load_rows"]

REPORT_SCHEMA = "semantic-asr-eval-report-v1"
_COMPARED = ("strict", "lenient", "flex", "kana")


@dataclass(frozen=True, slots=True)
class EvaluationRow:
    id: str
    reference: str
    hypotheses: Mapping[str, str]
    group: str = ""
    kind: str = "speech"
    duration_ms: int | None = None
    terms: tuple[str, ...] = ()
    distractors: tuple[str, ...] = ()
    masked_tokens: tuple[str, ...] = ()
    erroneous_reference: str | None = None
    corrected_reference: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> EvaluationRow:
        identifier = str(row.get("id") or "").strip()
        if not identifier:
            raise ValueError("every evaluation row needs an id")
        hypotheses = row.get("hypotheses")
        if not isinstance(hypotheses, Mapping) or not hypotheses:
            raise ValueError(f"{identifier}: hypotheses must be a non-empty object")
        kind = str(row.get("kind") or "speech")
        if kind not in {"speech", "nonspeech"}:
            raise ValueError(f"{identifier}: kind must be speech or nonspeech")
        duration = row.get("durationMs")
        if duration is not None and (isinstance(duration, bool) or int(duration) < 0):
            raise ValueError(f"{identifier}: durationMs must be a non-negative integer")
        if kind == "nonspeech" and duration is None:
            raise ValueError(f"{identifier}: non-speech rows require durationMs")
        reference = str(row.get("reference") or "")
        if kind == "speech" and not reference.strip():
            raise ValueError(f"{identifier}: speech rows require a reference")
        return cls(
            id=identifier,
            reference=reference,
            hypotheses={str(key): str(value or "") for key, value in hypotheses.items()},
            group=str(row.get("group") or identifier),
            kind=kind,
            duration_ms=None if duration is None else int(duration),
            terms=tuple(str(value) for value in row.get("terms") or ()),
            distractors=tuple(str(value) for value in row.get("distractors") or ()),
            masked_tokens=tuple(str(value) for value in row.get("maskedTokens") or ()),
            erroneous_reference=row.get("erroneousReference"),
            corrected_reference=row.get("correctedReference"),
        )


def load_rows(path: str | Path) -> list[EvaluationRow]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {number}: invalid JSON") from exc
            rows.append(EvaluationRow.from_mapping(payload))
    return rows


def _count(value: ErrorCount | None) -> dict[str, Any] | None:
    if value is None:
        return None
    return {"errors": value.errors, "referenceLength": value.reference_length, "rate": value.rate}


def _events(value: EventScore) -> dict[str, Any]:
    return {
        "expected": value.expected,
        "observed": value.observed,
        "matched": value.matched,
        "precision": value.precision,
        "recall": value.recall,
        "f1": value.f1,
    }


def evaluate_rows(
    rows: Iterable[EvaluationRow | Mapping[str, Any]],
    *,
    baseline: str | None = None,
    reading: ReadingFunction | None = default_reading,
    iterations: int = 2000,
    seed: int = 17,
) -> dict[str, Any]:
    """Return a JSON-serialisable report for every system in the rows."""

    parsed = [
        row if isinstance(row, EvaluationRow) else EvaluationRow.from_mapping(row) for row in rows
    ]
    if not parsed:
        raise ValueError("no evaluation rows")
    identifiers = [row.id for row in parsed]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("evaluation row ids must be unique")
    systems = sorted(parsed[0].hypotheses)
    for row in parsed:
        if sorted(row.hypotheses) != systems:
            raise ValueError(f"{row.id}: every row must contain the same systems")
    if baseline is not None and baseline not in systems:
        raise ValueError(f"unknown baseline system: {baseline}")

    per_row: dict[str, dict[str, dict[str, ErrorCount | None]]] = {name: {} for name in systems}
    report_systems: dict[str, Any] = {}
    excluded = [
        row.id
        for row in parsed
        if row.kind == "speech" and not reference_annotations(row.reference).exact_metrics_defined
    ]
    for name in systems:
        totals: dict[str, ErrorCount] = {metric: ErrorCount(0, 0) for metric in _COMPARED}
        kana_complete = flex_complete = True
        critical: dict[str, ErrorCount] = {}
        fillers = EventScore(0, 0, 0)
        backchannels = EventScore(0, 0, 0)
        term_expected = term_hits = distractors = false_alarms = 0
        nonspeech_rows: list[tuple[str, int]] = []
        masked: list[float] = []
        reproduced: list[bool] = []
        for row in parsed:
            hypothesis = row.hypotheses[name]
            if row.kind == "nonspeech":
                nonspeech_rows.append((hypothesis, row.duration_ms or 0))
                continue
            fillers = fillers + filler_score(row.reference, hypothesis)
            backchannels = backchannels + backchannel_score(row.reference, hypothesis)
            surface = spoken_reference_surface(row.reference)
            if row.terms or row.distractors:
                terms = context_term_scores(
                    surface, hypothesis, row.terms, distractors=row.distractors
                )
                term_expected += terms.expected
                term_hits += terms.hits
                distractors += terms.distractors_checked
                false_alarms += terms.false_alarms
            if row.masked_tokens:
                value = masked_content_recovered(row.masked_tokens, hypothesis)
                if value is not None:
                    masked.append(value)
            if row.erroneous_reference and row.corrected_reference:
                flag = reproduces_reference_error(
                    hypothesis,
                    erroneous_reference=row.erroneous_reference,
                    corrected_reference=row.corrected_reference,
                )
                if flag is not None:
                    reproduced.append(flag)
            if row.id in excluded:
                continue
            values: dict[str, ErrorCount | None] = {
                "strict": strict_errors(surface, hypothesis),
                "lenient": lenient_errors(surface, hypothesis),
            }
            flex, complete = flex_errors(surface, hypothesis, reading=reading)
            values["flex"] = flex
            flex_complete &= complete
            values["kana"] = (
                None if reading is None else kana_errors(surface, hypothesis, reading=reading)
            )
            if values["kana"] is None:
                kana_complete = False
            per_row[name][row.id] = values
            for metric in _COMPARED:
                if values[metric] is not None:
                    totals[metric] = totals[metric] + values[metric]
            for key, count in critical_errors(surface, hypothesis).items():
                critical[key] = critical.get(key, ErrorCount(0, 0)) + count
        summary = nonspeech_summary(nonspeech_rows)
        report_systems[name] = {
            "speech": {
                "strict": _count(totals["strict"]),
                "lenient": _count(totals["lenient"]),
                "flex": _count(totals["flex"]),
                "flexReadingComplete": flex_complete,
                "kana": _count(totals["kana"]) if kana_complete else None,
                "critical": {key: _count(value) for key, value in sorted(critical.items())},
                "fillers": _events(fillers),
                "backchannels": _events(backchannels),
                "contextTerms": {
                    "expected": term_expected,
                    "hits": term_hits,
                    "recall": None if term_expected == 0 else term_hits / term_expected,
                    "distractorsChecked": distractors,
                    "falseAlarms": false_alarms,
                },
            },
            "nonspeech": {
                "clips": summary.clips,
                "clipsWithOutput": summary.clips_with_output,
                "hallucinationRate": summary.hallucination_rate,
                "charactersPerMinute": summary.characters_per_minute,
            },
            "probes": {
                "maskedRows": len(masked),
                "maskedContentRecovered": None if not masked else sum(masked) / len(masked),
                "referenceErrorRows": len(reproduced),
                "referenceErrorsReproduced": sum(reproduced),
            },
        }

    comparisons: dict[str, Any] = {}
    if baseline is not None:
        for name in systems:
            if name == baseline:
                continue
            metrics: dict[str, Any] = {}
            for metric in _COMPARED:
                paired = []
                for row in parsed:
                    left = per_row[baseline].get(row.id, {}).get(metric)
                    right = per_row[name].get(row.id, {}).get(metric)
                    if left is None or right is None:
                        continue
                    paired.append((row.group, left.reference_length, left.errors, right.errors))
                result = paired_bootstrap(paired, iterations=iterations, seed=seed)
                metrics[metric] = (
                    None
                    if result is None
                    else {
                        "baselineRate": result.baseline_rate,
                        "candidateRate": result.candidate_rate,
                        "difference": result.difference,
                        "lower": result.lower,
                        "upper": result.upper,
                        "confidence": result.confidence,
                        "groups": result.groups,
                        "samples": result.samples,
                        "improved": result.improved,
                        "tied": result.tied,
                        "harmed": result.harmed,
                        "significantImprovement": result.significant_improvement,
                        "significantHarm": result.significant_harm,
                    }
                )
            comparisons[f"{name} vs {baseline}"] = metrics
    return {
        "schema": REPORT_SCHEMA,
        "rows": len(parsed),
        "speechRows": sum(row.kind == "speech" for row in parsed),
        "nonspeechRows": sum(row.kind == "nonspeech" for row in parsed),
        "excludedFromExactMetrics": excluded,
        "systems": report_systems,
        "baseline": baseline,
        "comparisons": comparisons,
    }


def format_summary(report: Mapping[str, Any], systems: Sequence[str] | None = None) -> str:
    """Human-readable one-line-per-system summary of a report."""

    names = list(systems or sorted(report["systems"]))
    lines = []
    for name in names:
        values = report["systems"][name]
        speech = values["speech"]

        def rate(entry: Mapping[str, Any] | None) -> str:
            if not entry or entry.get("rate") is None:
                return "n/a"
            return f"{100 * entry['rate']:.2f}%"

        hallucination = values["nonspeech"]["hallucinationRate"]
        lines.append(
            f"{name}: strict {rate(speech['strict'])}, lenient {rate(speech['lenient'])}, "
            f"flex {rate(speech['flex'])}, kana {rate(speech['kana'])}, "
            "non-speech output "
            + ("n/a" if hallucination is None else f"{100 * hallucination:.1f}%")
        )
    return "\n".join(lines)

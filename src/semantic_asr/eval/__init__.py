"""Model-free evaluation for Japanese ASR.

Nothing in this package selects or rewrites a transcript. It measures:

* recognition: strict / lenient / flex / kana CER and mora errors,
* meaning-critical errors: numbers, dates, money and negation,
* context terms: recall of spoken terms and false alarms on distractors,
* verbatim fidelity: fillers and back-channels (相づち),
* unsupported output: non-speech hallucination, masked-content recovery and
  reproduction of known reference errors,
* paired, group-clustered bootstrap comparisons between systems.

:mod:`semantic_asr.eval.bench` measures cost instead (per-stage wall clock,
real-time factor, peak memory) of a transcriber the caller constructs.

Names are imported on first use.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "ErrorCount": "metrics",
    "EvaluationRow": "report",
    "EventScore": "verbatim",
    "NonSpeechSummary": "hallucination",
    "PairedComparison": "bootstrap",
    "REPORT_SCHEMA": "report",
    "TermScore": "metrics",
    "backchannel_score": "verbatim",
    "brier_score": "metrics",
    "context_term_scores": "metrics",
    "critical_errors": "metrics",
    "default_reading": "metrics",
    "evaluate_rows": "report",
    "expected_calibration_error": "metrics",
    "filler_score": "verbatim",
    "flex_errors": "metrics",
    "format_summary": "report",
    "kana_errors": "metrics",
    "lenient_errors": "metrics",
    "load_rows": "report",
    "masked_content_recovered": "hallucination",
    "mora_errors": "metrics",
    "nonspeech_summary": "hallucination",
    "paired_bootstrap": "bootstrap",
    "reference_annotations": "verbatim",
    "reproduces_reference_error": "hallucination",
    "spoken_reference_surface": "verbatim",
    "strict_errors": "metrics",
}

__all__ = [
    "ErrorCount",
    "EvaluationRow",
    "EventScore",
    "NonSpeechSummary",
    "PairedComparison",
    "REPORT_SCHEMA",
    "TermScore",
    "backchannel_score",
    "brier_score",
    "context_term_scores",
    "critical_errors",
    "default_reading",
    "evaluate_rows",
    "expected_calibration_error",
    "filler_score",
    "flex_errors",
    "format_summary",
    "kana_errors",
    "lenient_errors",
    "load_rows",
    "masked_content_recovered",
    "mora_errors",
    "nonspeech_summary",
    "paired_bootstrap",
    "reference_annotations",
    "reproduces_reference_error",
    "spoken_reference_surface",
    "strict_errors",
]


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'semantic_asr.eval' has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})

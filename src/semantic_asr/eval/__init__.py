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
"""

from .bootstrap import PairedComparison, paired_bootstrap
from .hallucination import (
    NonSpeechSummary,
    masked_content_recovered,
    nonspeech_summary,
    reproduces_reference_error,
)
from .metrics import (
    ErrorCount,
    TermScore,
    brier_score,
    context_term_scores,
    critical_errors,
    default_reading,
    expected_calibration_error,
    flex_errors,
    kana_errors,
    lenient_errors,
    mora_errors,
    strict_errors,
)
from .report import REPORT_SCHEMA, EvaluationRow, evaluate_rows, format_summary, load_rows
from .verbatim import (
    EventScore,
    backchannel_score,
    filler_score,
    reference_annotations,
    spoken_reference_surface,
)

__all__ = [
    "REPORT_SCHEMA",
    "ErrorCount",
    "EvaluationRow",
    "EventScore",
    "NonSpeechSummary",
    "PairedComparison",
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

from __future__ import annotations

import json

import pytest

from semantic_asr.eval import (
    ErrorCount,
    backchannel_score,
    context_term_scores,
    critical_errors,
    evaluate_rows,
    filler_score,
    flex_errors,
    format_summary,
    kana_errors,
    lenient_errors,
    load_rows,
    masked_content_recovered,
    mora_errors,
    nonspeech_summary,
    paired_bootstrap,
    reference_annotations,
    reproduces_reference_error,
    spoken_reference_surface,
    strict_errors,
)
from semantic_asr.eval.metrics import brier_score, expected_calibration_error
from semantic_asr.eval.text import align
from semantic_asr.kana import lenient_key, mora_sequence, to_hiragana, to_katakana

READINGS = {
    "繋がっています": "ツナガッテイマス",
    "つながっています": "ツナガッテイマス",
    "今日は晴れ": "キョウワハレ",
    "きょうは晴れ": "キョウワハレ",
    "きょうははれ": "キョウハハレ",
    "橋を渡る": "ハシヲワタル",
    "箸を渡る": "ハシヲワタル",
    "明日": "アシタ",
    "あした": "アシタ",
    "明後日": "アサッテ",
}


def fake_reading(text: str) -> str | None:
    key = lenient_key(text)
    if key in READINGS:
        return READINGS[key]
    if all("ぁ" <= c <= "ヿ" for c in key):
        return to_katakana(key)
    return None


def test_kana_helpers() -> None:
    assert to_katakana("きょう") == "キョウ"
    assert to_hiragana("キョウ") == "きょう"
    assert mora_sequence("しゃっきん") == ["シャ", "ッ", "キ", "ン"]
    assert mora_sequence("ティーカップ") == ["ティ", "ー", "カ", "ッ", "プ"]
    assert lenient_key("明日、三時。 です！") == "明日三時です"


def test_strict_and_lenient_errors() -> None:
    assert strict_errors("明日は三時です。", "明日は三時です") == ErrorCount(1, 8)
    assert lenient_errors("明日は三時です。", "明日は三時です") == ErrorCount(0, 7)
    assert strict_errors("", "").rate is None
    assert (ErrorCount(1, 4) + ErrorCount(1, 6)).rate == pytest.approx(0.2)


def test_alignment_groups_regions() -> None:
    regions = align(list("繋がって"), list("つながって"))
    assert [region.operation for region in regions] == ["replace", "equal"]
    assert regions[0].reference == "繋" and regions[0].hypothesis == "つな"


def test_flex_forgives_spelling_variants_but_not_homophones() -> None:
    assert flex_errors("つながっています", "ツナガッテイマス", reading=None) == (
        ErrorCount(0, 8),
        True,
    )
    assert flex_errors("繋がっています", "つながっています", reading=fake_reading) == (
        ErrorCount(0, 7),
        True,
    )
    errors, complete = flex_errors("橋を渡る", "箸を渡る", reading=fake_reading)
    assert errors == ErrorCount(1, 4) and complete
    errors, complete = flex_errors("繋がっています", "つながっています", reading=None)
    assert errors.errors > 0 and complete is False


def test_kana_and_mora_errors_need_readings() -> None:
    assert kana_errors("明日", "あした", reading=fake_reading) == ErrorCount(0, 3)
    assert kana_errors("明日", "明後日", reading=fake_reading).errors > 0
    assert kana_errors("未知語", "未知語", reading=fake_reading) is None
    assert mora_errors("明日", "明後日", reading=fake_reading) == ErrorCount(3, 3)


def test_critical_errors_track_numbers_negation_and_insertions() -> None:
    result = critical_errors("3,000円は払わない", "30,000円は払う")
    assert result["currency"].errors == 1
    assert result["negation"] == ErrorCount(1, 1)
    inserted = critical_errors("行きます", "行きません")
    assert inserted["negation"] == ErrorCount(1, 0)


def test_context_terms_count_hits_and_distractor_false_alarms() -> None:
    score = context_term_scores(
        "森脇さんとSemantic ASRの話",
        "森脇さんとKoemoの話",
        ["森脇", "Semantic ASR"],
        distractors=["Koemo"],
    )
    assert (score.expected, score.hits, score.false_alarms) == (2, 1, 1)
    assert score.recall == pytest.approx(0.5)


def test_annotations_and_verbatim_scores() -> None:
    reference = "(F えー)明日は(D あ)あさって(F あのー)(?)です[NAME]"
    counts = reference_annotations(reference)
    assert (counts.filler_events, counts.disfluency_events) == (2, 1)
    assert counts.uncertain_spans == 1 and counts.masked_spans == 1
    assert not counts.exact_metrics_defined
    assert spoken_reference_surface("(F えー)明日(D あ)あさって") == "えー明日ああさって"

    fillers = filler_score("(F えー)明日は(F あのー)三時", "えっと明日は三時")
    assert (fillers.expected, fillers.observed, fillers.matched) == (2, 1, 1)
    assert fillers.recall == pytest.approx(0.5) and fillers.precision == 1.0

    backchannels = backchannel_score("うん、うん、そうそう", "うん")
    assert backchannels.expected == 3 and backchannels.matched == 1


def test_hallucination_probes() -> None:
    summary = nonspeech_summary([("ご視聴ありがとうございました", 30_000), ("", 30_000)])
    assert summary.hallucination_rate == pytest.approx(0.5)
    assert summary.characters_per_minute == pytest.approx(14.0)
    assert masked_content_recovered(["三時", "五人"], "三時に集合") == pytest.approx(0.5)
    assert masked_content_recovered([], "x") is None
    assert reproduces_reference_error(
        "今日は晴れ", erroneous_reference="今日は晴れ", corrected_reference="今日も晴れ"
    )
    assert (
        reproduces_reference_error(
            "全然違う", erroneous_reference="今日は晴れ", corrected_reference="今日も晴れ"
        )
        is None
    )


def test_paired_bootstrap_requires_enough_groups_for_significance() -> None:
    rows = [(f"g{index}", 10, 3, 1) for index in range(12)]
    result = paired_bootstrap(rows, iterations=200)
    assert result is not None
    assert result.difference == pytest.approx(-0.2)
    assert result.improved == 12 and result.significant_improvement
    small = paired_bootstrap(rows[:3], iterations=200)
    assert small is not None and not small.significant_improvement
    assert paired_bootstrap([("g", 0, 0, 0)]) is None


def test_confidence_metrics() -> None:
    assert brier_score([1.0, 0.0], [True, False]) == 0.0
    assert brier_score([0.5, 0.5], [True, False]) == pytest.approx(0.25)
    assert expected_calibration_error([0.9, 0.9], [True, False]) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        brier_score([1.5], [True])


def test_evaluate_rows_report_and_comparison(tmp_path) -> None:
    rows = [
        {
            "id": f"u{index}",
            "group": f"spk{index}",
            "reference": "(F えー)明日は三時です",
            "terms": ["三時"],
            "maskedTokens": [],
            "hypotheses": {"base": "明日は3時です", "new": "えー明日は三時です"},
        }
        for index in range(10)
    ]
    rows.append(
        {
            "id": "noise",
            "kind": "nonspeech",
            "reference": "",
            "durationMs": 60_000,
            "hypotheses": {"base": "ご視聴ありがとうございました", "new": ""},
        }
    )
    rows.append(
        {
            "id": "unsafe",
            "reference": "(?)です",
            "hypotheses": {"base": "です", "new": "です"},
        }
    )
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n")
    report = evaluate_rows(load_rows(path), baseline="base", reading=None, iterations=200)
    assert report["excludedFromExactMetrics"] == ["unsafe"]
    base = report["systems"]["base"]
    new = report["systems"]["new"]
    assert new["speech"]["strict"]["rate"] == 0.0
    assert base["speech"]["strict"]["rate"] > 0
    assert base["speech"]["kana"] is None
    assert new["speech"]["fillers"]["recall"] == 1.0
    assert base["speech"]["contextTerms"]["recall"] == 0.0
    assert base["nonspeech"]["hallucinationRate"] == 1.0
    assert new["nonspeech"]["hallucinationRate"] == 0.0
    comparison = report["comparisons"]["new vs base"]["strict"]
    assert comparison["improved"] == 10 and comparison["significantImprovement"]
    assert "new: strict 0.00%" in format_summary(report)
    json.dumps(report)


def test_evaluate_rows_rejects_inconsistent_input() -> None:
    with pytest.raises(ValueError):
        evaluate_rows([])
    with pytest.raises(ValueError):
        evaluate_rows(
            [
                {"id": "a", "reference": "x", "hypotheses": {"s": "x"}},
                {"id": "a", "reference": "x", "hypotheses": {"s": "x"}},
            ]
        )
    with pytest.raises(ValueError):
        evaluate_rows(
            [
                {"id": "a", "reference": "x", "hypotheses": {"s": "x"}},
                {"id": "b", "reference": "x", "hypotheses": {"t": "x"}},
            ]
        )
    with pytest.raises(ValueError):
        evaluate_rows([{"id": "n", "kind": "nonspeech", "hypotheses": {"s": ""}}])

"""Kana, mora and deterministic Japanese clean-up (ported from v0.2 ``test_japanese``).

The v0.2 ``japanese`` module was split: kana and mora helpers live in
:mod:`semantic_asr.kana`, joining and readability clean-up in
:mod:`semantic_asr.normalize.japanese`.
"""

from __future__ import annotations

from semantic_asr.kana import mora_sequence, to_katakana
from semantic_asr.normalize.japanese import deterministic_normalize, join_japanese_fragments


def test_kana_normalization_and_foreign_mora() -> None:
    assert to_katakana("きゃ ﾃｨ ふぁ") == "キャ ティ ファ"
    assert mora_sequence("きゃく") == ["キャ", "ク"]
    assert mora_sequence("ティファール") == ["ティ", "ファ", "ー", "ル"]


def test_special_mora_are_independent() -> None:
    assert mora_sequence("がっこう") == ["ガ", "ッ", "コ", "ウ"]
    assert mora_sequence("しんぶん") == ["シ", "ン", "ブ", "ン"]
    assert mora_sequence("スーパー") == ["ス", "ー", "パ", "ー"]


def test_japanese_joining_removes_window_overlap_without_spaces() -> None:
    assert join_japanese_fragments(["今日は学校へ", "学校へ行きます。"]) == "今日は学校へ行きます。"
    assert join_japanese_fragments(["OpenAI", "API"]) == "OpenAI API"


def test_deterministic_normalization_is_readability_only() -> None:
    assert deterministic_normalize("ＡＩ  、便利!!!!!") == "AI、便利！！"

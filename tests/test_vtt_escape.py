from __future__ import annotations

from types import SimpleNamespace

from semantic_asr.outputs import render_vtt


def _result(text: str) -> SimpleNamespace:
    segment = SimpleNamespace(
        window=SimpleNamespace(start_ms=0, end_ms=1000),
        observed=SimpleNamespace(text=text),
        normalized=SimpleNamespace(text=text),
    )
    return SimpleNamespace(segments=[segment])


def test_vtt_escapes_markup_and_character_references() -> None:
    rendered = render_vtt(_result("<b>太字</b> & <v 太郎>こんにちは &amp;"))
    assert "&lt;b&gt;太字&lt;/b&gt; &amp; &lt;v 太郎&gt;こんにちは &amp;amp;" in rendered
    assert "<b>" not in rendered


def test_vtt_plain_text_is_unchanged() -> None:
    assert "明日は三時です" in render_vtt(_result("明日は三時です"))

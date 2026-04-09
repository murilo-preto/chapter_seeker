"""Tests for epub_parser using minimal synthetic EPUB content."""
from unittest.mock import MagicMock

from chapter_seeker.epub_parser import (
    MIN_CHAPTER_TEXT_CHARS,
    _extract_text_from_item,
    _infer_title_from_html,
)


def _make_mock_item(content: str, file_name: str = "chapter.xhtml", media_type: str = "application/xhtml+xml"):
    item = MagicMock()
    item.get_content.return_value = content.encode("utf-8")
    item.file_name = file_name
    item.media_type = media_type
    return item


class TestExtractText:
    def test_strips_html_tags(self):
        html = "<html><body><p>Hello world.</p></body></html>"
        item = _make_mock_item(html)
        text = _extract_text_from_item(item)
        assert "<" not in text
        assert "Hello world" in text

    def test_removes_script_and_style(self):
        html = "<html><body><script>alert(1)</script><p>Real text</p><style>.x{}</style></body></html>"
        item = _make_mock_item(html)
        text = _extract_text_from_item(item)
        assert "alert" not in text
        assert "Real text" in text

    def test_collapses_whitespace(self):
        html = "<html><body><p>word1   word2\n\nword3</p></body></html>"
        item = _make_mock_item(html)
        text = _extract_text_from_item(item)
        assert "  " not in text

    def test_empty_content_returns_empty(self):
        item = _make_mock_item("")
        text = _extract_text_from_item(item)
        assert text == ""


class TestInferTitleFromHtml:
    def test_uses_h1_tag(self):
        html = "<html><body><h1>Chapter One</h1><p>text</p></body></html>"
        item = _make_mock_item(html)
        assert _infer_title_from_html(item) == "Chapter One"

    def test_uses_h2_if_no_h1(self):
        html = "<html><body><h2>Part II</h2><p>text</p></body></html>"
        item = _make_mock_item(html)
        assert _infer_title_from_html(item) == "Part II"

    def test_returns_none_when_no_heading(self):
        html = "<html><body><p>no heading here</p></body></html>"
        item = _make_mock_item(html)
        assert _infer_title_from_html(item) is None

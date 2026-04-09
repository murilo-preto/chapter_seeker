"""Tests for binary_search._is_before_chapter and word alignment logic."""
from unittest.mock import MagicMock

import pytest

from chapter_seeker.binary_search import (
    _find_chapter_start_in_words,
    _is_before_chapter,
    _normalize_word,
)
from chapter_seeker.models import Chapter


def _chapter(index: int, offset: int, end: int, title: str = "Ch") -> Chapter:
    return Chapter(index=index, title=title, text="x" * (end - offset), char_offset=offset, char_end=end)


def _mock_embedder(total_chars: int, returned_position: float | None):
    """Return a BookEmbedder mock whose find_position() returns a fixed value."""
    embedder = MagicMock()
    embedder.total_chars = total_chars
    embedder.find_position.return_value = returned_position
    return embedder


class TestIsBeforeChapter:
    TOTAL = 1000

    def test_returns_true_when_no_match(self):
        chapter = _chapter(0, 500, 750)
        embedder = _mock_embedder(self.TOTAL, None)
        assert _is_before_chapter("anything", chapter, None, embedder) is True

    def test_clearly_before_chapter(self):
        chapter = _chapter(0, 500, 750)
        # position 0.1 = char 100, which is < chapter.char_offset (500)
        embedder = _mock_embedder(self.TOTAL, 0.1)
        assert _is_before_chapter("text", chapter, None, embedder) is True

    def test_at_or_after_chapter(self):
        chapter = _chapter(0, 500, 750)
        # position 0.6 = char 600, which is >= chapter.char_offset (500)
        embedder = _mock_embedder(self.TOTAL, 0.6)
        assert _is_before_chapter("text", chapter, None, embedder) is False

    def test_exactly_at_chapter_boundary(self):
        chapter = _chapter(0, 500, 750)
        # position 0.5 = char 500 = exactly at boundary → not before
        embedder = _mock_embedder(self.TOTAL, 0.5)
        assert _is_before_chapter("text", chapter, None, embedder) is False

    def test_search_window_passed_to_embedder(self):
        prev = _chapter(0, 0, 300)
        chapter = _chapter(1, 300, 600)
        embedder = _mock_embedder(self.TOTAL, 0.35)

        _is_before_chapter("text", chapter, prev, embedder)

        # Verify find_position was called with window args
        call_kwargs = embedder.find_position.call_args
        assert "window_start" in call_kwargs.kwargs
        assert "window_end" in call_kwargs.kwargs


class TestNormalizeWord:
    def test_lowercases(self):
        assert _normalize_word("Hello") == "hello"

    def test_strips_punctuation(self):
        assert _normalize_word("world,") == "world"
        assert _normalize_word("it's") == "its"
        assert _normalize_word("end.") == "end"

    def test_keeps_digits(self):
        assert _normalize_word("chapter1") == "chapter1"

    def test_empty_string(self):
        assert _normalize_word("") == ""

    def test_pure_punctuation(self):
        assert _normalize_word("...") == ""


class TestFindChapterStartInWords:
    def _make_timed(self, words: list[str], start_time: float = 10.0, gap: float = 0.5):
        """Build (word, time) pairs with evenly spaced timestamps."""
        return [(w, start_time + i * gap) for i, w in enumerate(words)]

    def test_exact_match_returns_correct_timestamp(self):
        transcript = self._make_timed(["the", "night", "was", "dark", "and", "stormy"])
        chapter_opening = ["the", "night", "was", "dark", "and", "stormy"]
        result = _find_chapter_start_in_words(transcript, chapter_opening)
        assert result == pytest.approx(10.0)

    def test_match_in_middle_of_transcript(self):
        prefix = self._make_timed(["some", "earlier", "words"], start_time=0.0)
        chapter_start = self._make_timed(
            ["the", "night", "was", "dark", "and", "stormy"], start_time=1.5
        )
        transcript = prefix + chapter_start
        chapter_opening = ["the", "night", "was", "dark", "and", "stormy"]
        result = _find_chapter_start_in_words(transcript, chapter_opening)
        assert result == pytest.approx(1.5)

    def test_returns_none_when_no_match(self):
        transcript = self._make_timed(["one", "two", "three", "four", "five"])
        chapter_opening = ["alpha", "beta", "gamma", "delta", "epsilon"]
        result = _find_chapter_start_in_words(transcript, chapter_opening)
        assert result is None

    def test_returns_none_when_transcript_too_short(self):
        transcript = self._make_timed(["only", "two"])
        chapter_opening = ["only", "two", "three", "four", "five"] * 5
        result = _find_chapter_start_in_words(transcript, chapter_opening)
        assert result is None

    def test_partial_match_above_threshold(self):
        # 15/20 words match = 0.75 > threshold 0.45
        matching = ["word"] * 15
        noise = ["other"] * 5
        transcript = self._make_timed(matching + noise)
        chapter_opening = ["word"] * 20
        result = _find_chapter_start_in_words(transcript, chapter_opening)
        assert result is not None

    def test_partial_match_below_threshold(self):
        # 4/20 words match = 0.2 < threshold 0.45
        matching = ["word"] * 4
        noise = ["other"] * 16
        transcript = self._make_timed(matching + noise)
        chapter_opening = ["word"] * 20
        result = _find_chapter_start_in_words(transcript, chapter_opening)
        assert result is None

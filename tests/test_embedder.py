"""Tests for BookEmbedder — vector similarity book position matching."""
import numpy as np
import pytest

from chapter_seeker.embedder import BookEmbedder, _build_chunks


class TestBuildChunks:
    def test_single_chunk_for_short_text(self):
        text = "hello world foo bar baz"
        texts, metas = _build_chunks(text, chunk_words=10, overlap_words=2)
        assert len(texts) >= 1
        assert metas[0].char_offset == 0

    def test_char_offsets_are_valid(self):
        text = "word " * 300  # 300 words
        texts, metas = _build_chunks(text, chunk_words=100, overlap_words=50)
        for i, (t, m) in enumerate(zip(texts, metas)):
            assert m.char_offset >= 0
            assert m.char_end <= len(text)
            assert m.char_offset < m.char_end, f"Chunk {i} has inverted offsets"

    def test_chunks_are_overlapping(self):
        text = "word " * 300
        texts, metas = _build_chunks(text, chunk_words=100, overlap_words=50)
        # With 50% overlap consecutive chunks should overlap
        assert len(metas) >= 2
        assert metas[1].char_offset < metas[0].char_end

    def test_full_text_coverage(self):
        text = "word " * 200
        texts, metas = _build_chunks(text, chunk_words=100, overlap_words=50)
        # First chunk starts at 0, last chunk ends near the end
        assert metas[0].char_offset == 0
        assert metas[-1].char_end >= len(text) - 10  # allow minor trailing whitespace


class TestBookEmbedder:
    @pytest.fixture(scope="class")
    def embedder(self):
        """Shared embedder instance — model load is expensive."""
        e = BookEmbedder()
        text = (
            "The sun rose slowly over the misty mountains. "
            "Birds sang their morning songs in the ancient forest. " * 30
            + "Darkness fell upon the city at midnight. "
            "Shadows crept along the empty streets, silent and cold. " * 30
            + "Spring blossoms covered the meadow in pink and white. "
            "Children laughed and played under the warm afternoon sun. " * 30
        )
        e.index(text)
        return e

    def test_index_creates_chunks(self, embedder):
        assert len(embedder._chunks) > 0
        assert embedder._embeddings is not None

    def test_embeddings_are_normalised(self, embedder):
        norms = np.linalg.norm(embedder._embeddings, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_finds_matching_position(self, embedder):
        # Query from the first section (morning / mountains)
        pos = embedder.find_position("sun rose mountains birds sang forest morning")
        assert pos is not None
        # Should be in the first third of the book
        assert pos < 0.5

    def test_finds_midnight_section(self, embedder):
        pos = embedder.find_position("darkness midnight shadows streets silent cold city")
        assert pos is not None
        assert 0.2 < pos < 0.8  # middle third

    def test_returns_none_for_gibberish(self, embedder):
        pos = embedder.find_position("xkzqw mprfv blorg fnzzzt", min_similarity=0.9)
        assert pos is None

    def test_window_restriction_works(self, embedder):
        # Force search only in the last third for a query from the first third
        pos_restricted = embedder.find_position(
            "sun rose mountains birds sang forest morning",
            window_start=0.66,
            window_end=1.0,
        )
        pos_unrestricted = embedder.find_position(
            "sun rose mountains birds sang forest morning",
        )
        # The unrestricted match should score better (lower position)
        if pos_restricted is not None and pos_unrestricted is not None:
            assert pos_unrestricted < pos_restricted

    def test_empty_transcription_returns_none(self, embedder):
        assert embedder.find_position("") is None

    def test_position_is_normalised(self, embedder):
        pos = embedder.find_position("spring blossoms meadow children laughed")
        if pos is not None:
            assert 0.0 <= pos <= 1.0

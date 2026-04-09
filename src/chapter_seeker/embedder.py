from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "all-MiniLM-L6-v2"  # ~80 MB, 384-dim, fast on CPU
CHUNK_WORDS = 100      # words per chunk — roughly 60 s of narration
CHUNK_OVERLAP = 50     # overlap between consecutive chunks (50%)
MIN_SIMILARITY = 0.25  # cosine similarity threshold to accept a match


@dataclass
class _TextChunk:
    char_offset: int  # start position in full_text
    char_end: int     # end position (exclusive)


class BookEmbedder:
    """Embeds EPUB text chunks and matches transcriptions to book positions via cosine similarity.

    Usage:
        embedder = BookEmbedder()
        embedder.index(full_text)           # done once at startup
        pos = embedder.find_position(text)  # called per probe
    """

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model = SentenceTransformer(model_name)
        self._chunks: list[_TextChunk] = []
        self._embeddings: np.ndarray | None = None  # shape (n_chunks, dim), L2-normalised
        self.total_chars: int = 0

    def index(self, full_text: str) -> None:
        """Chunk the book text and embed every chunk in one batch.

        Chunks are overlapping windows of CHUNK_WORDS words. The overlap ensures
        that a 30-second probe spanning a chunk boundary still matches well.
        """
        self.total_chars = len(full_text)
        texts, self._chunks = _build_chunks(full_text, CHUNK_WORDS, CHUNK_OVERLAP)

        if not texts:
            return

        raw = self.model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        # L2-normalise so dot product == cosine similarity
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        self._embeddings = raw / np.maximum(norms, 1e-10)

    def find_position(
        self,
        transcription: str,
        window_start: float = 0.0,
        window_end: float = 1.0,
        min_similarity: float = MIN_SIMILARITY,
    ) -> float | None:
        """Return the normalised book position [0, 1] of the chunk most similar to the transcription.

        window_start / window_end restrict the search to a fraction of the book,
        preventing false matches far from the expected location.
        Returns None if the best cosine similarity is below min_similarity.
        """
        if not transcription or self._embeddings is None or self.total_chars == 0:
            return None

        query_raw = self.model.encode([transcription], show_progress_bar=False, convert_to_numpy=True)[0]
        query_emb = query_raw / max(float(np.linalg.norm(query_raw)), 1e-10)

        # Filter to chunks that fall within the requested window
        win_start_char = int(window_start * self.total_chars)
        win_end_char = int(window_end * self.total_chars)
        indices = [
            i for i, c in enumerate(self._chunks)
            if c.char_offset >= win_start_char and c.char_end <= win_end_char
        ]

        if not indices:
            # Window too narrow to contain any chunk — fall back to full range
            indices = list(range(len(self._chunks)))

        candidate_embs = self._embeddings[indices]           # (k, dim)
        similarities = candidate_embs @ query_emb            # (k,) cosine similarities

        best_local = int(np.argmax(similarities))
        best_sim = float(similarities[best_local])

        if best_sim < min_similarity:
            return None

        best_chunk = self._chunks[indices[best_local]]
        center_char = (best_chunk.char_offset + best_chunk.char_end) / 2.0
        return center_char / self.total_chars


def _build_chunks(
    full_text: str,
    chunk_words: int,
    overlap_words: int,
) -> tuple[list[str], list[_TextChunk]]:
    """Split full_text into overlapping word-count chunks, tracking exact char offsets."""
    # Build (word, char_start) list in one pass
    word_offsets: list[tuple[str, int]] = []
    i = 0
    n = len(full_text)
    while i < n:
        while i < n and full_text[i].isspace():
            i += 1
        if i >= n:
            break
        j = i
        while j < n and not full_text[j].isspace():
            j += 1
        word_offsets.append((full_text[i:j], i))
        i = j

    step = max(1, chunk_words - overlap_words)
    texts: list[str] = []
    metas: list[_TextChunk] = []

    for start in range(0, len(word_offsets), step):
        end = min(start + chunk_words, len(word_offsets))
        if end <= start:
            break

        char_start = word_offsets[start][1]
        last_word, last_offset = word_offsets[end - 1]
        char_end = last_offset + len(last_word)

        texts.append(full_text[char_start:char_end])
        metas.append(_TextChunk(char_offset=char_start, char_end=char_end))

    return texts, metas

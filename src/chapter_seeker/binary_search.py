import logging
import re
from pathlib import Path
from typing import Any

from chapter_seeker import audio_handler, transcriber
from chapter_seeker.embedder import BookEmbedder
from chapter_seeker.models import Chapter

logger = logging.getLogger(__name__)

BINARY_SEARCH_THRESHOLD_S = 5.0
MAX_BINARY_ITERATIONS = 12
PROBE_DURATION_S = 30.0       # always transcribe exactly 30 s, centered on the midpoint
_MAX_CONSECUTIVE_EMPTY = 3

WORD_ALIGN_WINDOW_S = 60.0    # window transcribed for word-level alignment
WORD_ALIGN_N_WORDS = 20       # number of chapter opening words to match against
WORD_ALIGN_MIN_SCORE = 0.45   # fraction of words that must match to accept alignment


def pinpoint_chapter_start(
    audio_path: Path,
    embedder: BookEmbedder,
    chapter: Chapter,
    prev_chapter: Chapter | None,
    initial_estimate_s: float,
    search_radius_s: float,
    model: Any,
    duration_s: float,
    threshold_s: float = BINARY_SEARCH_THRESHOLD_S,
    max_iter: int = MAX_BINARY_ITERATIONS,
) -> tuple[float, str]:
    """Binary search to pinpoint the chapter start, then refine with word-level alignment.

    Phase 1: binary search using embedding-based before/after decisions,
             terminates when interval ≤ threshold_s (default 5 s).
    Phase 2: one-shot word-level timestamp alignment for ~1-second precision.

    Returns (start_time_s, confidence) where confidence is:
      "exact"        — word alignment succeeded (sub-second accuracy)
      "approximate"  — binary search converged but word alignment failed (~5 s accuracy)
      "interpolated" — hit max_iter or repeated STT failures
    """
    lo = max(0.0, initial_estimate_s - search_radius_s)
    hi = min(duration_s, initial_estimate_s + search_radius_s)

    consecutive_empty = 0
    binary_result: float | None = None
    binary_confidence = "interpolated"

    for iteration in range(max_iter):
        if hi - lo <= threshold_s:
            logger.debug(
                "Chapter %d '%s': binary search converged at %.1f s (interval %.1f s) after %d iterations",
                chapter.index, chapter.title, hi, hi - lo, iteration,
            )
            binary_result = hi
            binary_confidence = "approximate"
            break

        mid = (lo + hi) / 2.0
        half_probe = PROBE_DURATION_S / 2.0
        probe_start = max(0.0, mid - half_probe)
        probe_end = min(duration_s, mid + half_probe)

        try:
            pcm = audio_handler.extract_segment_pcm(audio_path, probe_start, probe_end)
            transcript = transcriber.transcribe_pcm(pcm, model)
        except Exception as exc:
            logger.warning("Chapter %d probe at %.1f s failed: %s", chapter.index, mid, exc)
            transcript = ""

        if not transcript:
            consecutive_empty += 1
            logger.debug("Chapter %d: empty probe at %.1f s (%d consecutive)", chapter.index, mid, consecutive_empty)
            if consecutive_empty >= _MAX_CONSECUTIVE_EMPTY:
                logger.warning(
                    "Chapter %d '%s': %d consecutive empty probes, giving up binary search",
                    chapter.index, chapter.title, consecutive_empty,
                )
                binary_result = (lo + hi) / 2.0
                binary_confidence = "interpolated"
                break
            lo = mid
            continue

        consecutive_empty = 0

        before = _is_before_chapter(transcript, chapter, prev_chapter, embedder)
        if before:
            lo = mid
        else:
            hi = mid

        logger.debug(
            "Chapter %d iter %d: mid=%.1f s, interval=%.1f s, before=%s",
            chapter.index, iteration + 1, mid, hi - lo, before,
        )
    else:
        # Exhausted max_iter without converging
        binary_result = (lo + hi) / 2.0
        binary_confidence = "interpolated"

    # Phase 2: word-level alignment for sub-second precision
    # Attempted even on "interpolated" — a rough estimate can still be refined.
    refined = refine_with_word_alignment(audio_path, chapter, binary_result, model, duration_s)
    if refined is not None:
        logger.debug(
            "Chapter %d '%s': word alignment refined %.1f s → %.2f s",
            chapter.index, chapter.title, binary_result, refined,
        )
        return refined, "exact"

    logger.debug(
        "Chapter %d '%s': word alignment failed, using binary search result %.1f s",
        chapter.index, chapter.title, binary_result,
    )
    return binary_result, binary_confidence


def refine_with_word_alignment(
    audio_path: Path,
    chapter: Chapter,
    estimate_s: float,
    model: Any,
    duration_s: float,
) -> float | None:
    """Attempt sub-second refinement using word-level timestamps.

    Transcribes WORD_ALIGN_WINDOW_S of audio centered on estimate_s with
    word-level timestamps, then slides the first WORD_ALIGN_N_WORDS of the
    chapter text against the timed transcript.

    Returns the timestamp of the matched first chapter word, or None if
    the alignment score is below WORD_ALIGN_MIN_SCORE.
    """
    half = WORD_ALIGN_WINDOW_S / 2.0
    probe_start = max(0.0, estimate_s - half)
    probe_end = min(duration_s, estimate_s + half)

    try:
        pcm = audio_handler.extract_segment_pcm(audio_path, probe_start, probe_end)
        timed_words_rel = transcriber.transcribe_with_words(pcm, model)
    except Exception as exc:
        logger.warning("Chapter %d word alignment probe failed: %s", chapter.index, exc)
        return None

    if not timed_words_rel:
        return None

    # Convert relative word times to absolute audio times
    timed_words = [(w, probe_start + t) for w, t in timed_words_rel]

    # Normalise chapter opening words, skip empty tokens
    chapter_words = [
        _normalize_word(w) for w in chapter.text.split()
    ]
    chapter_words = [w for w in chapter_words if w]

    return _find_chapter_start_in_words(timed_words, chapter_words)


def _find_chapter_start_in_words(
    timed_words: list[tuple[str, float]],
    chapter_opening: list[str],
) -> float | None:
    """Slide chapter_opening over timed_words to find the best-matching position.

    Returns the absolute timestamp of the first word in the best-matching window,
    or None if the best score is below WORD_ALIGN_MIN_SCORE.
    """
    n = min(len(chapter_opening), WORD_ALIGN_N_WORDS)
    if n == 0 or len(timed_words) < n:
        return None

    target = chapter_opening[:n]
    best_score = 0.0
    best_time: float | None = None

    for i in range(len(timed_words) - n + 1):
        window = [w for w, _ in timed_words[i : i + n]]
        score = sum(a == b for a, b in zip(target, window)) / n
        if score > best_score:
            best_score = score
            best_time = timed_words[i][1]

    logger.debug("Word alignment best score: %.2f (threshold %.2f)", best_score, WORD_ALIGN_MIN_SCORE)
    return best_time if best_score >= WORD_ALIGN_MIN_SCORE else None


def _normalize_word(word: str) -> str:
    """Lowercase and strip all non-alphanumeric characters."""
    return re.sub(r"[^a-z0-9]", "", word.lower())


def _is_before_chapter(
    transcription: str,
    chapter: Chapter,
    prev_chapter: Chapter | None,
    embedder: BookEmbedder,
) -> bool:
    """Determine if the transcribed audio is before the chapter boundary.

    Embeds the transcription and finds its best-matching position in the book.
    Returns True (before) conservatively if no match is found.
    """
    total_chars = embedder.total_chars
    if total_chars == 0:
        return True

    SLACK = 5000  # characters (~2–3 pages) either side
    win_start_char = max(0, (prev_chapter.char_offset if prev_chapter else 0) - SLACK)
    win_end_char = min(total_chars, chapter.char_end + SLACK)

    win_start = win_start_char / total_chars
    win_end = win_end_char / total_chars

    position = embedder.find_position(transcription, window_start=win_start, window_end=win_end)

    if position is None:
        return True  # conservative: don't overshoot

    chapter_start_normalized = chapter.char_offset / total_chars
    return position < chapter_start_normalized

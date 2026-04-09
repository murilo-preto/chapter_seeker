import logging
from pathlib import Path
from typing import Any

from chapter_seeker import audio_handler, transcriber
from chapter_seeker.embedder import BookEmbedder
from chapter_seeker.models import AnchorPoint

logger = logging.getLogger(__name__)

N_ANCHOR_SEGMENTS = 16
ANCHOR_PROBE_DURATION_S = 30.0  # seconds transcribed at each equally-spaced sample point


class InsufficientAnchorsError(Exception):
    pass


def build_anchor_points(
    audio_path: Path,
    embedder: BookEmbedder,
    duration_s: float,
    model: Any,
    n: int = N_ANCHOR_SEGMENTS,
    probe_duration_s: float = ANCHOR_PROBE_DURATION_S,
    progress_callback: object = None,
) -> list[AnchorPoint]:
    """Sample n equally-spaced 30-second windows across the audio to build anchor points.

    Each of the n sample points is the centre of its equally-spaced slot.
    Only probe_duration_s seconds are transcribed at each point — the rest of
    the audio is never decoded. This keeps the anchor pass fast regardless of
    total book length.

    Transcriptions are matched to book positions via the BookEmbedder (vector
    cosine similarity), not fuzzy string matching.

    Returns a validated, monotonically-increasing list of AnchorPoints.
    Raises InsufficientAnchorsError if fewer than 4 valid anchors are found.
    """
    slot_duration = duration_s / n
    anchors: list[AnchorPoint] = []

    for i in range(n):
        # Centre of the i-th equally-spaced slot
        slot_center = (i + 0.5) * slot_duration
        half_probe = probe_duration_s / 2.0
        start_s = max(0.0, slot_center - half_probe)
        end_s = min(duration_s, slot_center + half_probe)
        mid_s = slot_center  # anchor time is the slot centre, not the probe midpoint

        # Restrict text search to a window biased toward expected position,
        # ±30% of one slot width to prevent cross-chapter false matches.
        expected_pos = (i + 0.5) / n
        margin = 0.3 / n
        win_start = max(0.0, expected_pos - margin)
        win_end = min(1.0, expected_pos + margin)

        logger.debug(
            "Sample %d/%d: probe %.1f–%.1f s (slot centre %.1f s), expected book pos %.3f",
            i + 1, n, start_s, end_s, mid_s, expected_pos,
        )

        try:
            pcm = audio_handler.extract_segment_pcm(audio_path, start_s, end_s)
            transcript = transcriber.transcribe_pcm(pcm, model)
        except Exception as exc:
            logger.warning("Sample %d: extraction/transcription failed: %s", i + 1, exc)
            if progress_callback:
                progress_callback()
            continue

        if not transcript:
            logger.debug("Sample %d: empty transcript (silence or music), skipping", i + 1)
            if progress_callback:
                progress_callback()
            continue

        position = embedder.find_position(transcript, window_start=win_start, window_end=win_end)

        if position is None:
            logger.debug("Sample %d: no embedding match found, skipping", i + 1)
        else:
            logger.debug("Sample %d: anchor at %.1f s → book pos %.4f", i + 1, mid_s, position)
            anchors.append(AnchorPoint(audio_time_s=mid_s, book_position=position))

        if progress_callback:
            progress_callback()

    anchors = _validate_monotonicity(anchors)

    if len(anchors) < 4:
        raise InsufficientAnchorsError(
            f"Only {len(anchors)} valid anchor(s) found (need at least 4). "
            "The audio and EPUB may not match, or the STT model may need improvement."
        )

    logger.info("Built %d/%d anchor points", len(anchors), n)
    return anchors


def _validate_monotonicity(anchors: list[AnchorPoint]) -> list[AnchorPoint]:
    """Remove anchors that violate strictly-increasing book_position order.

    Keeps the longest non-decreasing subsequence by a simple forward pass:
    any anchor whose book_position is not greater than the previous kept
    anchor is discarded.
    """
    if not anchors:
        return anchors

    valid: list[AnchorPoint] = [anchors[0]]
    for anchor in anchors[1:]:
        if anchor.book_position > valid[-1].book_position:
            valid.append(anchor)
        else:
            logger.debug(
                "Discarding non-monotonic anchor: pos %.4f after %.4f",
                anchor.book_position,
                valid[-1].book_position,
            )
    return valid

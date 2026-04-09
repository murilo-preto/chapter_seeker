from chapter_seeker.models import AnchorPoint


def interpolate_chapter_time(
    chapter_book_position: float,
    anchors: list[AnchorPoint],
    duration_s: float,
) -> float:
    """Estimate audio time for a chapter at the given normalized book position.

    Finds the two surrounding anchors and linearly interpolates.
    Extrapolates (with clamping) if the position is outside the anchor range.
    """
    if not anchors:
        # No anchors at all — distribute chapters evenly across duration
        return chapter_book_position * duration_s

    if chapter_book_position <= anchors[0].book_position:
        # Extrapolate left: assume audio starts at position 0
        if anchors[0].book_position == 0.0:
            return anchors[0].audio_time_s
        ratio = chapter_book_position / anchors[0].book_position
        return max(0.0, ratio * anchors[0].audio_time_s)

    if chapter_book_position >= anchors[-1].book_position:
        # Extrapolate right: assume audio ends at duration_s
        last = anchors[-1]
        remaining_book = 1.0 - last.book_position
        remaining_audio = duration_s - last.audio_time_s
        if remaining_book == 0.0:
            return last.audio_time_s
        overshoot = chapter_book_position - last.book_position
        return min(duration_s, last.audio_time_s + (overshoot / remaining_book) * remaining_audio)

    # Binary search for surrounding anchors
    lo, hi = 0, len(anchors) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if anchors[mid].book_position <= chapter_book_position:
            lo = mid
        else:
            hi = mid

    left = anchors[lo]
    right = anchors[hi]

    span_book = right.book_position - left.book_position
    span_audio = right.audio_time_s - left.audio_time_s

    if span_book == 0.0:
        return left.audio_time_s

    ratio = (chapter_book_position - left.book_position) / span_book
    return left.audio_time_s + ratio * span_audio

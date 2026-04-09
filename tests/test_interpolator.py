"""Tests for interpolator — pure math, no I/O."""
import pytest

from chapter_seeker.interpolator import interpolate_chapter_time
from chapter_seeker.models import AnchorPoint


def _anchors(*pairs: tuple[float, float]) -> list[AnchorPoint]:
    return [AnchorPoint(audio_time_s=t, book_position=p) for t, p in pairs]


DURATION = 3600.0  # 1 hour


class TestInterpolateChapterTime:
    def test_exact_anchor_position(self):
        anchors = _anchors((600.0, 0.25), (1200.0, 0.5), (1800.0, 0.75))
        assert interpolate_chapter_time(0.5, anchors, DURATION) == pytest.approx(1200.0)

    def test_midpoint_between_anchors(self):
        anchors = _anchors((0.0, 0.0), (3600.0, 1.0))
        result = interpolate_chapter_time(0.5, anchors, DURATION)
        assert result == pytest.approx(1800.0)

    def test_extrapolation_left_clamps_to_zero(self):
        anchors = _anchors((900.0, 0.25))
        result = interpolate_chapter_time(0.0, anchors, DURATION)
        assert result >= 0.0

    def test_extrapolation_right_clamps_to_duration(self):
        anchors = _anchors((2700.0, 0.75))
        result = interpolate_chapter_time(1.0, anchors, DURATION)
        assert result <= DURATION

    def test_no_anchors_distributes_evenly(self):
        result = interpolate_chapter_time(0.5, [], DURATION)
        assert result == pytest.approx(1800.0)

    def test_interpolation_between_inner_anchors(self):
        anchors = _anchors((0.0, 0.0), (1000.0, 0.4), (2000.0, 0.6), (3600.0, 1.0))
        # Position 0.5 is midway between anchors at 0.4 and 0.6
        result = interpolate_chapter_time(0.5, anchors, DURATION)
        assert result == pytest.approx(1500.0)

    def test_monotonic_with_uneven_anchors(self):
        # Audio/book pace varies — verify we pick the correct bracket
        anchors = _anchors((100.0, 0.1), (500.0, 0.2), (3000.0, 0.8), (3500.0, 0.95))
        r1 = interpolate_chapter_time(0.15, anchors, DURATION)
        r2 = interpolate_chapter_time(0.5, anchors, DURATION)
        r3 = interpolate_chapter_time(0.9, anchors, DURATION)
        assert r1 < r2 < r3

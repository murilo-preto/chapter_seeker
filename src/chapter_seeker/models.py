from dataclasses import dataclass


@dataclass
class Chapter:
    index: int         # 0-based position in EPUB spine
    title: str
    text: str          # plain text of chapter
    char_offset: int   # start position in concatenated full_text
    char_end: int      # end position (exclusive)


@dataclass
class AnchorPoint:
    audio_time_s: float   # midpoint of the transcribed audio segment
    book_position: float  # normalized position in [0.0, 1.0] = char_offset / total_chars


@dataclass
class ChapterTimestamp:
    chapter_index: int
    title: str
    start_time_s: float
    start_time_hms: str   # "H:MM:SS"
    confidence: str       # "exact" | "interpolated" | "skipped"

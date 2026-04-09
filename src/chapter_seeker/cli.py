import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from chapter_seeker import anchor, audio_handler, binary_search, epub_parser, interpolator, transcriber
from chapter_seeker.embedder import BookEmbedder
from chapter_seeker.models import ChapterTimestamp

_WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3"]


def main() -> None:
    args = _parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    audio_path = Path(args.audio)
    epub_path = Path(args.epub)
    output_path = Path(args.output)
    # --- Parse EPUB ---
    print(f"Parsing EPUB: {epub_path.name}")
    chapters, full_text = epub_parser.parse_epub(epub_path)
    print(f"  Found {len(chapters)} spine items, {len(full_text):,} chars of text")

    # --- Probe audio duration ---
    print(f"Probing audio: {audio_path.name}")
    duration_s = audio_handler.get_duration(audio_path)
    print(f"  Duration: {_fmt_hms(duration_s)}")

    # --- Build book embedding index (done once) ---
    print(f"Indexing book with embedding model '{args.embed_model}' …")
    embedder = BookEmbedder(model_name=args.embed_model)
    embedder.index(full_text)
    print(f"  Indexed {len(embedder._chunks)} text chunks")

    # --- Load Whisper STT model ---
    print(f"Loading faster-whisper '{args.model}' model …")
    model = transcriber.load_model(model_size=args.model)

    # --- Phase 1: anchor pass ---
    print(f"\nPhase 1: building {args.segments} anchor points …")
    with tqdm(total=args.segments, unit="seg", ncols=70) as pbar:
        anchors = anchor.build_anchor_points(
            audio_path=audio_path,
            embedder=embedder,
            duration_s=duration_s,
            model=model,
            n=args.segments,
            progress_callback=pbar.update,
        )
    print(f"  {len(anchors)}/{args.segments} anchors established")

    # --- Phase 2: per-chapter binary search ---
    total_chars = len(full_text)
    timestamps: list[ChapterTimestamp] = []

    print(f"\nPhase 2: pinpointing {len(chapters)} chapter boundaries …")
    with tqdm(total=len(chapters), unit="ch", ncols=70) as pbar:
        for i, chapter in enumerate(chapters):
            pbar.set_description(chapter.title[:30])
            prev = chapters[i - 1] if i > 0 else None

            # Chapters with no content are skipped
            if not chapter.text:
                timestamps.append(ChapterTimestamp(
                    chapter_index=chapter.index,
                    title=chapter.title,
                    start_time_s=0.0,
                    start_time_hms="0:00:00",
                    confidence="skipped",
                ))
                pbar.update()
                continue

            chapter_pos = chapter.char_offset / max(1, total_chars)
            estimate_s = interpolator.interpolate_chapter_time(chapter_pos, anchors, duration_s)
            search_radius_s = _compute_search_radius(chapter_pos, anchors, duration_s)

            start_s, confidence = binary_search.pinpoint_chapter_start(
                audio_path=audio_path,
                embedder=embedder,
                chapter=chapter,
                prev_chapter=prev,
                initial_estimate_s=estimate_s,
                search_radius_s=search_radius_s,
                model=model,
                duration_s=duration_s,
                threshold_s=args.threshold,
            )

            timestamps.append(ChapterTimestamp(
                chapter_index=chapter.index,
                title=chapter.title,
                start_time_s=round(start_s, 2),
                start_time_hms=_fmt_hms(start_s),
                confidence=confidence,
            ))
            pbar.update()

    # --- Output ---
    output = {
        "metadata": {
            "audio_file": audio_path.name,
            "epub_file": epub_path.name,
            "duration_s": round(duration_s, 2),
            "total_chapters": len(chapters),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "threshold_s": args.threshold,
            "segments": args.segments,
            "embed_model": args.embed_model,
            "whisper_model": args.model,
        },
        "anchors": [
            {"audio_time_s": round(a.audio_time_s, 2), "book_position": round(a.book_position, 6)}
            for a in anchors
        ],
        "chapters": [
            {
                "index": ts.chapter_index,
                "title": ts.title,
                "start_time_s": ts.start_time_s,
                "start_time_hms": ts.start_time_hms,
                "confidence": ts.confidence,
            }
            for ts in timestamps
        ],
    }

    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"\nWrote index to: {output_path}")
    _print_summary(timestamps)


def _compute_search_radius(chapter_pos: float, anchors: list, duration_s: float) -> float:
    """Half the audio span between the two anchors surrounding this chapter position."""
    if not anchors:
        return duration_s / 2.0
    if chapter_pos <= anchors[0].book_position:
        return anchors[0].audio_time_s / 2.0 if anchors[0].audio_time_s > 0 else duration_s / 4.0
    if chapter_pos >= anchors[-1].book_position:
        return (duration_s - anchors[-1].audio_time_s) / 2.0
    for j in range(len(anchors) - 1):
        if anchors[j].book_position <= chapter_pos <= anchors[j + 1].book_position:
            return (anchors[j + 1].audio_time_s - anchors[j].audio_time_s) / 2.0
    return duration_s / (2.0 * max(1, len(anchors)))


def _fmt_hms(seconds: float) -> str:
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h}:{m:02d}:{s:02d}"


def _print_summary(timestamps: list[ChapterTimestamp]) -> None:
    print("\n{:<5} {:<40} {:<12} {}".format("No.", "Title", "Start", "Confidence"))
    print("-" * 65)
    for ts in timestamps:
        print("{:<5} {:<40} {:<12} {}".format(
            ts.chapter_index + 1,
            ts.title[:40],
            ts.start_time_hms,
            ts.confidence,
        ))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="chapter-seeker",
        description="Find chapter timestamps in an audiobook by aligning EPUB text to audio.",
    )
    parser.add_argument("--audio", required=True, help="Audiobook file (any ffmpeg-supported format)")
    parser.add_argument("--epub", required=True, help="Matching EPUB file")
    parser.add_argument("--output", required=True, help="Output JSON file path")
    parser.add_argument("--model", default="tiny", choices=_WHISPER_MODELS,
                        help="Whisper model size (default: tiny)")
    parser.add_argument("--embed-model", default="all-MiniLM-L6-v2",
                        help="Sentence-transformers model name for book indexing (default: all-MiniLM-L6-v2)")
    parser.add_argument("--segments", type=int, default=16, help="Number of anchor segments (default: 16)")
    parser.add_argument("--threshold", type=float, default=5.0,
                        help="Binary search stop threshold in seconds (default: 5.0)")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(main())

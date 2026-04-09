# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install (requires Python 3.11+)
pip install -e ".[dev]"

# Run all tests
pytest

# Run a single test file
pytest tests/test_embedder.py -v

# Run the tool
chapter-seeker --audio book.mp3 --epub book.epub --output index.json --model-dir /path/to/vosk-model

# Lint
ruff check src/ tests/
```

**System dependency:** `ffmpeg` must be installed (`apt install ffmpeg` / `brew install ffmpeg`). Audio extraction uses ffmpeg directly via subprocess.

**vosk model:** Download separately from https://alphacephei.com/vosk/models — recommended `vosk-model-en-us-0.22` (~40MB). Pass its directory path to `--model-dir`.

**Embedding model:** Downloaded automatically from HuggingFace on first run (~80MB). Default is `all-MiniLM-L6-v2`. Override with `--embed-model`.

## Architecture

The tool finds chapter timestamps in a single audiobook MP3 by matching transcribed audio to EPUB text using vector embeddings.

### Two-phase algorithm

**Phase 1 — Anchor points** (`anchor.py`): Picks 16 equally-spaced positions across the audio and transcribes a **30-second probe** centered at each. Each transcript is embedded and matched to a book position via cosine similarity (`embedder.py`). This produces up to 16 `(audio_time, book_position)` pairs without decoding the full audio.

**Phase 2 — Binary search** (`binary_search.py`): For each EPUB chapter, linearly interpolates between surrounding anchors to get an initial time estimate, then halves the search interval — transcribing a **30-second probe centered on the midpoint** and calling `_is_before_chapter()` via the embedder — until the chapter start is within 5 seconds.

### Key design decisions

- **Single flat text coordinate**: `epub_parser.py` concatenates all spine items into one string. Each `Chapter` records `char_offset`/`char_end` into this string. All matching and interpolation works on a single `[0.0, 1.0]` normalized position.
- **Vector matching**: The EPUB is chunked into 100-word overlapping windows and embedded in one batch at startup (`embedder.index()`). Probe transcriptions are embedded and compared via cosine dot product — tolerant of STT errors and paraphrasing.
- **Biased anchor search window**: The `find_position()` call for anchor `i` restricts candidate chunks to the expected region (±30%/n) to prevent false matches in other chapters.
- **Audio via ffmpeg**: `audio_handler.extract_segment_pcm()` calls ffmpeg directly to extract and resample to 16kHz mono 16-bit PCM. vosk requires this exact format.

### Module map

| File | Responsibility |
|---|---|
| `models.py` | `Chapter`, `AnchorPoint`, `ChapterTimestamp` dataclasses |
| `epub_parser.py` | EPUB spine → `list[Chapter]` + `full_text` |
| `audio_handler.py` | Duration probe (mutagen), segment extraction (ffmpeg) → PCM bytes |
| `transcriber.py` | vosk singleton model, PCM → normalized text |
| `embedder.py` | Chunk + embed EPUB text; cosine-similarity `find_position()` |
| `anchor.py` | 16 equally-spaced 30-second probes → `list[AnchorPoint]`, monotonicity validation |
| `interpolator.py` | Linear interpolation between anchors |
| `binary_search.py` | Halving search, `_is_before_chapter` via embedder |
| `cli.py` | argparse, tqdm progress, JSON output |

### Key tuneable constants

| Constant | Default | Module |
|---|---|---|
| `N_ANCHOR_SEGMENTS` | 16 | `anchor.py` |
| `ANCHOR_PROBE_DURATION_S` | 30.0 | `anchor.py` |
| `CHUNK_WORDS` | 100 | `embedder.py` |
| `CHUNK_OVERLAP` | 50 | `embedder.py` |
| `MIN_SIMILARITY` | 0.25 | `embedder.py` |
| `BINARY_SEARCH_THRESHOLD_S` | 5.0 | `binary_search.py` |
| `PROBE_DURATION_S` | 30.0 | `binary_search.py` |
| `MIN_CHAPTER_TEXT_CHARS` | 150 | `epub_parser.py` |

# chapter-seeker

Find where each chapter begins in an audiobook MP3 by aligning the EPUB text to the audio using speech-to-text.

## How it works

1. **Anchor pass** — picks 16 equally-spaced points across the audio and transcribes a **30-second window** at each point using [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Each transcript is matched to a position in the EPUB text, producing up to 16 `(audio_time, book_position)` anchor points. Only 16 × 30 s = 8 minutes of audio is ever decoded, regardless of the book's length.
2. **Binary search** — for each EPUB chapter boundary, linearly interpolates between the two surrounding anchors to get an initial time estimate, then halves the search interval — transcribing a **30-second probe centered on the midpoint** and checking whether the audio falls before or after the chapter boundary — until the start time is within 5 seconds.

Output is a JSON file with a timestamp for each chapter.

## Requirements

- Python 3.11+
- **ffmpeg** installed on your system:
  ```bash
  # Debian/Ubuntu
  sudo apt install ffmpeg
  # macOS
  brew install ffmpeg
  ```
- A **faster-whisper STT model** — downloaded automatically from HuggingFace on first run. The default `tiny` model is ~75 MB; larger models (`base`, `small`, `medium`, `large-v3`) trade speed for accuracy.
- A **sentence-transformers embedding model** — downloaded automatically from HuggingFace on first run (~80 MB for the default `all-MiniLM-L6-v2`).

## Installation

```bash
git clone https://github.com/murilo-preto/chapter_seeker.git
cd chapter_seeker
pip install -e .
```

## Usage

```bash
chapter-seeker \
  --audio  /path/to/book.mp3 \
  --epub   /path/to/book.epub \
  --output index.json
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--audio` | *(required)* | Audiobook file (any format ffmpeg supports: MP3, M4B, AAC, …) |
| `--epub` | *(required)* | Matching EPUB file |
| `--output` | *(required)* | Output JSON file path |
| `--model` | `tiny` | faster-whisper model size: `tiny`, `base`, `small`, `medium`, `large-v3` |
| `--embed-model` | `all-MiniLM-L6-v2` | Sentence-transformers model for book indexing |
| `--segments` | `16` | Number of anchor segments for the initial pass |
| `--threshold` | `5.0` | Binary search stops when the interval is this many seconds wide |
| `--verbose` | off | Enable debug logging |

## Output format

```json
{
  "metadata": {
    "audio_file": "book.mp3",
    "epub_file": "book.epub",
    "duration_s": 43200.5,
    "total_chapters": 24,
    "generated_at": "2026-04-08T21:32:00+00:00",
    "threshold_s": 5.0,
    "segments": 16,
    "embed_model": "all-MiniLM-L6-v2",
    "whisper_model": "tiny"
  },
  "anchors": [
    {"audio_time_s": 1350.2, "book_position": 0.061234},
    ...
  ],
  "chapters": [
    {"index": 0, "title": "Prologue", "start_time_s": 45.3, "start_time_hms": "0:00:45", "confidence": "exact"},
    {"index": 1, "title": "Chapter 1", "start_time_s": 312.0, "start_time_hms": "0:05:12", "confidence": "exact"},
    ...
  ]
}
```

**`confidence`** values:
- `exact` — binary search converged within the threshold
- `interpolated` — hit the iteration limit or the probe audio was silent/music; position is an estimate
- `skipped` — EPUB chapter had too little text to match (e.g. a copyright page or dedication)

The `anchors` array is included so you can verify the anchor pass was sane before trusting chapter times.

## Limitations

- Designed for English narration. Other languages may work if a matching vosk model is used, but have not been tested.
- Chapters with very short text (dedication pages, epigraphs under ~150 characters) are flagged as `skipped` and receive an interpolated timestamp.
- Long periods of music or silence at segment boundaries can cause anchors to be discarded. The tool requires at least 4 valid anchors; if fewer are found it will error with a message.
- Accuracy degrades if the EPUB and audio do not cover the same content (e.g. an abridged recording paired with an unabridged EPUB).

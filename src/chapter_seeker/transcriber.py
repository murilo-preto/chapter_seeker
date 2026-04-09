from typing import Any

from faster_whisper import WhisperModel

from chapter_seeker.audio_handler import pcm_to_float32

_model_cache: dict[tuple[str, str, str], WhisperModel] = {}


def load_model(
    model_size: str = "tiny",
    device: str = "cpu",
    compute_type: str = "int8",
) -> WhisperModel:
    """Load (or return cached) a faster-whisper model.

    model_size: "tiny" (~40MB), "base" (~150MB), "small" (~500MB)
    Uses int8 quantisation on CPU for maximum speed.
    """
    key = (model_size, device, compute_type)
    if key not in _model_cache:
        _model_cache[key] = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _model_cache[key]


def transcribe_pcm(pcm_bytes: bytes, model: Any, language: str = "en") -> str:
    """Transcribe raw 16kHz mono 16-bit PCM bytes using faster-whisper.

    Returns lowercased, whitespace-normalised text.
    Returns empty string if no speech is detected.
    """
    if not pcm_bytes:
        return ""

    audio = pcm_to_float32(pcm_bytes)  # shape (samples,), float32, 16kHz

    segments, _info = model.transcribe(
        audio,
        language=language,
        beam_size=1,          # greedy — fast enough for matching purposes
        vad_filter=True,      # skip silent regions automatically
        vad_parameters={"min_silence_duration_ms": 500},
    )

    parts = [seg.text.strip() for seg in segments if seg.text.strip()]
    text = " ".join(parts)
    return " ".join(text.lower().split())  # normalise whitespace


def transcribe_with_words(
    pcm_bytes: bytes,
    model: Any,
    language: str = "en",
) -> list[tuple[str, float]]:
    """Transcribe PCM with word-level timestamps.

    Returns a list of (normalised_word, start_time_s) pairs where
    start_time_s is relative to the start of the PCM segment.
    The caller must add the segment's absolute start time for book-level times.
    Returns [] if no speech is detected.
    """
    if not pcm_bytes:
        return []

    import re

    audio = pcm_to_float32(pcm_bytes)

    segments, _info = model.transcribe(
        audio,
        language=language,
        beam_size=5,          # higher beam size for better word-level accuracy
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    result: list[tuple[str, float]] = []
    for seg in segments:
        if seg.words is None:
            continue
        for word in seg.words:
            normalised = re.sub(r"[^a-z0-9]", "", word.word.lower())
            if normalised:
                result.append((normalised, word.start))

    return result

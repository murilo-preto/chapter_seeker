import subprocess
from pathlib import Path

import numpy as np
from mutagen import File as MutagenFile


def get_duration(path: Path) -> float:
    """Return audio duration in seconds without decoding the full file."""
    audio = MutagenFile(str(path))
    if audio is None or audio.info is None:
        raise ValueError(f"Could not read audio metadata from {path}")
    return float(audio.info.length)


def extract_segment_pcm(path: Path, start_s: float, end_s: float) -> bytes:
    """Extract audio between start_s and end_s and return 16kHz mono 16-bit PCM bytes.

    Uses ffmpeg directly for frame-accurate seeking and format conversion.
    The returned bytes are raw signed 16-bit little-endian PCM at 16kHz mono,
    with no WAV header — ready for faster-whisper via pcm_to_float32().

    Requires ffmpeg to be installed on the system.
    """
    duration = end_s - start_s
    if duration <= 0:
        return b""

    cmd = [
        "ffmpeg",
        "-y",                    # overwrite without asking
        "-ss", str(start_s),     # seek before input (fast)
        "-t", str(duration),
        "-i", str(path),
        "-ac", "1",              # mono
        "-ar", "16000",          # 16kHz sample rate
        "-f", "s16le",           # signed 16-bit little-endian PCM (no header)
        "-",                     # output to stdout
    ]
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return result.stdout


def pcm_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert raw 16-bit PCM bytes to float32 numpy array in [-1, 1]."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    return samples.astype(np.float32) / 32768.0

"""Audio files: conversion to one standard format, hashing, quality checks.

Every audio file the benchmark uses is stored in one *canonical* format:
16 kHz, mono, 16-bit PCM WAV. That is what Whisper and MMS expect, and the
standard library can read it, so metrics and tests need no audio package.

Conversion from other formats (webm, mp4, mp3, 44.1 kHz WAV, ...) uses the
``ffmpeg`` program, which must be installed separately. Audio that is
already canonical WAV is rewritten with the standard library, so ffmpeg is
not needed for it.
"""

from __future__ import annotations

import array
import hashlib
import io
import math
import shutil
import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, Path]

SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH = 2  # bytes, i.e. 16-bit
CANONICAL_FORMAT = {"container": "wav", "codec": "pcm_s16le", "sample_rate": SAMPLE_RATE, "channels": CHANNELS}

# ``-bitexact`` keeps ffmpeg from writing its version into the file, so the
# same input and ffmpeg version give the same bytes.
FFMPEG_ARGS = [
    "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
    "-i", "{src}",
    "-vn", "-map", "0:a:0",
    "-ac", str(CHANNELS), "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
    "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact",
    "{dst}",
]


class AudioError(ValueError):
    """An audio file could not be read or converted."""


@dataclass(frozen=True)
class WavInfo:
    sample_rate: int
    channels: int
    sample_width: int
    frames: int

    @property
    def duration_seconds(self) -> float:
        return self.frames / self.sample_rate if self.sample_rate else 0.0

    @property
    def is_canonical(self) -> bool:
        return (self.sample_rate, self.channels, self.sample_width) == (SAMPLE_RATE, CHANNELS, SAMPLE_WIDTH)


def sha256_file(path: PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def wav_info(source: Union[PathLike, bytes]) -> WavInfo:
    """Header of a PCM WAV file (path or bytes). Raises AudioError otherwise."""
    try:
        handle = wave.open(io.BytesIO(source) if isinstance(source, bytes) else str(source), "rb")
    except (wave.Error, EOFError) as exc:
        raise AudioError(f"not a PCM WAV file: {exc}") from exc
    with handle:
        return WavInfo(handle.getframerate(), handle.getnchannels(), handle.getsampwidth(), handle.getnframes())


def find_ffmpeg(ffmpeg: Optional[str] = None) -> Optional[str]:
    return shutil.which(ffmpeg or "ffmpeg")


def ffmpeg_version(ffmpeg: Optional[str] = None) -> Optional[str]:
    """First line of ``ffmpeg -version``, or None if ffmpeg is not installed."""
    path = find_ffmpeg(ffmpeg)
    if path is None:
        return None
    result = subprocess.run([path, "-version"], capture_output=True, text=True, check=False)
    return result.stdout.splitlines()[0].strip() if result.stdout else None


def _rewrite_wav(src: PathLike, dst: Path) -> None:
    with wave.open(str(src), "rb") as reader:
        frames = reader.readframes(reader.getnframes())
    with wave.open(str(dst), "wb") as writer:
        writer.setnchannels(CHANNELS)
        writer.setsampwidth(SAMPLE_WIDTH)
        writer.setframerate(SAMPLE_RATE)
        writer.writeframes(frames)


def to_canonical(src: PathLike, dst: PathLike, ffmpeg: Optional[str] = None) -> str:
    """Write ``src`` to ``dst`` as canonical WAV. Returns which tool did it.

    Raises AudioError if the file needs ffmpeg and ffmpeg is missing, or if
    the conversion fails.
    """
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if wav_info(src).is_canonical:
            _rewrite_wav(src, dst)
            return "python-wave"
    except AudioError:
        pass  # not a PCM WAV file; ffmpeg has to convert it
    path = find_ffmpeg(ffmpeg)
    if path is None:
        raise AudioError(
            f"{src.name} is not 16 kHz mono 16-bit WAV, so ffmpeg is needed to convert it, "
            "but ffmpeg was not found (macOS: brew install ffmpeg)"
        )
    args = [path] + [a.format(src=src, dst=dst) for a in FFMPEG_ARGS]
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        dst.unlink(missing_ok=True)
        message = (result.stderr or "").strip().splitlines()
        raise AudioError(f"ffmpeg could not convert {src.name}: {message[-1] if message else 'unknown error'}")
    info = wav_info(dst)
    if not info.is_canonical:  # should not happen; never store a wrong file silently
        raise AudioError(f"ffmpeg output for {src.name} is not canonical: {info}")
    return "ffmpeg"


# --------------------------------------------------------------------------
# Quality checks
# --------------------------------------------------------------------------

# Thresholds. A flag is a reason to look at a clip, not proof it is bad.
MIN_SECONDS = 0.5
MAX_SECONDS = 30.0  # Whisper reads at most 30 s at a time
SILENT_DBFS = -50.0  # whole-clip RMS below this
CLIPPED_FRACTION = 0.001  # share of samples at full scale

FLAG_TOO_SHORT = "too_short"
FLAG_TOO_LONG = "too_long"
FLAG_SILENT = "silent"
FLAG_CLIPPED = "clipped"
QUALITY_FLAGS = (FLAG_TOO_SHORT, FLAG_TOO_LONG, FLAG_SILENT, FLAG_CLIPPED)


@dataclass(frozen=True)
class AudioQuality:
    duration_seconds: float
    rms_dbfs: Optional[float]  # None for an empty clip
    peak_dbfs: Optional[float]
    clipped_fraction: float
    flags: tuple[str, ...]


def _samples(path: PathLike) -> array.array:
    with wave.open(str(path), "rb") as reader:
        if reader.getsampwidth() != SAMPLE_WIDTH:
            raise AudioError("quality checks need 16-bit audio; convert the file first")
        data = array.array("h", reader.readframes(reader.getnframes()))
    if sys.byteorder == "big":  # WAV samples are little-endian
        data.byteswap()
    return data


def _dbfs(value: float) -> Optional[float]:
    return 20 * math.log10(value / 32768.0) if value > 0 else None


def check_quality(path: PathLike) -> AudioQuality:
    """Duration, loudness and clipping of a canonical WAV file, with flags."""
    info = wav_info(path)
    samples = _samples(path)
    count = len(samples)
    try:  # numpy is much faster on long files, but optional
        import numpy as np

        values = np.frombuffer(samples.tobytes(), dtype="<i2").astype(np.float64)
        sum_squares = float(np.dot(values, values))
        peak = float(np.abs(values).max()) if count else 0.0
        clipped = int(np.count_nonzero((values >= 32767) | (values <= -32768)))
    except ImportError:
        sum_squares = float(sum(s * s for s in samples))
        peak = float(max((abs(s) for s in samples), default=0))
        clipped = sum(1 for s in samples if s >= 32767 or s <= -32768)

    rms = math.sqrt(sum_squares / count) if count else 0.0
    rms_dbfs, peak_dbfs = _dbfs(rms), _dbfs(peak)
    clipped_fraction = clipped / count if count else 0.0
    duration = info.duration_seconds

    flags = []
    if duration < MIN_SECONDS:
        flags.append(FLAG_TOO_SHORT)
    if duration > MAX_SECONDS:
        flags.append(FLAG_TOO_LONG)
    if rms_dbfs is None or rms_dbfs < SILENT_DBFS:
        flags.append(FLAG_SILENT)
    if clipped_fraction > CLIPPED_FRACTION:
        flags.append(FLAG_CLIPPED)
    return AudioQuality(
        duration_seconds=duration,
        rms_dbfs=None if rms_dbfs is None else round(rms_dbfs, 2),
        peak_dbfs=None if peak_dbfs is None else round(peak_dbfs, 2),
        clipped_fraction=round(clipped_fraction, 6),
        flags=tuple(flags),
    )

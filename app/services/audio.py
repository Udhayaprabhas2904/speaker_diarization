"""Audio preprocessing via FFmpeg (16 kHz mono WAV) and duration via librosa."""
import subprocess
from pathlib import Path


def to_wav16k(src: Path) -> Path:
    dst = src.with_suffix(".16k.wav")
    cmd = ["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", "-vn", str(dst)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {res.stderr[-300:]}")
    return dst


def duration(path: Path) -> float:
    import librosa  # lazy import keeps API start-up and tests light

    return float(librosa.get_duration(path=str(path)))

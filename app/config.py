
"""Centralised configuration for the Speaker Diarization System."""

import os
import logging
from dataclasses import dataclass
from pathlib import Path

# Project root directory
PROJECT = Path(__file__).resolve().parents[2]

# Load .env file if python-dotenv is installed.
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT / ".env")
except ImportError:
    pass

log = logging.getLogger("config")


@dataclass(frozen=True)
class Settings:
    # Database configuration
    database_url: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{PROJECT / 'storage' / 'app.db'}"
    )

    # File storage configuration
    upload_dir: Path = Path(
        os.getenv("UPLOAD_DIR", str(PROJECT / "storage" / "uploads"))
    )

    max_upload_mb: int = int(
        os.getenv("MAX_UPLOAD_MB", "200")
    )

    allowed_ext: tuple = (
        ".wav",
        ".mp3",
        ".m4a",
        ".flac",
        ".ogg",
        ".webm",
        ".mp4"
    )

    # Faster-Whisper configuration
    whisper_model: str = os.getenv(
        "WHISPER_MODEL", "small"
    )

    whisper_device: str = os.getenv(
        "WHISPER_DEVICE", "auto"
    )

    whisper_compute: str = os.getenv(
        "WHISPER_COMPUTE_TYPE", "int8"
    )

    # Hugging Face configuration
    hf_token: str = os.getenv(
        "HF_TOKEN", ""
    ).strip()

    # Pyannote speaker diarization configuration
    diarization_model: str = os.getenv(
        "DIARIZATION_MODEL",
        "pyannote/speaker-diarization-3.1"
    )

    # Frontend configuration
    frontend_dir: Path = PROJECT / "frontend"


# Initialize application settings
settings = Settings()

# Create upload directory if it does not exist
settings.upload_dir.mkdir(
    parents=True,
    exist_ok=True
)

# Configuration status logging
if settings.hf_token:
    log.info("Hugging Face token configured.")
else:
    log.warning(
        "Hugging Face token is missing. "
        "Speaker diarization will be skipped."
    )

log.info("Whisper model: %s", settings.whisper_model)
log.info("Whisper device: %s", settings.whisper_device)
log.info("Diarization model: %s", settings.diarization_model)
log.info("Upload directory: %s", settings.upload_dir)


"""
Professional speech-to-text transcription using Faster-Whisper.

Features:
- Cached model loading
- Word-level timestamps internally
- Sentence-level transcript output
- Language detection
- Timestamp validation
- Sentence preservation
- Compatible with existing diarization pipeline

Output:
    [
        {
            "start": 0.5,
            "end": 2.4,
            "text": "Hii, how are you?"
        }
    ]

Words are never returned as separate transcript entries.
"""

import logging
from functools import lru_cache
from pathlib import Path
from math import isfinite

from ..config import settings


log = logging.getLogger("transcription")


# ---------------------------------------------------------
# LOAD FASTER-WHISPER MODEL
# ---------------------------------------------------------

@lru_cache(maxsize=1)
def _model():
    from faster_whisper import WhisperModel

    log.info(
        "Loading Faster-Whisper model: %s, device: %s, compute: %s",
        settings.whisper_model,
        settings.whisper_device,
        settings.whisper_compute
    )

    model = WhisperModel(
        settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute
    )

    log.info("Faster-Whisper model loaded successfully")

    return model


# ---------------------------------------------------------
# TIMESTAMP VALIDATION
# ---------------------------------------------------------

def _valid_timestamp(start, end):
    try:
        start = float(start)
        end = float(end)

        return (
            isfinite(start)
            and isfinite(end)
            and start >= 0
            and end > start
        )

    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------
# EXTRACT WORD TIMESTAMPS
# ---------------------------------------------------------

def _extract_words(segment):
    """
    Extract words internally for timing information.
    These words will be grouped into one transcript segment.
    """

    words = getattr(segment, "words", None)

    if not words:
        return []

    output = []

    for word in words:

        text = getattr(word, "word", "")
        start = getattr(word, "start", None)
        end = getattr(word, "end", None)

        if not text or not text.strip():
            continue

        if not _valid_timestamp(start, end):
            continue

        output.append({
            "start": float(start),
            "end": float(end),
            "text": text
        })

    return output


# ---------------------------------------------------------
# BUILD COMPLETE SENTENCE
# ---------------------------------------------------------

def _build_sentence(segment, words):
    """
    Return one complete Faster-Whisper segment.

    Important:
    Do not return individual words separately.
    Keep the original sentence text and segment boundaries.
    """

    text = (segment.text or "").strip()

    if not text:
        return None

    # Prefer the original segment timestamps.
    start = getattr(segment, "start", None)
    end = getattr(segment, "end", None)

    if not _valid_timestamp(start, end):

        # Use word boundaries only as a fallback.
        if words:
            start = words[0]["start"]
            end = words[-1]["end"]

        else:
            return None

    return {
        "start": float(start),
        "end": float(end),
        "text": text
    }


# ---------------------------------------------------------
# SPEECH TRANSCRIPTION
# ---------------------------------------------------------

def transcribe(
    wav_path: str | Path,
    language: str | None = None
):
    """
    Transcribe audio using Faster-Whisper.

    Word timestamps are extracted internally,
    but the output remains grouped by sentence/phrase.

    Returns:
        output, detected_language
    """

    wav_path = Path(wav_path)

    if not wav_path.exists():
        raise FileNotFoundError(
            f"Audio file does not exist: {wav_path}"
        )

    if wav_path.stat().st_size == 0:
        raise ValueError("Audio file is empty")

    log.info(
        "Starting transcription: %s",
        wav_path.name
    )

    segments, info = _model().transcribe(
        str(wav_path),
        language=language,
        word_timestamps=True,
        vad_filter=True,
        beam_size=5
    )

    output = []

    total_words = 0
    total_sentences = 0

    # -----------------------------------------------------
    # PROCESS EACH COMPLETE TRANSCRIPTION SEGMENT
    # -----------------------------------------------------

    for segment in segments:

        # Extract word timestamps internally.
        words = _extract_words(segment)

        total_words += len(words)

        # Keep the original sentence together.
        sentence = _build_sentence(
            segment,
            words
        )

        if sentence is None:
            continue

        output.append(sentence)
        total_sentences += 1

    # -----------------------------------------------------
    # SORT CHRONOLOGICALLY
    # -----------------------------------------------------

    output.sort(
        key=lambda item: (
            item["start"],
            item["end"]
        )
    )

    detected_language = getattr(
        info,
        "language",
        None
    )

    # -----------------------------------------------------
    # LOG RESULTS
    # -----------------------------------------------------

    log.info(
        "Transcription completed | "
        "Sentences: %d | "
        "Internal word timestamps: %d | "
        "Language: %s",
        total_sentences,
        total_words,
        detected_language
    )

    if not output:
        log.warning(
            "No speech segments detected in audio."
        )

    return output, detected_language

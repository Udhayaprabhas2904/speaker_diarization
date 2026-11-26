
"""
Professional speaker diarization and transcript alignment
using pyannote.audio.

Features:
- Cached pyannote pipeline loading
- Automatic GPU/CPU selection
- Mono audio conversion
- Pyannote output compatibility
- Speaker labels normalized by first appearance
- Chronological speaker turns
- Improved transcript-to-speaker alignment
- Overlap and ambiguity handling
- Merged speaker intervals to avoid double-counting
- Database-compatible transcript output

Note:
Speaker confidence is intentionally not added to transcript segments
because the current SQLAlchemy Segment model does not contain that field.
"""

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ..config import settings


log = logging.getLogger("diarization")


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

MIN_OVERLAP_RATIO = 0.20
AMBIGUITY_RATIO = 0.90


# ---------------------------------------------------------
# LOAD DIARIZATION PIPELINE
# ---------------------------------------------------------

@lru_cache(maxsize=1)
def _pipeline():
    """
    Load the pyannote diarization pipeline once.

    The cached pipeline avoids repeatedly loading the model
    for every uploaded recording.
    """

    from pyannote.audio import Pipeline

    if not settings.hf_token:
        raise RuntimeError(
            "Hugging Face token is missing. "
            "Configure HF_TOKEN in your .env file."
        )

    log.info(
        "Loading diarization model: %s",
        settings.diarization_model
    )

    pipeline = Pipeline.from_pretrained(
        settings.diarization_model,
        token=settings.hf_token
    )

    if pipeline is None:
        raise RuntimeError(
            "Failed to load pyannote diarization model."
        )

    # Select available device.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    pipeline.to(device)

    log.info(
        "Diarization pipeline loaded successfully on %s.",
        device
    )

    return pipeline


# ---------------------------------------------------------
# AUDIO LOADING
# ---------------------------------------------------------

def _load_audio(wav_path: Path):
    """
    Load audio and convert multichannel audio to mono.

    Returns:
        waveform: torch.Tensor [channels, samples]
        sample_rate: int
        duration: float
    """

    audio_data, sample_rate = sf.read(
        str(wav_path),
        dtype="float32",
        always_2d=True
    )

    if audio_data.size == 0:
        raise ValueError(
            "The WAV audio file is empty."
        )

    if sample_rate <= 0:
        raise ValueError(
            f"Invalid sample rate: {sample_rate}"
        )

    if not np.isfinite(audio_data).all():
        raise ValueError(
            "Audio contains invalid numerical values."
        )

    # Convert stereo/multichannel audio to mono.
    if audio_data.shape[1] > 1:
        audio_data = audio_data.mean(
            axis=1,
            keepdims=True
        )

    # Pyannote expects channels x samples.
    waveform = torch.from_numpy(
        audio_data.T.copy()
    ).contiguous()

    duration = (
        audio_data.shape[0] / sample_rate
    )

    return waveform, sample_rate, duration


# ---------------------------------------------------------
# EXTRACT PYANNOTE ANNOTATION
# ---------------------------------------------------------

def _get_annotation(result):
    """
    Support different pyannote output versions.

    Exclusive diarization is preferred because the transcript
    currently stores one speaker per segment. Standard diarization
    is used as a fallback.
    """

    annotation = getattr(
        result,
        "exclusive_speaker_diarization",
        None
    )

    if annotation is not None:
        log.info(
            "Using exclusive speaker diarization."
        )
        return annotation

    annotation = getattr(
        result,
        "speaker_diarization",
        None
    )

    if annotation is not None:
        log.info(
            "Using standard speaker diarization."
        )
        return annotation

    # Compatibility with older pyannote versions.
    if hasattr(result, "itertracks"):
        log.info(
            "Using legacy Annotation output."
        )
        return result

    raise TypeError(
        "Unsupported pyannote output format. "
        f"Received: {type(result).__name__}"
    )


# ---------------------------------------------------------
# NORMALIZE SPEAKER LABELS
# ---------------------------------------------------------

def _normalize_speaker_turns(raw_turns):
    """
    Rename original pyannote speaker IDs according to
    their first chronological appearance.
    """

    raw_turns.sort(
        key=lambda turn: (
            turn["start"],
            turn["end"]
        )
    )

    speaker_names = {}
    normalized_turns = []

    for turn in raw_turns:

        original_name = turn["original_speaker"]

        if original_name not in speaker_names:
            speaker_names[original_name] = (
                f"Speaker {len(speaker_names)}"
            )

        normalized_turns.append({
            "start": round(turn["start"], 3),
            "end": round(turn["end"], 3),
            "speaker": speaker_names[original_name]
        })

    return normalized_turns


# ---------------------------------------------------------
# SPEAKER DIARIZATION
# ---------------------------------------------------------

def diarize(wav_path) -> list[dict]:
    """
    Detect speakers and return normalized speaker turns.

    Example output:
        [
            {
                "start": 0.0,
                "end": 2.5,
                "speaker": "Speaker 0"
            },
            {
                "start": 2.5,
                "end": 4.8,
                "speaker": "Speaker 1"
            }
        ]
    """

    wav_path = Path(wav_path)

    if not settings.hf_token:
        log.warning(
            "Diarization skipped: Hugging Face token missing."
        )
        return []

    if not wav_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {wav_path}"
        )

    log.info(
        "Starting speaker diarization: %s",
        wav_path.name
    )

    # -----------------------------------------------------
    # LOAD AUDIO
    # -----------------------------------------------------

    waveform, sample_rate, duration = _load_audio(
        wav_path
    )

    log.info(
        "Audio loaded: %.2f seconds, %d Hz",
        duration,
        sample_rate
    )

    # -----------------------------------------------------
    # RUN PYANNOTE
    # -----------------------------------------------------

    result = _pipeline()({
        "waveform": waveform,
        "sample_rate": sample_rate
    })

    # -----------------------------------------------------
    # GET ANNOTATION
    # -----------------------------------------------------

    annotation = _get_annotation(result)

    if not hasattr(annotation, "itertracks"):
        raise TypeError(
            "Pyannote annotation does not support itertracks()."
        )

    # -----------------------------------------------------
    # EXTRACT SPEAKER TURNS
    # -----------------------------------------------------

    raw_turns = []

    for segment, _, speaker in annotation.itertracks(
        yield_label=True
    ):

        try:
            start = float(segment.start)
            end = float(segment.end)

        except (TypeError, ValueError, AttributeError):
            continue

        if not np.isfinite(start) or not np.isfinite(end):
            continue

        if end <= start:
            continue

        # Restrict turns to actual audio duration.
        start = max(0.0, start)
        end = min(duration, end)

        if end <= start:
            continue

        raw_turns.append({
            "start": start,
            "end": end,
            "original_speaker": str(speaker)
        })

    # -----------------------------------------------------
    # NORMALIZE SPEAKER NAMES
    # -----------------------------------------------------

    turns = _normalize_speaker_turns(
        raw_turns
    )

    detected_speakers = sorted(
        {
            turn["speaker"]
            for turn in turns
        },
        key=lambda name: int(name.split()[-1])
    )

    # -----------------------------------------------------
    # LOG RESULTS
    # -----------------------------------------------------

    log.info(
        "Diarization completed | "
        "Duration: %.2f seconds | "
        "Turns: %d | "
        "Speaker count: %d | "
        "Speakers: %s",
        duration,
        len(turns),
        len(detected_speakers),
        detected_speakers
    )

    if not detected_speakers:
        log.warning(
            "No speakers detected."
        )

    elif len(detected_speakers) == 1:
        log.info(
            "Single speaker detected."
        )

    else:
        log.info(
            "Multiple speakers detected: %s",
            detected_speakers
        )

    return turns


# ---------------------------------------------------------
# MERGE SPEAKER INTERVALS
# ---------------------------------------------------------

def _merge_speaker_intervals(turns):
    """
    Merge overlapping intervals belonging to the same speaker.

    This prevents double-counting when multiple annotation
    tracks for the same speaker overlap.
    """

    speaker_intervals = {}

    for turn in turns:

        try:
            start = float(turn["start"])
            end = float(turn["end"])
            speaker = str(turn["speaker"])

        except (KeyError, TypeError, ValueError):
            continue

        if end <= start:
            continue

        speaker_intervals.setdefault(
            speaker,
            []
        ).append((start, end))

    merged = {}

    for speaker, intervals in speaker_intervals.items():

        intervals.sort(
            key=lambda interval: interval[0]
        )

        merged_intervals = []

        for start, end in intervals:

            if (
                merged_intervals
                and start <= merged_intervals[-1][1]
            ):
                previous_start, previous_end = (
                    merged_intervals[-1]
                )

                merged_intervals[-1] = (
                    previous_start,
                    max(previous_end, end)
                )

            else:
                merged_intervals.append(
                    (start, end)
                )

        merged[speaker] = merged_intervals

    return merged


# ---------------------------------------------------------
# CALCULATE TEMPORAL OVERLAP
# ---------------------------------------------------------

def _calculate_overlap(
    segment_start,
    segment_end,
    intervals
):
    """
    Calculate the total overlap between one transcript
    segment and a speaker's merged intervals.
    """

    total_overlap = 0.0

    for turn_start, turn_end in intervals:

        if turn_start >= segment_end:
            break

        if turn_end <= segment_start:
            continue

        overlap_start = max(
            segment_start,
            turn_start
        )

        overlap_end = min(
            segment_end,
            turn_end
        )

        overlap = (
            overlap_end - overlap_start
        )

        if overlap > 0:
            total_overlap += overlap

    return total_overlap


# ---------------------------------------------------------
# TRANSCRIPT AND SPEAKER ALIGNMENT
# ---------------------------------------------------------

def assign_speakers(
    segments: list[dict],
    turns: list[dict],
    min_overlap_ratio: float = MIN_OVERLAP_RATIO,
    ambiguity_ratio: float = AMBIGUITY_RATIO
) -> list[dict]:
    """
    Assign speakers to transcription segments
    using temporal overlap.

    Improvements:
    - Calculates overlap for every speaker.
    - Merges same-speaker intervals.
    - Uses temporal coverage ratio.
    - Rejects weak assignments.
    - Rejects ambiguous assignments.
    - Handles invalid timestamps.
    - Does not add unsupported database fields.

    Important:
    The returned segment structure contains:
        start
        end
        text
        speaker

    No speaker_confidence field is added.
    """

    if not segments:
        log.warning(
            "No transcription segments available."
        )
        return segments

    # -----------------------------------------------------
    # NO SPEAKER TURNS
    # -----------------------------------------------------

    if not turns:

        log.warning(
            "No speaker turns available. "
            "Assigning UNKNOWN to all segments."
        )

        for segment in segments:
            segment["speaker"] = "UNKNOWN"

        return segments

    # -----------------------------------------------------
    # PREPARE SPEAKER INTERVALS
    # -----------------------------------------------------

    speaker_intervals = _merge_speaker_intervals(
        turns
    )

    if not speaker_intervals:

        log.warning(
            "No valid speaker intervals found."
        )

        for segment in segments:
            segment["speaker"] = "UNKNOWN"

        return segments

    # -----------------------------------------------------
    # PROCESS EACH TRANSCRIPT SEGMENT
    # -----------------------------------------------------

    for segment in segments:

        try:
            segment_start = float(
                segment["start"]
            )

            segment_end = float(
                segment["end"]
            )

        except (
            KeyError,
            TypeError,
            ValueError
        ):

            segment["speaker"] = "UNKNOWN"

            log.warning(
                "Invalid transcript timestamps: %s",
                segment
            )

            continue

        # Reject invalid timestamps.
        if (
            not np.isfinite(segment_start)
            or not np.isfinite(segment_end)
        ):

            segment["speaker"] = "UNKNOWN"
            continue

        segment_duration = (
            segment_end - segment_start
        )

        if segment_duration <= 0:

            segment["speaker"] = "UNKNOWN"
            continue

        # -------------------------------------------------
        # CALCULATE OVERLAP FOR EACH SPEAKER
        # -------------------------------------------------

        speaker_overlap = {}

        for speaker, intervals in speaker_intervals.items():

            overlap = _calculate_overlap(
                segment_start,
                segment_end,
                intervals
            )

            if overlap > 0:
                speaker_overlap[speaker] = overlap

        # -------------------------------------------------
        # NO SPEAKER OVERLAP
        # -------------------------------------------------

        if not speaker_overlap:

            segment["speaker"] = "UNKNOWN"
            continue

        # -------------------------------------------------
        # RANK SPEAKERS
        # -------------------------------------------------

        ranked_speakers = sorted(
            speaker_overlap.items(),
            key=lambda item: item[1],
            reverse=True
        )

        best_speaker, best_overlap = (
            ranked_speakers[0]
        )

        # Temporal coverage ratio.
        overlap_ratio = min(
            best_overlap / segment_duration,
            1.0
        )

        # -------------------------------------------------
        # CHECK MINIMUM OVERLAP
        # -------------------------------------------------

        if overlap_ratio < min_overlap_ratio:

            segment["speaker"] = "UNKNOWN"

            log.debug(
                "Weak speaker assignment | "
                "Segment: %.2f-%.2f | "
                "Coverage: %.1f%%",
                segment_start,
                segment_end,
                overlap_ratio * 100
            )

            continue

        # -------------------------------------------------
        # CHECK AMBIGUITY
        # -------------------------------------------------

        if len(ranked_speakers) > 1:

            second_overlap = (
                ranked_speakers[1][1]
            )

            competition_ratio = (
                second_overlap / best_overlap
            )

            if competition_ratio >= ambiguity_ratio:

                segment["speaker"] = "UNKNOWN"

                log.debug(
                    "Ambiguous speaker assignment | "
                    "Segment: %.2f-%.2f | "
                    "Overlaps: %s",
                    segment_start,
                    segment_end,
                    speaker_overlap
                )

                continue

        # -------------------------------------------------
        # ASSIGN BEST SPEAKER
        # -------------------------------------------------

        segment["speaker"] = best_speaker

        log.debug(
            "Assigned %s to segment %.2f-%.2f "
            "(coverage: %.1f%%)",
            best_speaker,
            segment_start,
            segment_end,
            overlap_ratio * 100
        )

    # -----------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------

    assigned = sum(
        1
        for segment in segments
        if segment.get("speaker") != "UNKNOWN"
    )

    unknown = len(segments) - assigned

    log.info(
        "Speaker alignment completed | "
        "Total segments: %d | "
        "Assigned: %d | "
        "Unknown: %d",
        len(segments),
        assigned,
        unknown
    )

    return segments

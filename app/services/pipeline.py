
"""End-to-end recording processing pipeline."""

import logging
import time
from pathlib import Path

from ..config import settings
from ..database import SessionLocal
from ..models import Recording, Segment
from . import audio, diarization, transcription

log = logging.getLogger("pipeline")


# Only these fields are supported by the Segment model.
SEGMENT_FIELDS = {
    "start",
    "end",
    "speaker",
    "text",
}


def process_recording(recording_id: int) -> None:
    """
    Convert, transcribe, diarize and save an uploaded recording.
    """

    started_at = time.perf_counter()

    db = SessionLocal()
    wav_path = None
    source_path = None

    try:
        # -------------------------------------------------
        # STEP 1: RETRIEVE RECORDING
        # -------------------------------------------------

        rec = db.get(Recording, recording_id)

        if rec is None:
            log.error(
                "Recording %s not found",
                recording_id
            )
            return

        source_path = settings.upload_dir / rec.filename

        rec.status = "processing"
        rec.error = None

        db.commit()

        log.info(
            "Starting processing for recording %s",
            recording_id
        )

        # -------------------------------------------------
        # STEP 2: VALIDATE AUDIO
        # -------------------------------------------------

        if not source_path.exists():
            raise FileNotFoundError(
                f"Original audio file not found: {source_path}"
            )

        # -------------------------------------------------
        # STEP 3: CONVERT AUDIO TO 16 KHZ MONO WAV
        # -------------------------------------------------

        log.info("Converting audio to WAV...")

        wav_path = Path(
            audio.to_wav16k(source_path)
        )

        if not wav_path.exists():
            raise FileNotFoundError(
                f"Converted WAV file not found: {wav_path}"
            )

        # -------------------------------------------------
        # STEP 4: CALCULATE AUDIO DURATION
        # -------------------------------------------------

        rec.duration = float(
            audio.duration(wav_path)
        )

        log.info(
            "Audio duration: %.2f seconds",
            rec.duration
        )

        # -------------------------------------------------
        # STEP 5: FASTER-WHISPER TRANSCRIPTION
        # -------------------------------------------------

        log.info(
            "Starting Faster-Whisper transcription..."
        )

        segments, language = transcription.transcribe(
            wav_path
        )

        rec.language = language

        log.info(
            "Transcription completed. "
            "Segments: %d | Language: %s",
            len(segments),
            language
        )

        # -------------------------------------------------
        # STEP 6: PYANNOTE SPEAKER DIARIZATION
        # -------------------------------------------------

        log.info(
            "Starting Pyannote speaker diarization..."
        )

        speaker_turns = diarization.diarize(
            wav_path
        )

        detected_speakers = sorted(
            {
                turn["speaker"]
                for turn in speaker_turns
                if turn.get("speaker") != "UNKNOWN"
            },
            key=lambda name: (
                int(name.split()[-1])
                if (
                    name.startswith("Speaker ")
                    and name.split()[-1].isdigit()
                )
                else name
            )
        )

        log.info(
            "Diarization completed. "
            "Turns: %d | Speakers: %s",
            len(speaker_turns),
            detected_speakers
        )

        if not speaker_turns:
            log.warning(
                "No speaker turns detected. "
                "Transcript segments will use UNKNOWN."
            )

        elif len(detected_speakers) == 1:
            log.info(
                "One speaker detected: %s",
                detected_speakers[0]
            )

        else:
            log.info(
                "Multiple speakers detected: %s",
                detected_speakers
            )

        # -------------------------------------------------
        # STEP 7: ASSIGN SPEAKERS TO TRANSCRIPT
        # -------------------------------------------------

        log.info(
            "Assigning speakers to transcript segments..."
        )

        segments = diarization.assign_speakers(
            segments,
            speaker_turns
        )

        # -------------------------------------------------
        # STEP 8: VALIDATE AND CLEAN SEGMENTS
        # -------------------------------------------------

        clean_segments = []

        for index, segment in enumerate(segments):

            try:
                start = float(segment["start"])
                end = float(segment["end"])

                if start < 0 or end <= start:
                    log.warning(
                        "Skipping invalid segment %d: %s",
                        index,
                        segment
                    )
                    continue

                clean_segment = {
                    "start": start,
                    "end": end,
                    "speaker": str(
                        segment.get("speaker") or "UNKNOWN"
                    ),
                    "text": str(
                        segment.get("text") or ""
                    ).strip()
                }

                clean_segments.append(
                    clean_segment
                )

            except (
                KeyError,
                TypeError,
                ValueError
            ):

                log.warning(
                    "Skipping malformed transcript segment %d: %s",
                    index,
                    segment
                )

        log.info(
            "Validated transcript segments: %d",
            len(clean_segments)
        )

        # -------------------------------------------------
        # STEP 9: SPEAKER DISTRIBUTION
        # -------------------------------------------------

        speaker_counts = {}

        for segment in clean_segments:

            speaker = segment["speaker"]

            speaker_counts[speaker] = (
                speaker_counts.get(speaker, 0) + 1
            )

        log.info(
            "Speaker assignment distribution: %s",
            speaker_counts
        )

        # -------------------------------------------------
        # STEP 10: SAVE TRANSCRIPT TO DATABASE
        # -------------------------------------------------

        log.info(
            "Saving transcript segments..."
        )

        # Explicitly pass only SQLAlchemy model fields.
        # This prevents errors from additional fields such
        # as speaker_confidence or debugging metadata.

        rec.segments = [
            Segment(
                start=segment["start"],
                end=segment["end"],
                speaker=segment["speaker"],
                text=segment["text"]
            )
            for segment in clean_segments
        ]

        # -------------------------------------------------
        # STEP 11: SAVE PROCESSING INFORMATION
        # -------------------------------------------------

        rec.status = "completed"
        rec.error = None

        rec.processing_latency = round(
            time.perf_counter() - started_at,
            3
        )

        db.commit()

        log.info(
            "Recording %s processed successfully. "
            "Duration: %.2fs | "
            "Latency: %.3fs | "
            "Speakers: %d | "
            "Segments: %d",
            recording_id,
            rec.duration,
            rec.processing_latency,
            len(detected_speakers),
            len(clean_segments)
        )

    except Exception as exc:

        db.rollback()

        log.exception(
            "Processing failed for recording %s",
            recording_id
        )

        # -------------------------------------------------
        # SAVE FAILURE STATUS
        # -------------------------------------------------

        try:
            rec = db.get(
                Recording,
                recording_id
            )

            if rec is not None:

                rec.status = "failed"
                rec.error = str(exc)[:500]

                rec.processing_latency = round(
                    time.perf_counter() - started_at,
                    3
                )

                db.commit()

        except Exception:

            db.rollback()

            log.exception(
                "Unable to save failure status "
                "for recording %s",
                recording_id
            )

    finally:

        # -------------------------------------------------
        # STEP 12: CLEAN UP TEMPORARY WAV
        # -------------------------------------------------

        if wav_path is not None:

            try:
                if (
                    wav_path.exists()
                    and (
                        source_path is None
                        or wav_path.resolve()
                        != source_path.resolve()
                    )
                ):

                    wav_path.unlink(
                        missing_ok=True
                    )

                    log.info(
                        "Temporary WAV file cleaned up: %s",
                        wav_path
                    )

            except Exception:

                log.exception(
                    "Temporary WAV cleanup failed"
                )

        # -------------------------------------------------
        # STEP 13: CLOSE DATABASE SESSION
        # -------------------------------------------------

        db.close()

        log.info(
            "Processing pipeline finished for recording %s",
            recording_id
        )

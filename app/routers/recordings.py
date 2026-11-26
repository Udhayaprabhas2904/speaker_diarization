
"""Recording upload, management, transcript and analytics endpoints."""

import uuid
import logging
from collections import defaultdict
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile
)
from fastapi.responses import FileResponse, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..models import Recording, Segment
from ..schemas import (
    RecordingDetail,
    RecordingOut,
    SegmentOut,
    SegmentUpdate,
    SpeakerRename
)
from ..services.exporters import EXPORTERS
from ..services.pipeline import process_recording

router = APIRouter(tags=["recordings"])
log = logging.getLogger("recordings")


def _get(db: Session, rid: int) -> Recording:
    """Retrieve a recording or return 404."""

    rec = db.get(Recording, rid)

    if rec is None:
        raise HTTPException(
            status_code=404,
            detail="Recording not found"
        )

    return rec


def _speaker_sort_key(name: str):
    """Sort Speaker 0, Speaker 1, Speaker 2 numerically."""

    if name.startswith("Speaker "):
        number = name.replace("Speaker ", "", 1)

        if number.isdigit():
            return (0, int(number))

    return (1, name.lower())


def _recording_payload(rec: Recording) -> dict:
    """Build recording response with calculated speaker information."""

    segments = rec.segments or []

    speakers = sorted(
        {
            segment.speaker
            for segment in segments
            if segment.speaker
            and segment.speaker != "UNKNOWN"
        },
        key=_speaker_sort_key
    )

    return {
        "id": rec.id,
        "title": rec.title,
        "status": rec.status,
        "error": rec.error,
        "duration": rec.duration or 0.0,
        "processing_latency": rec.processing_latency or 0.0,
        "language": rec.language,
        "created_at": rec.created_at,
        "speaker_count": len(speakers),
        "speakers": speakers
    }


def _recording_detail_payload(rec: Recording) -> dict:
    """Build detailed recording response including transcript segments."""

    payload = _recording_payload(rec)

    payload["segments"] = [
        {
            "id": segment.id,
            "start": segment.start,
            "end": segment.end,
            "speaker": segment.speaker,
            "text": segment.text
        }
        for segment in rec.segments
    ]

    return payload


@router.post(
    "/recordings",
    response_model=RecordingOut,
    status_code=201
)
async def upload(
    bg: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """Upload an audio recording and start background processing."""

    ext = Path(file.filename or "").suffix.lower()

    if ext not in settings.allowed_ext:
        raise HTTPException(
            status_code=415,
            detail=(
                "Unsupported file type. Allowed: "
                f"{', '.join(settings.allowed_ext)}"
            )
        )

    settings.upload_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = f"{uuid.uuid4().hex}{ext}"
    destination = settings.upload_dir / filename

    size = 0
    limit = settings.max_upload_mb * 1024 * 1024

    try:
        with destination.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                size += len(chunk)

                if size > limit:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"File exceeds "
                            f"{settings.max_upload_mb} MB"
                        )
                    )

                output.write(chunk)

        if size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded audio file is empty"
            )

        rec = Recording(
            title=Path(
                file.filename or "recording"
            ).stem[:255],
            filename=filename,
            status="uploaded"
        )

        db.add(rec)
        db.commit()
        db.refresh(rec)

        recording_id = rec.id

        bg.add_task(
            process_recording,
            recording_id
        )

        log.info(
            "Recording %s uploaded successfully",
            recording_id
        )

        return _recording_payload(rec)

    except HTTPException:
        destination.unlink(missing_ok=True)
        raise

    except Exception:
        db.rollback()
        destination.unlink(missing_ok=True)

        log.exception("Audio upload failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to save uploaded audio"
        )

    finally:
        await file.close()


@router.get(
    "/recordings",
    response_model=list[RecordingOut]
)
def list_recordings(db: Session = Depends(get_db)):
    """List all recordings."""

    recordings = db.scalars(
        select(Recording).order_by(
            Recording.created_at.desc()
        )
    ).all()

    return [
        _recording_payload(rec)
        for rec in recordings
    ]


@router.get(
    "/recordings/{rid}",
    response_model=RecordingDetail
)
def detail(
    rid: int,
    db: Session = Depends(get_db)
):
    """Get recording details and transcript segments."""

    rec = _get(db, rid)

    return _recording_detail_payload(rec)


@router.delete(
    "/recordings/{rid}",
    status_code=204
)
def delete(
    rid: int,
    db: Session = Depends(get_db)
):
    """Delete a recording and its transcript segments."""

    rec = _get(db, rid)

    (settings.upload_dir / rec.filename).unlink(
        missing_ok=True
    )

    db.delete(rec)
    db.commit()

    return None


@router.get("/recordings/{rid}/audio")
def audio_file(
    rid: int,
    db: Session = Depends(get_db)
):
    """Download the original uploaded audio."""

    rec = _get(db, rid)

    path = settings.upload_dir / rec.filename

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Audio file not found"
        )

    return FileResponse(path)


@router.patch(
    "/segments/{sid}",
    response_model=SegmentOut
)
def edit_segment(
    sid: int,
    body: SegmentUpdate,
    db: Session = Depends(get_db)
):
    """Edit transcript text or speaker label."""

    seg = db.get(Segment, sid)

    if seg is None:
        raise HTTPException(
            status_code=404,
            detail="Segment not found"
        )

    for key, value in body.model_dump(
        exclude_none=True
    ).items():
        setattr(seg, key, value)

    db.commit()
    db.refresh(seg)

    return seg


@router.post("/recordings/{rid}/speakers/rename")
def rename_speaker(
    rid: int,
    body: SpeakerRename,
    db: Session = Depends(get_db)
):
    """Rename a speaker across all segments in a recording."""

    _get(db, rid)

    segments = db.scalars(
        select(Segment).where(
            Segment.recording_id == rid,
            Segment.speaker == body.old
        )
    ).all()

    for segment in segments:
        segment.speaker = body.new

    db.commit()

    log.info(
        "Renamed speaker '%s' to '%s' in recording %s",
        body.old,
        body.new,
        rid
    )

    return {
        "updated": len(segments),
        "old_speaker": body.old,
        "new_speaker": body.new
    }


@router.get("/recordings/{rid}/analytics")
def analytics(
    rid: int,
    db: Session = Depends(get_db)
):
    """Calculate speaking time, words, turns and percentage per speaker."""

    rec = _get(db, rid)

    stats = defaultdict(
        lambda: {
            "duration": 0.0,
            "words": 0,
            "turns": 0
        }
    )

    for segment in rec.segments:
        speaker_name = segment.speaker or "UNKNOWN"

        speaker = stats[speaker_name]

        speaker["duration"] += max(
            0.0,
            segment.end - segment.start
        )

        speaker["words"] += len(
            segment.text.split()
        )

        speaker["turns"] += 1

    total = sum(
        value["duration"]
        for value in stats.values()
    ) or 1.0

    return [
        {
            "speaker": name,
            **value,
            "share": round(
                value["duration"] / total * 100,
                1
            )
        }
        for name, value in sorted(
            stats.items(),
            key=lambda item: _speaker_sort_key(item[0])
        )
    ]


@router.get(
    "/recordings/{rid}/search",
    response_model=list[SegmentOut]
)
def search(
    rid: int,
    q: str = Query(min_length=1),
    db: Session = Depends(get_db)
):
    """Search transcript text and speaker labels."""

    _get(db, rid)

    like = f"%{q}%"

    stmt = select(Segment).where(
        Segment.recording_id == rid,
        (
            Segment.text.ilike(like)
            | Segment.speaker.ilike(like)
        )
    ).order_by(Segment.start)

    return db.scalars(stmt).all()


@router.get("/recordings/{rid}/export")
def export(
    rid: int,
    format: str = Query(default="json"),
    db: Session = Depends(get_db)
):
    """Export transcript in a supported format."""

    if format not in EXPORTERS:
        raise HTTPException(
            status_code=400,
            detail=f"Format must be one of {list(EXPORTERS)}"
        )

    rec = _get(db, rid)

    if rec.status != "completed":
        raise HTTPException(
            status_code=409,
            detail="Recording processing is not completed yet"
        )

    exporter, mime = EXPORTERS[format]

    data = [
        SegmentOut.model_validate(segment).model_dump(
            exclude={"id"}
        )
        for segment in rec.segments
    ]

    headers = {
        "Content-Disposition": (
            f'attachment; filename="transcript-{rec.id}.{format}"'
        )
    }

    return Response(
        content=exporter(data),
        media_type=mime,
        headers=headers
    )


@router.get("/stats")
def overview(db: Session = Depends(get_db)):
    """Return overall application statistics."""

    return {
        "recordings": db.scalar(
            select(func.count(Recording.id))
        ) or 0,

        "completed": db.scalar(
            select(func.count(Recording.id)).where(
                Recording.status == "completed"
            )
        ) or 0,

        "hours": round(
            (
                db.scalar(
                    select(
                        func.coalesce(
                            func.sum(Recording.duration),
                            0
                        )
                    )
                ) or 0
            ) / 3600,
            2
        ),

        "speakers": db.scalar(
            select(
                func.count(func.distinct(Segment.speaker))
            ).where(
                Segment.speaker != "UNKNOWN"
            )
        ) or 0
    }

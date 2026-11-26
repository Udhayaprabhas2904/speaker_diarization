
from datetime import datetime, timezone

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    String,
    Text
)
from sqlalchemy.orm import (
    Mapped,
    mapped_column,
    relationship
)

from .database import Base


def _now():
    return datetime.now(timezone.utc)


class Recording(Base):
    __tablename__ = "recordings"

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    title: Mapped[str] = mapped_column(
        String(255)
    )

    filename: Mapped[str] = mapped_column(
        String(255)
    )

    status: Mapped[str] = mapped_column(
        String(20),
        default="uploaded"
    )

    error: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    # Original audio duration in seconds
    duration: Mapped[float] = mapped_column(
        Float,
        default=0.0
    )

    # Total audio processing time in seconds
    processing_latency: Mapped[float] = mapped_column(
        Float,
        default=0.0
    )

    # Detected transcription language
    language: Mapped[str | None] = mapped_column(
        String(10),
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_now
    )

    # Relationship with transcript segments
    segments: Mapped[list["Segment"]] = relationship(
        back_populates="recording",
        cascade="all, delete-orphan",
        order_by="Segment.start"
    )


class Segment(Base):
    __tablename__ = "segments"

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    recording_id: Mapped[int] = mapped_column(
        ForeignKey(
            "recordings.id",
            ondelete="CASCADE"
        ),
        index=True
    )

    # Transcript start timestamp in seconds
    start: Mapped[float] = mapped_column(
        Float
    )

    # Transcript end timestamp in seconds
    end: Mapped[float] = mapped_column(
        Float
    )

    # Speaker label: Speaker 0, Speaker 1, etc.
    speaker: Mapped[str] = mapped_column(
        String(100)
    )

    # Recognized speech text
    text: Mapped[str] = mapped_column(
        Text
    )

    # Relationship with recording
    recording: Mapped["Recording"] = relationship(
        back_populates="segments"
    )

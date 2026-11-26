
from datetime import datetime

from pydantic import (
    BaseModel,
    ConfigDict,
    Field
)


# --------------------------------------------------
# Transcript segment response
# --------------------------------------------------

class SegmentOut(BaseModel):
    model_config = ConfigDict(
        from_attributes=True
    )

    id: int

    start: float

    end: float

    speaker: str

    text: str


# --------------------------------------------------
# Recording response
# --------------------------------------------------

class RecordingOut(BaseModel):
    model_config = ConfigDict(
        from_attributes=True
    )

    id: int

    title: str

    status: str

    error: str | None = None

    # Audio duration in seconds
    duration: float = 0.0

    # Processing latency in seconds
    processing_latency: float = 0.0

    # Detected language
    language: str | None = None

    created_at: datetime

    # Calculated from transcript segments
    speaker_count: int = 0

    speakers: list[str] = Field(
        default_factory=list
    )


# --------------------------------------------------
# Detailed recording response
# --------------------------------------------------

class RecordingDetail(RecordingOut):

    segments: list[SegmentOut] = Field(
        default_factory=list
    )


# --------------------------------------------------
# Update transcript segment
# --------------------------------------------------

class SegmentUpdate(BaseModel):

    text: str | None = Field(
        default=None,
        max_length=10000
    )

    speaker: str | None = Field(
        default=None,
        min_length=1,
        max_length=100
    )


# --------------------------------------------------
# Rename speaker
# --------------------------------------------------

class SpeakerRename(BaseModel):

    old: str = Field(
        min_length=1,
        max_length=100
    )

    new: str = Field(
        min_length=1,
        max_length=100
    )

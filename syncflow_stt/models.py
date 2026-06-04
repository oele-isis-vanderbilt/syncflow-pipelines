"""Data models for agent artifacts.

This module defines the standardized data model for transcription artifacts
published to the agent-artifacts LiveKit topic. The model is designed to be
extensible for future artifact types (diarization, sentiment, etc.).
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class ArtifactKind(str, Enum):
    """Types of artifacts that can be published."""

    TRANSCRIPT = "transcript"
    # Future extensibility:
    # DIARIZATION = "diarization"
    # SENTIMENT = "sentiment"
    # ENTITY = "entity"


class WordInfo(BaseModel):
    """Per-word timing and confidence information."""

    word: str = Field(description="The transcribed word")
    start_time: float = Field(description="Start time in seconds from audio segment start")
    end_time: float = Field(description="End time in seconds from audio segment start")
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Word-level confidence score (optional, not all providers support this)",
    )


class BaseArtifact(BaseModel):
    """Base class for all agent artifacts.

    All artifacts share common metadata fields for traceability and
    standardization across different artifact types.
    """

    topic: str = Field(
        default="agent-artifacts",
        description="LiveKit topic for publishing",
    )
    kind: ArtifactKind = Field(description="Type of artifact")
    provider: str = Field(description="Service provider that generated this artifact")

    timestamp_utc: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when artifact was created",
    )

    # Participant context
    participant_id: str = Field(description="LiveKit participant identity")
    track_id: str | None = Field(
        default=None,
        description="Audio track ID (if applicable)",
    )
    room_name: str | None = Field(
        default=None,
        description="LiveKit room name",
    )


class TranscriptArtifact(BaseArtifact):
    """Transcript artifact from STT processing.

    Contains the transcribed text along with timing information,
    confidence scores, and optional word-level details.
    """

    kind: Literal[ArtifactKind.TRANSCRIPT] = Field(
        default=ArtifactKind.TRANSCRIPT,
        description="Artifact type identifier",
    )
    provider: Literal["nvidia-riva"] = Field(
        default="nvidia-riva",
        description="STT provider",
    )

    # Audio timing (relative to stream start)
    audio_start_time: float = Field(
        description="Audio segment start time in seconds from stream start",
    )
    audio_end_time: float = Field(
        description="Audio segment end time in seconds from stream start",
    )

    # LiveKit track timestamps (for precise synchronization)
    track_timestamp_start: int | None = Field(
        default=None,
        description="LiveKit track timestamp at audio segment start (microseconds)",
    )
    track_timestamp_end: int | None = Field(
        default=None,
        description="LiveKit track timestamp at audio segment end (microseconds)",
    )
    track_timestamp_start_utc: datetime | None = Field(
        default=None,
        description="UTC datetime derived from track timestamp at segment start",
    )
    track_timestamp_end_utc: datetime | None = Field(
        default=None,
        description="UTC datetime derived from track timestamp at segment end",
    )

    # Transcript data
    transcript: str = Field(description="The transcribed text")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Overall confidence score (0.0-1.0)",
    )
    is_final: bool = Field(
        description="True if final transcript, False if interim/partial",
    )

    # Language information
    language_code: str = Field(
        description="BCP-47 language code (e.g., 'en-US')",
    )

    # Optional word-level details
    words: list[WordInfo] | None = Field(
        default=None,
        description="Per-word timing and confidence (if available)",
    )

    def to_json(self) -> str:
        """Serialize to JSON string for publishing."""
        return self.model_dump_json()

    @classmethod
    def create(
        cls,
        participant_id: str,
        transcript: str,
        confidence: float,
        is_final: bool,
        audio_start_time: float,
        audio_end_time: float,
        language_code: str,
        track_id: str | None = None,
        room_name: str | None = None,
        words: list[WordInfo] | None = None,
        track_timestamp_start: int | None = None,
        track_timestamp_end: int | None = None,
        track_timestamp_start_utc: datetime | None = None,
        track_timestamp_end_utc: datetime | None = None,
    ) -> "TranscriptArtifact":
        """Factory method to create a transcript artifact."""
        return cls(
            participant_id=participant_id,
            track_id=track_id,
            room_name=room_name,
            transcript=transcript,
            confidence=confidence,
            is_final=is_final,
            audio_start_time=audio_start_time,
            audio_end_time=audio_end_time,
            language_code=language_code,
            words=words,
            track_timestamp_start=track_timestamp_start,
            track_timestamp_end=track_timestamp_end,
            track_timestamp_start_utc=track_timestamp_start_utc,
            track_timestamp_end_utc=track_timestamp_end_utc,
        )

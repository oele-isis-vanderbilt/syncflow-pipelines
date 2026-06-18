"""Data models for agent artifacts.

This module defines the standardized data models for artifacts
published to the agent-artifacts LiveKit topic. Supports:
- Transcription artifacts (STT)
- Face detection artifacts (Vision)
- Emotion detection artifacts (Vision)
- Combined face + emotion artifacts (Vision)
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class ArtifactKind(str, Enum):
    """Types of artifacts that can be published."""

    TRANSCRIPT = "transcript"
    FACE_DETECTION = "face_detection"
    EMOTION = "emotion"
    FACE_EMOTION = "face_emotion"


# =============================================================================
# Shared Models
# =============================================================================


class WordInfo(BaseModel):
    """Per-word timing and confidence information (for transcripts)."""

    word: str = Field(description="The transcribed word")
    start_time: float = Field(description="Start time in seconds from audio segment start")
    end_time: float = Field(description="End time in seconds from audio segment start")
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Word-level confidence score (optional)",
    )


class FaceInfo(BaseModel):
    """Face detection result for a single face."""

    box: list[float] = Field(
        description="Bounding box [x1, y1, x2, y2] in pixel coordinates"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Detection confidence score",
    )
    landmarks: list[list[float]] | None = Field(
        default=None,
        description="Facial landmarks [[x, y], ...] if available",
    )


class EmotionInfo(BaseModel):
    """Emotion classification result."""

    label: str = Field(description="Predicted emotion label (e.g., 'Happiness')")
    label_index: int = Field(description="Index of predicted emotion in class list")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence for predicted emotion",
    )
    probabilities: dict[str, float] = Field(
        description="Probability distribution across all emotion classes"
    )
    valence: float | None = Field(
        default=None,
        description="Valence score (-1 to 1) if available",
    )
    arousal: float | None = Field(
        default=None,
        description="Arousal score (-1 to 1) if available",
    )


class FaceEmotionInfo(BaseModel):
    """Combined face detection + emotion result for a single face."""

    face: FaceInfo = Field(description="Face detection result")
    emotion: EmotionInfo | None = Field(
        default=None,
        description="Emotion result (None if emotion detection failed for this face)",
    )


# =============================================================================
# Base Artifact
# =============================================================================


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
        description="Track ID (audio or video)",
    )
    room_name: str | None = Field(
        default=None,
        description="LiveKit room name",
    )

    def to_json(self) -> str:
        """Serialize to JSON string for publishing."""
        return self.model_dump_json()


# =============================================================================
# Transcript Artifacts (STT)
# =============================================================================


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


# =============================================================================
# Vision Artifacts
# =============================================================================


class FaceDetectionArtifact(BaseArtifact):
    """Face detection results for a single frame."""

    kind: Literal[ArtifactKind.FACE_DETECTION] = Field(
        default=ArtifactKind.FACE_DETECTION,
        description="Artifact type identifier",
    )
    provider: str = Field(
        default="retinaface",
        description="Face detection provider/model",
    )

    # Frame context
    frame_timestamp_utc: datetime = Field(
        description="UTC timestamp when frame was captured/processed",
    )
    frame_index: int = Field(
        description="Sequential frame number in the video stream",
    )

    # Detection results
    faces: list[FaceInfo] = Field(
        default_factory=list,
        description="List of detected faces",
    )
    face_count: int = Field(
        default=0,
        description="Number of faces detected",
    )

    @classmethod
    def create(
        cls,
        participant_id: str,
        frame_index: int,
        faces: list[FaceInfo],
        track_id: str | None = None,
        room_name: str | None = None,
        frame_timestamp_utc: datetime | None = None,
        provider: str = "retinaface",
    ) -> "FaceDetectionArtifact":
        """Factory method to create a face detection artifact."""
        return cls(
            participant_id=participant_id,
            track_id=track_id,
            room_name=room_name,
            frame_timestamp_utc=frame_timestamp_utc or datetime.now(timezone.utc),
            frame_index=frame_index,
            faces=faces,
            face_count=len(faces),
            provider=provider,
        )


class EmotionArtifact(BaseArtifact):
    """Emotion detection results for a single frame."""

    kind: Literal[ArtifactKind.EMOTION] = Field(
        default=ArtifactKind.EMOTION,
        description="Artifact type identifier",
    )
    provider: str = Field(
        default="hsemotion",
        description="Emotion detection provider/model",
    )

    # Frame context
    frame_timestamp_utc: datetime = Field(
        description="UTC timestamp when frame was captured/processed",
    )
    frame_index: int = Field(
        description="Sequential frame number in the video stream",
    )

    # Detection results
    emotions: list[EmotionInfo] = Field(
        default_factory=list,
        description="List of emotion results (one per face/crop)",
    )

    # Available emotion classes
    emotion_classes: list[str] = Field(
        default_factory=lambda: [
            "Anger", "Contempt", "Disgust", "Fear",
            "Happiness", "Neutral", "Sadness", "Surprise"
        ],
        description="List of emotion class names",
    )

    @classmethod
    def create(
        cls,
        participant_id: str,
        frame_index: int,
        emotions: list[EmotionInfo],
        track_id: str | None = None,
        room_name: str | None = None,
        frame_timestamp_utc: datetime | None = None,
        provider: str = "hsemotion",
        emotion_classes: list[str] | None = None,
    ) -> "EmotionArtifact":
        """Factory method to create an emotion artifact."""
        return cls(
            participant_id=participant_id,
            track_id=track_id,
            room_name=room_name,
            frame_timestamp_utc=frame_timestamp_utc or datetime.now(timezone.utc),
            frame_index=frame_index,
            emotions=emotions,
            provider=provider,
            emotion_classes=emotion_classes or [
                "Anger", "Contempt", "Disgust", "Fear",
                "Happiness", "Neutral", "Sadness", "Surprise"
            ],
        )


class FaceEmotionArtifact(BaseArtifact):
    """Combined face + emotion detection results for a single frame.

    This artifact contains face bounding boxes with associated
    emotion classifications for each detected face.
    """

    kind: Literal[ArtifactKind.FACE_EMOTION] = Field(
        default=ArtifactKind.FACE_EMOTION,
        description="Artifact type identifier",
    )
    provider: str = Field(
        default="retinaface+hsemotion",
        description="Combined provider string",
    )

    # Frame context
    frame_timestamp_utc: datetime = Field(
        description="UTC timestamp when frame was captured/processed",
    )
    frame_index: int = Field(
        description="Sequential frame number in the video stream",
    )

    # Combined detection results
    detections: list[FaceEmotionInfo] = Field(
        default_factory=list,
        description="List of face + emotion detection results",
    )
    face_count: int = Field(
        default=0,
        description="Number of faces detected",
    )

    # Available emotion classes
    emotion_classes: list[str] = Field(
        default_factory=lambda: [
            "Anger", "Contempt", "Disgust", "Fear",
            "Happiness", "Neutral", "Sadness", "Surprise"
        ],
        description="List of emotion class names",
    )

    @classmethod
    def create(
        cls,
        participant_id: str,
        frame_index: int,
        detections: list[FaceEmotionInfo],
        track_id: str | None = None,
        room_name: str | None = None,
        frame_timestamp_utc: datetime | None = None,
        provider: str = "retinaface+hsemotion",
        emotion_classes: list[str] | None = None,
    ) -> "FaceEmotionArtifact":
        """Factory method to create a face+emotion artifact."""
        return cls(
            participant_id=participant_id,
            track_id=track_id,
            room_name=room_name,
            frame_timestamp_utc=frame_timestamp_utc or datetime.now(timezone.utc),
            frame_index=frame_index,
            detections=detections,
            face_count=len(detections),
            provider=provider,
            emotion_classes=emotion_classes or [
                "Anger", "Contempt", "Disgust", "Fear",
                "Happiness", "Neutral", "Sadness", "Surprise"
            ],
        )

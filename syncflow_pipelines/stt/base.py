"""Abstract base class for STT providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from livekit.agents import stt


@dataclass
class STTConfig:
    """Base configuration for STT providers."""

    language_code: str = "en-US"


class STTProvider(ABC):
    """Abstract base class for STT providers.

    Providers manage connections to STT services and create
    speech streams for transcription.

    Implementations should:
    - Support health tracking and failover
    - Be thread-safe for concurrent stream creation
    - Handle errors gracefully with proper logging
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name for logging and identification."""
        ...

    @property
    @abstractmethod
    def provider_string(self) -> str:
        """Provider string for TranscriptArtifact.provider field."""
        ...

    @property
    def supports_speaker_labels(self) -> bool:
        """Whether this provider supports speaker diarization.

        Override in subclasses that support speaker identification.
        """
        return False

    @abstractmethod
    async def create_stream(self) -> tuple[stt.SpeechStream, str]:
        """Create a new speech stream for transcription.

        Returns:
            Tuple of (SpeechStream, endpoint_info_string).
            endpoint_info_string identifies the specific endpoint/server used.

        Raises:
            RuntimeError: If no healthy endpoints are available.
        """
        ...

    @abstractmethod
    def mark_stream_error(self, endpoint_info: str) -> None:
        """Mark an endpoint as failed due to stream error.

        Call this when a stream fails mid-transcription to update health status.

        Args:
            endpoint_info: The endpoint string returned from create_stream.
        """
        ...

    @abstractmethod
    def get_healthy_endpoint_count(self) -> int:
        """Return count of currently healthy endpoints."""
        ...

    def get_endpoint_status(self) -> list[dict]:
        """Get status of all endpoints for monitoring/logging.

        Override in subclasses for detailed health reporting.
        """
        return []

    def cleanup(self) -> None:
        """Release provider resources.

        Called when the provider is no longer needed.
        Override in subclasses that hold resources.
        """
        pass

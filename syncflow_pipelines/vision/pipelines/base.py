"""Abstract base class for vision pipelines."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from ...core.artifacts import BaseArtifact


@dataclass
class FrameContext:
    """Context for a video frame being processed.

    Contains all metadata needed by pipelines to process a frame
    and construct artifacts.
    """

    frame: np.ndarray  # BGR uint8 array (H, W, 3)
    frame_index: int  # Sequential frame number
    timestamp_utc: datetime  # When frame was captured/processed
    participant_id: str  # Resolved participant name (or LiveKit identity)
    track_id: str  # Video track ID
    room_name: str  # LiveKit room name
    session_id: str | None = None  # SyncFlow session ID
    participant_identity: str | None = None  # Raw LiveKit participant identity


class VisionPipeline(ABC):
    """Abstract base class for vision processing pipelines.

    Pipelines process video frames and produce artifacts that are
    published to the agent-artifacts LiveKit topic.

    Implementations should:
    - Be stateless per-frame (no frame-to-frame dependencies)
    - Handle errors gracefully (return None instead of raising)
    - Be efficient (pipelines are called for every sampled frame)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Pipeline name for logging and identification."""
        ...

    @property
    def provider(self) -> str:
        """Provider string for artifacts. Override in subclasses."""
        return self.name

    @abstractmethod
    async def process(self, ctx: FrameContext) -> BaseArtifact | None:
        """Process a single frame and return artifact.

        Args:
            ctx: Frame context with image data and metadata

        Returns:
            Artifact to publish, or None to skip publishing.
            Return None for frames with no detections or on errors.
        """
        ...

    def cleanup(self) -> None:
        """Release pipeline resources.

        Called when the pipeline is no longer needed.
        Override in subclasses that hold resources.
        """
        pass

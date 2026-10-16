"""Face detection pipeline."""

import logging
from dataclasses import dataclass

from ...core.artifacts import FaceDetectionArtifact, FaceInfo
from ..model_pool import ModelPool
from .base import FrameContext, VisionPipeline

logger = logging.getLogger(__name__)


@dataclass
class FaceDetectionPipeline(VisionPipeline):
    """Pipeline that detects faces in video frames.

    Uses online-face-detection library with RetinaFace model
    to detect faces and their landmarks.
    """

    model_pool: ModelPool

    @property
    def name(self) -> str:
        return "face_detection"

    @property
    def provider(self) -> str:
        if self.model_pool.is_service_mode:
            return self.model_pool.config.face_service_url or "face-service"
        return self.model_pool.config.face_detector_model

    async def process(self, ctx: FrameContext) -> FaceDetectionArtifact | None:
        """Detect faces in the frame.

        Args:
            ctx: Frame context with BGR image

        Returns:
            FaceDetectionArtifact with detected faces, or None if no faces found
        """
        try:
            face_detector = self.model_pool.get_face_detector()

            # Handle async FaceStreamManager (multi-endpoint service mode)
            if hasattr(face_detector, "detect"):
                result = await face_detector.detect(ctx.frame, ctx.frame_index)
            else:
                # Sync FaceClient or embedded detector
                result = face_detector(ctx.frame)

            # Check if any faces detected
            if len(result.boxes) == 0:
                logger.debug(
                    "No faces detected in frame %d for %s",
                    ctx.frame_index,
                    ctx.participant_id,
                )
                return None

            # Build face info list
            faces: list[FaceInfo] = []
            for i, (box, score) in enumerate(zip(result.boxes, result.scores)):
                landmarks = None
                if result.landmarks is not None and i < len(result.landmarks):
                    landmarks = result.landmarks[i].tolist()

                faces.append(
                    FaceInfo(
                        box=box.tolist(),  # [x1, y1, x2, y2]
                        confidence=float(score),
                        landmarks=landmarks,
                    )
                )

            logger.debug(
                "Detected %d face(s) in frame %d for %s",
                len(faces),
                ctx.frame_index,
                ctx.participant_id,
            )

            return FaceDetectionArtifact.create(
                participant_id=ctx.participant_id,
                participant_identity=ctx.participant_identity,
                track_id=ctx.track_id,
                room_name=ctx.room_name,
                frame_timestamp_utc=ctx.timestamp_utc,
                frame_index=ctx.frame_index,
                faces=faces,
                provider=self.provider,
                session_id=ctx.session_id,
            )

        except Exception:
            logger.exception(
                "Error in face detection for frame %d, participant %s",
                ctx.frame_index,
                ctx.participant_id,
            )
            return None

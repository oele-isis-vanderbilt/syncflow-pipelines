"""Emotion detection pipeline (standalone, requires face crops)."""

import logging
from dataclasses import dataclass

from ...core.artifacts import EmotionArtifact, EmotionInfo
from ..model_pool import ModelPool
from .base import FrameContext, VisionPipeline

logger = logging.getLogger(__name__)


@dataclass
class EmotionDetectionPipeline(VisionPipeline):
    """Pipeline that detects emotions from the full frame.

    This pipeline runs face detection first, then emotion classification
    on detected faces. It's a simplified version that treats the whole
    frame as input.

    For better results, use FaceEmotionPipeline which chains face
    detection and emotion recognition properly.
    """

    model_pool: ModelPool

    @property
    def name(self) -> str:
        return "emotion_detection"

    @property
    def provider(self) -> str:
        if self.model_pool.is_service_mode:
            return self.model_pool.config.emotion_service_url or "emotion-service"
        return self.model_pool.config.emotion_model

    async def process(self, ctx: FrameContext) -> EmotionArtifact | None:
        """Detect emotions in the frame.

        This pipeline first detects faces, then classifies emotions
        for each detected face.

        Args:
            ctx: Frame context with BGR image

        Returns:
            EmotionArtifact with emotion results, or None if no faces/emotions found
        """
        try:
            # First, detect faces
            face_detector = self.model_pool.get_face_detector()

            # Handle async FaceStreamManager (multi-endpoint service mode)
            if hasattr(face_detector, "detect"):
                face_result = await face_detector.detect(ctx.frame, ctx.frame_index)
            else:
                # Sync FaceClient or embedded detector
                face_result = face_detector(ctx.frame)

            if len(face_result.boxes) == 0:
                logger.debug(
                    "No faces for emotion detection in frame %d for %s",
                    ctx.frame_index,
                    ctx.participant_id,
                )
                return None

            # Get emotion recognizer
            emotion_recognizer = self.model_pool.get_emotion_recognizer()

            # Handle async EmotionStreamManager (multi-endpoint service mode)
            if hasattr(emotion_recognizer, "detect_boxes"):
                emotion_result = await emotion_recognizer.detect_boxes(
                    ctx.frame, face_result.boxes, ctx.frame_index
                )
            else:
                # Sync EmotionClient or embedded recognizer
                emotion_result = emotion_recognizer.predict_on_boxes(
                    ctx.frame, face_result.boxes
                )

            # Build emotion info list
            emotions: list[EmotionInfo] = []
            for emo in emotion_result.emotions:
                # Build probability dict (handle different result structures)
                probs = {}
                if (
                    hasattr(emo, "probs")
                    and hasattr(emotion_result, "classes")
                    and emotion_result.classes
                ):
                    # Embedded recognizer returns probs array + classes list
                    for cls, prob in zip(emotion_result.classes, emo.probs):
                        probs[cls] = float(prob)
                elif hasattr(emo, "score"):
                    # Service mode returns score (top prediction only)
                    probs = {emo.label: float(emo.score)}

                # Get confidence score
                if hasattr(emo, "score"):
                    # Service returns "score" field
                    confidence = float(emo.score)
                elif hasattr(emo, "probs") and hasattr(emo, "label_index"):
                    # Embedded returns probs array
                    confidence = float(emo.probs[emo.label_index])
                else:
                    confidence = 0.0

                emotions.append(
                    EmotionInfo(
                        label=emo.label,
                        label_index=getattr(emo, "label_index", 0),
                        confidence=confidence,
                        probabilities=probs,
                        valence=getattr(emo, "valence", None),
                        arousal=getattr(emo, "arousal", None),
                    )
                )

            if not emotions:
                return None

            logger.debug(
                "Detected emotions for %d face(s) in frame %d for %s",
                len(emotions),
                ctx.frame_index,
                ctx.participant_id,
            )

            # Get emotion classes from result
            emotion_classes = None
            if hasattr(emotion_result, "classes") and emotion_result.classes:
                emotion_classes = list(emotion_result.classes)

            return EmotionArtifact.create(
                participant_id=ctx.participant_id,
                participant_identity=ctx.participant_identity,
                track_id=ctx.track_id,
                room_name=ctx.room_name,
                frame_timestamp_utc=ctx.timestamp_utc,
                frame_index=ctx.frame_index,
                emotions=emotions,
                provider=self.provider,
                emotion_classes=emotion_classes,
                session_id=ctx.session_id,
            )

        except Exception:
            logger.exception(
                "Error in emotion detection for frame %d, participant %s",
                ctx.frame_index,
                ctx.participant_id,
            )
            return None

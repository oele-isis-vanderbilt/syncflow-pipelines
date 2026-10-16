"""Chained face detection + emotion recognition pipeline."""

import logging
from dataclasses import dataclass

from ...core.artifacts import (
    FaceEmotionArtifact,
    FaceEmotionInfo,
    FaceInfo,
    EmotionInfo,
)
from ..model_pool import ModelPool
from .base import FrameContext, VisionPipeline

logger = logging.getLogger(__name__)


@dataclass
class FaceEmotionPipeline(VisionPipeline):
    """Pipeline that detects faces then classifies emotions for each face.

    This is the recommended pipeline for combined face + emotion detection.
    It chains:
    1. Face detection (RetinaFace) to find face bounding boxes
    2. Emotion recognition (HSEmotion) on each detected face

    The result includes both face locations and per-face emotion classifications.
    """

    model_pool: ModelPool

    @property
    def name(self) -> str:
        return "face_emotion"

    @property
    def provider(self) -> str:
        return self.model_pool.get_provider_string()

    async def process(self, ctx: FrameContext) -> FaceEmotionArtifact | None:
        """Detect faces and classify emotions for each.

        Args:
            ctx: Frame context with BGR image

        Returns:
            FaceEmotionArtifact with face boxes and emotions, or None if no faces
        """
        try:
            # Step 1: Face detection
            face_detector = self.model_pool.get_face_detector()

            # Handle async FaceStreamManager (multi-endpoint service mode)
            if hasattr(face_detector, "detect"):
                face_result = await face_detector.detect(ctx.frame, ctx.frame_index)
            else:
                # Sync FaceClient or embedded detector
                face_result = face_detector(ctx.frame)

            if len(face_result.boxes) == 0:
                logger.debug(
                    "No faces detected in frame %d for %s",
                    ctx.frame_index,
                    ctx.participant_id,
                )
                return None

            # Step 2: Emotion classification on face boxes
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

            # Build combined detections
            detections: list[FaceEmotionInfo] = []

            for i, (box, score) in enumerate(
                zip(face_result.boxes, face_result.scores)
            ):
                # Build face info
                landmarks = None
                if face_result.landmarks is not None and i < len(face_result.landmarks):
                    landmarks = face_result.landmarks[i].tolist()

                face_info = FaceInfo(
                    box=box.tolist(),  # [x1, y1, x2, y2]
                    confidence=float(score),
                    landmarks=landmarks,
                )

                # Build emotion info (if available for this face)
                emotion_info = None
                if i < len(emotion_result.emotions):
                    emo = emotion_result.emotions[i]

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

                    emotion_info = EmotionInfo(
                        label=emo.label,
                        label_index=getattr(emo, "label_index", 0),
                        confidence=confidence,
                        probabilities=probs,
                        valence=getattr(emo, "valence", None),
                        arousal=getattr(emo, "arousal", None),
                    )

                detections.append(
                    FaceEmotionInfo(
                        face=face_info,
                        emotion=emotion_info,
                    )
                )

            if not detections:
                return None

            # Log summary
            emotions_detected = sum(1 for d in detections if d.emotion is not None)
            logger.debug(
                "Detected %d face(s), %d emotion(s) in frame %d for %s",
                len(detections),
                emotions_detected,
                ctx.frame_index,
                ctx.participant_id,
            )

            # Get emotion classes from result
            emotion_classes = None
            if hasattr(emotion_result, "classes") and emotion_result.classes:
                emotion_classes = list(emotion_result.classes)

            return FaceEmotionArtifact.create(
                participant_id=ctx.participant_id,
                participant_identity=ctx.participant_identity,
                track_id=ctx.track_id,
                room_name=ctx.room_name,
                frame_timestamp_utc=ctx.timestamp_utc,
                frame_index=ctx.frame_index,
                detections=detections,
                provider=self.provider,
                emotion_classes=emotion_classes,
                session_id=ctx.session_id,
            )

        except Exception:
            logger.exception(
                "Error in face+emotion pipeline for frame %d, participant %s",
                ctx.frame_index,
                ctx.participant_id,
            )
            return None

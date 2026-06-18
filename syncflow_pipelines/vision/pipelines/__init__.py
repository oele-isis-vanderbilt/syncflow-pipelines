"""Vision pipeline implementations."""

from .base import VisionPipeline, FrameContext
from .face_detection import FaceDetectionPipeline
from .emotion_detection import EmotionDetectionPipeline
from .face_emotion import FaceEmotionPipeline


def create_pipeline(pipeline_type: str, model_pool) -> VisionPipeline:
    """Factory function to create vision pipelines.

    Args:
        pipeline_type: Type of pipeline ("face", "emotion", "face_emotion")
        model_pool: ModelPool instance for model access

    Returns:
        Configured VisionPipeline instance
    """
    pipelines = {
        "face": FaceDetectionPipeline,
        "emotion": EmotionDetectionPipeline,
        "face_emotion": FaceEmotionPipeline,
    }

    if pipeline_type not in pipelines:
        raise ValueError(
            f"Unknown pipeline type: {pipeline_type}. "
            f"Available: {list(pipelines.keys())}"
        )

    return pipelines[pipeline_type](model_pool=model_pool)


__all__ = [
    "VisionPipeline",
    "FrameContext",
    "FaceDetectionPipeline",
    "EmotionDetectionPipeline",
    "FaceEmotionPipeline",
    "create_pipeline",
]

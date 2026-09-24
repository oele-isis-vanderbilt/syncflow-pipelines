"""Lazy-loading model pool for vision inference."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..config import AppConfig

if TYPE_CHECKING:
    from .emotion_stream_manager import EmotionStreamManager
    from .face_stream_manager import FaceStreamManager
    from .vision_model_pool import VisionModelPool

logger = logging.getLogger(__name__)


@dataclass
class ModelPool:
    """Manages face and emotion detection models.

    Models are loaded lazily on first use to:
    - Reduce startup time
    - Allow optional dependency checking at runtime
    - Share models across multiple video tracks

    The pool supports both embedded mode (local models) and service mode
    (remote API clients).

    Usage:
        pool = ModelPool(config)
        face_detector = pool.get_face_detector()
        emotion_recognizer = pool.get_emotion_recognizer()
    """

    config: AppConfig
    _face_detector: Any = field(default=None, init=False)
    _emotion_recognizer: Any = field(default=None, init=False)
    _face_client: Any = field(default=None, init=False)
    _emotion_client: Any = field(default=None, init=False)
    _face_detector_pool: VisionModelPool | None = field(default=None, init=False)
    _emotion_recognizer_pool: VisionModelPool | None = field(default=None, init=False)
    _face_stream_manager: FaceStreamManager | None = field(default=None, init=False)
    _emotion_stream_manager: EmotionStreamManager | None = field(
        default=None, init=False
    )

    def _check_vision_deps(self) -> None:
        """Check if vision dependencies are installed."""
        try:
            import online_face  # noqa: F401
            import online_emotion  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "Vision dependencies not installed. "
                "Run: pip install syncflow-pipelines[vision]"
            ) from e

    def get_face_detector(self):
        """Get or create face detector instance.

        Returns embedded FaceDetector or FaceClient depending on config.vision_mode.
        When pool_size > 1, uses round-robin selection from multiple instances.
        """
        if self.config.vision_mode == "service" and self.config.get_face_service_urls():
            return self._get_face_client()

        # Use pool for load balancing when pool_size > 1
        if self.config.face_detector_pool_size > 1:
            return self._get_face_detector_from_pool()

        return self._get_embedded_face_detector()

    def _get_embedded_face_detector(self):
        """Get or create embedded face detector."""
        if self._face_detector is None:
            self._check_vision_deps()

            from online_face import FaceDetector

            logger.info(
                "Initializing FaceDetector: model=%s, weights=%s, device=%s, runtime=%s",
                self.config.face_detector_model,
                self.config.face_detector_weights,
                self.config.face_detector_device,
                self.config.face_detector_runtime,
            )

            self._face_detector = FaceDetector(
                self.config.face_detector_model,
                weights=self.config.face_detector_weights,
                device=self.config.face_detector_device,
                runtime=self.config.face_detector_runtime,
                conf=self.config.face_detector_conf,
                nms=self.config.face_detector_nms,
            )

            logger.info("FaceDetector initialized successfully")

        return self._face_detector

    def _get_face_detector_from_pool(self):
        """Get face detector from round-robin pool."""
        if self._face_detector_pool is None:
            from .vision_model_pool import VisionModelPool

            self._face_detector_pool = VisionModelPool(
                pool_size=self.config.face_detector_pool_size,
                devices=self.config.get_face_detector_devices(),
                config=self.config,
                model_type="face_detector",
            )

        return self._face_detector_pool.get()

    def _get_face_client(self):
        """Get or create remote face detection client/stream.

        Uses FaceStreamManager for multi-endpoint load balancing when
        FACE_SERVICE_URLS has multiple URLs. Falls back to simple FaceClient
        for single endpoint.
        """
        # Use FaceStream for multi-endpoint load balancing
        face_urls = self.config.get_face_service_urls()
        if len(face_urls) > 1:
            return self._get_face_stream_manager()

        # Fall back to simple FaceClient for single endpoint
        if self._face_client is None:
            # Import only the client module (no CUDA/model loading)
            from online_face.client import FaceClient

            logger.info(
                "Initializing FaceClient: url=%s",
                self.config.face_service_url,
            )

            self._face_client = FaceClient(
                self.config.face_service_url,
                encode="jpeg",
                quality=90,
                timeout=30,
            )

            logger.info("FaceClient initialized successfully")

        return self._face_client

    def _get_face_stream_manager(self) -> "FaceStreamManager":
        """Get FaceStreamManager for async multi-endpoint detection."""
        if self._face_stream_manager is None:
            from .face_stream_manager import FaceStreamManager

            logger.info(
                "Initializing FaceStreamManager: urls=%s",
                self.config.get_face_service_urls(),
            )
            self._face_stream_manager = FaceStreamManager(config=self.config)

        return self._face_stream_manager

    def get_emotion_recognizer(self):
        """Get or create emotion recognizer instance.

        Returns embedded EmotionRecognizer or EmotionClient depending on config.vision_mode.
        When pool_size > 1, uses round-robin selection from multiple instances.
        """
        if (
            self.config.vision_mode == "service"
            and self.config.get_emotion_service_urls()
        ):
            return self._get_emotion_client()

        # Use pool for load balancing when pool_size > 1
        if self.config.emotion_pool_size > 1:
            return self._get_emotion_recognizer_from_pool()

        return self._get_embedded_emotion_recognizer()

    def _get_embedded_emotion_recognizer(self):
        """Get or create embedded emotion recognizer."""
        if self._emotion_recognizer is None:
            self._check_vision_deps()

            from online_emotion import EmotionRecognizer

            logger.info(
                "Initializing EmotionRecognizer: model=%s, weights=%s, device=%s, runtime=%s",
                self.config.emotion_model,
                self.config.emotion_weights,
                self.config.emotion_device,
                self.config.emotion_runtime,
            )

            self._emotion_recognizer = EmotionRecognizer(
                self.config.emotion_model,
                weights=self.config.emotion_weights,
                device=self.config.emotion_device,
                runtime=self.config.emotion_runtime,
                batch_max=self.config.emotion_batch_max,
            )

            logger.info("EmotionRecognizer initialized successfully")

        return self._emotion_recognizer

    def _get_emotion_recognizer_from_pool(self):
        """Get emotion recognizer from round-robin pool."""
        if self._emotion_recognizer_pool is None:
            from .vision_model_pool import VisionModelPool

            self._emotion_recognizer_pool = VisionModelPool(
                pool_size=self.config.emotion_pool_size,
                devices=self.config.get_emotion_devices(),
                config=self.config,
                model_type="emotion_recognizer",
            )

        return self._emotion_recognizer_pool.get()

    def _get_emotion_client(self):
        """Get or create remote emotion detection client/stream.

        Uses EmotionStreamManager for multi-endpoint load balancing when
        EMOTION_SERVICE_URLS has multiple URLs. Falls back to simple EmotionClient
        for single endpoint.
        """
        # Use EmotionStream for multi-endpoint load balancing
        emotion_urls = self.config.get_emotion_service_urls()
        if len(emotion_urls) > 1:
            return self._get_emotion_stream_manager()

        # Fall back to simple EmotionClient for single endpoint
        if self._emotion_client is None:
            # Import only the client module (no CUDA/model loading)
            from online_emotion.client import EmotionClient

            logger.info(
                "Initializing EmotionClient: url=%s",
                self.config.emotion_service_url,
            )

            self._emotion_client = EmotionClient(
                self.config.emotion_service_url,
                encode="jpeg",
                quality=90,
                timeout=30,
            )

            logger.info("EmotionClient initialized successfully")

        return self._emotion_client

    def _get_emotion_stream_manager(self) -> "EmotionStreamManager":
        """Get EmotionStreamManager for async multi-endpoint detection."""
        if self._emotion_stream_manager is None:
            from .emotion_stream_manager import EmotionStreamManager

            logger.info(
                "Initializing EmotionStreamManager: urls=%s",
                self.config.get_emotion_service_urls(),
            )
            self._emotion_stream_manager = EmotionStreamManager(config=self.config)

        return self._emotion_stream_manager

    async def start_async_services(self) -> None:
        """Start async services like FaceStream and EmotionStream.

        Should be called during agent startup before processing frames.
        """
        if self._face_stream_manager is not None:
            await self._face_stream_manager.start()
        if self._emotion_stream_manager is not None:
            await self._emotion_stream_manager.start()

    async def stop_async_services(self) -> None:
        """Stop async services.

        Should be called during agent shutdown.
        """
        if self._face_stream_manager is not None:
            await self._face_stream_manager.stop()
        if self._emotion_stream_manager is not None:
            await self._emotion_stream_manager.stop()

    def cleanup(self) -> None:
        """Release model resources (sync cleanup only).

        For async services like FaceStream, call stop_async_services() instead.
        """
        logger.info("Cleaning up ModelPool resources")

        # Clean up pools if they exist
        if self._face_detector_pool is not None:
            self._face_detector_pool.cleanup()
            self._face_detector_pool = None

        if self._emotion_recognizer_pool is not None:
            self._emotion_recognizer_pool.cleanup()
            self._emotion_recognizer_pool = None

        # Clean up single instances
        self._face_detector = None
        self._emotion_recognizer = None
        self._face_client = None
        self._emotion_client = None
        # Note: _face_stream_manager and _emotion_stream_manager cleanup
        # is handled by stop_async_services()

    @property
    def is_service_mode(self) -> bool:
        """Check if running in service mode."""
        return self.config.vision_mode == "service"

    def get_provider_string(self) -> str:
        """Get provider string for artifacts based on current configuration."""
        if self.is_service_mode:
            face_provider = self.config.face_service_url or "unknown"
            emotion_provider = self.config.emotion_service_url or "unknown"
            return f"{face_provider}+{emotion_provider}"
        return f"{self.config.face_detector_model}+{self.config.emotion_model}"

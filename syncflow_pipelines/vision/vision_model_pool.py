"""Round-robin model pool for vision inference across multiple devices."""

import logging
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from ..config import AppConfig

logger = logging.getLogger(__name__)


@dataclass
class ModelInstance:
    """Tracks a model instance on a specific device."""

    device: str
    model: Any
    usage_count: int = 0


@dataclass
class VisionModelPool:
    """Manages multiple model instances with round-robin selection.

    This class provides:
    - Criss-cross distribution of model instances across devices
    - Round-robin model selection for load balancing
    - Lazy loading of models on first use
    - Thread-safe operations for concurrent inference
    - Usage tracking for monitoring

    Example with pool_size=4 and devices=[cuda:0, cuda:1]:
        Instance 0 → cuda:0
        Instance 1 → cuda:1
        Instance 2 → cuda:0
        Instance 3 → cuda:1

    Usage:
        pool = VisionModelPool(
            pool_size=4,
            devices=["cuda:0", "cuda:1"],
            config=config,
            model_type="face_detector",
        )
        detector = pool.get()  # Returns model from next instance in rotation
    """

    pool_size: int
    devices: list[str]
    config: AppConfig
    model_type: str  # "face_detector" or "emotion_recognizer"

    # Internal state
    _instances: list[ModelInstance] = field(default_factory=list, init=False)
    _current_index: int = field(default=0, init=False)
    _lock: Lock = field(default_factory=Lock, init=False)
    _initialized: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        """Log pool initialization."""
        # Build device distribution for logging
        device_distribution = self._get_device_distribution()
        logger.info(
            "VisionModelPool created for %s: pool_size=%d, devices=%s, distribution=%s",
            self.model_type,
            self.pool_size,
            self.devices,
            device_distribution,
        )

    def _get_device_distribution(self) -> dict[str, int]:
        """Calculate how many instances will be on each device."""
        distribution: dict[str, int] = {}
        for i in range(self.pool_size):
            device = self.devices[i % len(self.devices)]
            distribution[device] = distribution.get(device, 0) + 1
        return distribution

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

    def _create_face_detector(self, device: str, instance_id: int) -> Any:
        """Create a FaceDetector instance on the specified device."""
        from online_face import FaceDetector

        logger.info(
            "Initializing FaceDetector[%d] on device=%s: model=%s, weights=%s, runtime=%s",
            instance_id,
            device,
            self.config.face_detector_model,
            self.config.face_detector_weights,
            self.config.face_detector_runtime,
        )

        detector = FaceDetector(
            self.config.face_detector_model,
            weights=self.config.face_detector_weights,
            device=device,
            runtime=self.config.face_detector_runtime,
            conf=self.config.face_detector_conf,
            nms=self.config.face_detector_nms,
        )

        logger.info(
            "FaceDetector[%d] initialized successfully on %s", instance_id, device
        )
        return detector

    def _create_emotion_recognizer(self, device: str, instance_id: int) -> Any:
        """Create an EmotionRecognizer instance on the specified device."""
        from online_emotion import EmotionRecognizer

        logger.info(
            "Initializing EmotionRecognizer[%d] on device=%s: model=%s, weights=%s, runtime=%s",
            instance_id,
            device,
            self.config.emotion_model,
            self.config.emotion_weights,
            self.config.emotion_runtime,
        )

        recognizer = EmotionRecognizer(
            self.config.emotion_model,
            weights=self.config.emotion_weights,
            device=device,
            runtime=self.config.emotion_runtime,
            batch_max=self.config.emotion_batch_max,
        )

        logger.info(
            "EmotionRecognizer[%d] initialized successfully on %s", instance_id, device
        )
        return recognizer

    def _initialize_models(self) -> None:
        """Lazily initialize all model instances with criss-cross device distribution."""
        if self._initialized:
            return

        self._check_vision_deps()

        for i in range(self.pool_size):
            # Criss-cross distribution: assign device using modulo
            device = self.devices[i % len(self.devices)]

            if self.model_type == "face_detector":
                model = self._create_face_detector(device, i)
            elif self.model_type == "emotion_recognizer":
                model = self._create_emotion_recognizer(device, i)
            else:
                raise ValueError(f"Unknown model_type: {self.model_type}")

            self._instances.append(ModelInstance(device=device, model=model))

        self._initialized = True
        logger.info(
            "VisionModelPool initialized %d %s instance(s) across %d device(s)",
            len(self._instances),
            self.model_type,
            len(self.devices),
        )

    def get(self) -> Any:
        """Get next model instance using round-robin selection.

        Returns:
            Model instance from the next slot in rotation.
        """
        with self._lock:
            # Lazy initialization on first access
            if not self._initialized:
                self._initialize_models()

            instance = self._instances[self._current_index]
            instance.usage_count += 1

            # Advance to next instance
            self._current_index = (self._current_index + 1) % len(self._instances)

            logger.debug(
                "Selected %s[%d] on %s (usage count: %d)",
                self.model_type,
                (self._current_index - 1) % len(self._instances),
                instance.device,
                instance.usage_count,
            )

            return instance.model

    def get_stats(self) -> list[dict[str, Any]]:
        """Get usage statistics for all model instances."""
        return [
            {
                "instance_id": i,
                "device": inst.device,
                "model_type": self.model_type,
                "usage_count": inst.usage_count,
            }
            for i, inst in enumerate(self._instances)
        ]

    def get_pool_size(self) -> int:
        """Return the number of model instances in the pool."""
        return self.pool_size

    def get_device_count(self) -> int:
        """Return the number of unique devices in the pool."""
        return len(self.devices)

    def is_multi_instance(self) -> bool:
        """Check if pool has multiple instances for load balancing."""
        return self.pool_size > 1

    def cleanup(self) -> None:
        """Release all model resources."""
        logger.info("Cleaning up VisionModelPool for %s", self.model_type)
        with self._lock:
            # Log final stats before cleanup
            if self._instances:
                stats = self.get_stats()
                total_usage = sum(s["usage_count"] for s in stats)
                distribution = {}
                for s in stats:
                    key = f"{s['device']}[{s['instance_id']}]"
                    distribution[key] = s["usage_count"]
                logger.info(
                    "VisionModelPool %s final stats: total_usage=%d, distribution=%s",
                    self.model_type,
                    total_usage,
                    distribution,
                )

            self._instances.clear()
            self._initialized = False
            self._current_index = 0

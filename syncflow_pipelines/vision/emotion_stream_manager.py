"""Async EmotionStream manager for multi-endpoint emotion detection."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ..config import AppConfig

logger = logging.getLogger(__name__)


@dataclass
class EmotionStreamManager:
    """Manages EmotionStream lifecycle and provides async detection interface.

    Wraps the online-emotion-detection EmotionStream to provide:
    - Multi-endpoint load balancing
    - Auto-scaling based on latency/throughput targets
    - Result correlation via frame_id metadata
    - Efficient crop-based submission (only face crops sent, not full frames)

    Usage:
        manager = EmotionStreamManager(config=config)
        await manager.start()
        result = await manager.detect_crops(crops, frame_id=42)
        await manager.stop()
    """

    config: AppConfig
    _stream: Any = field(default=None, init=False)
    _results_task: asyncio.Task | None = field(default=None, init=False)
    _pending_results: dict[int, asyncio.Future] = field(default_factory=dict, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _started: bool = field(default=False, init=False)

    async def start(self) -> None:
        """Initialize and start the EmotionStream.

        Starts the background task that collects results and resolves futures.
        """
        if self._started:
            logger.warning("EmotionStreamManager already started")
            return

        try:
            from online_emotion import EmotionStream
        except ImportError as e:
            raise ImportError(
                "EmotionStream not available. Update online-emotion-detection: "
                "pip install -U online-emotion-detection"
            ) from e

        endpoints = self.config.get_emotion_service_urls()
        if not endpoints:
            raise ValueError("No emotion service URLs configured for EmotionStream")

        logger.info(
            "Starting EmotionStream: endpoints=%s, target_fps=%.1f, target_latency_ms=%d, max_inflight=%d",
            endpoints,
            self.config.emotion_stream_target_fps,
            self.config.emotion_stream_target_latency_ms,
            self.config.emotion_stream_max_inflight,
        )

        self._stream = EmotionStream(
            urls=endpoints,
            target_fps=self.config.emotion_stream_target_fps,
            target_latency_ms=self.config.emotion_stream_target_latency_ms,
            max_inflight=self.config.emotion_stream_max_inflight,
        )
        await self._stream.__aenter__()
        self._results_task = asyncio.create_task(self._collect_results())
        self._started = True

        logger.info("EmotionStream started successfully")

    async def _collect_results(self) -> None:
        """Background task collecting results and resolving futures."""
        try:
            async for result, meta in self._stream.results():
                frame_id = meta.get("frame_id")
                if frame_id is None:
                    logger.warning("Received emotion result without frame_id in meta")
                    continue

                async with self._lock:
                    if frame_id in self._pending_results:
                        self._pending_results[frame_id].set_result(result)
                        del self._pending_results[frame_id]
                    else:
                        logger.warning(
                            "Received emotion result for unknown frame_id=%d", frame_id
                        )
        except asyncio.CancelledError:
            logger.debug("EmotionStream result collector cancelled")
        except Exception:
            logger.exception("Error in EmotionStream result collector")

    async def detect_crops(
        self, crops: list[np.ndarray], frame_id: int
    ) -> Any:
        """Submit face crops and wait for emotion results.

        Args:
            crops: List of BGR uint8 face crop images
            frame_id: Unique identifier for correlating result

        Returns:
            EmotionFrameResult with emotions for each crop
        """
        # Auto-start on first use (handles lazy initialization)
        if not self._started:
            await self.start()

        if not crops:
            # Return empty result for no crops
            return self._create_empty_result()

        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()

        async with self._lock:
            self._pending_results[frame_id] = future

        await self._stream.push_crops(crops, meta={"frame_id": frame_id})
        return await future

    async def detect_boxes(
        self, frame: np.ndarray, boxes: np.ndarray, frame_id: int
    ) -> Any:
        """Submit frame with face boxes and wait for emotion results.

        Extracts crops locally and sends them to the service.

        Args:
            frame: BGR uint8 image (H, W, 3)
            boxes: Face bounding boxes (N, 4) in [x1, y1, x2, y2] format
            frame_id: Unique identifier for correlating result

        Returns:
            EmotionFrameResult with emotions for each face
        """
        # Auto-start on first use (handles lazy initialization)
        if not self._started:
            await self.start()

        if len(boxes) == 0:
            return self._create_empty_result()

        # Extract crops from frame using boxes
        crops = self._extract_crops(frame, boxes)

        return await self.detect_crops(crops, frame_id)

    def _extract_crops(
        self, frame: np.ndarray, boxes: np.ndarray
    ) -> list[np.ndarray]:
        """Extract face crops from frame using bounding boxes.

        Args:
            frame: BGR uint8 image (H, W, 3)
            boxes: Face bounding boxes (N, 4) in [x1, y1, x2, y2] format

        Returns:
            List of cropped face images
        """
        h, w = frame.shape[:2]
        crops = []

        for box in boxes:
            x1, y1, x2, y2 = box.astype(int)
            # Clamp to frame boundaries
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            if x2 > x1 and y2 > y1:
                crop = frame[y1:y2, x1:x2].copy()
                crops.append(crop)

        return crops

    def _create_empty_result(self) -> Any:
        """Create an empty emotion result for when there are no crops."""
        # Return a minimal object that has an empty emotions list
        # This matches the expected interface
        class EmptyResult:
            emotions: list = []
            classes: list = []

        return EmptyResult()

    async def stop(self) -> None:
        """Clean up stream and background task."""
        if not self._started:
            return

        logger.info("Stopping EmotionStream...")

        # Cancel result collector
        if self._results_task is not None:
            self._results_task.cancel()
            try:
                await self._results_task
            except asyncio.CancelledError:
                pass
            self._results_task = None

        # Close stream
        if self._stream is not None:
            try:
                await self._stream.aclose()
            except Exception:
                logger.exception("Error closing EmotionStream")
            self._stream = None

        # Clear pending results
        async with self._lock:
            for future in self._pending_results.values():
                if not future.done():
                    future.cancel()
            self._pending_results.clear()

        self._started = False
        logger.info("EmotionStream stopped")

    @property
    def is_started(self) -> bool:
        """Check if the stream is running."""
        return self._started

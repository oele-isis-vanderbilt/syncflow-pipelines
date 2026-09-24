"""Async FaceStream manager for multi-endpoint face detection."""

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
class FaceStreamManager:
    """Manages FaceStream lifecycle and provides async detection interface.

    Wraps the online-face-detection FaceStream to provide:
    - Multi-endpoint load balancing
    - Auto-scaling based on latency/throughput targets
    - Result correlation via frame_id metadata

    Usage:
        manager = FaceStreamManager(config=config)
        await manager.start()
        result = await manager.detect(frame, frame_id=42)
        await manager.stop()
    """

    config: AppConfig
    _stream: Any = field(default=None, init=False)
    _results_task: asyncio.Task | None = field(default=None, init=False)
    _pending_results: dict[int, asyncio.Future] = field(
        default_factory=dict, init=False
    )
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _started: bool = field(default=False, init=False)

    async def start(self) -> None:
        """Initialize and start the FaceStream.

        Starts the background task that collects results and resolves futures.
        """
        if self._started:
            logger.warning("FaceStreamManager already started")
            return

        try:
            from online_face import FaceStream
        except ImportError as e:
            raise ImportError(
                "FaceStream not available. Update online-face-detection: "
                "pip install -U online-face-detection"
            ) from e

        endpoints = self.config.get_face_service_urls()
        if not endpoints:
            raise ValueError("No face service URLs configured for FaceStream")

        logger.info(
            "Starting FaceStream: endpoints=%s, target_fps=%.1f, target_latency_ms=%d, max_inflight=%d",
            endpoints,
            self.config.face_stream_target_fps,
            self.config.face_stream_target_latency_ms,
            self.config.face_stream_max_inflight,
        )

        self._stream = FaceStream(
            urls=endpoints,
            target_fps=self.config.face_stream_target_fps,
            target_latency_ms=self.config.face_stream_target_latency_ms,
            max_inflight=self.config.face_stream_max_inflight,
        )
        await self._stream.__aenter__()
        self._results_task = asyncio.create_task(self._collect_results())
        self._started = True

        logger.info("FaceStream started successfully")

    async def _collect_results(self) -> None:
        """Background task collecting results and resolving futures."""
        try:
            async for result, meta in self._stream.results():
                frame_id = meta.get("frame_id")
                if frame_id is None:
                    logger.warning("Received result without frame_id in meta")
                    continue

                async with self._lock:
                    if frame_id in self._pending_results:
                        self._pending_results[frame_id].set_result(result)
                        del self._pending_results[frame_id]
                    else:
                        logger.warning(
                            "Received result for unknown frame_id=%d", frame_id
                        )
        except asyncio.CancelledError:
            logger.debug("FaceStream result collector cancelled")
        except Exception:
            logger.exception("Error in FaceStream result collector")

    async def detect(self, frame: np.ndarray, frame_id: int) -> Any:
        """Submit frame and wait for its result.

        Args:
            frame: BGR uint8 image (H, W, 3)
            frame_id: Unique identifier for correlating result

        Returns:
            FaceResult with boxes, scores, landmarks
        """
        # Auto-start on first use (handles lazy initialization)
        if not self._started:
            await self.start()

        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()

        async with self._lock:
            self._pending_results[frame_id] = future

        await self._stream.push(frame, meta={"frame_id": frame_id})
        return await future

    async def stop(self) -> None:
        """Clean up stream and background task."""
        if not self._started:
            return

        logger.info("Stopping FaceStream...")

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
                logger.exception("Error closing FaceStream")
            self._stream = None

        # Clear pending results
        async with self._lock:
            for future in self._pending_results.values():
                if not future.done():
                    future.cancel()
            self._pending_results.clear()

        self._started = False
        logger.info("FaceStream stopped")

    @property
    def is_started(self) -> bool:
        """Check if the stream is running."""
        return self._started

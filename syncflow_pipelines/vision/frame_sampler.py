"""Frame sampling for rate-limited video processing."""

import time
from dataclasses import dataclass, field


@dataclass
class FrameSampler:
    """Controls frame processing rate.

    Ensures we don't process more than target_fps frames per second,
    which is important for:
    - Reducing GPU/CPU load
    - Controlling artifact publishing rate
    - Balancing accuracy vs performance

    Usage:
        sampler = FrameSampler(target_fps=5.0)
        for frame in video_stream:
            if sampler.should_process():
                process(frame)
    """

    target_fps: float = 5.0
    _last_process_time: float = field(default=0.0, init=False)
    _frame_count: int = field(default=0, init=False)
    _processed_count: int = field(default=0, init=False)

    @property
    def min_interval(self) -> float:
        """Minimum seconds between processed frames."""
        return 1.0 / self.target_fps if self.target_fps > 0 else 0.0

    def should_process(self) -> bool:
        """Check if enough time has passed to process next frame.

        Returns:
            True if this frame should be processed, False to skip.
        """
        self._frame_count += 1
        current_time = time.time()

        if current_time - self._last_process_time >= self.min_interval:
            self._last_process_time = current_time
            self._processed_count += 1
            return True

        return False

    @property
    def total_frames(self) -> int:
        """Total frames seen (processed + skipped)."""
        return self._frame_count

    @property
    def processed_frames(self) -> int:
        """Number of frames actually processed."""
        return self._processed_count

    @property
    def drop_rate(self) -> float:
        """Fraction of frames dropped (not processed)."""
        if self._frame_count == 0:
            return 0.0
        return 1.0 - (self._processed_count / self._frame_count)

    @property
    def actual_fps(self) -> float:
        """Calculate actual processing FPS based on processed frames and elapsed time."""
        if self._processed_count < 2 or self._last_process_time == 0:
            return 0.0
        # This is approximate - would need to track first process time for accuracy
        return self._processed_count / max(time.time() - self._last_process_time, 0.001)

    def reset(self) -> None:
        """Reset sampling state."""
        self._last_process_time = 0.0
        self._frame_count = 0
        self._processed_count = 0

    def get_stats(self) -> dict:
        """Get sampling statistics."""
        return {
            "target_fps": self.target_fps,
            "total_frames": self._frame_count,
            "processed_frames": self._processed_count,
            "drop_rate": self.drop_rate,
        }

"""RIVA server pool with round-robin selection and failover."""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from livekit.agents import stt
from livekit.plugins import nvidia

logger = logging.getLogger(__name__)


@dataclass
class ServerHealth:
    """Tracks health status of a RIVA server."""

    server: str
    healthy: bool = True
    last_failure: float | None = None
    failure_count: int = 0
    consecutive_failures: int = 0

    def mark_failed(self) -> None:
        """Mark server as unhealthy after a failure."""
        self.healthy = False
        self.last_failure = time.time()
        self.failure_count += 1
        self.consecutive_failures += 1

    def mark_healthy(self) -> None:
        """Mark server as healthy after successful connection."""
        self.healthy = True
        self.consecutive_failures = 0

    def should_retry(self, cooldown_seconds: float) -> bool:
        """Check if enough time has passed to retry an unhealthy server."""
        if self.healthy:
            return True
        if self.last_failure is None:
            return True
        return (time.time() - self.last_failure) >= cooldown_seconds


@dataclass
class RivaServerPool:
    """Manages a pool of RIVA servers with round-robin selection and failover.

    This class provides:
    - Round-robin server selection across multiple RIVA servers
    - Health tracking with automatic failover
    - Periodic health re-checks for recovered servers
    - Thread-safe operations for concurrent stream creation

    Usage:
        pool = RivaServerPool(
            servers=["server1:50051", "server2:50051"],
            use_ssl=False,
            language_code="en-US",
        )
        stt_stream = await pool.create_stream()  # Returns stream from next healthy server
    """

    servers: list[str]
    use_ssl: bool = False
    language_code: str = "en-US"
    model: str | None = None
    health_check_interval: int = 30  # Seconds before retrying unhealthy server
    max_retries: int = 3  # Max servers to try before giving up

    # Internal state (initialized in __post_init__)
    _health: dict[str, ServerHealth] = field(default_factory=dict, init=False)
    _stt_instances: dict[str, nvidia.STT] = field(default_factory=dict, init=False)
    _current_index: int = field(default=0, init=False)
    _lock: Lock = field(default_factory=Lock, init=False)

    def __post_init__(self) -> None:
        """Initialize health tracking for all servers."""
        for server in self.servers:
            self._health[server] = ServerHealth(server=server)
        logger.info(
            "RIVA server pool initialized with %d server(s): %s",
            len(self.servers),
            ", ".join(self.servers),
        )

    def _get_stt_instance(self, server: str) -> nvidia.STT:
        """Get or create STT instance for a server."""
        if server not in self._stt_instances:
            stt_kwargs: dict[str, Any] = {
                "server": server,
                "use_ssl": self.use_ssl,
                "language_code": self.language_code,
            }
            if self.model:
                stt_kwargs["model"] = self.model
            self._stt_instances[server] = nvidia.STT(**stt_kwargs)
            logger.debug("Created STT instance for server: %s", server)
        return self._stt_instances[server]

    def _get_next_server(self) -> str | None:
        """Get next healthy server using round-robin selection.

        Returns None if no healthy servers are available.
        """
        with self._lock:
            # First pass: try healthy servers
            for i in range(len(self.servers)):
                idx = (self._current_index + i) % len(self.servers)
                server = self.servers[idx]
                health = self._health[server]

                if health.healthy:
                    self._current_index = (idx + 1) % len(self.servers)
                    return server

            # Second pass: try servers that have cooled down
            for i in range(len(self.servers)):
                idx = (self._current_index + i) % len(self.servers)
                server = self.servers[idx]
                health = self._health[server]

                if health.should_retry(self.health_check_interval):
                    self._current_index = (idx + 1) % len(self.servers)
                    logger.info("Retrying previously unhealthy server: %s", server)
                    return server

            return None

    def get_healthy_server_count(self) -> int:
        """Return count of currently healthy servers."""
        return sum(1 for h in self._health.values() if h.healthy)

    def get_server_status(self) -> list[dict[str, Any]]:
        """Get status of all servers for monitoring/logging."""
        return [
            {
                "server": h.server,
                "healthy": h.healthy,
                "failure_count": h.failure_count,
                "consecutive_failures": h.consecutive_failures,
                "last_failure": h.last_failure,
            }
            for h in self._health.values()
        ]

    async def create_stream(self) -> tuple[stt.SpeechStream, str]:
        """Create STT stream using round-robin server selection with failover.

        Attempts to create a stream on the next healthy server. If creation
        fails, marks the server as unhealthy and tries the next server.

        Returns:
            Tuple of (SpeechStream, server_address) from a healthy RIVA server.

        Raises:
            RuntimeError: If no healthy servers are available after max_retries.
        """
        attempts = 0
        last_error: Exception | None = None

        while attempts < self.max_retries:
            server = self._get_next_server()

            if server is None:
                # All servers unhealthy, wait briefly and retry
                logger.warning("All RIVA servers unhealthy, waiting before retry...")
                await asyncio.sleep(1.0)
                attempts += 1
                continue

            try:
                stt_instance = self._get_stt_instance(server)
                stream = stt_instance.stream()

                # Mark server healthy on successful stream creation
                self._health[server].mark_healthy()
                logger.debug("Created STT stream on server: %s", server)
                return stream, server

            except Exception as e:
                last_error = e
                self._health[server].mark_failed()
                logger.warning(
                    "Failed to create stream on %s: %s. Trying next server...",
                    server,
                    str(e),
                )
                attempts += 1

        # All retries exhausted
        status = self.get_server_status()
        raise RuntimeError(
            f"Failed to create STT stream after {self.max_retries} attempts. "
            f"Server status: {status}. Last error: {last_error}"
        )

    def mark_stream_error(self, server: str) -> None:
        """Mark a server as failed due to stream error during transcription.

        Call this when a stream fails mid-transcription to update health status.
        """
        if server in self._health:
            self._health[server].mark_failed()
            logger.warning("Server %s marked unhealthy due to stream error", server)

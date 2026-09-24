"""NVIDIA Riva STT provider with server pool and failover."""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from livekit.agents import stt
from livekit.plugins import nvidia

from ..base import STTProvider, STTConfig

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
class RivaConfig(STTConfig):
    """Configuration for NVIDIA Riva STT."""

    servers: list[str] = field(default_factory=lambda: ["localhost:50051"])
    use_ssl: bool = False
    model: str | None = None
    health_check_interval: int = 30
    max_retries: int = 3


class RivaProvider(STTProvider):
    """NVIDIA Riva STT provider with server pool and failover.

    This provider manages a pool of RIVA servers with:
    - Round-robin server selection across multiple servers
    - Health tracking with automatic failover
    - Periodic health re-checks for recovered servers
    - Thread-safe operations for concurrent stream creation
    """

    def __init__(self, config: RivaConfig):
        self.config = config
        self._health: dict[str, ServerHealth] = {}
        self._stt_instances: dict[str, nvidia.STT] = {}
        self._current_index: int = 0
        self._lock = Lock()

        # Initialize health tracking for all servers
        for server in config.servers:
            self._health[server] = ServerHealth(server=server)

        logger.info(
            "NVIDIA Riva provider initialized with %d server(s): %s",
            len(config.servers),
            ", ".join(config.servers),
        )

    @property
    def name(self) -> str:
        return "nvidia-riva"

    @property
    def provider_string(self) -> str:
        return "nvidia-riva"

    @property
    def supports_speaker_labels(self) -> bool:
        # Riva does not support speaker diarization in streaming mode
        return False

    def _get_stt_instance(self, server: str) -> nvidia.STT:
        """Get or create STT instance for a server."""
        if server not in self._stt_instances:
            stt_kwargs: dict[str, Any] = {
                "server": server,
                "use_ssl": self.config.use_ssl,
                "language_code": self.config.language_code,
            }
            if self.config.model:
                stt_kwargs["model"] = self.config.model

            self._stt_instances[server] = nvidia.STT(**stt_kwargs)
            logger.debug("Created STT instance for server: %s", server)

        return self._stt_instances[server]

    def _get_next_server(self) -> str | None:
        """Get next healthy server using round-robin selection.

        Returns None if no healthy servers are available.
        """
        with self._lock:
            # First pass: try healthy servers
            for i in range(len(self.config.servers)):
                idx = (self._current_index + i) % len(self.config.servers)
                server = self.config.servers[idx]
                health = self._health[server]

                if health.healthy:
                    self._current_index = (idx + 1) % len(self.config.servers)
                    return server

            # Second pass: try servers that have cooled down
            for i in range(len(self.config.servers)):
                idx = (self._current_index + i) % len(self.config.servers)
                server = self.config.servers[idx]
                health = self._health[server]

                if health.should_retry(self.config.health_check_interval):
                    self._current_index = (idx + 1) % len(self.config.servers)
                    logger.info("Retrying previously unhealthy server: %s", server)
                    return server

            return None

    def get_healthy_endpoint_count(self) -> int:
        """Return count of currently healthy servers."""
        return sum(1 for h in self._health.values() if h.healthy)

    def get_endpoint_status(self) -> list[dict]:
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

        while attempts < self.config.max_retries:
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
        status = self.get_endpoint_status()
        raise RuntimeError(
            f"Failed to create STT stream after {self.config.max_retries} attempts. "
            f"Server status: {status}. Last error: {last_error}"
        )

    def mark_stream_error(self, endpoint_info: str) -> None:
        """Mark a server as failed due to stream error during transcription.

        Call this when a stream fails mid-transcription to update health status.
        """
        if endpoint_info in self._health:
            self._health[endpoint_info].mark_failed()
            logger.warning(
                "Server %s marked unhealthy due to stream error", endpoint_info
            )

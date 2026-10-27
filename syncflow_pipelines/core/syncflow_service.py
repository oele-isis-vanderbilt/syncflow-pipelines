"""SyncFlow service for RabbitMQ-based session management.

This module implements the device registration, RabbitMQ message consumption,
and session-based token generation workflow similar to the Rust implementation.
"""

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Callable, Awaitable

import aio_pika
from aio_pika.abc import AbstractIncomingMessage

from syncflow.project_client import ProjectClient
from syncflow.models import (
    RegisterDeviceRequest,
    TokenRequest,
    VideoGrantsWrapper,
    DeviceResponse,
    TokenResponse,
)

from ..config import SyncFlowConfig, AppConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SessionContext:
    """Session and project details passed to the agent factory."""

    session_id: str
    session_name: str  # LiveKit room name
    project_id: str | None = None
    project_name: str | None = None


@dataclass
class SessionMessage:
    """Parsed session notification from RabbitMQ."""

    session_id: str
    session_name: str  # LiveKit room name
    action: str = "start"  # "start" or "stop"

    @classmethod
    def from_json(cls, data: dict) -> "SessionMessage":
        """Create SessionMessage from JSON dict."""
        return cls(
            session_id=data.get("sessionId", data.get("session_id", "")),
            session_name=data.get("sessionName", data.get("session_name", "")),
            action=data.get("action", "start"),
        )


class SyncFlowService:
    """Service that manages device lifecycle and session handling via RabbitMQ.

    This service:
    1. Registers as a device with SyncFlow API on startup
    2. Connects to RabbitMQ and listens for session notifications
    3. For each new session, generates a token and spawns an agent
    4. Cleans up on shutdown (cancels agents, deletes device)
    """

    def __init__(
        self,
        syncflow_config: SyncFlowConfig,
        app_config: AppConfig,
        agent_factory: Callable[[str, str, SessionContext], Awaitable[None]],
        pipeline_type: str = "stt",
    ):
        """Initialize the SyncFlow service.

        Args:
            syncflow_config: SyncFlow API and RabbitMQ configuration
            app_config: Application configuration for agent creation
            agent_factory: Async function to create and run an agent.
                          Called with (token, livekit_url, session_context).
            pipeline_type: Type of pipeline ("stt" or "vision") for queue naming
        """
        self.syncflow_config = syncflow_config
        self.app_config = app_config
        self.agent_factory = agent_factory
        self.pipeline_type = pipeline_type

        self._client: ProjectClient | None = None
        self._device: DeviceResponse | None = None
        self._project_id: str | None = syncflow_config.project_id
        self._project_name: str | None = None
        self._connection: aio_pika.abc.AbstractRobustConnection | None = None
        self._channel: aio_pika.abc.AbstractChannel | None = None
        self._active_sessions: dict[str, asyncio.Task] = {}
        self._shutdown_event = asyncio.Event()
        self._consuming = False

    async def start(self) -> None:
        """Start the SyncFlow service lifecycle.

        This method:
        1. Initializes the SyncFlow client
        2. Registers the device
        3. Connects to RabbitMQ
        4. Starts consuming session messages

        The method runs until shutdown is requested or an error occurs.
        """
        try:
            # 1. Initialize SyncFlow client
            self._client = ProjectClient(
                server_url=self.syncflow_config.server_url,
                project_id=self.syncflow_config.project_id,
                api_key=self.syncflow_config.api_key,
                api_secret=self.syncflow_config.api_secret,
            )

            # Project name is part of the metrics upload path
            await self._load_project_details()

            # 2. Register device
            await self._register_device()

            # 3. Connect to RabbitMQ
            await self._connect_rabbitmq()

            # 4. Start consuming messages
            await self._consume_messages()

        except asyncio.CancelledError:
            logger.info("Service cancelled, shutting down...")
        except Exception:
            logger.exception("Error in SyncFlow service")
            raise
        finally:
            await self._cleanup()

    async def _load_project_details(self) -> None:
        """Fetch the project name and ID (used in the metrics S3 path)."""
        if self._client is None:
            return
        try:
            project = await self._client.get_project_details()
            self._project_id = project.id or self._project_id
            self._project_name = project.name
            logger.info("Project: %s (%s)", self._project_name, self._project_id)
        except Exception:
            logger.warning(
                "Could not fetch project details; metrics path will use a placeholder name",
                exc_info=True,
            )

    async def _register_device(self) -> None:
        """Register this device with SyncFlow API."""
        if self._client is None:
            raise RuntimeError("Client not initialized")

        request = RegisterDeviceRequest(
            name=self.syncflow_config.device_name,
            group=self.syncflow_config.device_group,
            comments=f"SyncFlow Pipeline Agent ({self.pipeline_type}) - {self.syncflow_config.device_name}",
        )

        self._device = await self._client.register_device(request)

        logger.info(
            "Device registered: id=%s, exchange=%s, binding_key=%s",
            self._device.id,
            self._device.session_notification_exchange_name,
            self._device.session_notification_binding_key,
        )

    async def _connect_rabbitmq(self) -> None:
        """Connect to RabbitMQ and bind to session notifications."""
        if self._device is None:
            raise RuntimeError("Device not registered")

        logger.info("Connecting to RabbitMQ: %s", self.syncflow_config.rabbitmq_url)

        self._connection = await aio_pika.connect_robust(
            self.syncflow_config.rabbitmq_url
        )
        self._channel = await self._connection.channel()

        # Get reference to existing exchange (passive=True means don't create, just get)
        exchange_name = self._device.session_notification_exchange_name
        if exchange_name:
            exchange = await self._channel.get_exchange(exchange_name)

            # Declare and bind queue for this device
            queue_name = f"{self.pipeline_type}-agent-{self._device.id}"
            queue = await self._channel.declare_queue(
                queue_name,
                durable=False,
                auto_delete=True,
            )

            binding_key = self._device.session_notification_binding_key
            if binding_key:
                await queue.bind(exchange, routing_key=binding_key)

            logger.info(
                "RabbitMQ connected: queue=%s, binding_key=%s",
                queue_name,
                binding_key,
            )

    async def _consume_messages(self) -> None:
        """Consume session notification messages from RabbitMQ."""
        if self._channel is None or self._device is None:
            raise RuntimeError("RabbitMQ not connected")

        queue_name = f"{self.pipeline_type}-agent-{self._device.id}"
        queue = await self._channel.declare_queue(
            queue_name,
            durable=False,
            auto_delete=True,
        )

        logger.info("Listening for session notifications on queue: %s", queue_name)
        self._consuming = True

        # Create iterator outside context manager so we can cancel it
        queue_iter = queue.iterator()

        async def consume_loop() -> None:
            async with queue_iter:
                async for message in queue_iter:
                    async with message.process():
                        await self._handle_message(message)

        # Run consumer in a task that can be cancelled by shutdown
        consume_task = asyncio.create_task(consume_loop())
        shutdown_task = asyncio.create_task(self._shutdown_event.wait())

        try:
            done, pending = await asyncio.wait(
                [consume_task, shutdown_task],
                return_when=asyncio.FIRST_COMPLETED,
            )

            # Cancel pending tasks
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        except asyncio.CancelledError:
            consume_task.cancel()
            shutdown_task.cancel()
            raise

    async def _handle_message(self, message: AbstractIncomingMessage) -> None:
        """Handle incoming session notification message."""
        try:
            body = json.loads(message.body.decode())
            session_msg = SessionMessage.from_json(body)

            logger.info(
                "Received session message: session_id=%s, room=%s, action=%s",
                session_msg.session_id,
                session_msg.session_name,
                session_msg.action,
            )

            if session_msg.action == "start":
                await self._handle_session_start(session_msg)
            elif session_msg.action == "stop":
                await self._handle_session_stop(session_msg)
            else:
                logger.warning("Unknown action: %s", session_msg.action)

        except json.JSONDecodeError:
            logger.exception("Failed to decode message: %s", message.body)
        except Exception:
            logger.exception("Error handling message")

    async def _handle_session_start(self, session: SessionMessage) -> None:
        """Handle new session start - generate token and spawn agent."""
        if session.session_id in self._active_sessions:
            logger.warning("Session already active, ignoring: %s", session.session_id)
            return

        logger.info(
            "Starting agent for session: %s (room=%s)",
            session.session_id,
            session.session_name,
        )

        try:
            # Generate token via SyncFlow API
            token_response = await self._generate_token(
                session.session_id,
                session.session_name,
            )

            if not token_response.livekit_server_url:
                logger.error(
                    "No LiveKit server URL in token response for session: %s",
                    session.session_id,
                )
                return

            context = SessionContext(
                session_id=session.session_id,
                session_name=session.session_name,
                project_id=self._project_id,
                project_name=self._project_name,
            )

            # Start agent task for this session
            task = asyncio.create_task(
                self._run_agent_with_error_handling(
                    context,
                    token_response.token,
                    token_response.livekit_server_url,
                )
            )
            self._active_sessions[session.session_id] = task

            logger.info("Agent started for session: %s", session.session_id)

        except Exception:
            logger.exception(
                "Failed to start agent for session: %s", session.session_id
            )

    async def _run_agent_with_error_handling(
        self,
        context: SessionContext,
        token: str,
        livekit_url: str,
    ) -> None:
        """Run agent with error handling and cleanup."""
        session_id = context.session_id
        try:
            await self.agent_factory(token, livekit_url, context)
        except asyncio.CancelledError:
            logger.info("Agent cancelled for session: %s", session_id)
        except Exception:
            logger.exception("Agent error for session: %s", session_id)
        finally:
            # Remove from active sessions when done
            self._active_sessions.pop(session_id, None)

    async def _handle_session_stop(self, session: SessionMessage) -> None:
        """Handle session stop - cancel agent task."""
        if session.session_id not in self._active_sessions:
            logger.debug("Session not active, ignoring stop: %s", session.session_id)
            return

        logger.info("Stopping agent for session: %s", session.session_id)

        task = self._active_sessions.pop(session.session_id)
        task.cancel()

        try:
            await task
        except asyncio.CancelledError:
            pass

        logger.info("Agent stopped for session: %s", session.session_id)

    async def _generate_token(
        self,
        session_id: str,
        room_name: str,
    ) -> TokenResponse:
        """Generate LiveKit token via SyncFlow API."""
        if self._client is None or self._device is None:
            raise RuntimeError("Client or device not initialized")

        video_grants = VideoGrantsWrapper(
            room=room_name,
            room_join=True,
            can_subscribe=True,
            can_publish=True,
            can_publish_data=True,
        )

        token_request = TokenRequest(
            identity=f"{self.pipeline_type}-agent-{self._device.id}",
            name=f"{self.pipeline_type.upper()} Pipeline Agent",
            video_grants=video_grants,
        )

        return await self._client.generate_session_token(
            session_id,
            token_request,
        )

    async def _cleanup(self) -> None:
        """Cleanup resources on shutdown."""
        logger.info("Cleaning up SyncFlow service...")

        # Cancel all active sessions
        for session_id, task in list(self._active_sessions.items()):
            logger.info("Cancelling session: %s", session_id)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._active_sessions.clear()

        # Delete device registration
        if self._client and self._device:
            try:
                await self._client.delete_device(self._device.id)
                logger.info("Device unregistered: %s", self._device.id)
            except Exception:
                logger.exception("Failed to unregister device")

        # Close RabbitMQ connection
        if self._channel:
            try:
                await self._channel.close()
            except Exception:
                logger.exception("Failed to close RabbitMQ channel")

        if self._connection:
            try:
                await self._connection.close()
            except Exception:
                logger.exception("Failed to close RabbitMQ connection")

        # Close SyncFlow client
        if self._client:
            try:
                await self._client.aclose()
            except Exception:
                logger.exception("Failed to close SyncFlow client")

        logger.info("SyncFlow service cleanup complete")

    def request_shutdown(self) -> None:
        """Request graceful shutdown of the service."""
        logger.info("Shutdown requested")
        self._shutdown_event.set()

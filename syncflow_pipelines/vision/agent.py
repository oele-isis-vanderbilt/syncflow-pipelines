"""Vision agent for processing video tracks."""

import asyncio
import logging
from datetime import datetime, timezone

import numpy as np
from livekit import api, rtc

from ..config import AppConfig
from ..core.artifacts import BaseArtifact
from ..core.participants import ParticipantResolver
from .frame_sampler import FrameSampler
from .model_pool import ModelPool
from .pipelines import create_pipeline
from .pipelines.base import FrameContext

logger = logging.getLogger(__name__)


class VisionAgent:
    """Agent that processes video tracks from LiveKit participants.

    This agent connects to a LiveKit room and monitors for participants
    matching the configured filter list. When a matching participant's
    video track is subscribed, it processes frames through the configured
    vision pipeline (face detection, emotion detection, etc.).

    Artifacts are published to the 'agent-artifacts' topic as JSON.
    """

    def __init__(
        self,
        config: AppConfig,
        session_id: str | None = None,
        participants: ParticipantResolver | None = None,
    ):
        self.config = config
        self.target_participants = (
            participants
            if participants is not None
            else config.build_participant_resolver()
        )
        self._active_tasks: dict[str, asyncio.Task[None]] = {}
        self._model_pool = ModelPool(config)
        self._room: rtc.Room | None = None
        self._frame_counters: dict[str, int] = {}
        self._frame_samplers: dict[str, FrameSampler] = {}
        self._session_id = session_id

    async def entrypoint(self, ctx) -> None:
        """Main entrypoint called by LiveKit worker for each job (worker mode)."""
        logger.info(
            "Starting vision agent (worker mode) for participants: %s",
            self.target_participants,
        )

        await ctx.connect()
        self._room = ctx.room

        await self._setup_and_run()

    async def run_explicit(self, room_name: str) -> None:
        """Run agent by explicitly joining a room (explicit mode).

        This mode connects directly to a specific room using the LiveKit API
        to generate an access token, rather than waiting for job dispatch.
        """
        logger.info(
            "Starting vision agent (explicit mode) for room: %s, participants: %s",
            room_name,
            self.target_participants,
        )

        # Get validated LiveKit config (raises if not configured)
        livekit_config = self.config.require_livekit_config()

        # Generate access token for the agent
        token = (
            api.AccessToken(
                livekit_config.api_key,
                livekit_config.api_secret,
            )
            .with_identity(f"vision-agent-{room_name}")
            .with_name("Vision Pipeline Agent")
            .with_grants(
                api.VideoGrants(
                    room_join=True,
                    room=room_name,
                    can_subscribe=True,
                    can_publish=True,
                    can_publish_data=True,
                )
            )
        )

        # Create and connect to room
        self._room = rtc.Room()
        await self._room.connect(livekit_config.url, token.to_jwt())

        logger.info("Connected to room: %s", room_name)

        await self._setup_and_run()

    async def _setup_and_run(self) -> None:
        """Common setup and run logic for both worker and explicit modes."""
        if self._room is None:
            raise RuntimeError("Room not initialized")

        logger.info(
            "Vision pipeline: %s, FPS: %.1f, mode: %s",
            self.config.vision_pipeline,
            self.config.vision_fps,
            self.config.vision_mode,
        )

        # Start async services (FaceStream, etc.)
        await self._model_pool.start_async_services()

        # Register event handlers for dynamic participant monitoring
        self._room.on("participant_connected", self._on_participant_connected)
        self._room.on("participant_disconnected", self._on_participant_disconnected)
        self._room.on("track_subscribed", self._on_track_subscribed)
        self._room.on("track_unsubscribed", self._on_track_unsubscribed)

        # Process existing participants
        for participant in self._room.remote_participants.values():
            if participant.identity in self.target_participants:
                logger.info(
                    "Found existing target participant: %s",
                    participant.identity,
                )
                await self._subscribe_to_video_tracks(participant)

        logger.info("Vision agent running, waiting for participants...")

        # Keep agent alive until shutdown
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            logger.info("Vision agent shutting down...")
            await self._cleanup()

    async def _cleanup(self) -> None:
        """Clean up active tasks and disconnect from room."""
        for identity, task in self._active_tasks.items():
            logger.info("Cancelling vision processing for: %s", identity)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._active_tasks.clear()

        # Stop async services (FaceStream, etc.)
        await self._model_pool.stop_async_services()

        # Clean up model pool (sync resources)
        self._model_pool.cleanup()

        # Disconnect from room if connected
        if self._room is not None:
            await self._room.disconnect()
            self._room = None

    def _on_participant_connected(self, participant: rtc.RemoteParticipant) -> None:
        """Handle new participant joining the room."""
        if participant.identity in self.target_participants:
            logger.info(
                "Target participant connected: %s",
                self.target_participants.label(participant.identity),
            )
            asyncio.create_task(self._subscribe_to_video_tracks(participant))

    def _on_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        """Handle participant leaving the room."""
        if participant.identity in self._active_tasks:
            logger.info("Participant disconnected: %s", participant.identity)
            task = self._active_tasks.pop(participant.identity)
            task.cancel()

        # Clean up frame state
        self._frame_counters.pop(participant.identity, None)
        self._frame_samplers.pop(participant.identity, None)

    def _on_track_subscribed(
        self,
        track: rtc.Track,
        publication: rtc.TrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        """Handle track subscription - start processing for video tracks."""
        if track.kind != rtc.TrackKind.KIND_VIDEO:
            return

        if participant.identity not in self.target_participants:
            return

        logger.info(
            "Video track subscribed for %s (track: %s)",
            participant.identity,
            track.sid,
        )

        # Start video processing if not already running
        if participant.identity not in self._active_tasks:
            self._frame_counters[participant.identity] = 0
            self._frame_samplers[participant.identity] = FrameSampler(
                target_fps=self.config.vision_fps
            )
            task = asyncio.create_task(
                self._process_video_track(participant, track, publication)
            )
            self._active_tasks[participant.identity] = task

    def _on_track_unsubscribed(
        self,
        track: rtc.Track,
        publication: rtc.TrackPublication,  # noqa: ARG002
        participant: rtc.RemoteParticipant,
    ) -> None:
        """Handle track unsubscription - stop processing."""
        if track.kind != rtc.TrackKind.KIND_VIDEO:
            return

        if participant.identity in self._active_tasks:
            logger.info(
                "Video track unsubscribed for %s, stopping vision processing",
                participant.identity,
            )
            task = self._active_tasks.pop(participant.identity)
            task.cancel()

    async def _subscribe_to_video_tracks(
        self, participant: rtc.RemoteParticipant
    ) -> None:
        """Subscribe to all video tracks from a participant."""
        for publication in participant.track_publications.values():
            if publication.kind == rtc.TrackKind.KIND_VIDEO:
                if publication.track is not None:
                    self._on_track_subscribed(
                        publication.track, publication, participant
                    )

    async def _process_video_track(
        self,
        participant: rtc.RemoteParticipant,
        track: rtc.Track,
        publication: rtc.TrackPublication,
    ) -> None:
        """Process video frames from a track through the vision pipeline."""
        if self._room is None:
            return

        logger.info(
            "Starting vision processing for %s (pipeline: %s)",
            participant.identity,
            self.config.vision_pipeline,
        )

        # Create pipeline for this participant
        pipeline = create_pipeline(
            self.config.vision_pipeline,
            self._model_pool,
        )

        sampler = self._frame_samplers.get(participant.identity)
        if sampler is None:
            sampler = FrameSampler(target_fps=self.config.vision_fps)
            self._frame_samplers[participant.identity] = sampler

        try:
            video_stream = rtc.VideoStream(track)

            async for frame_event in video_stream:
                # Rate limiting
                if not sampler.should_process():
                    continue

                frame_index = self._frame_counters.get(participant.identity, 0)
                self._frame_counters[participant.identity] = frame_index + 1

                # Convert frame to numpy array (BGR format)
                frame = self._frame_to_numpy(frame_event.frame)

                # Create frame context
                ctx = FrameContext(
                    frame=frame,
                    frame_index=frame_index,
                    timestamp_utc=datetime.now(timezone.utc),
                    participant_id=self.target_participants.resolve(
                        participant.identity
                    )
                    or participant.identity,
                    participant_identity=participant.identity,
                    track_id=track.sid,
                    room_name=self._room.name if self._room else "",
                    session_id=self._session_id,
                )

                # Process frame through pipeline
                try:
                    artifact = await pipeline.process(ctx)
                    if artifact is not None:
                        await self._publish_artifact(artifact)
                except Exception:
                    logger.exception(
                        "Error processing frame %d for %s",
                        frame_index,
                        participant.identity,
                    )

        except asyncio.CancelledError:
            logger.info("Vision processing cancelled for %s", participant.identity)
            raise
        except Exception:
            logger.exception("Error in vision processing for %s", participant.identity)
        finally:
            pipeline.cleanup()
            # Log sampling stats
            if sampler:
                stats = sampler.get_stats()
                logger.info(
                    "Vision processing ended for %s: %d frames processed, %.1f%% dropped",
                    participant.identity,
                    stats["processed_frames"],
                    stats["drop_rate"] * 100,
                )

    def _frame_to_numpy(self, frame: rtc.VideoFrame) -> np.ndarray:
        """Convert LiveKit VideoFrame to numpy array (BGR).

        Args:
            frame: LiveKit VideoFrame

        Returns:
            BGR numpy array (H, W, 3), dtype uint8
        """
        # Get RGBA buffer
        argb_frame = frame.convert(rtc.VideoBufferType.RGBA)
        arr = np.frombuffer(argb_frame.data, dtype=np.uint8)
        arr = arr.reshape((frame.height, frame.width, 4))

        # Convert RGBA to BGR (drop alpha, swap R and B)
        bgr = arr[:, :, [2, 1, 0]]
        return np.ascontiguousarray(bgr)

    async def _publish_artifact(self, artifact: BaseArtifact) -> None:
        """Publish vision artifact to LiveKit topic."""
        if self._room is None:
            return

        try:
            await self._room.local_participant.publish_data(
                artifact.to_json().encode("utf-8"),
                topic=artifact.topic,
            )
        except Exception:
            logger.exception("Failed to publish vision artifact")

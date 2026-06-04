"""LiveKit agent for transcribing participants using NVIDIA Riva STT."""

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from livekit import api, rtc
from livekit.agents import JobContext, stt
from livekit.plugins import nvidia

from .config import AppConfig
from .models import TranscriptArtifact, WordInfo


@dataclass
class AudioFrameTimestamp:
    """Tracks audio frame timestamps for a participant."""

    first_frame_timestamp: int | None = None  # microseconds
    first_frame_time: float | None = None  # wall clock time
    last_frame_timestamp: int | None = None  # microseconds
    last_frame_time: float | None = None  # wall clock time

    def update(self, frame: rtc.AudioFrame) -> None:
        """Update timestamps from an audio frame."""
        # LiveKit frames have a timestamp in microseconds
        if hasattr(frame, "timestamp") and frame.timestamp is not None:
            if self.first_frame_timestamp is None:
                self.first_frame_timestamp = frame.timestamp
                self.first_frame_time = time.time()
            self.last_frame_timestamp = frame.timestamp
            self.last_frame_time = time.time()

    def get_track_timestamp_for_time(self, wall_time: float) -> int | None:
        """Estimate track timestamp for a given wall clock time."""
        if (
            self.first_frame_timestamp is None
            or self.first_frame_time is None
        ):
            return None
        # Estimate based on time offset from first frame
        time_offset = wall_time - self.first_frame_time
        return self.first_frame_timestamp + int(time_offset * 1_000_000)

    def timestamp_to_utc(self, track_timestamp: int | None) -> datetime | None:
        """Convert track timestamp to UTC datetime."""
        if track_timestamp is None:
            return None
        # Track timestamps are relative, so we map them to wall clock time
        if (
            self.first_frame_timestamp is None
            or self.first_frame_time is None
        ):
            return None
        time_offset_seconds = (
            track_timestamp - self.first_frame_timestamp
        ) / 1_000_000
        wall_time = self.first_frame_time + time_offset_seconds
        return datetime.fromtimestamp(wall_time, tz=timezone.utc)

logger = logging.getLogger(__name__)


class TranscriptionAgent:
    """Agent that transcribes specific participants using NVIDIA Riva STT.

    This agent connects to a LiveKit room and monitors for participants
    matching the configured filter list. When a matching participant's
    audio track is subscribed, it streams the audio to NVIDIA Riva for
    real-time transcription.

    Transcripts are published to the 'agent-artifacts' topic as JSON.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self.target_participants = config.get_participant_set()
        self._active_transcriptions: dict[str, asyncio.Task[None]] = {}
        self._stt: nvidia.STT | None = None
        self._room: rtc.Room | None = None
        self._stream_start_times: dict[str, float] = {}
        self._frame_timestamps: dict[str, AudioFrameTimestamp] = {}

    async def entrypoint(self, ctx: JobContext) -> None:
        """Main entrypoint called by LiveKit worker for each job (worker mode)."""
        logger.info(
            "Starting transcription agent (worker mode) for participants: %s",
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
            "Starting transcription agent (explicit mode) for room: %s, participants: %s",
            room_name,
            self.target_participants,
        )

        # Generate access token for the agent
        token = (
            api.AccessToken(
                self.config.livekit_api_key,
                self.config.livekit_api_secret,
            )
            .with_identity(f"stt-agent-{room_name}")
            .with_name("STT Transcription Agent")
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
        await self._room.connect(self.config.livekit_url, token.to_jwt())

        logger.info("Connected to room: %s", room_name)

        await self._setup_and_run()

    async def _setup_and_run(self) -> None:
        """Common setup and run logic for both worker and explicit modes."""
        if self._room is None:
            raise RuntimeError("Room not initialized")

        # Configure NVIDIA STT for self-hosted Riva
        stt_kwargs: dict[str, Any] = {
            "server": self.config.riva_server,
            "use_ssl": self.config.riva_use_ssl,
            "language_code": self.config.riva_language_code,
        }
        # Add model if specified
        if self.config.riva_model:
            stt_kwargs["model"] = self.config.riva_model

        self._stt = nvidia.STT(**stt_kwargs)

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
                await self._subscribe_to_audio_tracks(participant)

        logger.info("Agent running, waiting for participants...")

        # Keep agent alive until shutdown
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            logger.info("Agent shutting down...")
            await self._cleanup()

    async def _cleanup(self) -> None:
        """Clean up active transcription tasks and disconnect from room."""
        for identity, task in self._active_transcriptions.items():
            logger.info("Cancelling transcription for: %s", identity)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._active_transcriptions.clear()

        # Disconnect from room if connected
        if self._room is not None:
            await self._room.disconnect()
            self._room = None

    def _on_participant_connected(self, participant: rtc.RemoteParticipant) -> None:
        """Handle new participant joining the room."""
        if participant.identity in self.target_participants:
            logger.info("Target participant connected: %s", participant.identity)
            asyncio.create_task(self._subscribe_to_audio_tracks(participant))

    def _on_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        """Handle participant leaving the room."""
        if participant.identity in self._active_transcriptions:
            logger.info("Participant disconnected: %s", participant.identity)
            task = self._active_transcriptions.pop(participant.identity)
            task.cancel()

        # Clean up stream start time and frame timestamps
        self._stream_start_times.pop(participant.identity, None)
        self._frame_timestamps.pop(participant.identity, None)

    def _on_track_subscribed(
        self,
        track: rtc.Track,
        publication: rtc.TrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        """Handle track subscription - start transcription for audio tracks."""
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return

        if participant.identity not in self.target_participants:
            return

        logger.info(
            "Audio track subscribed for %s (track: %s)",
            participant.identity,
            track.sid,
        )

        # Start transcription if not already running
        if participant.identity not in self._active_transcriptions:
            self._stream_start_times[participant.identity] = time.time()
            self._frame_timestamps[participant.identity] = AudioFrameTimestamp()
            task = asyncio.create_task(
                self._transcribe_track(participant, track, publication)
            )
            self._active_transcriptions[participant.identity] = task

    def _on_track_unsubscribed(
        self,
        track: rtc.Track,
        publication: rtc.TrackPublication,  # noqa: ARG002
        participant: rtc.RemoteParticipant,
    ) -> None:
        """Handle track unsubscription - stop transcription."""
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return

        if participant.identity in self._active_transcriptions:
            logger.info(
                "Audio track unsubscribed for %s, stopping transcription",
                participant.identity,
            )
            task = self._active_transcriptions.pop(participant.identity)
            task.cancel()

    async def _subscribe_to_audio_tracks(
        self, participant: rtc.RemoteParticipant
    ) -> None:
        """Subscribe to all audio tracks from a participant."""
        for publication in participant.track_publications.values():
            if publication.kind == rtc.TrackKind.KIND_AUDIO:
                if publication.track is not None:
                    self._on_track_subscribed(
                        publication.track, publication, participant
                    )

    async def _transcribe_track(
        self,
        participant: rtc.RemoteParticipant,
        track: rtc.Track,
        publication: rtc.TrackPublication,
    ) -> None:
        """Transcribe audio from a track using NVIDIA Riva STT."""
        if self._stt is None or self._room is None:
            return

        logger.info("Starting transcription stream for %s", participant.identity)

        try:
            # Create audio stream from the track
            audio_stream = rtc.AudioStream(track)

            # Create STT stream for real-time transcription
            stt_stream = self._stt.stream()

            # Process audio frames and transcription results concurrently
            await asyncio.gather(
                self._feed_audio(audio_stream, stt_stream, participant.identity),
                self._process_transcriptions(stt_stream, participant, track),
            )

        except asyncio.CancelledError:
            logger.info("Transcription cancelled for %s", participant.identity)
            raise
        except Exception:
            logger.exception(
                "Error in transcription for %s", participant.identity
            )

    async def _feed_audio(
        self,
        audio_stream: rtc.AudioStream,
        stt_stream: stt.SpeechStream,
        participant_identity: str,
    ) -> None:
        """Feed audio frames from LiveKit to STT stream."""
        frame_tracker = self._frame_timestamps.get(participant_identity)
        try:
            async for frame_event in audio_stream:
                # Track frame timestamps for synchronization
                if frame_tracker is not None:
                    frame_tracker.update(frame_event.frame)
                stt_stream.push_frame(frame_event.frame)
        except asyncio.CancelledError:
            pass
        finally:
            await stt_stream.aclose()
            logger.debug("Audio feed closed for %s", participant_identity)

    async def _process_transcriptions(
        self,
        stt_stream: stt.SpeechStream,
        participant: rtc.RemoteParticipant,
        track: rtc.Track,
    ) -> None:
        """Process transcription results and publish to agent-artifacts topic."""
        if self._room is None:
            return

        stream_start = self._stream_start_times.get(participant.identity, time.time())

        try:
            async for event in stt_stream:
                if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                    await self._handle_transcript(
                        event,
                        participant,
                        track,
                        stream_start,
                        is_final=True,
                    )
                elif event.type == stt.SpeechEventType.INTERIM_TRANSCRIPT:
                    await self._handle_transcript(
                        event,
                        participant,
                        track,
                        stream_start,
                        is_final=False,
                    )

        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception(
                "Error processing transcriptions for %s", participant.identity
            )

    async def _handle_transcript(
        self,
        event: stt.SpeechEvent,
        participant: rtc.RemoteParticipant,
        track: rtc.Track,
        stream_start: float,
        is_final: bool,
    ) -> None:
        """Handle a transcription event and publish artifact."""
        if self._room is None:
            return

        # Skip empty transcripts
        if not event.alternatives:
            return

        best_alternative = event.alternatives[0]
        transcript_text = best_alternative.text.strip()

        if not transcript_text:
            return

        # Calculate timing relative to stream start
        current_time = time.time()
        audio_end_time = current_time - stream_start

        # Estimate start time based on text length (rough approximation)
        # This is a simplification; actual timing comes from STT if available
        words_count = len(transcript_text.split())
        estimated_duration = words_count * 0.3  # ~300ms per word average
        audio_start_time = max(0.0, audio_end_time - estimated_duration)

        # Calculate LiveKit track timestamps
        frame_tracker = self._frame_timestamps.get(participant.identity)
        track_timestamp_start: int | None = None
        track_timestamp_end: int | None = None
        track_timestamp_start_utc: datetime | None = None
        track_timestamp_end_utc: datetime | None = None

        if frame_tracker is not None:
            start_wall_time = stream_start + audio_start_time
            end_wall_time = stream_start + audio_end_time

            track_timestamp_start = frame_tracker.get_track_timestamp_for_time(
                start_wall_time
            )
            track_timestamp_end = frame_tracker.get_track_timestamp_for_time(
                end_wall_time
            )
            track_timestamp_start_utc = frame_tracker.timestamp_to_utc(
                track_timestamp_start
            )
            track_timestamp_end_utc = frame_tracker.timestamp_to_utc(
                track_timestamp_end
            )

        # Extract word-level info if available
        # LiveKit NVIDIA plugin uses TimedString with: text, start_time, end_time
        words: list[WordInfo] | None = None
        print("Best alternative:", best_alternative)
        if hasattr(best_alternative, "words") and best_alternative.words:
            words = []
            for w in best_alternative.words:
                # Get confidence if available, handling NOT_GIVEN sentinel
                word_confidence = getattr(w, "confidence", None)
                if word_confidence is not None and not isinstance(word_confidence, (int, float)):
                    word_confidence = None  # Handle NOT_GIVEN or other sentinel values

                words.append(
                    WordInfo(
                        word=getattr(w, "text", ""),  # TimedString uses 'text' not 'word'
                        start_time=getattr(w, "start_time", 0.0),
                        end_time=getattr(w, "end_time", 0.0),
                        confidence=word_confidence,
                    )
                )

        # Create transcript artifact
        artifact = TranscriptArtifact.create(
            participant_id=participant.identity,
            track_id=track.sid,
            room_name=self._room.name,
            transcript=transcript_text,
            confidence=best_alternative.confidence if hasattr(best_alternative, "confidence") and is_final else 0.0,
            is_final=is_final,
            audio_start_time=audio_start_time,
            audio_end_time=audio_end_time,
            language_code=self.config.riva_language_code,
            words=words,
            track_timestamp_start=track_timestamp_start,
            track_timestamp_end=track_timestamp_end,
            track_timestamp_start_utc=track_timestamp_start_utc,
            track_timestamp_end_utc=track_timestamp_end_utc,
        )

        # Publish to agent-artifacts topic
        await self._publish_artifact(artifact)

        log_level = logging.INFO if is_final else logging.DEBUG
        logger.log(
            log_level,
            "[%s] %s: %s (confidence: %.2f)",
            "FINAL" if is_final else "INTERIM",
            participant.identity,
            transcript_text,
            artifact.confidence,
        )

    async def _publish_artifact(self, artifact: TranscriptArtifact) -> None:
        """Publish transcript artifact to LiveKit topic."""
        if self._room is None:
            return

        try:
            if artifact.is_final:
                await self._room.local_participant.publish_data(
                    artifact.to_json().encode("utf-8"),
                    topic=artifact.topic,
                )
        except Exception:
            logger.exception("Failed to publish artifact")


def create_entrypoint(config: AppConfig) -> Any:
    """Create an entrypoint function for the LiveKit worker."""
    agent = TranscriptionAgent(config)
    return agent.entrypoint

"""LiveKit agent for transcribing participants using configurable STT providers."""

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from livekit import api, rtc
from livekit.agents import JobContext, stt

from ..config import AppConfig
from ..core.artifacts import TranscriptArtifact, WordInfo
from ..core.participants import ParticipantResolver
from .base import STTProvider


@dataclass
class AudioFrameTimestamp:
    """Tracks audio frame timestamps for a participant.

    Since LiveKit AudioFrame doesn't expose RTP timestamps at the Python level,
    we track timing based on accumulated sample count and wall-clock time.
    """

    first_frame_time: float | None = None  # wall clock time when first frame arrived
    total_samples: int = 0  # total samples received
    sample_rate: int = 48000  # sample rate (updated from first frame)

    def update(self, frame: rtc.AudioFrame) -> None:
        """Update timing from an audio frame."""
        if self.first_frame_time is None:
            # Anchor at the start of the first frame's audio, as LiveKit's own
            # voice pipeline does. Audio time 0.0 maps to this wall-clock time.
            self.first_frame_time = time.time() - frame.duration
            self.sample_rate = frame.sample_rate

        self.total_samples += frame.samples_per_channel

    def get_stream_duration_seconds(self) -> float:
        """Get duration of audio received so far in seconds."""
        if self.sample_rate == 0:
            return 0.0
        return self.total_samples / self.sample_rate

    def get_track_timestamp_for_audio_time(self, audio_offset_seconds: float) -> int:
        """Get track timestamp (microseconds) for a given audio offset from stream start."""
        return int(audio_offset_seconds * 1_000_000)

    def audio_time_to_utc(self, audio_offset_seconds: float) -> datetime | None:
        """Convert audio offset time to UTC datetime."""
        if self.first_frame_time is None:
            return None
        wall_time = self.first_frame_time + audio_offset_seconds
        return datetime.fromtimestamp(wall_time, tz=timezone.utc)


# Rough speaking rate, used only when the provider gives no segment times.
_ESTIMATED_SECONDS_PER_WORD = 0.3
# Provider end time this far behind the audio we've pushed suggests its clock reset.
_CLOCK_RESET_LAG_SECONDS = 5.0
# Wall clock this far ahead of the audio we've pushed means frames stopped arriving.
_FRAME_GAP_SECONDS = 2.0


@dataclass(frozen=True)
class SegmentTiming:
    """Segment start/end in seconds on the audio timeline (0.0 = first frame)."""

    audio_start_time: float
    audio_end_time: float
    source: str  # "provider" or "estimated"


def resolve_segment_timing(
    alternative: stt.SpeechData,
    frame_tracker: AudioFrameTimestamp | None,
    word_count: int,
) -> SegmentTiming:
    """Pick segment times for a transcript.

    The STT plugins report start/end in seconds of audio since the first frame
    pushed (plus LiveKit's retry offset), which is the same timeline as
    `AudioFrameTimestamp`. Fall back to the audio pushed so far minus a
    word-count estimate only when the provider gives no times.
    """
    if alternative.end_time > 0:
        return SegmentTiming(
            audio_start_time=max(0.0, alternative.start_time),
            audio_end_time=alternative.end_time,
            source="provider",
        )

    audio_end_time = (
        frame_tracker.get_stream_duration_seconds() if frame_tracker else 0.0
    )
    return SegmentTiming(
        audio_start_time=max(
            0.0, audio_end_time - word_count * _ESTIMATED_SECONDS_PER_WORD
        ),
        audio_end_time=audio_end_time,
        source="estimated",
    )


def word_time_seconds(value: float, offset: Any, *, milliseconds: bool) -> float:
    """Convert a plugin word time to seconds on the audio timeline.

    The Riva plugin adds its offset (seconds) to raw word times in
    milliseconds without converting, so undo that for Riva.
    """
    if not milliseconds:
        return float(value)
    offset_s = float(offset) if isinstance(offset, (int, float)) else 0.0
    return (float(value) - offset_s) / 1000.0 + offset_s


logger = logging.getLogger(__name__)


class TranscriptionAgent:
    """Agent that transcribes specific participants using configurable STT providers.

    This agent connects to a LiveKit room and monitors for participants
    matching the configured filter list. When a matching participant's
    audio track is subscribed, it streams the audio to the configured STT
    provider for real-time transcription.

    Supported providers:
    - nvidia-riva: NVIDIA Riva STT
    - aws-transcribe: AWS Transcribe (with speaker diarization support)

    Transcripts are published to the 'agent-artifacts' topic as JSON.
    """

    def __init__(
        self,
        config: AppConfig,
        provider: STTProvider | None = None,
        session_id: str | None = None,
        participants: ParticipantResolver | None = None,
    ):
        self.config = config
        self.target_participants = (
            participants
            if participants is not None
            else config.build_participant_resolver()
        )
        self._active_transcriptions: dict[str, asyncio.Task[None]] = {}
        self._provider: STTProvider | None = provider
        self._room: rtc.Room | None = None
        self._frame_timestamps: dict[str, AudioFrameTimestamp] = {}
        self._session_id = session_id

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

        # Get validated LiveKit config (raises if not configured)
        livekit_config = self.config.require_livekit_config()

        # Generate access token for the agent
        token = (
            api.AccessToken(
                livekit_config.api_key,
                livekit_config.api_secret,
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
        await self._room.connect(livekit_config.url, token.to_jwt())

        logger.info("Connected to room: %s", room_name)

        await self._setup_and_run()

    async def _setup_and_run(self) -> None:
        """Common setup and run logic for both worker and explicit modes."""
        if self._room is None:
            raise RuntimeError("Room not initialized")

        # Initialize STT provider if not injected
        if self._provider is None:
            from .factory import STTProviderFactory

            self._provider = STTProviderFactory.create(self.config)

        logger.info(
            "Using STT provider: %s (%d healthy endpoint(s))",
            self._provider.name,
            self._provider.get_healthy_endpoint_count(),
        )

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
                    self.target_participants.label(participant.identity),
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
            logger.info(
                "Target participant connected: %s",
                self.target_participants.label(participant.identity),
            )
            asyncio.create_task(self._subscribe_to_audio_tracks(participant))

    def _on_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        """Handle participant leaving the room."""
        if participant.identity in self._active_transcriptions:
            logger.info("Participant disconnected: %s", participant.identity)
            task = self._active_transcriptions.pop(participant.identity)
            task.cancel()

        # Clean up frame timestamps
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
        """Transcribe audio from a track using the configured STT provider."""
        if self._provider is None or self._room is None:
            return

        logger.info("Starting transcription stream for %s", participant.identity)

        try:
            # Create audio stream from the track
            audio_stream = rtc.AudioStream(track)
            logger.debug("Created audio stream for %s", participant.identity)

            # Create STT stream via provider (round-robin with failover)
            logger.debug("Creating STT stream via %s provider...", self._provider.name)
            stt_stream, endpoint = await self._provider.create_stream()
            logger.info(
                "Transcription for %s using %s endpoint: %s",
                participant.identity,
                self._provider.name,
                endpoint,
            )

            # Process audio frames and transcription results concurrently
            await asyncio.gather(
                self._feed_audio(audio_stream, stt_stream, participant.identity),
                self._process_transcriptions(stt_stream, participant, track, endpoint),
            )

        except asyncio.CancelledError:
            logger.info("Transcription cancelled for %s", participant.identity)
            raise
        except Exception:
            logger.exception("Error in transcription for %s", participant.identity)

    async def _feed_audio(
        self,
        audio_stream: rtc.AudioStream,
        stt_stream: stt.SpeechStream,
        participant_identity: str,
    ) -> None:
        """Feed audio frames from LiveKit to STT stream."""
        frame_tracker = self._frame_timestamps.get(participant_identity)
        frame_count = 0
        try:
            async for frame_event in audio_stream:
                frame_count += 1
                if frame_count == 1:
                    logger.info(
                        "Receiving audio from %s (sample_rate=%d, channels=%d)",
                        participant_identity,
                        frame_event.frame.sample_rate,
                        frame_event.frame.num_channels,
                    )
                elif frame_count % 500 == 0:  # Log every ~10 seconds at 48kHz
                    logger.debug(
                        "Fed %d audio frames from %s",
                        frame_count,
                        participant_identity,
                    )
                # Track frame timestamps for synchronization
                if frame_tracker is not None:
                    frame_tracker.update(frame_event.frame)
                stt_stream.push_frame(frame_event.frame)
        except asyncio.CancelledError:
            pass
        finally:
            await stt_stream.aclose()
            logger.info(
                "Audio feed closed for %s (total frames: %d)",
                participant_identity,
                frame_count,
            )

    async def _process_transcriptions(
        self,
        stt_stream: stt.SpeechStream,
        participant: rtc.RemoteParticipant,
        track: rtc.Track,
        endpoint: str,
    ) -> None:
        """Process transcription results and publish to agent-artifacts topic."""
        if self._room is None:
            return

        event_count = 0

        logger.info("Waiting for transcription events from %s...", participant.identity)

        try:
            async for event in stt_stream:
                event_count += 1
                if event_count == 1:
                    logger.info(
                        "Received first STT event for %s (type: %s)",
                        participant.identity,
                        event.type,
                    )
                if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                    await self._handle_transcript(
                        event,
                        participant,
                        track,
                        is_final=True,
                        endpoint=endpoint,
                    )
                elif event.type == stt.SpeechEventType.INTERIM_TRANSCRIPT:
                    await self._handle_transcript(
                        event,
                        participant,
                        track,
                        is_final=False,
                        endpoint=endpoint,
                    )

        except asyncio.CancelledError:
            logger.info(
                "Transcription processing cancelled for %s (received %d events)",
                participant.identity,
                event_count,
            )
        except Exception:
            logger.exception(
                "Error processing transcriptions for %s (received %d events)",
                participant.identity,
                event_count,
            )

    async def _handle_transcript(
        self,
        event: stt.SpeechEvent,
        participant: rtc.RemoteParticipant,
        track: rtc.Track,
        is_final: bool,
        endpoint: str,
    ) -> None:
        """Handle a transcription event and publish artifact."""
        if self._room is None or self._provider is None:
            return

        # Skip empty transcripts
        if not event.alternatives:
            return

        best_alternative = event.alternatives[0]
        transcript_text = best_alternative.text.strip()

        if not transcript_text:
            return

        # Segment times on the audio timeline (seconds since the first frame),
        # taken from the STT provider when it reports them.
        frame_tracker = self._frame_timestamps.get(participant.identity)
        timing = resolve_segment_timing(
            best_alternative, frame_tracker, len(transcript_text.split())
        )
        audio_start_time = timing.audio_start_time
        audio_end_time = timing.audio_end_time
        if is_final:
            self._log_timing_diagnostics(participant.identity, timing, frame_tracker)

        # Convert to microseconds and to wall-clock UTC (first frame + offset)
        track_timestamp_start: int | None = None
        track_timestamp_end: int | None = None
        track_timestamp_start_utc: datetime | None = None
        track_timestamp_end_utc: datetime | None = None

        if frame_tracker is not None:
            track_timestamp_start = frame_tracker.get_track_timestamp_for_audio_time(
                audio_start_time
            )
            track_timestamp_end = frame_tracker.get_track_timestamp_for_audio_time(
                audio_end_time
            )
            track_timestamp_start_utc = frame_tracker.audio_time_to_utc(
                audio_start_time
            )
            track_timestamp_end_utc = frame_tracker.audio_time_to_utc(audio_end_time)

        # Extract word-level info if available
        # LiveKit uses TimedString which extends str - the word IS the string value
        words: list[WordInfo] | None = None
        riva_word_times = self._provider.provider_string == "nvidia-riva"
        if hasattr(best_alternative, "words") and best_alternative.words:
            words = []
            for w in best_alternative.words:
                # Get confidence if available, handling NOT_GIVEN sentinel
                word_confidence = getattr(w, "confidence", None)
                if word_confidence is not None and not isinstance(
                    word_confidence, (int, float)
                ):
                    word_confidence = None  # Handle NOT_GIVEN or other sentinel values

                # Get timing, handling NOT_GIVEN sentinel
                start_time = getattr(w, "start_time", 0.0)
                if not isinstance(start_time, (int, float)):
                    start_time = 0.0
                end_time = getattr(w, "end_time", 0.0)
                if not isinstance(end_time, (int, float)):
                    end_time = 0.0
                offset = getattr(w, "start_time_offset", 0.0)
                start_time = word_time_seconds(
                    start_time, offset, milliseconds=riva_word_times
                )
                end_time = word_time_seconds(
                    end_time, offset, milliseconds=riva_word_times
                )

                words.append(
                    WordInfo(
                        word=str(w),  # TimedString extends str - the word IS the string
                        start_time=start_time,
                        end_time=end_time,
                        confidence=word_confidence,
                    )
                )

        # Get language code based on provider
        language_code = self._get_language_code()

        # Extract speaker label if available (AWS Transcribe diarization)
        speaker_label: str | None = None
        channel: int | None = None
        detected_language: str | None = None

        # Check for speaker label in the event (AWS Transcribe feature)
        if hasattr(best_alternative, "speaker_id") and best_alternative.speaker_id:
            speaker_label = str(best_alternative.speaker_id)

        # Check for detected language (language auto-detection feature)
        if hasattr(event, "language") and event.language:
            detected_language = str(event.language)

        # Create transcript artifact
        artifact = TranscriptArtifact.create(
            participant_id=self.target_participants.resolve(participant.identity)
            or participant.identity,
            participant_identity=participant.identity,
            track_id=track.sid,
            room_name=self._room.name,
            transcript=transcript_text,
            confidence=best_alternative.confidence
            if hasattr(best_alternative, "confidence") and is_final
            else 0.0,
            is_final=is_final,
            audio_start_time=audio_start_time,
            audio_end_time=audio_end_time,
            language_code=language_code,
            words=words,
            track_timestamp_start=track_timestamp_start,
            track_timestamp_end=track_timestamp_end,
            track_timestamp_start_utc=track_timestamp_start_utc,
            track_timestamp_end_utc=track_timestamp_end_utc,
            provider=self._provider.provider_string,
            detected_language=detected_language,
            speaker_label=speaker_label,
            channel=channel,
            session_id=self._session_id,
        )

        # Publish to agent-artifacts topic
        await self._publish_artifact(artifact)

        # Build log message with optional speaker label
        speaker_info = f", speaker: {speaker_label}" if speaker_label else ""
        log_level = logging.INFO if is_final else logging.DEBUG
        logger.log(
            log_level,
            "[%s] %s: %s (confidence: %.2f, endpoint: %s%s)",
            "FINAL" if is_final else "INTERIM",
            self.target_participants.label(participant.identity),
            transcript_text,
            artifact.confidence,
            endpoint,
            speaker_info,
        )

    def _log_timing_diagnostics(
        self,
        participant_identity: str,
        timing: SegmentTiming,
        frame_tracker: AudioFrameTimestamp | None,
    ) -> None:
        """Compare provider times with our own clocks to spot drift."""
        if frame_tracker is None or frame_tracker.first_frame_time is None:
            return

        sample_clock = frame_tracker.get_stream_duration_seconds()
        wall_clock = time.time() - frame_tracker.first_frame_time
        lag = sample_clock - timing.audio_end_time

        logger.debug(
            "Timing for %s: segment=%.3f-%.3fs source=%s sample_clock=%.3fs "
            "wall_clock=%.3fs lag=%.3fs",
            participant_identity,
            timing.audio_start_time,
            timing.audio_end_time,
            timing.source,
            sample_clock,
            wall_clock,
            lag,
        )

        if timing.source == "provider" and lag > _CLOCK_RESET_LAG_SECONDS:
            logger.warning(
                "STT segment end (%.3fs) is %.3fs behind audio pushed for %s; "
                "provider clock may have reset",
                timing.audio_end_time,
                lag,
                participant_identity,
            )
        if wall_clock - sample_clock > _FRAME_GAP_SECONDS:
            logger.warning(
                "Wall clock is %.3fs ahead of audio received for %s; "
                "frames stopped arriving (mute or network gap), UTC times will run early",
                wall_clock - sample_clock,
                participant_identity,
            )

    def _get_language_code(self) -> str:
        """Get the language code based on the configured provider."""
        if self.config.stt_provider.lower() == "aws":
            return self.config.aws_transcribe_language
        else:
            return self.config.riva_language_code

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


def create_entrypoint(
    config: AppConfig, participants: ParticipantResolver | None = None
) -> Any:
    """Create an entrypoint function for the LiveKit worker."""
    agent = TranscriptionAgent(config, participants=participants)
    return agent.entrypoint

"""AWS Transcribe STT provider with regional failover."""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from livekit.agents import stt
from livekit.plugins import aws
from livekit.plugins.aws.stt import NOT_GIVEN, DEFAULT_API_CONNECT_OPTIONS

from ..base import STTProvider, STTConfig
from collections import Counter
from dataclasses import dataclass, field, replace

logger = logging.getLogger(__name__)


class _DiarizedSpeechStream(aws.stt.SpeechStream):
    """Copies AWS speaker/channel labels onto SpeechData.speaker_id."""

    def _streaming_recognize_response_to_speech_data(self, resp):
        if not resp.is_partial:
            print(f"Received streaming response: {resp}")
        data = super()._streaming_recognize_response_to_speech_data(resp)

        speaker_id = None
        if resp.alternatives and resp.alternatives[0].items:
            speakers = [
                s
                for i in resp.alternatives[0].items
                if (s := getattr(i, "speaker", None)) is not None
            ]
            if speakers:
                speaker_id = Counter(speakers).most_common(1)[0][0]  # majority vote
        if speaker_id is None:
            speaker_id = getattr(resp, "channel_id", None)

        if speaker_id is None:
            return data
        return replace(data, speaker_id=str(speaker_id))


class _TranscribeSTT(aws.STT):
    """aws.STT that returns the diarized stream and can supply fresh credentials per stream."""

    def __init__(self, *, credentials_factory=None, **kwargs):
        super().__init__(**kwargs)
        self._credentials_factory = credentials_factory

    def stream(self, *, language=NOT_GIVEN, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        creds = (
            self._credentials_factory()
            if self._credentials_factory
            else self._credentials
        )
        return _DiarizedSpeechStream(
            stt=self,
            conn_options=conn_options,
            opts=self._config,
            credentials=creds,
        )


@dataclass
class RegionHealth:
    """Tracks health status of an AWS region."""

    region: str
    healthy: bool = True
    last_failure: float | None = None
    failure_count: int = 0
    consecutive_failures: int = 0

    def mark_failed(self) -> None:
        """Mark region as unhealthy after a failure."""
        self.healthy = False
        self.last_failure = time.time()
        self.failure_count += 1
        self.consecutive_failures += 1

    def mark_healthy(self) -> None:
        """Mark region as healthy after successful connection."""
        self.healthy = True
        self.consecutive_failures = 0

    def should_retry(self, cooldown_seconds: float) -> bool:
        """Check if enough time has passed to retry an unhealthy region."""
        if self.healthy:
            return True
        if self.last_failure is None:
            return True
        return (time.time() - self.last_failure) >= cooldown_seconds


@dataclass
class AWSTranscribeConfig(STTConfig):
    """Configuration for AWS Transcribe STT.

    Supports all AWS Transcribe streaming features including:
    - Speaker diarization (show_speaker_label)
    - Channel identification for multi-channel audio
    - Language auto-detection (single or multi-language)
    - Custom vocabularies and vocabulary filters
    - Custom language models
    - Partial results stabilization
    """

    # Regional configuration
    regions: list[str] = field(default_factory=lambda: ["us-east-1"])

    # Audio settings
    sample_rate: int = 48000
    encoding: str = "pcm"

    # Language settings
    language_code: str = "en-US"
    identify_language: bool = False
    identify_multiple_languages: bool = False
    language_options: list[str] | None = None
    preferred_language: str | None = None

    # Speaker identification (diarization)
    # Note: Cannot use both show_speaker_label and enable_channel_identification
    show_speaker_label: bool = False
    enable_channel_identification: bool = False
    number_of_channels: int | None = None

    # Vocabulary customization
    vocabulary_name: str | None = None
    vocabulary_names: str | None = None  # Per-language vocabularies
    vocab_filter_name: str | None = None
    vocabulary_filter_names: str | None = None  # Per-language filters
    vocab_filter_method: str = "mask"  # mask | remove | tag

    # Custom language model
    language_model_name: str | None = None

    # Partial results configuration
    enable_partial_results_stabilization: bool = False
    partial_results_stability: str | None = None  # low | medium | high

    # Session tracking
    session_id: str | None = None

    # Pool/failover settings
    health_check_interval: int = 30
    max_retries: int = 3


class AWSTranscribeProvider(STTProvider):
    """AWS Transcribe STT provider with regional failover.

    This provider manages AWS Transcribe streaming with:
    - Multiple AWS regions with round-robin and health tracking
    - Speaker diarization (show_speaker_label) - identifies who said what
    - Channel identification - for multi-channel/stereo audio
    - Single and multi-language detection
    - Custom vocabularies and vocabulary filters
    - Custom language models for domain-specific accuracy
    - Partial results stabilization for smoother interim transcripts
    - Automatic failover on region errors

    Authentication:
    - Uses environment variables by default: AWS_ACCESS_KEY_ID,
      AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION
    - Falls back to boto3 credential chain (IAM roles, instance profiles, etc.)
    """

    def __init__(self, config: AWSTranscribeConfig):
        self.config = config
        self._health: dict[str, RegionHealth] = {}
        self._stt_instances: dict[str, _TranscribeSTT] = {}
        self._current_index: int = 0
        self._lock = Lock()

        # Validate config
        if config.show_speaker_label and config.enable_channel_identification:
            raise ValueError(
                "Cannot use both show_speaker_label and enable_channel_identification. "
                "Choose one based on your audio setup."
            )

        if config.enable_channel_identification and not config.number_of_channels:
            raise ValueError(
                "number_of_channels is required when enable_channel_identification is True"
            )

        # Initialize health tracking for all regions
        for region in config.regions:
            self._health[region] = RegionHealth(region=region)

        logger.info(
            "AWS Transcribe provider initialized with %d region(s): %s",
            len(config.regions),
            ", ".join(config.regions),
        )

        if config.show_speaker_label:
            logger.info("Speaker diarization enabled")
        if config.enable_channel_identification:
            logger.info(
                "Channel identification enabled with %d channels",
                config.number_of_channels,
            )
        if config.identify_language:
            logger.info("Single-language detection enabled")
        elif config.identify_multiple_languages:
            logger.info("Multi-language detection enabled")

    @property
    def name(self) -> str:
        return "aws-transcribe"

    @property
    def provider_string(self) -> str:
        return "aws-transcribe"

    @property
    def supports_speaker_labels(self) -> bool:
        return (
            self.config.show_speaker_label or self.config.enable_channel_identification
        )

    def _get_stt_instance(self, region: str) -> _TranscribeSTT:
        """Get or create STT instance for a region."""
        if region not in self._stt_instances:
            stt_kwargs: dict[str, Any] = {
                "region": region,
                "sample_rate": self.config.sample_rate,
                "encoding": self.config.encoding,
            }

            # Language settings
            if (
                not self.config.identify_language
                and not self.config.identify_multiple_languages
            ):
                stt_kwargs["language"] = self.config.language_code

            # Language detection
            if self.config.identify_language:
                stt_kwargs["identify_language"] = True
                if self.config.language_options:
                    stt_kwargs["language_options"] = ",".join(
                        self.config.language_options
                    )
                if self.config.preferred_language:
                    stt_kwargs["preferred_language"] = self.config.preferred_language
            elif self.config.identify_multiple_languages:
                stt_kwargs["identify_multiple_languages"] = True
                if self.config.language_options:
                    stt_kwargs["language_options"] = ",".join(
                        self.config.language_options
                    )
                if self.config.preferred_language:
                    stt_kwargs["preferred_language"] = self.config.preferred_language

            # Speaker identification (diarization)
            if self.config.show_speaker_label:
                stt_kwargs["show_speaker_label"] = True
            if self.config.enable_channel_identification:
                stt_kwargs["enable_channel_identification"] = True
                if self.config.number_of_channels:
                    stt_kwargs["number_of_channels"] = self.config.number_of_channels

            # Vocabulary customization
            if self.config.vocabulary_name:
                stt_kwargs["vocabulary_name"] = self.config.vocabulary_name
            if self.config.vocabulary_names:
                stt_kwargs["vocabulary_names"] = self.config.vocabulary_names
            if self.config.vocab_filter_name:
                stt_kwargs["vocab_filter_name"] = self.config.vocab_filter_name
                stt_kwargs["vocab_filter_method"] = self.config.vocab_filter_method
            if self.config.vocabulary_filter_names:
                stt_kwargs["vocabulary_filter_names"] = (
                    self.config.vocabulary_filter_names
                )

            # Custom language model
            if self.config.language_model_name:
                stt_kwargs["language_model_name"] = self.config.language_model_name

            # Partial results stabilization
            if self.config.enable_partial_results_stabilization:
                stt_kwargs["enable_partial_results_stabilization"] = True
                if self.config.partial_results_stability:
                    stt_kwargs["partial_results_stability"] = (
                        self.config.partial_results_stability
                    )

            # Session ID
            if self.config.session_id:
                stt_kwargs["session_id"] = self.config.session_id

            self._stt_instances[region] = _TranscribeSTT(**stt_kwargs)
            logger.debug("Created AWS STT instance for region: %s", region)

        return self._stt_instances[region]

    def _get_next_region(self) -> str | None:
        """Get next healthy region using round-robin selection.

        Returns None if no healthy regions are available.
        """
        with self._lock:
            # First pass: try healthy regions
            for i in range(len(self.config.regions)):
                idx = (self._current_index + i) % len(self.config.regions)
                region = self.config.regions[idx]
                health = self._health[region]

                if health.healthy:
                    self._current_index = (idx + 1) % len(self.config.regions)
                    return region

            # Second pass: try regions that have cooled down
            for i in range(len(self.config.regions)):
                idx = (self._current_index + i) % len(self.config.regions)
                region = self.config.regions[idx]
                health = self._health[region]

                if health.should_retry(self.config.health_check_interval):
                    self._current_index = (idx + 1) % len(self.config.regions)
                    logger.info("Retrying previously unhealthy region: %s", region)
                    return region

            return None

    def get_healthy_endpoint_count(self) -> int:
        """Return count of currently healthy regions."""
        return sum(1 for h in self._health.values() if h.healthy)

    def get_endpoint_status(self) -> list[dict]:
        """Get status of all regions for monitoring/logging."""
        return [
            {
                "region": h.region,
                "healthy": h.healthy,
                "failure_count": h.failure_count,
                "consecutive_failures": h.consecutive_failures,
                "last_failure": h.last_failure,
            }
            for h in self._health.values()
        ]

    async def create_stream(self) -> tuple[_DiarizedSpeechStream, str]:
        """Create STT stream using round-robin region selection with failover.

        Attempts to create a stream on the next healthy region. If creation
        fails, marks the region as unhealthy and tries the next region.

        Returns:
            Tuple of (SpeechStream, region_name) from a healthy AWS region.

        Raises:
            RuntimeError: If no healthy regions are available after max_retries.
        """
        attempts = 0
        last_error: Exception | None = None

        while attempts < self.config.max_retries:
            region = self._get_next_region()

            if region is None:
                logger.warning("All AWS regions unhealthy, waiting before retry...")
                await asyncio.sleep(1.0)
                attempts += 1
                continue

            try:
                logger.debug("Getting STT instance for region: %s", region)
                stt_instance = self._get_stt_instance(region)
                logger.debug("Creating stream from STT instance...")
                stream = stt_instance.stream()

                # Mark region healthy on successful stream creation
                self._health[region].mark_healthy()
                logger.info("Created STT stream on AWS region: %s", region)
                return stream, region

            except Exception as e:
                last_error = e
                self._health[region].mark_failed()
                logger.error(
                    "Failed to create stream on %s: %s (type: %s). Trying next region...",
                    region,
                    str(e),
                    type(e).__name__,
                )
                attempts += 1

        # All retries exhausted
        status = self.get_endpoint_status()
        raise RuntimeError(
            f"Failed to create STT stream after {self.config.max_retries} attempts. "
            f"Region status: {status}. Last error: {last_error}"
        )

    def mark_stream_error(self, endpoint_info: str) -> None:
        """Mark a region as failed due to stream error during transcription.

        Call this when a stream fails mid-transcription to update health status.
        """
        if endpoint_info in self._health:
            self._health[endpoint_info].mark_failed()
            logger.warning(
                "Region %s marked unhealthy due to stream error", endpoint_info
            )

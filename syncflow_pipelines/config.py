"""Configuration management using pydantic-settings."""

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from .core.participants import ParticipantResolver

logger = logging.getLogger(__name__)


@dataclass
class LiveKitJoinConfig:
    """LiveKit configuration for join command (built from AppConfig)."""

    url: str
    api_key: str
    api_secret: str


@dataclass
class SyncFlowConfig:
    """SyncFlow API configuration (built from AppConfig)."""

    server_url: str
    project_id: str
    api_key: str
    api_secret: str
    device_name: str
    device_group: str
    rabbitmq_url: str


@dataclass
class S3Config:
    """S3 (or S3-compatible) bucket for pipeline metrics (built from AppConfig)."""

    access_key: str
    secret_key: str
    bucket: str
    region: str | None = None
    endpoint: str | None = None


class LiveKitConfig(BaseSettings):
    """LiveKit server configuration."""

    model_config = SettingsConfigDict(env_prefix="LIVEKIT_")

    url: str = Field(description="LiveKit server WebSocket URL")
    api_key: str = Field(description="LiveKit API key")
    api_secret: str = Field(description="LiveKit API secret")


class RivaConfig(BaseSettings):
    """NVIDIA Riva STT server configuration."""

    model_config = SettingsConfigDict(env_prefix="RIVA_")

    server: str = Field(
        default="localhost:50051",
        description="Riva gRPC server address (host:port)",
    )
    use_ssl: bool = Field(
        default=False,
        description="Whether to use SSL/TLS for Riva connection",
    )
    language_code: str = Field(
        default="en-US",
        description="BCP-47 language code for speech recognition",
    )


class AppConfig(BaseSettings):
    """Main application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
        # CLI overrides rebuild the config from model_dump(), keyed by field name.
        populate_by_name=True,
    )

    # ==========================================================================
    # Common Settings
    # ==========================================================================

    participants: str = Field(
        default="",
        description="Comma-separated list of participant identities to process",
    )

    participants_map: str = Field(
        default="",
        alias="PARTICIPANTS_MAP",
        description=(
            "Participant map JSON file path or http(s) URL mapping identity "
            "prefixes to participant names. Overrides PARTICIPANTS."
        ),
    )

    room: str = Field(
        default="",
        alias="LIVEKIT_ROOM",
        description="Room name to join directly (if empty, runs in worker mode)",
    )

    # LiveKit settings (required for join command, optional for listen command)
    livekit_url: str | None = Field(
        default=None,
        alias="LIVEKIT_URL",
        description="LiveKit server WebSocket URL (required for join command)",
    )
    livekit_api_key: str | None = Field(
        default=None,
        alias="LIVEKIT_API_KEY",
        description="LiveKit API key (required for join command)",
    )
    livekit_api_secret: str | None = Field(
        default=None,
        alias="LIVEKIT_API_SECRET",
        description="LiveKit API secret (required for join command)",
    )

    # ==========================================================================
    # STT (Speech-to-Text) Settings
    # ==========================================================================

    # Provider selection
    stt_provider: str = Field(
        default="riva",
        alias="STT_PROVIDER",
        description="STT provider: riva | aws",
    )

    # --------------------------------------------------------------------------
    # NVIDIA Riva Settings (when stt_provider="riva")
    # --------------------------------------------------------------------------

    riva_server: str = Field(default="localhost:50051", alias="RIVA_SERVER")
    riva_servers: str | None = Field(
        default=None,
        alias="RIVA_SERVERS",
        description="Comma-separated list of Riva servers for round-robin (host:port,host:port,...)",
    )
    riva_use_ssl: bool = Field(default=False, alias="RIVA_USE_SSL")
    riva_language_code: str = Field(default="en-US", alias="RIVA_LANGUAGE_CODE")
    riva_model: str = Field(
        default="",
        alias="RIVA_MODEL",
        description="NVIDIA Riva ASR model name (if empty, uses default)",
    )
    riva_health_check_interval: int = Field(
        default=30,
        alias="RIVA_HEALTH_CHECK_INTERVAL",
        description="Seconds before retrying an unhealthy server",
    )
    riva_max_retries: int = Field(
        default=3,
        alias="RIVA_MAX_RETRIES",
        description="Maximum servers to try before failing",
    )

    # --------------------------------------------------------------------------
    # AWS Credentials Settings (for AWS Transcribe)
    # --------------------------------------------------------------------------

    aws_access_key_id: str | None = Field(
        default=None,
        alias="AWS_ACCESS_KEY_ID",
        description="AWS access key ID (if not set, uses IAM role or environment credentials)",
    )

    aws_secret_access_key: str | None = Field(
        default=None,
        alias="AWS_SECRET_ACCESS_KEY",
        description="AWS secret access key (if not set, uses IAM role or environment credentials)",
    )

    aws_session_token: str | None = Field(
        default=None,
        alias="AWS_SESSION_TOKEN",
        description="AWS session token (if using temporary credentials)",
    )

    # --------------------------------------------------------------------------
    # AWS Transcribe Settings (when stt_provider="aws")
    # --------------------------------------------------------------------------

    # Regional configuration
    aws_region: str = Field(
        default="us-east-1",
        alias="AWS_DEFAULT_REGION",
        description="Default AWS region for Transcribe",
    )
    aws_regions: str | None = Field(
        default=None,
        alias="AWS_REGIONS",
        description="Comma-separated AWS regions for round-robin failover",
    )

    # Language settings
    aws_transcribe_language: str = Field(
        default="en-US",
        alias="AWS_TRANSCRIBE_LANGUAGE",
        description="Language code for AWS Transcribe (e.g., en-US, es-US)",
    )
    aws_transcribe_identify_language: bool = Field(
        default=False,
        alias="AWS_TRANSCRIBE_IDENTIFY_LANGUAGE",
        description="Auto-detect language at session start",
    )
    aws_transcribe_identify_multiple_languages: bool = Field(
        default=False,
        alias="AWS_TRANSCRIBE_IDENTIFY_MULTIPLE_LANGUAGES",
        description="Detect language switches mid-stream",
    )
    aws_transcribe_language_options: str | None = Field(
        default=None,
        alias="AWS_TRANSCRIBE_LANGUAGE_OPTIONS",
        description="Comma-separated candidate languages for detection (2-12 codes)",
    )
    aws_transcribe_preferred_language: str | None = Field(
        default=None,
        alias="AWS_TRANSCRIBE_PREFERRED_LANGUAGE",
        description="Priority language for detection bias",
    )

    # Speaker identification (diarization)
    aws_transcribe_show_speaker_label: bool = Field(
        default=False,
        alias="AWS_TRANSCRIBE_SHOW_SPEAKER_LABEL",
        description="Enable speaker diarization (identifies who said what)",
    )
    aws_transcribe_enable_channel_identification: bool = Field(
        default=False,
        alias="AWS_TRANSCRIBE_ENABLE_CHANNEL_IDENTIFICATION",
        description="Enable multi-channel speaker detection (stereo audio)",
    )
    aws_transcribe_number_of_channels: int | None = Field(
        default=None,
        alias="AWS_TRANSCRIBE_NUMBER_OF_CHANNELS",
        description="Number of audio channels (required if channel identification enabled)",
    )

    # Vocabulary customization
    aws_transcribe_vocabulary_name: str | None = Field(
        default=None,
        alias="AWS_TRANSCRIBE_VOCABULARY_NAME",
        description="Custom vocabulary name for improved accuracy",
    )
    aws_transcribe_vocabulary_names: str | None = Field(
        default=None,
        alias="AWS_TRANSCRIBE_VOCABULARY_NAMES",
        description="Per-language vocabularies mapping",
    )
    aws_transcribe_vocab_filter_name: str | None = Field(
        default=None,
        alias="AWS_TRANSCRIBE_VOCAB_FILTER_NAME",
        description="Vocabulary filter name for word filtering",
    )
    aws_transcribe_vocabulary_filter_names: str | None = Field(
        default=None,
        alias="AWS_TRANSCRIBE_VOCABULARY_FILTER_NAMES",
        description="Per-language vocabulary filters mapping",
    )
    aws_transcribe_vocab_filter_method: str = Field(
        default="mask",
        alias="AWS_TRANSCRIBE_VOCAB_FILTER_METHOD",
        description="Filter method: mask | remove | tag",
    )

    # Custom language model
    aws_transcribe_language_model_name: str | None = Field(
        default=None,
        alias="AWS_TRANSCRIBE_LANGUAGE_MODEL_NAME",
        description="Custom language model for domain-specific accuracy",
    )

    # Partial results stabilization
    aws_transcribe_enable_partial_results_stabilization: bool = Field(
        default=False,
        alias="AWS_TRANSCRIBE_ENABLE_PARTIAL_RESULTS_STABILIZATION",
        description="Stabilize interim transcription results",
    )
    aws_transcribe_partial_results_stability: str | None = Field(
        default=None,
        alias="AWS_TRANSCRIBE_PARTIAL_RESULTS_STABILITY",
        description="Stability level: low | medium | high",
    )

    # Pool/failover settings
    aws_health_check_interval: int = Field(
        default=30,
        alias="AWS_HEALTH_CHECK_INTERVAL",
        description="Seconds before retrying an unhealthy region",
    )
    aws_max_retries: int = Field(
        default=3,
        alias="AWS_MAX_RETRIES",
        description="Maximum regions to try before failing",
    )

    # ==========================================================================
    # Vision Pipeline Settings
    # ==========================================================================

    vision_pipeline: str = Field(
        default="face_emotion",
        alias="VISION_PIPELINE",
        description="Vision pipeline type: face | emotion | face_emotion",
    )
    vision_fps: float = Field(
        default=5.0,
        alias="VISION_FPS",
        description="Target FPS for vision processing (frames per second)",
    )
    vision_mode: str = Field(
        default="embedded",
        alias="VISION_MODE",
        description="Vision mode: embedded (local models) | service (remote API)",
    )

    # Face detection settings
    face_detector_model: str = Field(
        default="retinaface",
        alias="FACE_DETECTOR_MODEL",
        description="Face detection model name",
    )
    face_detector_weights: str = Field(
        default="mobilenet0.25",
        alias="FACE_DETECTOR_WEIGHTS",
        description="Face detector weights: mobilenet0.25 | resnet50",
    )
    face_detector_device: str = Field(
        default="auto",
        alias="FACE_DETECTOR_DEVICE",
        description="Device for face detection: auto | cpu | cuda | mps",
    )
    face_detector_devices: str | None = Field(
        default=None,
        alias="FACE_DETECTOR_DEVICES",
        description="Comma-separated devices for round-robin load balancing (e.g., cuda:0,cuda:1)",
    )
    face_detector_pool_size: int = Field(
        default=1,
        alias="FACE_DETECTOR_POOL_SIZE",
        description="Number of face detector instances for load balancing (distributed across devices)",
    )
    face_detector_runtime: str = Field(
        default="auto",
        alias="FACE_DETECTOR_RUNTIME",
        description="Runtime for face detection: auto | torch | torchscript | onnx | trt",
    )
    face_detector_conf: float = Field(
        default=0.5,
        alias="FACE_DETECTOR_CONF",
        description="Face detection confidence threshold",
    )
    face_detector_nms: float = Field(
        default=0.4,
        alias="FACE_DETECTOR_NMS",
        description="Face detection NMS IoU threshold",
    )
    face_service_url: str | None = Field(
        default=None,
        alias="FACE_SERVICE_URL",
        description="URL for remote face detection service (service mode)",
    )
    face_service_urls: str | None = Field(
        default=None,
        alias="FACE_SERVICE_URLS",
        description="Comma-separated URLs for multi-endpoint face detection (e.g., http://gpu0:8001,http://gpu1:8001)",
    )
    face_stream_target_fps: float = Field(
        default=30.0,
        alias="FACE_STREAM_TARGET_FPS",
        description="Target FPS for FaceStream auto-scaling",
    )
    face_stream_target_latency_ms: int = Field(
        default=150,
        alias="FACE_STREAM_TARGET_LATENCY_MS",
        description="Target latency in ms for FaceStream auto-scaling",
    )
    face_stream_max_inflight: int = Field(
        default=64,
        alias="FACE_STREAM_MAX_INFLIGHT",
        description="Maximum concurrent frames in flight",
    )

    # Emotion detection settings
    emotion_model: str = Field(
        default="hsemotion",
        alias="EMOTION_MODEL",
        description="Emotion detection model name",
    )
    emotion_weights: str = Field(
        default="enet_b0_8_best_vgaf",
        alias="EMOTION_WEIGHTS",
        description="Emotion model weights: enet_b0_8_best_vgaf | enet_b0_8_best_afew | enet_b2_8 | enet_b0_8_va_mtl",
    )
    emotion_device: str = Field(
        default="auto",
        alias="EMOTION_DEVICE",
        description="Device for emotion detection: auto | cpu | cuda | mps",
    )
    emotion_devices: str | None = Field(
        default=None,
        alias="EMOTION_DEVICES",
        description="Comma-separated devices for round-robin load balancing (e.g., cuda:0,cuda:1)",
    )
    emotion_pool_size: int = Field(
        default=1,
        alias="EMOTION_POOL_SIZE",
        description="Number of emotion recognizer instances for load balancing (distributed across devices)",
    )
    emotion_runtime: str = Field(
        default="auto",
        alias="EMOTION_RUNTIME",
        description="Runtime for emotion detection: auto | torch | torchscript | onnx | trt",
    )
    emotion_batch_max: int = Field(
        default=16,
        alias="EMOTION_BATCH_MAX",
        description="Maximum faces per forward pass for emotion detection",
    )
    emotion_service_url: str | None = Field(
        default=None,
        alias="EMOTION_SERVICE_URL",
        description="URL for remote emotion detection service (service mode)",
    )
    emotion_service_urls: str | None = Field(
        default=None,
        alias="EMOTION_SERVICE_URLS",
        description="Comma-separated URLs for multi-endpoint emotion detection (e.g., http://gpu0:8002,http://gpu1:8002)",
    )
    emotion_stream_target_fps: float = Field(
        default=30.0,
        alias="EMOTION_STREAM_TARGET_FPS",
        description="Target FPS for EmotionStream auto-scaling",
    )
    emotion_stream_target_latency_ms: int = Field(
        default=150,
        alias="EMOTION_STREAM_TARGET_LATENCY_MS",
        description="Target latency in ms for EmotionStream auto-scaling",
    )
    emotion_stream_max_inflight: int = Field(
        default=64,
        alias="EMOTION_STREAM_MAX_INFLIGHT",
        description="Maximum concurrent frames in flight for emotion detection",
    )

    # ==========================================================================
    # SyncFlow API Settings (for listen command)
    # ==========================================================================

    syncflow_server_url: str | None = Field(
        default=None,
        alias="SYNCFLOW_SERVER_URL",
        description="SyncFlow API server URL",
    )
    syncflow_project_id: str | None = Field(
        default=None,
        alias="SYNCFLOW_PROJECT_ID",
        description="SyncFlow project ID",
    )
    syncflow_api_key: str | None = Field(
        default=None,
        alias="SYNCFLOW_API_KEY",
        description="SyncFlow API key",
    )
    syncflow_api_secret: str | None = Field(
        default=None,
        alias="SYNCFLOW_API_SECRET",
        description="SyncFlow API secret",
    )
    syncflow_device_name: str = Field(
        default="pipeline-agent",
        alias="SYNCFLOW_DEVICE_NAME",
        description="Device name for SyncFlow registration",
    )
    syncflow_device_group: str = Field(
        default="pipeline-agents",
        alias="SYNCFLOW_DEVICE_GROUP",
        description="Device group for SyncFlow registration",
    )

    # RabbitMQ configuration (for listen command)
    rabbitmq_url: str = Field(
        default="",
        alias="RABBITMQ_URL",
        description="RabbitMQ connection URL (amqps://user:pass@host:port/vhost)",
    )

    # ==========================================================================
    # Pipeline Metrics Settings
    # ==========================================================================

    metrics_enabled: bool = Field(
        default=True,
        alias="METRICS_ENABLED",
        description="Record pipeline metrics and upload them at session end",
    )
    metrics_sample_interval: float = Field(
        default=5.0,
        alias="METRICS_SAMPLE_INTERVAL",
        description="Seconds between system/network metric samples",
    )
    metrics_output_dir: str = Field(
        default="./data/metrics",
        alias="METRICS_OUTPUT_DIR",
        description="Local directory for metrics (explicit mode, or when S3 upload fails)",
    )
    s3_access_key: str | None = Field(default=None, alias="S3_ACCESS_KEY")
    s3_secret_key: str | None = Field(default=None, alias="S3_SECRET_KEY")
    s3_endpoint: str | None = Field(
        default=None,
        alias="S3_ENDPOINT",
        description="S3-compatible endpoint URL (empty for AWS S3)",
    )
    s3_region: str | None = Field(default=None, alias="S3_REGION")
    s3_bucket: str | None = Field(default=None, alias="S3_BUCKET")

    # ==========================================================================
    # Helper Methods
    # ==========================================================================

    def get_s3_config(self) -> S3Config | None:
        """Build S3Config if the access key, secret key and bucket are set."""
        if not all([self.s3_access_key, self.s3_secret_key, self.s3_bucket]):
            return None
        return S3Config(
            access_key=self.s3_access_key,
            secret_key=self.s3_secret_key,
            bucket=self.s3_bucket,
            region=self.s3_region or None,
            endpoint=self.s3_endpoint or None,
        )

    def get_participant_list(self) -> list[str]:
        """Parse comma-separated participants into a list."""
        if not self.participants:
            return []
        return [p.strip() for p in self.participants.split(",") if p.strip()]

    def get_participant_set(self) -> set[str]:
        """Parse comma-separated participants into a set for fast lookup."""
        return set(self.get_participant_list())

    def build_participant_resolver(self) -> "ParticipantResolver":
        """Build the participant resolver from PARTICIPANTS_MAP or PARTICIPANTS.

        Raises:
            ParticipantMapError: If PARTICIPANTS_MAP is set but cannot be loaded
        """
        # Imported here: core/__init__ imports syncflow_service, which imports config.
        from .core.participants import ParticipantResolver, load_participant_map

        if self.participants_map:
            if self.participants:
                logger.warning(
                    "Both PARTICIPANTS_MAP and PARTICIPANTS are set; "
                    "PARTICIPANTS is ignored"
                )
            mapping = load_participant_map(self.participants_map)
            return ParticipantResolver.from_map(mapping, source=self.participants_map)
        return ParticipantResolver.from_identities(self.get_participant_list())

    def get_riva_server_list(self) -> list[str]:
        """Parse RIVA_SERVERS or fall back to single RIVA_SERVER."""
        if self.riva_servers:
            return [s.strip() for s in self.riva_servers.split(",") if s.strip()]
        return [self.riva_server]

    def get_aws_regions(self) -> list[str]:
        """Parse AWS_REGIONS or fall back to single AWS_DEFAULT_REGION."""
        if self.aws_regions:
            return [r.strip() for r in self.aws_regions.split(",") if r.strip()]
        return [self.aws_region]

    def get_aws_language_options(self) -> list[str] | None:
        """Parse AWS_TRANSCRIBE_LANGUAGE_OPTIONS into list."""
        if self.aws_transcribe_language_options:
            return [
                lang.strip()
                for lang in self.aws_transcribe_language_options.split(",")
                if lang.strip()
            ]
        return None

    def get_face_detector_devices(self) -> list[str]:
        """Parse FACE_DETECTOR_DEVICES or fall back to single FACE_DETECTOR_DEVICE."""
        if self.face_detector_devices:
            return [
                d.strip() for d in self.face_detector_devices.split(",") if d.strip()
            ]
        return [self.face_detector_device]

    def get_emotion_devices(self) -> list[str]:
        """Parse EMOTION_DEVICES or fall back to single EMOTION_DEVICE."""
        if self.emotion_devices:
            return [d.strip() for d in self.emotion_devices.split(",") if d.strip()]
        return [self.emotion_device]

    def get_face_service_urls(self) -> list[str]:
        """Parse FACE_SERVICE_URLS or fall back to single FACE_SERVICE_URL."""
        if self.face_service_urls:
            return [u.strip() for u in self.face_service_urls.split(",") if u.strip()]
        if self.face_service_url:
            return [self.face_service_url]
        return []

    def get_emotion_service_urls(self) -> list[str]:
        """Parse EMOTION_SERVICE_URLS or fall back to single EMOTION_SERVICE_URL."""
        if self.emotion_service_urls:
            return [
                u.strip() for u in self.emotion_service_urls.split(",") if u.strip()
            ]
        if self.emotion_service_url:
            return [self.emotion_service_url]
        return []

    def get_livekit_config(self) -> LiveKitJoinConfig | None:
        """Build LiveKitJoinConfig if all required fields are present."""
        if all([self.livekit_url, self.livekit_api_key, self.livekit_api_secret]):
            return LiveKitJoinConfig(
                url=self.livekit_url,
                api_key=self.livekit_api_key,
                api_secret=self.livekit_api_secret,
            )
        return None

    def require_livekit_config(self) -> LiveKitJoinConfig:
        """Get LiveKit config or raise an error if not configured.

        Use this for the join command where LiveKit settings are required.
        """
        config = self.get_livekit_config()
        if config is None:
            missing = []
            if not self.livekit_url:
                missing.append("LIVEKIT_URL")
            if not self.livekit_api_key:
                missing.append("LIVEKIT_API_KEY")
            if not self.livekit_api_secret:
                missing.append("LIVEKIT_API_SECRET")
            raise ValueError(
                f"LiveKit configuration required for join command. "
                f"Missing: {', '.join(missing)}"
            )
        return config

    def get_syncflow_config(self) -> SyncFlowConfig | None:
        """Build SyncFlowConfig if all required fields are present."""
        if all(
            [
                self.syncflow_server_url,
                self.syncflow_project_id,
                self.syncflow_api_key,
                self.syncflow_api_secret,
                self.rabbitmq_url,
            ]
        ):
            return SyncFlowConfig(
                server_url=self.syncflow_server_url,
                project_id=self.syncflow_project_id,
                api_key=self.syncflow_api_key,
                api_secret=self.syncflow_api_secret,
                device_name=self.syncflow_device_name,
                device_group=self.syncflow_device_group,
                rabbitmq_url=self.rabbitmq_url,
            )
        return None


def load_config(env_file: str = ".env") -> AppConfig:
    """Load configuration from environment file."""
    return AppConfig(_env_file=env_file)

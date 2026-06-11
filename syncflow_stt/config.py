"""Configuration management using pydantic-settings."""

from dataclasses import dataclass

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    )

    participants: str = Field(
        default="",
        description="Comma-separated list of participant identities to transcribe",
    )

    room: str = Field(
        default="",
        alias="LIVEKIT_ROOM",
        description="Room name to join directly (if empty, runs in worker mode)",
    )

    livekit_url: str = Field(alias="LIVEKIT_URL")
    livekit_api_key: str = Field(alias="LIVEKIT_API_KEY")
    livekit_api_secret: str = Field(alias="LIVEKIT_API_SECRET")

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

    # SyncFlow API configuration (for listen-session command)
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
        default="stt-agent",
        alias="SYNCFLOW_DEVICE_NAME",
        description="Device name for SyncFlow registration",
    )
    syncflow_device_group: str = Field(
        default="stt-agents",
        alias="SYNCFLOW_DEVICE_GROUP",
        description="Device group for SyncFlow registration",
    )

    # RabbitMQ configuration (for listen-session command)
    rabbitmq_url: str = Field(
        default="",
        alias="RABBITMQ_URL",
        description="RabbitMQ connection URL (amqps://user:pass@host:port/vhost)",
    )

    def get_participant_list(self) -> list[str]:
        """Parse comma-separated participants into a list."""
        if not self.participants:
            return []
        return [p.strip() for p in self.participants.split(",") if p.strip()]

    def get_participant_set(self) -> set[str]:
        """Parse comma-separated participants into a set for fast lookup."""
        return set(self.get_participant_list())

    def get_riva_server_list(self) -> list[str]:
        """Parse RIVA_SERVERS or fall back to single RIVA_SERVER."""
        if self.riva_servers:
            return [s.strip() for s in self.riva_servers.split(",") if s.strip()]
        return [self.riva_server]

    def get_syncflow_config(self) -> SyncFlowConfig | None:
        """Build SyncFlowConfig if all required fields are present."""
        if all([
            self.syncflow_server_url,
            self.syncflow_project_id,
            self.syncflow_api_key,
            self.syncflow_api_secret,
            self.rabbitmq_url,
        ]):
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

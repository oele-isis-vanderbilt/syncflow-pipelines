"""Configuration management using pydantic-settings."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    riva_use_ssl: bool = Field(default=False, alias="RIVA_USE_SSL")
    riva_language_code: str = Field(default="en-US", alias="RIVA_LANGUAGE_CODE")
    riva_model: str = Field(
        default="",
        alias="RIVA_MODEL",
        description="NVIDIA Riva ASR model name (if empty, uses default)",
    )

    def get_participant_list(self) -> list[str]:
        """Parse comma-separated participants into a list."""
        if not self.participants:
            return []
        return [p.strip() for p in self.participants.split(",") if p.strip()]

    def get_participant_set(self) -> set[str]:
        """Parse comma-separated participants into a set for fast lookup."""
        return set(self.get_participant_list())


def load_config(env_file: str = ".env") -> AppConfig:
    """Load configuration from environment file."""
    return AppConfig(_env_file=env_file)

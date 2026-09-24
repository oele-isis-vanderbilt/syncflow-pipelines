"""Factory for creating STT providers based on configuration."""

import logging
from typing import TYPE_CHECKING

from .base import STTProvider

if TYPE_CHECKING:
    from ..config import AppConfig

logger = logging.getLogger(__name__)


class STTProviderFactory:
    """Factory for creating STT providers from configuration.

    Supported providers:
    - riva: NVIDIA Riva STT (requires livekit-agents[nvidia])
    - aws: AWS Transcribe (requires livekit-plugins-aws)
    """

    @staticmethod
    def create(config: "AppConfig") -> STTProvider:
        """Create STT provider based on configuration.

        Args:
            config: Application configuration with STT settings.

        Returns:
            Configured STT provider instance.

        Raises:
            ValueError: If provider type is unknown.
            ImportError: If provider dependencies are not installed.
        """
        provider_type = config.stt_provider.lower()

        if provider_type == "riva":
            return STTProviderFactory._create_riva_provider(config)
        elif provider_type == "aws":
            return STTProviderFactory._create_aws_provider(config)
        else:
            raise ValueError(
                f"Unknown STT provider: {provider_type}. Supported providers: riva, aws"
            )

    @staticmethod
    def _create_riva_provider(config: "AppConfig") -> STTProvider:
        """Create NVIDIA Riva provider."""
        try:
            from .providers.riva import RivaProvider, RivaConfig
        except ImportError as e:
            raise ImportError(
                "NVIDIA Riva dependencies not installed. "
                "Run: pip install syncflow-pipelines[stt]"
            ) from e

        riva_config = RivaConfig(
            servers=config.get_riva_server_list(),
            use_ssl=config.riva_use_ssl,
            language_code=config.riva_language_code,
            model=config.riva_model if config.riva_model else None,
            health_check_interval=config.riva_health_check_interval,
            max_retries=config.riva_max_retries,
        )

        logger.info(
            "Creating NVIDIA Riva provider with %d server(s): %s",
            len(riva_config.servers),
            ", ".join(riva_config.servers),
        )

        return RivaProvider(riva_config)

    @staticmethod
    def _create_aws_provider(config: "AppConfig") -> STTProvider:
        """Create AWS Transcribe provider."""
        try:
            from .providers.aws import AWSTranscribeProvider, AWSTranscribeConfig
        except ImportError as e:
            raise ImportError(
                "AWS Transcribe dependencies not installed. "
                "Run: pip install syncflow-pipelines[aws]"
            ) from e

        aws_config = AWSTranscribeConfig(
            regions=config.get_aws_regions(),
            language_code=config.aws_transcribe_language,
            identify_language=config.aws_transcribe_identify_language,
            identify_multiple_languages=config.aws_transcribe_identify_multiple_languages,
            language_options=config.get_aws_language_options(),
            preferred_language=config.aws_transcribe_preferred_language,
            show_speaker_label=config.aws_transcribe_show_speaker_label,
            enable_channel_identification=config.aws_transcribe_enable_channel_identification,
            number_of_channels=config.aws_transcribe_number_of_channels,
            vocabulary_name=config.aws_transcribe_vocabulary_name,
            vocabulary_names=config.aws_transcribe_vocabulary_names,
            vocab_filter_name=config.aws_transcribe_vocab_filter_name,
            vocabulary_filter_names=config.aws_transcribe_vocabulary_filter_names,
            vocab_filter_method=config.aws_transcribe_vocab_filter_method,
            language_model_name=config.aws_transcribe_language_model_name,
            enable_partial_results_stabilization=config.aws_transcribe_enable_partial_results_stabilization,
            partial_results_stability=config.aws_transcribe_partial_results_stability,
            health_check_interval=config.aws_health_check_interval,
            max_retries=config.aws_max_retries,
        )

        logger.info(
            "Creating AWS Transcribe provider with %d region(s): %s",
            len(aws_config.regions),
            ", ".join(aws_config.regions),
        )

        return AWSTranscribeProvider(aws_config)

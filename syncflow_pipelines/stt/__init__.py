"""Speech-to-text pipeline with pluggable STT providers.

Supported providers:
- nvidia-riva: NVIDIA Riva STT (default)
- aws-transcribe: AWS Transcribe (with speaker diarization support)
"""

from .agent import TranscriptionAgent, create_entrypoint
from .base import STTProvider, STTConfig
from .factory import STTProviderFactory
from .riva_pool import RivaServerPool  # Kept for backward compatibility
from .syncflow_agent import SyncFlowAgentRunner

__all__ = [
    # Agent
    "TranscriptionAgent",
    "create_entrypoint",
    "SyncFlowAgentRunner",
    # Provider abstraction
    "STTProvider",
    "STTConfig",
    "STTProviderFactory",
    # Legacy (backward compatibility)
    "RivaServerPool",
]

# Conditionally export provider implementations
try:
    from .providers.riva import RivaProvider, RivaConfig

    __all__.extend(["RivaProvider", "RivaConfig"])
except ImportError:
    pass

try:
    from .providers.aws import AWSTranscribeProvider, AWSTranscribeConfig

    __all__.extend(["AWSTranscribeProvider", "AWSTranscribeConfig"])
except ImportError:
    pass

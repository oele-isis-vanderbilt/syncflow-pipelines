"""STT provider implementations."""

from .riva import RivaProvider, RivaConfig

__all__ = [
    "RivaProvider",
    "RivaConfig",
]

# Conditionally export AWS provider if dependencies are available
try:
    from .aws import AWSTranscribeProvider, AWSTranscribeConfig

    __all__.extend(["AWSTranscribeProvider", "AWSTranscribeConfig"])
except ImportError:
    pass

"""Participant filtering and identity-to-name resolution.

A participant map is a JSON object mapping LiveKit identity prefixes to
real participant names, e.g. ``{"LAPTOP01-": "Alice"}``. It can be loaded
from a local file or an HTTP(S) URL.
"""

import json
import logging
import urllib.error
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)


class ParticipantMapError(Exception):
    """Raised when a participant map cannot be loaded or is invalid."""


def load_participant_map(source: str, timeout: float = 10.0) -> dict[str, str]:
    """Load a participant map from a file path or an http(s) URL.

    Args:
        source: Local file path or http(s) URL returning the JSON map
        timeout: HTTP request timeout in seconds

    Returns:
        Mapping of identity prefix to participant name

    Raises:
        ParticipantMapError: If the map cannot be read or is invalid
    """
    source = source.strip()
    if source.startswith(("http://", "https://")):
        try:
            with urllib.request.urlopen(source, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise ParticipantMapError(
                f"Failed to fetch participant map from {source}: {e}"
            ) from e
    else:
        path = Path(source).expanduser()
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as e:
            raise ParticipantMapError(
                f"Failed to read participant map file {path}: {e}"
            ) from e

    # Don't include the content in errors: the map may come from a secret.
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ParticipantMapError(
            f"Participant map from {source} is not valid JSON "
            f"(line {e.lineno}, column {e.colno})"
        ) from e

    return _validate_map(data, source)


def _validate_map(data: object, source: str) -> dict[str, str]:
    """Validate that data is a non-empty {str: str} mapping."""
    if not isinstance(data, dict):
        raise ParticipantMapError(
            f"Participant map from {source} must be a JSON object"
        )

    mapping: dict[str, str] = {}
    for key, value in data.items():
        if not isinstance(value, str) or not key.strip() or not value.strip():
            raise ParticipantMapError(
                f"Participant map from {source} must map non-empty string "
                "prefixes to non-empty string names"
            )
        mapping[key.strip()] = value.strip()

    if not mapping:
        raise ParticipantMapError(f"Participant map from {source} is empty")
    return mapping


class ParticipantResolver:
    """Decides which participants to process and what to call them.

    In prefix mode (built from a participant map), an identity matches the
    longest map key it starts with and resolves to that key's name. In exact
    mode (built from a plain identity list), an identity matches only itself
    and resolves to itself.
    """

    def __init__(self, mapping: dict[str, str], prefix: bool, source: str):
        self._prefix = prefix
        self.source = source
        # Longest prefixes first so "LAPTOP10-" wins over "LAPTOP1".
        self._entries = sorted(mapping.items(), key=lambda kv: len(kv[0]), reverse=True)
        self._mapping = mapping

    @classmethod
    def from_map(cls, mapping: dict[str, str], source: str) -> "ParticipantResolver":
        """Create a prefix-matching resolver from a participant map."""
        return cls(mapping, prefix=True, source=source)

    @classmethod
    def from_identities(
        cls, identities: list[str], source: str = "PARTICIPANTS"
    ) -> "ParticipantResolver":
        """Create an exact-matching resolver from a list of identities."""
        return cls({i: i for i in identities}, prefix=False, source=source)

    def resolve(self, identity: str) -> str | None:
        """Return the participant name for an identity, or None if not targeted."""
        if not self._prefix:
            return self._mapping.get(identity)
        for key, name in self._entries:
            if identity.startswith(key):
                return name
        return None

    def __contains__(self, identity: object) -> bool:
        return isinstance(identity, str) and self.resolve(identity) is not None

    def __len__(self) -> int:
        return len(self._mapping)

    def describe(self) -> str:
        """Human-readable summary for startup output and logs."""
        if not self._prefix:
            return ", ".join(self._mapping)
        entries = ", ".join(f"{k}* -> {v}" for k, v in self._mapping.items())
        return f"{entries} (from {self.source})"

    def __str__(self) -> str:
        return self.describe()

    def label(self, identity: str) -> str:
        """Format an identity for logs, including its resolved name if different."""
        name = self.resolve(identity)
        if name is None or name == identity:
            return identity
        return f"{name} ({identity})"

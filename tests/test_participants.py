"""Tests for participant map loading and identity resolution."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from syncflow_pipelines.config import AppConfig
from syncflow_pipelines.core.artifacts import TranscriptArtifact
from syncflow_pipelines.core.participants import (
    ParticipantMapError,
    ParticipantResolver,
    load_participant_map,
)


# =============================================================================
# Resolver
# =============================================================================


def test_prefix_match_resolves_name():
    resolver = ParticipantResolver.from_map({"LAPTOP01-": "Alice"}, source="test")
    assert resolver.resolve("LAPTOP01-a8f3") == "Alice"
    assert "LAPTOP01-a8f3" in resolver


def test_non_matching_identity_is_not_targeted():
    resolver = ParticipantResolver.from_map({"LAPTOP01-": "Alice"}, source="test")
    assert resolver.resolve("LAPTOP02-a8f3") is None
    assert "LAPTOP02-a8f3" not in resolver
    assert "stt-agent-room" not in resolver


def test_longest_prefix_wins():
    resolver = ParticipantResolver.from_map(
        {"LAPTOP1": "Short", "LAPTOP10-": "Long"}, source="test"
    )
    assert resolver.resolve("LAPTOP10-xyz") == "Long"
    assert resolver.resolve("LAPTOP1-xyz") == "Short"


def test_exact_mode_from_identities():
    resolver = ParticipantResolver.from_identities(["user1", "user2"])
    assert resolver.resolve("user1") == "user1"
    assert resolver.resolve("user10") is None
    assert len(resolver) == 2


def test_label_includes_identity_when_name_differs():
    resolver = ParticipantResolver.from_map({"LAPTOP01-": "Alice"}, source="test")
    assert resolver.label("LAPTOP01-a8f3") == "Alice (LAPTOP01-a8f3)"
    exact = ParticipantResolver.from_identities(["user1"])
    assert exact.label("user1") == "user1"


# =============================================================================
# Loading
# =============================================================================


def _write(tmp_path, content: str):
    path = tmp_path / "map.json"
    path.write_text(content)
    return str(path)


def test_load_from_file_strips_whitespace(tmp_path):
    source = _write(tmp_path, json.dumps({" LAPTOP01- ": " Alice "}))
    assert load_participant_map(source) == {"LAPTOP01-": "Alice"}


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        json.dumps(["LAPTOP01-"]),
        json.dumps({}),
        json.dumps({"LAPTOP01-": 1}),
        json.dumps({"LAPTOP01-": ""}),
        json.dumps({" ": "Alice"}),
    ],
)
def test_invalid_map_raises(tmp_path, content):
    with pytest.raises(ParticipantMapError):
        load_participant_map(_write(tmp_path, content))


def test_invalid_json_error_does_not_echo_content(tmp_path):
    with pytest.raises(ParticipantMapError) as exc_info:
        load_participant_map(_write(tmp_path, '{"LAPTOP01-": "Secret Name"'))
    assert "Secret Name" not in str(exc_info.value)


def test_missing_file_raises(tmp_path):
    with pytest.raises(ParticipantMapError):
        load_participant_map(str(tmp_path / "missing.json"))


@pytest.fixture
def http_server():
    """Serve a participant map at /map.json; any other path returns 404."""
    body = json.dumps({"LAPTOP01-": "Alice"}).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/map.json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_load_from_url(http_server):
    assert load_participant_map(f"{http_server}/map.json") == {"LAPTOP01-": "Alice"}


def test_url_error_status_raises(http_server):
    with pytest.raises(ParticipantMapError):
        load_participant_map(f"{http_server}/missing.json")


# =============================================================================
# Config integration
# =============================================================================


def test_map_overrides_participants(tmp_path):
    source = _write(tmp_path, json.dumps({"LAPTOP01-": "Alice"}))
    config = AppConfig(_env_file=None, participants="user1", participants_map=source)
    resolver = config.build_participant_resolver()
    assert resolver.resolve("LAPTOP01-x") == "Alice"
    assert resolver.resolve("user1") is None


def test_participants_used_without_map():
    config = AppConfig(_env_file=None, participants="user1, user2", participants_map="")
    resolver = config.build_participant_resolver()
    assert resolver.resolve("user2") == "user2"


def test_artifact_carries_name_and_identity():
    artifact = TranscriptArtifact.create(
        participant_id="Alice",
        participant_identity="LAPTOP01-a8f3",
        transcript="hello",
        confidence=0.9,
        is_final=True,
        audio_start_time=0.0,
        audio_end_time=1.0,
        language_code="en-US",
    )
    data = json.loads(artifact.to_json())
    assert data["participant_id"] == "Alice"
    assert data["participant_identity"] == "LAPTOP01-a8f3"

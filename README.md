# SyncFlow TTS

A LiveKit STT (Speech-to-Text) transcription service using NVIDIA Riva for real-time audio transcription.

## Features

- **Real-time transcription** of LiveKit room participants using NVIDIA Riva STT
- **Participant filtering** - transcribe only specific participants by identity
- **Dynamic participant monitoring** - automatically handles participants joining/leaving
- **Two operation modes**:
  - **Worker mode**: Registers with LiveKit and waits for job dispatch
  - **Explicit mode**: Joins a specific room directly
- **Standardized artifact output** - publishes transcripts to `agent-artifacts` topic with comprehensive metadata
- **LiveKit track timestamps** - precise timing synchronization with audio streams

## Installation

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -e .
```

## Configuration

Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `LIVEKIT_URL` | Yes | LiveKit server WebSocket URL |
| `LIVEKIT_API_KEY` | Yes | LiveKit API key |
| `LIVEKIT_API_SECRET` | Yes | LiveKit API secret |
| `RIVA_SERVER` | No | Riva gRPC server address (default: `localhost:50051`) |
| `RIVA_USE_SSL` | No | Use SSL/TLS for Riva (default: `false`) |
| `RIVA_LANGUAGE_CODE` | No | BCP-47 language code (default: `en-US`) |
| `PARTICIPANTS` | Yes | Comma-separated participant identities to transcribe |
| `LIVEKIT_ROOM` | No | Room name for explicit mode (if unset, runs in worker mode) |

## Usage

### Validate Configuration

```bash
syncflow-tts validate
```

### Start in Worker Mode

Worker mode registers with LiveKit and waits for job dispatch:

```bash
syncflow-tts start --participants "user1,user2,user3"
```

### Start in Explicit Mode

Explicit mode joins a specific room directly:

```bash
syncflow-tts start --room my-room --participants "user1,user2"
```

### CLI Options

```
syncflow-tts start [OPTIONS]

Options:
  -e, --env-file TEXT      Path to environment file [default: .env]
  -p, --participants TEXT  Override PARTICIPANTS env var
  -r, --room TEXT          Room name for explicit mode
  -l, --log-level TEXT     Logging level [default: INFO]
```

## Transcript Artifact Schema

Transcripts are published to the `agent-artifacts` LiveKit topic as JSON:

```json
{
  "topic": "agent-artifacts",
  "kind": "transcript",
  "provider": "nvidia-riva",
  "timestamp_utc": "2024-01-15T10:30:00.000000Z",
  "participant_id": "user123",
  "track_id": "TR_abc123",
  "room_name": "my-room",
  "audio_start_time": 1.5,
  "audio_end_time": 3.2,
  "track_timestamp_start": 1500000,
  "track_timestamp_end": 3200000,
  "track_timestamp_start_utc": "2024-01-15T10:30:01.500000Z",
  "track_timestamp_end_utc": "2024-01-15T10:30:03.200000Z",
  "transcript": "Hello, this is a test transcript.",
  "confidence": 0.95,
  "is_final": true,
  "language_code": "en-US",
  "words": [
    {
      "word": "Hello",
      "start_time": 0.0,
      "end_time": 0.3,
      "confidence": 0.98
    }
  ]
}
```

### Artifact Fields

| Field | Type | Description |
|-------|------|-------------|
| `topic` | string | LiveKit topic (`agent-artifacts`) |
| `kind` | string | Artifact type (`transcript`) |
| `provider` | string | STT provider (`nvidia-riva`) |
| `timestamp_utc` | datetime | When artifact was created |
| `participant_id` | string | LiveKit participant identity |
| `track_id` | string | Audio track ID |
| `room_name` | string | LiveKit room name |
| `audio_start_time` | float | Segment start (seconds from stream start) |
| `audio_end_time` | float | Segment end (seconds from stream start) |
| `track_timestamp_start` | int | LiveKit track timestamp at start (microseconds) |
| `track_timestamp_end` | int | LiveKit track timestamp at end (microseconds) |
| `track_timestamp_start_utc` | datetime | UTC time at segment start |
| `track_timestamp_end_utc` | datetime | UTC time at segment end |
| `transcript` | string | Transcribed text |
| `confidence` | float | Confidence score (0.0-1.0) |
| `is_final` | bool | Final vs interim transcript |
| `language_code` | string | BCP-47 language code |
| `words` | array | Per-word timing (optional) |

## Requirements

- Python 3.12+
- Self-hosted NVIDIA Riva server
- LiveKit server

## Dependencies

- `livekit-agents[nvidia]` - LiveKit agents framework with NVIDIA plugins
- `pydantic-settings` - Configuration management
- `typer` - CLI framework
- `rich` - Terminal formatting

## License

MIT

---

*Generated with [Claude Code](https://claude.com/code) by Anthropic*

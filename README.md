# SyncFlow Pipelines

A LiveKit pipeline framework for real-time STT (speech-to-text) and vision (face/emotion detection) processing.

## Features

- **Multiple pipeline types**:
  - **STT**: Real-time transcription using NVIDIA Riva
  - **Vision**: Face detection and emotion recognition
- **Three operation modes**:
  - **Worker mode**: Registers with LiveKit and waits for job dispatch
  - **Explicit mode**: Joins a specific room directly
  - **SyncFlow service mode**: Listens to RabbitMQ for session notifications
- **Standardized artifact output**: Publishes results to `agent-artifacts` topic with comprehensive metadata
- **Round-robin server pools**: Load balancing with automatic failover (Riva, vision services)
- **Configurable frame rate**: Control vision processing FPS

## Installation

```bash
# Using uv (recommended)
uv sync

# Install with STT support
pip install syncflow-pipelines[stt]

# Install with vision support
pip install syncflow-pipelines[vision]

# Install all features
pip install syncflow-pipelines[all]
```

## Configuration

Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

### Environment Variables

#### Core Settings

| Variable | Required | Description |
|----------|----------|-------------|
| `LIVEKIT_URL` | Yes | LiveKit server WebSocket URL |
| `LIVEKIT_API_KEY` | Yes | LiveKit API key |
| `LIVEKIT_API_SECRET` | Yes | LiveKit API secret |
| `PARTICIPANTS` | Yes* | Comma-separated participant identities to process (exact match) |
| `PARTICIPANTS_MAP` | Yes* | Participant map: JSON file path or `http(s)` URL. Overrides `PARTICIPANTS` |
| `LIVEKIT_ROOM` | No | Room name for explicit mode |

\* One of `PARTICIPANTS` or `PARTICIPANTS_MAP` is required.

#### Participant Map

A participant map maps LiveKit identity prefixes to real participant names:

```json
{
  "LAPTOP01-": "Alice",
  "LAPTOP02-": "Bob"
}
```

- A participant is processed if its identity starts with one of the keys. When
  several keys match, the longest one wins.
- Published artifacts use the mapped name as `participant_id` and keep the raw
  LiveKit identity in `participant_identity`.
- When `PARTICIPANTS_MAP` is set, `PARTICIPANTS` is ignored.
- The map is loaded once at startup. A URL is fetched with a plain `GET`. A
  missing file, unreachable URL or invalid JSON stops the CLI with an error.

On ECS, the map is stored in SSM (`/syncflow-pipelines/staging/participants-map`).
The task definition injects it as the `PARTICIPANTS_MAP_JSON` secret (decrypted
by the execution role), and the container command writes it to
`/app/participants.json` before starting the CLI (see
`.aws/transcribe-ecs-task-def.json`).

#### STT Settings

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `RIVA_SERVER` | No | `localhost:50051` | Riva gRPC server address |
| `RIVA_SERVERS` | No | - | Comma-separated servers for round-robin |
| `RIVA_USE_SSL` | No | `false` | Use SSL/TLS for Riva |
| `RIVA_LANGUAGE_CODE` | No | `en-US` | BCP-47 language code |
| `RIVA_MODEL` | No | - | NVIDIA Riva ASR model name |

#### Vision Settings

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `VISION_PIPELINE` | No | `face_emotion` | Pipeline type: `face`, `emotion`, `face_emotion` |
| `VISION_FPS` | No | `5.0` | Target FPS for video processing |
| `VISION_MODE` | No | `embedded` | Mode: `embedded` (local) or `service` (remote) |
| `FACE_DETECTOR_MODEL` | No | `retinaface` | Face detection model |
| `FACE_DETECTOR_WEIGHTS` | No | `mobilenet0.25` | Model weights |
| `FACE_DETECTOR_DEVICE` | No | `auto` | Device: `auto`, `cpu`, `cuda`, `mps` |
| `FACE_SERVICE_URL` | No | - | Single face detection service URL (service mode) |
| `FACE_SERVICE_URLS` | No | - | Multi-endpoint URLs for load-balanced face detection |
| `FACE_STREAM_TARGET_FPS` | No | `30` | Target FPS for FaceStream auto-scaling |
| `FACE_STREAM_TARGET_LATENCY_MS` | No | `150` | Target latency for FaceStream auto-scaling |
| `FACE_STREAM_MAX_INFLIGHT` | No | `64` | Max concurrent frames in flight |
| `EMOTION_MODEL` | No | `hsemotion` | Emotion detection model |
| `EMOTION_WEIGHTS` | No | `enet_b0_8_best_vgaf` | Model weights |
| `EMOTION_SERVICE_URL` | No | - | Single emotion detection service URL (service mode) |
| `EMOTION_SERVICE_URLS` | No | - | Multi-endpoint URLs for load-balanced emotion detection |
| `EMOTION_STREAM_TARGET_FPS` | No | `30` | Target FPS for EmotionStream auto-scaling |
| `EMOTION_STREAM_TARGET_LATENCY_MS` | No | `150` | Target latency for EmotionStream auto-scaling |
| `EMOTION_STREAM_MAX_INFLIGHT` | No | `64` | Max concurrent frames in flight for emotion |

##### Multi-Endpoint Face Detection Service Mode

For high-throughput face detection across multiple GPU servers, configure multiple endpoints:

```bash
VISION_MODE=service
FACE_SERVICE_URLS=http://gpu0:8001,http://gpu1:8001,http://gpu2:8001
FACE_STREAM_TARGET_FPS=30
FACE_STREAM_TARGET_LATENCY_MS=150
```

This uses the `FaceStream` async API which:
- Automatically load-balances across endpoints
- Auto-scales concurrency based on latency/throughput
- Handles out-of-order result delivery

##### Multi-Endpoint Emotion Detection Service Mode

For high-throughput emotion detection across multiple GPU servers:

```bash
VISION_MODE=service
EMOTION_SERVICE_URLS=http://gpu0:8002,http://gpu1:8002,http://gpu2:8002
EMOTION_STREAM_TARGET_FPS=30
EMOTION_STREAM_TARGET_LATENCY_MS=150
```

This uses the `EmotionStream` async API which:
- Sends only cropped face images (not full frames) for efficiency
- Automatically load-balances across endpoints
- Auto-scales concurrency based on latency/throughput

For combined face + emotion with multi-endpoint services:

```bash
VISION_MODE=service
FACE_SERVICE_URLS=http://gpu0:8001,http://gpu1:8001
EMOTION_SERVICE_URLS=http://gpu0:8002,http://gpu1:8002
```

#### SyncFlow Service Settings

| Variable | Required | Description |
|----------|----------|-------------|
| `SYNCFLOW_SERVER_URL` | Yes* | SyncFlow API server URL |
| `SYNCFLOW_PROJECT_ID` | Yes* | SyncFlow project ID |
| `SYNCFLOW_API_KEY` | Yes* | SyncFlow API key |
| `SYNCFLOW_API_SECRET` | Yes* | SyncFlow API secret |
| `SYNCFLOW_DEVICE_NAME` | No | Device name for registration |
| `SYNCFLOW_DEVICE_GROUP` | No | Device group for registration |
| `RABBITMQ_URL` | Yes* | RabbitMQ connection URL |

*Required only when using the `listen` command.

#### Pipeline Metrics Settings (STT)

| Variable | Required | Description |
|----------|----------|-------------|
| `METRICS_ENABLED` | No | Record pipeline metrics (default `true`) |
| `METRICS_SAMPLE_INTERVAL` | No | Seconds between system/network samples (default `5`) |
| `METRICS_OUTPUT_DIR` | No | Local directory for metrics in explicit mode, or if the S3 upload fails (default `./data/metrics`) |
| `S3_ACCESS_KEY` | Yes** | S3 access key |
| `S3_SECRET_KEY` | Yes** | S3 secret key |
| `S3_BUCKET` | Yes** | Bucket name |
| `S3_REGION` | No | Bucket region |
| `S3_ENDPOINT` | No | S3-compatible endpoint (e.g. MinIO); leave empty for AWS S3 |

**Needed for upload. Without them, metrics are written under `METRICS_OUTPUT_DIR`. On ECS these come from the `syncflow-aws-transcribe-staging` secret.

## Usage

### Validate Configuration

```bash
syncflow-pipeline validate
syncflow-pipeline validate --pipeline stt
syncflow-pipeline validate --pipeline vision
```

### SyncFlow Service Mode (RabbitMQ)

```bash
# STT pipeline
syncflow-pipeline listen --pipeline stt --participants "user1,user2"

# Vision pipeline
syncflow-pipeline listen --pipeline vision --participants "user1" --vision-fps 10

# Face + emotion pipeline
syncflow-pipeline listen --pipeline face_emotion --participants "user1"
```

### Explicit Mode (Direct Room Join)

```bash
# STT pipeline
syncflow-pipeline start --pipeline stt --room my-room --participants "user1"

# Vision pipeline
syncflow-pipeline start --pipeline vision --room my-room --participants "user1" --vision-fps 5
```

### Worker Mode (LiveKit Job Dispatch) - STT Only

```bash
syncflow-pipeline start --pipeline stt --participants "user1,user2"
```

### Preview Transcripts in Browser

```bash
syncflow-pipeline preview-transcript --session-id <SESSION_ID>
```

### CLI Options

```
syncflow-pipeline listen [OPTIONS]

Options:
  -P, --pipeline [stt|vision|face|emotion|face_emotion]
  -e, --env-file TEXT      Path to environment file [default: .env]
  -p, --participants TEXT  Override PARTICIPANTS env var
  -m, --participants-map TEXT
                           Override PARTICIPANTS_MAP (file path or URL)
  -d, --device-name TEXT   Override SYNCFLOW_DEVICE_NAME
  -g, --device-group TEXT  Override SYNCFLOW_DEVICE_GROUP
  --vision-fps FLOAT       Target FPS for vision processing
  -l, --log-level TEXT     Logging level [default: INFO]
```

## Artifact Schemas

### TranscriptArtifact (STT)

```json
{
  "topic": "agent-artifacts",
  "kind": "transcript",
  "provider": "nvidia-riva",
  "timestamp_utc": "2024-01-15T10:30:00.000000Z",
  "participant_id": "Alice",
  "participant_identity": "LAPTOP01-abc123",
  "track_id": "TR_abc123",
  "room_name": "my-room",
  "transcript": "Hello world",
  "confidence": 0.95,
  "is_final": true,
  "language_code": "en-US",
  "audio_start_time": 1.5,
  "audio_end_time": 3.2
}
```

### FaceEmotionArtifact (Vision)

```json
{
  "topic": "agent-artifacts",
  "kind": "face_emotion",
  "provider": "retinaface+hsemotion",
  "timestamp_utc": "2024-01-15T10:30:00.000000Z",
  "participant_id": "user123",
  "track_id": "TR_video123",
  "room_name": "my-room",
  "frame_timestamp_utc": "2024-01-15T10:30:00.000000Z",
  "frame_index": 42,
  "face_count": 1,
  "detections": [
    {
      "face": {
        "box": [100, 50, 200, 180],
        "confidence": 0.98
      },
      "emotion": {
        "label": "Happiness",
        "confidence": 0.87,
        "probabilities": {
          "Anger": 0.02,
          "Happiness": 0.87,
          "Neutral": 0.04,
          "...": "..."
        }
      }
    }
  ]
}
```

## Pipeline Metrics

In `listen` mode, the STT pipeline records metrics for each session. When the session ends (stop message, shutdown, or room disconnect), it uploads them to:

```
<S3_BUCKET>/<PROJECT_NAME>-<PROJECT_ID>/<SESSION_NAME>/pipeline-metrics/pipeline.json
```

In explicit mode (`start --room`), the file goes to `METRICS_OUTPUT_DIR/<ROOM>/pipeline-metrics/pipeline.json`.

Top-level sections:

| Section | Contents |
|---------|----------|
| `pipeline` | Summary: `which`, `provider`, `start_time`, `end_time`, `no_of_participants`, `rejoins`, `avg_cpu_pct` (% of one core), `avg_latency_ms`, `avg_processing_ms` |
| `session` | Session/project IDs and names, room, provider, language, end reason |
| `host` | Hostname, platform, package version, CPU count/limit, memory, ECS task ARN |
| `system` | Process CPU, memory, threads, FDs, host network, event-loop lag: a summary plus a timeseries |
| `aggregate` | All participants combined |
| `participants` | One record per **resolved participant ID** (the same `participant_id` as in transcript artifacts), with `totals` and one entry in `segments` per join |

Each participant's `totals`, and each segment, has these groups:

- `presence`: joins, rejoins, connected seconds, presence ratio
- `audio`: frames, seconds, gaps, speech seconds
- `network`: inbound RTP bytes, packets, loss, jitter, concealment, bitrate, agent link RTT
- `latency`: final, interim and first-interim latency, finalization, plugin queue, publish, end-to-end. Each is given as count/min/mean/p50/p90/p95/p99/max in ms.
- `transcripts`: counts, words, confidence, timing source, warnings
- `processing`: attributed processing time and an estimated CPU share

Final latency is measured from when the audio frame holding a segment's end arrived to when the final transcript was received.

## Package Structure

```
syncflow_pipelines/
├── __init__.py
├── config.py              # Unified configuration
├── cli.py                 # CLI with --pipeline argument
├── core/                  # Shared components
│   ├── artifacts.py       # All artifact models
│   ├── syncflow_service.py
│   └── preview_server.py
├── stt/                   # Speech-to-text
│   ├── agent.py
│   ├── riva_pool.py
│   └── syncflow_agent.py
└── vision/                # Vision pipelines
    ├── agent.py
    ├── model_pool.py
    ├── frame_sampler.py
    ├── syncflow_agent.py
    └── pipelines/
        ├── base.py
        ├── face_detection.py
        ├── emotion_detection.py
        └── face_emotion.py
```

## Migration from syncflow-stt

```bash
# Update package
pip uninstall syncflow-stt
pip install syncflow-pipelines[stt]

# Update CLI commands
# Old: syncflow-stt listen-session --participants "user1"
# New: syncflow-pipeline listen --pipeline stt --participants "user1"
```

The old `syncflow-stt` command still works but shows a deprecation warning.

## Requirements

- Python 3.12+
- For STT: NVIDIA Riva server
- For Vision: CUDA-capable GPU (recommended) or CPU
- LiveKit server

## Dependencies

### Core
- `livekit` - LiveKit SDK
- `pydantic-settings` - Configuration management
- `typer`, `rich` - CLI framework
- `aio-pika` - Async RabbitMQ client
- `aiohttp` - Async HTTP
- `syncflow` - SyncFlow Python client

### STT (`[stt]`)
- `livekit-agents[nvidia]` - LiveKit agents with NVIDIA plugins

### Vision (`[vision]`)
- `online-face-detection` - RetinaFace face detection
- `online-emotion-detection` - HSEmotion emotion recognition

## License

[MIT](./LICENSE)

"""Tests for pipeline metrics collection and upload."""

import asyncio
import json

import pytest
from livekit import rtc
from livekit.rtc._proto import stats_pb2

from syncflow_pipelines.config import S3Config
from syncflow_pipelines.core import metrics as metrics_module
from syncflow_pipelines.core.metrics import (
    SessionMetricsCollector,
    StatSummary,
    apply_inbound_stats,
    subscriber_rtt_ms,
)
from syncflow_pipelines.core.metrics_upload import (
    build_metrics_key,
    local_metrics_key,
    upload_metrics,
)
from syncflow_pipelines.core.participants import ParticipantResolver
from syncflow_pipelines.stt.agent import AudioFrameTimestamp

T0 = 1_700_000_000.0


class Clock:
    def __init__(self, t: float = T0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(metrics_module.time, "time", c)
    return c


def _collector(resolver: ParticipantResolver | None = None) -> SessionMetricsCollector:
    resolver = resolver or ParticipantResolver.from_map(
        {"LAPTOP01-": "Alice", "LAPTOP02-": "Bob"}, source="test"
    )
    return SessionMetricsCollector(
        resolve=lambda i: resolver.resolve(i) or i,
        provider="aws",
        session_id="s1",
        session_name="room-1",
        project_id="p1",
        project_name="Proj",
        enable_sampler=False,
    )


def _inbound(bytes_received: int, packets: int, lost: int, jitter_s: float):
    s = stats_pb2.RtcStats()
    s.inbound_rtp.received.packets_received = packets
    s.inbound_rtp.received.packets_lost = lost
    s.inbound_rtp.received.jitter = jitter_s
    s.inbound_rtp.inbound.bytes_received = bytes_received
    s.inbound_rtp.inbound.concealed_samples = 480
    s.inbound_rtp.inbound.total_samples_received = 48_000
    return s


# --------------------------------------------------------------------- StatSummary


def test_stat_summary_percentiles_and_merge():
    a, b = StatSummary(), StatSummary()
    for v in range(1, 51):
        a.add(float(v))
    for v in range(51, 101):
        b.add(float(v))

    merged = StatSummary.merged([a, b])
    d = merged.to_dict()

    assert d["count"] == 100
    assert d["min"] == 1.0 and d["max"] == 100.0
    assert d["mean"] == pytest.approx(50.5)
    assert d["p50"] == pytest.approx(50.5)
    assert d["p95"] == pytest.approx(95.05)


def test_stat_summary_reservoir_is_bounded():
    s = StatSummary(cap=100)
    for v in range(10_000):
        s.add(float(v))
    assert len(s.samples) == 100
    assert s.count == 10_000
    assert s.max == 9999.0


def test_empty_stat_summary():
    assert StatSummary().to_dict()["mean"] is None


# ------------------------------------------------------------ frame arrival times


def _frame(samples: int = 480):
    return rtc.AudioFrame.create(
        sample_rate=48000, num_channels=1, samples_per_channel=samples
    )


def test_arrival_wall_time_survives_frame_gap():
    tracker = AudioFrameTimestamp()
    # 1 s of audio in 10 ms frames, then a 5 s gap, then 1 s more.
    for i in range(100):
        tracker.update(_frame(), now=T0 + (i + 1) * 0.01)
    for i in range(100):
        tracker.update(_frame(), now=T0 + 6.0 + (i + 1) * 0.01)

    # Audio offset 1.5 s arrived ~6.5 s after start, not 1.5 s.
    assert tracker.arrival_wall_time(1.5) == pytest.approx(T0 + 6.5)
    assert tracker.arrival_wall_time(0.5) == pytest.approx(T0 + 0.5)
    # Past the end clamps to the newest frame.
    assert tracker.arrival_wall_time(9.0) == pytest.approx(T0 + 7.0)


def test_arrival_wall_time_empty_and_trimmed(monkeypatch):
    from syncflow_pipelines.stt import agent as agent_module

    assert AudioFrameTimestamp().arrival_wall_time(0.0) is None

    monkeypatch.setattr(agent_module, "_ARRIVAL_HISTORY_FRAMES", 10)
    tracker = AudioFrameTimestamp()
    for i in range(25):
        tracker.update(_frame(), now=T0 + i)
    assert tracker.arrival_wall_time(0.0) is None  # trimmed away
    assert tracker.arrival_wall_time(0.25) == pytest.approx(T0 + 24)


# --------------------------------------------------------- rejoin / aggregation


def test_rejoin_with_new_identity_merges_into_one_record(clock):
    c = _collector()

    c.on_join("LAPTOP01-abc", "TR_1")
    apply_inbound_stats(c._segment("LAPTOP01-abc"), [_inbound(1000, 10, 1, 0.01)], T0)
    clock.t += 10
    c.on_leave("LAPTOP01-abc", "disconnected")

    clock.t += 5
    c.on_join("LAPTOP01-xyz", "TR_2")  # same prefix -> Alice
    apply_inbound_stats(c._segment("LAPTOP01-xyz"), [_inbound(500, 5, 0, 0.02)], T0)
    clock.t += 10
    c.on_join("LAPTOP02-q", "TR_3")

    doc = c.finalize()

    assert set(doc["participants"]) == {"Alice", "Bob"}
    alice = doc["participants"]["Alice"]
    assert alice["livekit_identities"] == ["LAPTOP01-abc", "LAPTOP01-xyz"]
    assert len(alice["segments"]) == 2
    assert alice["segments"][0]["end_reason"] == "disconnected"
    assert alice["segments"][1]["end_reason"] == "session_end"

    totals = alice["totals"]
    assert totals["presence"]["joins"] == 2
    assert totals["presence"]["rejoins"] == 1
    assert totals["presence"]["connected_s"] == pytest.approx(20.0)
    # Counters reset per subscription, so totals add each segment's last values.
    assert totals["network"]["bytes_received"] == 1500
    assert totals["network"]["packets_lost"] == 1
    assert totals["network"]["loss_pct"] == pytest.approx(1 / 16 * 100, rel=1e-3)

    assert doc["pipeline"]["no_of_participants"] == 2
    assert doc["pipeline"]["rejoins"] == 1
    assert doc["aggregate"]["presence"]["peak_concurrent_streams"] == 2


def test_transcript_latency_and_utterances(clock):
    c = _collector()
    c.on_join("LAPTOP01-a", "TR_1")
    common = {
        "created_at": None,
        "audio_start_s": 1.0,
        "audio_end_s": 2.0,
        "timing_source": "provider",
        "arrival_start": T0 + 1.0,
        "arrival_end": T0 + 2.0,
        "words": 3,
        "confidence": 0.9,
    }
    c.on_transcript("LAPTOP01-a", is_final=False, received_at=T0 + 1.3, **common)
    c.on_transcript("LAPTOP01-a", is_final=False, received_at=T0 + 1.8, **common)
    c.on_transcript("LAPTOP01-a", is_final=True, received_at=T0 + 2.4, **common)
    c.on_publish("LAPTOP01-a", duration_s=0.01, ok=True, nbytes=200)
    c.on_transcript(
        "LAPTOP01-a",
        is_final=True,
        received_at=T0 + 3,
        **{**common, "timing_source": "estimated"},
    )

    lat = c.finalize()["participants"]["Alice"]["totals"]["latency"]
    assert lat["final_latency_ms"]["count"] == 1
    assert lat["final_latency_ms"]["mean"] == pytest.approx(400.0)
    assert lat["first_interim_latency_ms"]["mean"] == pytest.approx(300.0)
    assert lat["finalization_ms"]["mean"] == pytest.approx(1100.0)
    assert lat["end_to_end_ms"]["mean"] == pytest.approx(410.0)
    assert lat["latency_skipped_estimated"] == 1


def test_frame_gaps_and_processing_share(clock):
    c = _collector()
    c.on_join("LAPTOP01-a", "TR_1")
    c.on_join("LAPTOP02-b", "TR_2")
    for t in (0.0, 0.02, 3.0):  # one 2.98 s gap
        c.on_frame(
            "LAPTOP01-a",
            samples=480,
            sample_rate=48000,
            channels=1,
            wall=T0 + t,
            push_s=0.003,
        )
    c.on_processing("LAPTOP02-b", 0.001)

    doc = c.finalize()
    audio = doc["participants"]["Alice"]["totals"]["audio"]
    assert audio["frames"] == 3
    assert audio["frame_gaps"] == 1
    assert audio["max_gap_s"] == pytest.approx(2.98)
    assert doc["participants"]["Alice"]["totals"]["processing"]["processing_s"] == (
        pytest.approx(0.009)
    )


def test_finalize_document_shape(clock):
    c = _collector()
    doc = c.finalize(end_reason="cancelled")
    assert set(doc) == {
        "schema_version",
        "pipeline",
        "session",
        "host",
        "system",
        "aggregate",
        "participants",
    }
    assert doc["pipeline"]["which"] == "stt"
    assert doc["pipeline"]["provider"] == "aws"
    assert doc["session"]["end_reason"] == "cancelled"
    json.dumps(doc)  # serializable


def test_subscriber_rtt():
    s = stats_pb2.RtcStats()
    s.candidate_pair.candidate_pair.nominated = True
    s.candidate_pair.candidate_pair.current_round_trip_time = 0.042
    assert subscriber_rtt_ms([s]) == pytest.approx(42.0)
    assert subscriber_rtt_ms([]) is None


# ------------------------------------------------------------------------ upload


def test_build_metrics_key_sanitizes():
    assert (
        build_metrics_key("My Proj", "p-1", "room/1")
        == "My Proj-p-1/room_1/pipeline-metrics/pipeline.json"
    )
    assert (
        build_metrics_key(None, None, "../x")
        == "project-unknown/_x/pipeline-metrics/pipeline.json"
    )
    assert local_metrics_key("r") == "r/pipeline-metrics/pipeline.json"


class _FakeClient:
    def __init__(self, calls):
        self.calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def put_object(self, **kwargs):
        self.calls.append(kwargs)


class _FakeSession:
    def __init__(self):
        self.calls: list[dict] = []
        self.client_kwargs: dict = {}

    def create_client(self, service, **kwargs):
        assert service == "s3"
        self.client_kwargs = kwargs
        return _FakeClient(self.calls)


def test_upload_metrics_puts_json_object():
    session = _FakeSession()
    s3 = S3Config(
        access_key="ak",
        secret_key="sk",
        bucket="bucket",
        region="us-east-1",
        endpoint="http://localhost:9000",
    )
    asyncio.run(upload_metrics({"a": 1}, s3, "k/pipeline.json", session=session))

    (call,) = session.calls
    assert call["Bucket"] == "bucket"
    assert call["Key"] == "k/pipeline.json"
    assert call["ContentType"] == "application/json"
    assert json.loads(call["Body"]) == {"a": 1}
    assert session.client_kwargs["endpoint_url"] == "http://localhost:9000"
    assert session.client_kwargs["aws_access_key_id"] == "ak"


def test_s3_config_requires_key_secret_bucket(monkeypatch):
    from syncflow_pipelines.config import AppConfig

    for k in ("S3_ACCESS_KEY", "S3_SECRET_KEY", "S3_BUCKET", "S3_ENDPOINT"):
        monkeypatch.delenv(k, raising=False)
    assert AppConfig(_env_file=None).get_s3_config() is None

    monkeypatch.setenv("S3_ACCESS_KEY", "a")
    monkeypatch.setenv("S3_SECRET_KEY", "b")
    monkeypatch.setenv("S3_BUCKET", "c")
    monkeypatch.setenv("S3_ENDPOINT", "")
    cfg = AppConfig(_env_file=None).get_s3_config()
    assert cfg is not None and cfg.bucket == "c" and cfg.endpoint is None

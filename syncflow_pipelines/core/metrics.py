"""Per-session pipeline metrics: system usage, per-participant audio, network,
latency and processing cost.

A `SessionMetricsCollector` lives for one session. The agent calls its
``on_*`` hooks; a background `SystemSampler` polls process and WebRTC stats.
`finalize()` builds the JSON document that is uploaded at session end.

Participants are keyed by their resolved participant ID (the same value as
in transcript artifacts). Each join is a `ParticipantSegment`, so a rejoin
adds a segment to the existing record.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import platform
import random
import socket
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
# A pause longer than this between audio frames counts as a gap.
FRAME_GAP_SECONDS = 2.0
_RESERVOIR_CAP = 10_000
_STATS_TIMEOUT_S = 2.0


def _iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()


def _r(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


class StatSummary:
    """Running count/min/max/mean plus percentiles from a bounded reservoir."""

    def __init__(self, cap: int = _RESERVOIR_CAP) -> None:
        self.cap = cap
        self.count = 0
        self.total = 0.0
        self.min: float | None = None
        self.max: float | None = None
        self.samples: list[float] = []

    def add(self, value: float) -> None:
        self.count += 1
        self.total += value
        self.min = value if self.min is None else min(self.min, value)
        self.max = value if self.max is None else max(self.max, value)
        if len(self.samples) < self.cap:
            self.samples.append(value)
        else:
            # Reservoir sampling keeps a uniform sample of all values seen.
            j = random.randrange(self.count)
            if j < self.cap:
                self.samples[j] = value

    @property
    def mean(self) -> float | None:
        return self.total / self.count if self.count else None

    def percentile(self, p: float) -> float | None:
        if not self.samples:
            return None
        ordered = sorted(self.samples)
        k = (len(ordered) - 1) * p / 100.0
        lo = int(k)
        hi = min(lo + 1, len(ordered) - 1)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)

    @classmethod
    def merged(cls, parts: list[StatSummary]) -> StatSummary:
        out = cls()
        for part in parts:
            out.count += part.count
            out.total += part.total
            if part.min is not None:
                out.min = part.min if out.min is None else min(out.min, part.min)
            if part.max is not None:
                out.max = part.max if out.max is None else max(out.max, part.max)
            out.samples.extend(part.samples)
        if len(out.samples) > out.cap:
            out.samples = random.sample(out.samples, out.cap)
        return out

    def to_dict(self, digits: int = 2) -> dict[str, Any]:
        return {
            "count": self.count,
            "min": _r(self.min, digits),
            "mean": _r(self.mean, digits),
            "p50": _r(self.percentile(50), digits),
            "p90": _r(self.percentile(90), digits),
            "p95": _r(self.percentile(95), digits),
            "p99": _r(self.percentile(99), digits),
            "max": _r(self.max, digits),
        }


@dataclass
class NetworkCounters:
    """Inbound RTP counters for one subscription (they reset on resubscribe)."""

    bytes_received: int = 0
    packets_received: int = 0
    packets_lost: int = 0
    nack_count: int = 0
    concealed_samples: int = 0
    concealment_events: int = 0
    total_samples_received: int = 0

    def add(self, other: NetworkCounters) -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))


@dataclass
class ParticipantSegment:
    """Metrics for one join (one audio track subscription) of a participant."""

    livekit_identity: str
    track_sid: str
    joined_at: float
    left_at: float | None = None
    end_reason: str | None = None
    stt_endpoint: str | None = None
    stream_connect_ms: float | None = None
    first_frame_at: float | None = None
    first_final_at: float | None = None
    errors: int = 0
    last_error: str | None = None

    # Audio input
    frames: int = 0
    samples: int = 0
    sample_rate: int = 0
    channels: int = 0
    frame_gaps: int = 0
    max_gap_s: float = 0.0
    gap_s_total: float = 0.0
    last_frame_at: float | None = None
    speech_s: float = 0.0

    # Network (last values seen for this subscription)
    net: NetworkCounters = field(default_factory=NetworkCounters)
    jitter_ms: StatSummary = field(default_factory=StatSummary)
    bitrate_kbps: StatSummary = field(default_factory=StatSummary)
    agent_link_rtt_ms: StatSummary = field(default_factory=StatSummary)
    transcript_bytes_published: int = 0
    _last_poll: tuple[float, int] | None = None  # (wall time, bytes_received)

    # Latency
    final_latency_ms: StatSummary = field(default_factory=StatSummary)
    interim_latency_ms: StatSummary = field(default_factory=StatSummary)
    first_interim_latency_ms: StatSummary = field(default_factory=StatSummary)
    finalization_ms: StatSummary = field(default_factory=StatSummary)
    plugin_queue_ms: StatSummary = field(default_factory=StatSummary)
    publish_ms: StatSummary = field(default_factory=StatSummary)
    end_to_end_ms: StatSummary = field(default_factory=StatSummary)
    latency_skipped_estimated: int = 0
    _utterance_first_interim_at: float | None = None
    _last_final_latency_ms: float | None = None

    # Transcripts
    finals: int = 0
    interims: int = 0
    empty_skipped: int = 0
    words: int = 0
    confidence: StatSummary = field(default_factory=StatSummary)
    timing_provider: int = 0
    timing_estimated: int = 0
    clock_reset_warnings: int = 0
    frame_gap_warnings: int = 0
    publish_failures: int = 0
    speaker_labels: set[str] = field(default_factory=set)
    detected_languages: set[str] = field(default_factory=set)

    # Processing
    processing_s: float = 0.0

    # Live track handle, used only for stats polling (not serialized)
    track: Any = None

    @property
    def is_open(self) -> bool:
        return self.left_at is None

    def connected_s(self, now: float) -> float:
        return max(0.0, (self.left_at or now) - self.joined_at)

    @property
    def audio_s(self) -> float:
        return self.samples / self.sample_rate if self.sample_rate else 0.0

    def header(self, now: float) -> dict[str, Any]:
        return {
            "livekit_identity": self.livekit_identity,
            "track_sid": self.track_sid,
            "joined_at": _iso(self.joined_at),
            "left_at": _iso(self.left_at),
            "connected_s": _r(self.connected_s(now)),
            "end_reason": self.end_reason,
            "stt_endpoint": self.stt_endpoint,
            "stream_connect_ms": _r(self.stream_connect_ms, 2),
            "time_to_first_frame_ms": _r(
                (self.first_frame_at - self.joined_at) * 1000, 2
            )
            if self.first_frame_at
            else None,
            "time_to_first_transcript_ms": _r(
                (self.first_final_at - self.first_frame_at) * 1000, 2
            )
            if self.first_final_at and self.first_frame_at
            else None,
            "errors": self.errors,
            "last_error": self.last_error,
        }


def summarize_segments(
    segments: list[ParticipantSegment],
    *,
    now: float,
    session_duration_s: float,
    process_cpu_s: float,
    all_processing_s: float,
) -> dict[str, Any]:
    """Build the metric groups (presence, audio, network, latency, ...) for segments.

    Used for a single segment, a participant's totals, and the session aggregate.
    """
    connected = sum(s.connected_s(now) for s in segments)
    audio_s = sum(s.audio_s for s in segments)
    speech_s = sum(s.speech_s for s in segments)
    finals = sum(s.finals for s in segments)
    words = sum(s.words for s in segments)
    processing_s = sum(s.processing_s for s in segments)
    first = next((s for s in segments if s.sample_rate), None)

    net = NetworkCounters()
    for s in segments:
        net.add(s.net)
    sent_or_lost = net.packets_received + net.packets_lost
    rates = [s.bitrate_kbps for s in segments]

    def merged(attr: str) -> dict[str, Any]:
        return StatSummary.merged([getattr(s, attr) for s in segments]).to_dict()

    est_cpu_s = (
        processing_s / all_processing_s * process_cpu_s if all_processing_s else 0.0
    )
    joined = [s.joined_at for s in segments]
    left = [s.left_at for s in segments if s.left_at is not None]

    return {
        "presence": {
            "joins": len(segments),
            "rejoins": max(0, len(segments) - 1),
            "connected_s": _r(connected),
            "first_joined_at": _iso(min(joined)) if joined else None,
            "last_left_at": _iso(max(left)) if left else None,
            "presence_ratio": _r(connected / session_duration_s)
            if session_duration_s
            else None,
        },
        "audio": {
            "frames": sum(s.frames for s in segments),
            "samples": sum(s.samples for s in segments),
            "audio_s": _r(audio_s),
            "sample_rate": first.sample_rate if first else None,
            "channels": first.channels if first else None,
            "frame_gaps": sum(s.frame_gaps for s in segments),
            "max_gap_s": _r(max((s.max_gap_s for s in segments), default=0.0)),
            "gap_s_total": _r(sum(s.gap_s_total for s in segments)),
            "audio_wall_ratio": _r(audio_s / connected) if connected else None,
            "speech_s": _r(speech_s),
        },
        "network": {
            "bytes_received": net.bytes_received,
            "packets_received": net.packets_received,
            "packets_lost": net.packets_lost,
            "loss_pct": _r(net.packets_lost / sent_or_lost * 100)
            if sent_or_lost
            else None,
            "jitter_ms": merged("jitter_ms"),
            "concealed_samples": net.concealed_samples,
            "concealment_events": net.concealment_events,
            "concealed_pct": _r(
                net.concealed_samples / net.total_samples_received * 100
            )
            if net.total_samples_received
            else None,
            "nack_count": net.nack_count,
            "bitrate_kbps": StatSummary.merged(rates).to_dict(),
            "avg_bitrate_kbps": _r(net.bytes_received * 8 / 1000 / connected, 2)
            if connected
            else None,
            "agent_link_rtt_ms": merged("agent_link_rtt_ms"),
            "transcript_bytes_published": sum(
                s.transcript_bytes_published for s in segments
            ),
        },
        "latency": {
            "final_latency_ms": merged("final_latency_ms"),
            "interim_latency_ms": merged("interim_latency_ms"),
            "first_interim_latency_ms": merged("first_interim_latency_ms"),
            "finalization_ms": merged("finalization_ms"),
            "plugin_queue_ms": merged("plugin_queue_ms"),
            "publish_ms": merged("publish_ms"),
            "end_to_end_ms": merged("end_to_end_ms"),
            "latency_skipped_estimated": sum(
                s.latency_skipped_estimated for s in segments
            ),
        },
        "transcripts": {
            "finals": finals,
            "interims": sum(s.interims for s in segments),
            "empty_skipped": sum(s.empty_skipped for s in segments),
            "words": words,
            "words_per_min": _r(words / speech_s * 60, 1) if speech_s else None,
            "confidence": merged("confidence"),
            "timing_source": {
                "provider": sum(s.timing_provider for s in segments),
                "estimated": sum(s.timing_estimated for s in segments),
            },
            "clock_reset_warnings": sum(s.clock_reset_warnings for s in segments),
            "frame_gap_warnings": sum(s.frame_gap_warnings for s in segments),
            "publish_failures": sum(s.publish_failures for s in segments),
            "speaker_labels_seen": sorted(
                set().union(*(s.speaker_labels for s in segments))
            ),
            "detected_languages": sorted(
                set().union(*(s.detected_languages for s in segments))
            ),
        },
        "processing": {
            "cpu_attribution": "estimated",
            "processing_s": _r(processing_s, 4),
            "processing_ms_per_final": _r(processing_s / finals * 1000, 3)
            if finals
            else None,
            "processing_us_per_audio_s": _r(processing_s / audio_s * 1e6, 1)
            if audio_s
            else None,
            "est_cpu_s": _r(est_cpu_s, 3),
            "est_cpu_pct": _r(est_cpu_s / connected * 100, 3) if connected else None,
        },
    }


@dataclass
class ParticipantMetrics:
    """All segments for one resolved participant ID."""

    participant_id: str
    segments: list[ParticipantSegment] = field(default_factory=list)

    def open_segment(self) -> ParticipantSegment | None:
        if self.segments and self.segments[-1].is_open:
            return self.segments[-1]
        return None


def _cgroup_cpu_limit() -> float | None:
    """CPU cores allowed by the container's cgroup quota, if any."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()  # v2
        if quota != "max":
            return int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0:
            return quota / period
    except (OSError, ValueError):
        pass
    return None


def _package_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("syncflow-pipelines")
    except Exception:
        return None


class SystemSampler:
    """Samples process/system usage and per-track WebRTC stats on an interval."""

    def __init__(self, collector: SessionMetricsCollector, interval: float) -> None:
        import psutil

        self._psutil = psutil
        self._collector = collector
        self.interval = max(0.5, interval)
        self._proc = psutil.Process()
        self.cpu_count = os.cpu_count() or 1
        self.cpu_limit = _cgroup_cpu_limit() or float(self.cpu_count)
        self.timeseries: list[dict[str, Any]] = []
        self._task: asyncio.Task[None] | None = None
        self._start_cpu = self._cpu_seconds()
        self._last_cpu = self._start_cpu
        self._last_wall = time.time()
        self._last_net = self._net()
        self.cpu_pct = StatSummary()
        self.cpu_pct_of_limit = StatSummary()
        self.rss_mb = StatSummary()
        self.loop_lag_ms = StatSummary()
        self.net_rx_kbps = StatSummary()
        self.net_tx_kbps = StatSummary()
        self.peak_threads = 0
        self.peak_fds = 0
        self.peak_tasks = 0

    def _cpu_seconds(self) -> float:
        t = self._proc.cpu_times()
        return t.user + t.system

    def _net(self) -> Any:
        try:
            return self._psutil.net_io_counters()
        except Exception:
            return None

    def process_cpu_s(self) -> float:
        return self._cpu_seconds() - self._start_cpu

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="metrics-sampler")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        # One last poll so short sessions and final counters are captured.
        await self._poll_rtc()

    async def _run(self) -> None:
        while True:
            t0 = time.perf_counter()
            await asyncio.sleep(self.interval)
            lag_ms = max(0.0, (time.perf_counter() - t0 - self.interval) * 1000)
            try:
                self._sample(lag_ms)
                await self._poll_rtc()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("Metrics sample failed", exc_info=True)

    def _sample(self, lag_ms: float) -> None:
        now = time.time()
        wall = max(1e-6, now - self._last_wall)
        cpu = self._cpu_seconds()
        cpu_pct = (cpu - self._last_cpu) / wall * 100
        self._last_cpu, self._last_wall = cpu, now

        mem = self._proc.memory_info()
        threads = self._proc.num_threads()
        try:
            fds = self._proc.num_fds()
        except (AttributeError, Exception):
            fds = None
        ctx = self._proc.num_ctx_switches()
        tasks = len(asyncio.all_tasks())

        net = self._net()
        rx_kbps = tx_kbps = None
        if net is not None and self._last_net is not None:
            rx_kbps = (net.bytes_recv - self._last_net.bytes_recv) * 8 / 1000 / wall
            tx_kbps = (net.bytes_sent - self._last_net.bytes_sent) * 8 / 1000 / wall
            self.net_rx_kbps.add(rx_kbps)
            self.net_tx_kbps.add(tx_kbps)
        self._last_net = net

        self.cpu_pct.add(cpu_pct)
        self.cpu_pct_of_limit.add(cpu_pct / self.cpu_limit)
        self.rss_mb.add(mem.rss / 1e6)
        self.loop_lag_ms.add(lag_ms)
        self.peak_threads = max(self.peak_threads, threads)
        self.peak_fds = max(self.peak_fds, fds or 0)
        self.peak_tasks = max(self.peak_tasks, tasks)

        self.timeseries.append(
            {
                "t": _iso(now),
                "cpu_pct": _r(cpu_pct, 2),
                "cpu_pct_of_limit": _r(cpu_pct / self.cpu_limit, 2),
                "rss_mb": _r(mem.rss / 1e6, 2),
                "vms_mb": _r(mem.vms / 1e6, 2),
                "sys_mem_pct": self._psutil.virtual_memory().percent,
                "threads": threads,
                "open_fds": fds,
                "ctx_switches_voluntary": ctx.voluntary,
                "ctx_switches_involuntary": ctx.involuntary,
                "net_rx_kbps": _r(rx_kbps, 2),
                "net_tx_kbps": _r(tx_kbps, 2),
                "loop_lag_ms": _r(lag_ms, 2),
                "asyncio_tasks": tasks,
                "gc_collections": sum(g["collections"] for g in gc.get_stats()),
                "active_streams": self._collector.active_streams,
            }
        )

    async def _poll_rtc(self) -> None:
        """Read inbound-rtp stats for each open track and the agent link RTT."""
        collector = self._collector
        open_segments = [
            s
            for p in collector.participants.values()
            if (s := p.open_segment()) is not None and s.track is not None
        ]
        for seg in open_segments:
            try:
                stats = await asyncio.wait_for(seg.track.get_stats(), _STATS_TIMEOUT_S)
            except Exception:
                logger.debug("Track stats unavailable for %s", seg.track_sid)
                continue
            apply_inbound_stats(seg, stats, time.time())

        room = collector.room
        if room is None or not open_segments:
            return
        try:
            rtc_stats = await asyncio.wait_for(room.get_rtc_stats(), _STATS_TIMEOUT_S)
        except Exception:
            return
        rtt = subscriber_rtt_ms(rtc_stats.subscriber_stats)
        if rtt is not None:
            for seg in open_segments:
                seg.agent_link_rtt_ms.add(rtt)

    def summary(self) -> dict[str, Any]:
        return {
            "samples": len(self.timeseries),
            "interval_s": self.interval,
            "process_cpu_s": _r(self.process_cpu_s(), 3),
            "cpu_pct": self.cpu_pct.to_dict(),
            "cpu_pct_of_limit": self.cpu_pct_of_limit.to_dict(),
            "rss_mb": self.rss_mb.to_dict(),
            "loop_lag_ms": self.loop_lag_ms.to_dict(),
            "net_rx_kbps": self.net_rx_kbps.to_dict(),
            "net_tx_kbps": self.net_tx_kbps.to_dict(),
            "peak_threads": self.peak_threads,
            "peak_open_fds": self.peak_fds,
            "peak_asyncio_tasks": self.peak_tasks,
        }


def apply_inbound_stats(seg: ParticipantSegment, stats: list[Any], now: float) -> None:
    """Update a segment from a track's RtcStats list (inbound-rtp entry)."""
    for s in stats:
        if not s.HasField("inbound_rtp"):
            continue
        received = s.inbound_rtp.received
        inbound = s.inbound_rtp.inbound
        seg.net = NetworkCounters(
            bytes_received=int(inbound.bytes_received),
            packets_received=int(received.packets_received),
            packets_lost=max(0, int(received.packets_lost)),
            nack_count=int(inbound.nack_count),
            concealed_samples=int(inbound.concealed_samples),
            concealment_events=int(inbound.concealment_events),
            total_samples_received=int(inbound.total_samples_received),
        )
        seg.jitter_ms.add(float(received.jitter) * 1000)
        if seg._last_poll is not None:
            t_prev, b_prev = seg._last_poll
            dt = now - t_prev
            if dt > 0 and seg.net.bytes_received >= b_prev:
                seg.bitrate_kbps.add((seg.net.bytes_received - b_prev) * 8 / 1000 / dt)
        seg._last_poll = (now, seg.net.bytes_received)
        return


def subscriber_rtt_ms(stats: list[Any]) -> float | None:
    """Current RTT of the nominated subscriber candidate pair, in ms."""
    for s in stats:
        if s.HasField("candidate_pair"):
            pair = s.candidate_pair.candidate_pair
            if pair.nominated and pair.current_round_trip_time > 0:
                return float(pair.current_round_trip_time) * 1000
    return None


class SessionMetricsCollector:
    """Collects metrics for one pipeline session."""

    def __init__(
        self,
        *,
        resolve: Callable[[str], str],
        pipeline: str = "stt",
        provider: str | None = None,
        language: str | None = None,
        session_id: str | None = None,
        session_name: str | None = None,
        project_id: str | None = None,
        project_name: str | None = None,
        sample_interval: float = 5.0,
        enable_sampler: bool = True,
    ) -> None:
        self.resolve = resolve
        self.pipeline = pipeline
        self.provider = provider
        self.language = language
        self.session_id = session_id
        self.session_name = session_name
        self.project_id = project_id
        self.project_name = project_name
        self.room: Any = None
        self.room_name: str | None = None
        self.started_at = time.time()
        self.ended_at: float | None = None
        self.participants: dict[str, ParticipantMetrics] = {}
        self.active_streams = 0
        self.peak_concurrent_streams = 0
        self.ecs_task_arn: str | None = None
        self._sample_interval = sample_interval
        self._stopped = False
        self._ecs_task: asyncio.Task[None] | None = None
        self.sampler: SystemSampler | None = None
        if enable_sampler:
            try:
                self.sampler = SystemSampler(self, sample_interval)
            except Exception:
                logger.warning("System sampler unavailable", exc_info=True)

    # ------------------------------------------------------------------ lifecycle

    def start(self, room: Any = None) -> None:
        self.room = room
        if room is not None:
            self.room_name = getattr(room, "name", None)
        if self.sampler is not None:
            self.sampler.start()
        self._ecs_task = asyncio.get_running_loop().create_task(
            self._load_ecs_metadata()
        )

    async def stop(self) -> None:
        """Stop sampling. Safe to call more than once."""
        if self._stopped:
            return
        self._stopped = True
        if self.sampler is not None:
            await self.sampler.stop()

    async def _load_ecs_metadata(self) -> None:
        uri = os.environ.get("ECS_CONTAINER_METADATA_URI_V4")
        if not uri:
            return
        try:
            import aiohttp

            timeout = aiohttp.ClientTimeout(total=3)
            async with (
                aiohttp.ClientSession(timeout=timeout) as http,
                http.get(f"{uri}/task") as resp,
            ):
                self.ecs_task_arn = (await resp.json()).get("TaskARN")
        except Exception:
            logger.debug("ECS task metadata unavailable", exc_info=True)

    # ---------------------------------------------------------------------- hooks

    def _segment(self, identity: str) -> ParticipantSegment | None:
        p = self.participants.get(self.resolve(identity))
        return p.open_segment() if p else None

    def on_join(self, identity: str, track_sid: str, track: Any = None) -> None:
        pid = self.resolve(identity)
        p = self.participants.setdefault(pid, ParticipantMetrics(pid))
        if (current := p.open_segment()) is not None:
            self._close(current, "replaced")
        p.segments.append(
            ParticipantSegment(
                livekit_identity=identity,
                track_sid=track_sid,
                joined_at=time.time(),
                track=track,
            )
        )
        self.active_streams += 1
        self.peak_concurrent_streams = max(
            self.peak_concurrent_streams, self.active_streams
        )

    def on_leave(self, identity: str, reason: str) -> None:
        seg = self._segment(identity)
        if seg is not None and seg.livekit_identity == identity:
            self._close(seg, reason)

    def _close(self, seg: ParticipantSegment, reason: str) -> None:
        seg.left_at = time.time()
        seg.end_reason = reason
        seg.track = None
        self.active_streams = max(0, self.active_streams - 1)

    def on_stream_created(self, identity: str, endpoint: str, connect_s: float) -> None:
        if seg := self._segment(identity):
            seg.stt_endpoint = endpoint
            seg.stream_connect_ms = connect_s * 1000

    def on_frame(
        self,
        identity: str,
        *,
        samples: int,
        sample_rate: int,
        channels: int,
        wall: float,
        push_s: float,
    ) -> None:
        seg = self._segment(identity)
        if seg is None:
            return
        if seg.first_frame_at is None:
            seg.first_frame_at = wall
            seg.sample_rate = sample_rate
            seg.channels = channels
        elif seg.last_frame_at is not None:
            gap = wall - seg.last_frame_at
            if gap > FRAME_GAP_SECONDS:
                seg.frame_gaps += 1
                seg.gap_s_total += gap
                seg.max_gap_s = max(seg.max_gap_s, gap)
        seg.last_frame_at = wall
        seg.frames += 1
        seg.samples += samples
        seg.processing_s += push_s

    def on_transcript(
        self,
        identity: str,
        *,
        is_final: bool,
        received_at: float,
        created_at: float | None,
        audio_start_s: float,
        audio_end_s: float,
        timing_source: str,
        arrival_start: float | None,
        arrival_end: float | None,
        words: int,
        confidence: float | None,
        speaker: str | None = None,
        language: str | None = None,
    ) -> None:
        seg = self._segment(identity)
        if seg is None:
            return
        if created_at:
            seg.plugin_queue_ms.add(max(0.0, (received_at - created_at) * 1000))
        provider_timing = timing_source == "provider"
        latency_ms = (
            (received_at - arrival_end) * 1000
            if provider_timing and arrival_end is not None
            else None
        )

        if not is_final:
            seg.interims += 1
            if latency_ms is not None:
                seg.interim_latency_ms.add(latency_ms)
            if seg._utterance_first_interim_at is None:
                seg._utterance_first_interim_at = received_at
                if provider_timing and arrival_start is not None:
                    seg.first_interim_latency_ms.add(
                        (received_at - arrival_start) * 1000
                    )
            return

        seg.finals += 1
        seg.words += words
        seg.speech_s += max(0.0, audio_end_s - audio_start_s)
        if seg.first_final_at is None:
            seg.first_final_at = received_at
        if provider_timing:
            seg.timing_provider += 1
        else:
            seg.timing_estimated += 1
        if latency_ms is not None:
            seg.final_latency_ms.add(latency_ms)
        else:
            seg.latency_skipped_estimated += 1
        seg._last_final_latency_ms = latency_ms
        if seg._utterance_first_interim_at is not None:
            seg.finalization_ms.add(
                (received_at - seg._utterance_first_interim_at) * 1000
            )
            seg._utterance_first_interim_at = None
        if confidence is not None:
            seg.confidence.add(confidence)
        if speaker:
            seg.speaker_labels.add(speaker)
        if language:
            seg.detected_languages.add(language)

    def on_empty_transcript(self, identity: str) -> None:
        if seg := self._segment(identity):
            seg.empty_skipped += 1

    def on_publish(
        self, identity: str, *, duration_s: float, ok: bool, nbytes: int
    ) -> None:
        seg = self._segment(identity)
        if seg is None:
            return
        if not ok:
            seg.publish_failures += 1
            return
        publish_ms = duration_s * 1000
        seg.publish_ms.add(publish_ms)
        seg.transcript_bytes_published += nbytes
        if seg._last_final_latency_ms is not None:
            seg.end_to_end_ms.add(seg._last_final_latency_ms + publish_ms)
            seg._last_final_latency_ms = None

    def on_processing(self, identity: str, seconds: float) -> None:
        if seg := self._segment(identity):
            seg.processing_s += seconds

    def on_warning(self, identity: str, kind: str) -> None:
        if seg := self._segment(identity):
            if kind == "clock_reset":
                seg.clock_reset_warnings += 1
            elif kind == "frame_gap":
                seg.frame_gap_warnings += 1

    def on_error(self, identity: str, exc: BaseException) -> None:
        if seg := self._segment(identity):
            seg.errors += 1
            seg.last_error = f"{type(exc).__name__}: {exc}"[:500]

    # ------------------------------------------------------------------- finalize

    def finalize(self, end_reason: str = "session_end") -> dict[str, Any]:
        """Close open segments and build the metrics document."""
        now = self.ended_at = self.ended_at or time.time()
        for p in self.participants.values():
            if (seg := p.open_segment()) is not None:
                self._close(seg, "session_end")
                seg.left_at = min(seg.left_at or now, now)

        duration = max(0.0, now - self.started_at)
        process_cpu_s = self.sampler.process_cpu_s() if self.sampler else 0.0
        all_segments = [s for p in self.participants.values() for s in p.segments]
        all_processing = sum(s.processing_s for s in all_segments)
        common: dict[str, Any] = {
            "now": now,
            "session_duration_s": duration,
            "process_cpu_s": process_cpu_s,
            "all_processing_s": all_processing,
        }

        participants: dict[str, Any] = {}
        for pid, p in self.participants.items():
            segments = []
            for seg in p.segments:
                segments.append(
                    {**seg.header(now), **summarize_segments([seg], **common)}
                )
            participants[pid] = {
                "participant_id": pid,
                "livekit_identities": sorted({s.livekit_identity for s in p.segments}),
                "totals": summarize_segments(p.segments, **common),
                "segments": segments,
            }

        aggregate = summarize_segments(all_segments, **common)
        aggregate["presence"] = {
            "participants": len(self.participants),
            "total_joins": len(all_segments),
            "total_rejoins": len(all_segments) - len(self.participants),
            "connected_s": aggregate["presence"]["connected_s"],
            "peak_concurrent_streams": self.peak_concurrent_streams,
        }

        final_latency = StatSummary.merged([s.final_latency_ms for s in all_segments])
        total_finals = sum(s.finals for s in all_segments)
        cpu_mean = self.sampler.cpu_pct.mean if self.sampler else None

        return {
            "schema_version": SCHEMA_VERSION,
            "pipeline": {
                "which": self.pipeline,
                "provider": self.provider,
                "start_time": _iso(self.started_at),
                "end_time": _iso(now),
                "duration_s": _r(duration),
                "no_of_participants": len(self.participants),
                "rejoins": len(all_segments) - len(self.participants),
                "avg_cpu_pct": _r(cpu_mean, 2),
                "avg_latency_ms": _r(final_latency.mean, 2),
                "avg_processing_ms": _r(all_processing / total_finals * 1000, 3)
                if total_finals
                else None,
            },
            "session": {
                "session_id": self.session_id,
                "session_name": self.session_name,
                "project_id": self.project_id,
                "project_name": self.project_name,
                "room": self.room_name,
                "pipeline": self.pipeline,
                "provider": self.provider,
                "language": self.language,
                "started_at": _iso(self.started_at),
                "ended_at": _iso(now),
                "duration_s": _r(duration),
                "end_reason": end_reason,
            },
            "host": self._host_info(),
            "system": {
                "summary": self.sampler.summary() if self.sampler else None,
                "timeseries": self.sampler.timeseries if self.sampler else [],
            },
            "aggregate": aggregate,
            "participants": participants,
        }

    def _host_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "package_version": _package_version(),
            "cpu_count": os.cpu_count(),
            "cpu_limit": self.sampler.cpu_limit if self.sampler else None,
            "ecs_task_arn": self.ecs_task_arn,
        }
        try:
            import psutil

            info["memory_total_mb"] = round(psutil.virtual_memory().total / 1e6)
        except Exception:
            info["memory_total_mb"] = None
        return info

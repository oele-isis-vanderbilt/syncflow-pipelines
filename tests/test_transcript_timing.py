"""Tests for transcript segment timing (audio timeline and UTC conversion)."""

from datetime import UTC, datetime

import pytest
from livekit import rtc
from livekit.agents import stt

from syncflow_pipelines.stt import agent as agent_module
from syncflow_pipelines.stt.agent import (
    AudioFrameTimestamp,
    resolve_segment_timing,
    word_time_seconds,
)

T0 = 1_700_000_000.0  # wall-clock anchor for audio time 0.0


def _alt(start: float = 0.0, end: float = 0.0) -> stt.SpeechData:
    return stt.SpeechData(
        language="en-US", text="hello there everyone", start_time=start, end_time=end
    )


def _tracker(first_frame_time: float = T0, seconds_pushed: float = 0.0):
    return AudioFrameTimestamp(
        first_frame_time=first_frame_time,
        total_samples=int(seconds_pushed * 48000),
        sample_rate=48000,
    )


def test_first_frame_anchors_at_start_of_frame_audio(monkeypatch):
    monkeypatch.setattr(agent_module.time, "time", lambda: T0 + 0.30)
    frame = rtc.AudioFrame.create(
        sample_rate=48000, num_channels=1, samples_per_channel=480
    )
    tracker = AudioFrameTimestamp()

    tracker.update(frame)
    tracker.update(frame)

    assert tracker.first_frame_time == pytest.approx(T0 + 0.29)
    assert tracker.get_stream_duration_seconds() == pytest.approx(0.02)


def test_provider_times_are_used():
    timing = resolve_segment_timing(_alt(10.0, 11.5), _tracker(seconds_pushed=12.5), 3)

    assert timing.source == "provider"
    assert timing.audio_start_time == 10.0
    assert timing.audio_end_time == 11.5


def test_utc_is_anchor_plus_audio_time():
    tracker = _tracker()
    timing = resolve_segment_timing(_alt(10.0, 11.5), tracker, 3)

    start_utc = tracker.audio_time_to_utc(timing.audio_start_time)
    end_utc = tracker.audio_time_to_utc(timing.audio_end_time)

    assert start_utc == datetime.fromtimestamp(T0 + 10.0, tz=UTC)
    assert end_utc == datetime.fromtimestamp(T0 + 11.5, tz=UTC)
    assert (
        tracker.get_track_timestamp_for_audio_time(timing.audio_start_time)
        == 10_000_000
    )


def test_fallback_uses_audio_pushed_when_provider_has_no_times():
    timing = resolve_segment_timing(_alt(0.0, 0.0), _tracker(seconds_pushed=12.0), 3)

    assert timing.source == "estimated"
    assert timing.audio_end_time == pytest.approx(12.0)
    assert timing.audio_start_time == pytest.approx(12.0 - 3 * 0.3)


def test_fallback_without_tracker_is_zero():
    timing = resolve_segment_timing(_alt(), None, 3)
    assert (timing.audio_start_time, timing.audio_end_time) == (0.0, 0.0)


def test_riva_word_times_are_converted_from_milliseconds():
    # Riva plugin: raw 1500 ms + offset 2.0 s = 1502.0
    assert word_time_seconds(1502.0, 2.0, milliseconds=True) == pytest.approx(3.5)


def test_aws_word_times_pass_through():
    assert word_time_seconds(3.5, 2.0, milliseconds=False) == 3.5

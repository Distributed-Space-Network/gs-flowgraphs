"""DIFI context, sequence, timestamp, reorder, and restart state tests."""

from __future__ import annotations

from dataclasses import replace

import pytest

from difi.codec import (
    DataPacket,
    ReferencePoint,
    StandardContextPacket,
    Timestamp,
    TimestampType,
    VersionContextPacket,
)
from difi.stream import DifiStreamState, StreamError, StreamEventKind, StreamPolicy
from difi.transport import ReceivedPacket, StreamKey, UdpPeer

_PEER = UdpPeer("127.0.0.1", 41000)
_STREAM_ID = 7
_BASE_SECONDS = 100
_PS_PER_SAMPLE_1M = 1_000_000


def _timestamp(sample_index: int = 0, *, kind: TimestampType = TimestampType.POSIX) -> Timestamp:
    return Timestamp(kind, _BASE_SECONDS, sample_index * _PS_PER_SAMPLE_1M)


def _context(
    *,
    sequence: int = 0,
    sample_rate_hz: float = 1_000_000.0,
    timestamp: Timestamp | None = None,
    rf_frequency_hz: float = 401_500_000.0,
) -> StandardContextPacket:
    return StandardContextPacket(
        stream_id=_STREAM_ID,
        sequence=sequence,
        timestamp=timestamp or _timestamp(),
        context_changed=True,
        reference_point=ReferencePoint.IF,
        bandwidth_hz=min(200_000.0, sample_rate_hz),
        if_frequency_hz=0.0,
        rf_frequency_hz=rf_frequency_hz,
        if_band_offset_hz=0.0,
        reference_level_dbm=-20.0,
        scaling_level_db=0.0,
        gain_stage_1_db=0.0,
        gain_stage_2_db=12.5,
        sample_rate_hz=sample_rate_hz,
        state_event_indicator=0xA0004000,
    )


def _data(
    sequence: int,
    sample_index: int,
    *,
    sample_count: int = 4,
    kind: TimestampType = TimestampType.POSIX,
    fill: int = 0,
) -> DataPacket:
    return DataPacket(
        _STREAM_ID,
        sequence,
        _timestamp(sample_index, kind=kind),
        bytes([fill]) * (sample_count * 4),
    )


def _class(packet: object) -> tuple[int, int]:
    if isinstance(packet, DataPacket):
        return 0, 0
    if isinstance(packet, StandardContextPacket):
        return 0, 1
    if isinstance(packet, VersionContextPacket):
        return 1, 4
    raise AssertionError(type(packet))


def _received(packet: object, *, monotonic: float = 10.0) -> ReceivedPacket:
    info, packet_class = _class(packet)
    return ReceivedPacket(
        StreamKey("session", _PEER, _STREAM_ID, info, packet_class),
        packet,  # type: ignore[arg-type]
        100,
        monotonic,
    )


def _state(**overrides: object) -> DifiStreamState:
    values: dict[str, object] = {
        "session_id": "session",
        "peer": _PEER,
        "stream_id": _STREAM_ID,
        "context_ttl_s": 5.0,
        "reorder_window_packets": 4,
        "max_recent_packets": 32,
    }
    values.update(overrides)
    return DifiStreamState(StreamPolicy(**values))


def _establish(state: DifiStreamState, **context_overrides: object) -> str:
    update = state.ingest(_received(_context(**context_overrides)))
    assert [event.kind for event in update.events] == [StreamEventKind.CONTEXT_ESTABLISHED]
    assert state.context_hash is not None
    return state.context_hash


def test_data_is_rejected_until_matching_context_exists() -> None:
    state = _state()
    update = state.ingest(_received(_data(0, 0)))
    assert update.samples == ()
    assert [event.kind for event in update.events] == [StreamEventKind.DATA_WITHOUT_CONTEXT]
    assert state.output_sample_offset == 0


def test_sequence_rollover_14_15_0_1_preserves_offsets_and_source_time() -> None:
    state = _state()
    context_hash = _establish(state)
    updates = [
        state.ingest(_received(_data(seq, index)))
        for seq, index in zip((14, 15, 0, 1), (0, 4, 8, 12), strict=True)
    ]
    samples = [sample for update in updates for sample in update.samples]
    assert [sample.output_sample_offset for sample in samples] == [0, 4, 8, 12]
    assert [sample.sample_count for sample in samples] == [4, 4, 4, 4]
    assert {sample.context_hash for sample in samples} == {context_hash}
    assert state.output_sample_offset == 16
    assert all(update.events == () for update in updates)


def test_bounded_reorder_releases_packets_in_timestamp_order() -> None:
    state = _state(reorder_window_packets=2)
    _establish(state)
    assert state.ingest(_received(_data(0, 0))).samples[0].output_sample_offset == 0

    held = state.ingest(_received(_data(2, 8, fill=2)))
    assert held == replace(held, samples=(), events=())
    assert state.buffered_packets == 1

    released = state.ingest(_received(_data(1, 4, fill=1)))
    assert [sample.payload[0] for sample in released.samples] == [1, 2]
    assert [sample.output_sample_offset for sample in released.samples] == [4, 8]
    assert [event.kind for event in released.events] == [StreamEventKind.REORDERED]
    assert state.buffered_packets == 0


def test_flush_declares_gap_with_missing_samples_packets_and_new_generation() -> None:
    state = _state(reorder_window_packets=2)
    _establish(state)
    state.ingest(_received(_data(0, 0)))
    state.ingest(_received(_data(3, 12)))
    assert state.buffered_packets == 1

    update = state.flush_reorder()
    assert len(update.samples) == 1
    assert update.samples[0].output_sample_offset == 4
    assert update.samples[0].generation == 1
    assert len(update.events) == 1
    event = update.events[0]
    assert event.kind is StreamEventKind.GAP
    assert event.generation == 1
    assert event.output_sample_offset == 4
    assert event.missing_samples == 8
    assert event.missing_packets == 2


def test_packet_beyond_reorder_window_declares_gap_without_guessing_wrap() -> None:
    state = _state(reorder_window_packets=1)
    _establish(state)
    state.ingest(_received(_data(0, 0)))
    update = state.ingest(_received(_data(3, 12)))
    assert [event.kind for event in update.events] == [StreamEventKind.GAP]
    assert update.events[0].missing_samples == 8
    assert update.events[0].missing_packets == 2
    assert update.samples[0].generation == 1


def test_duplicate_and_late_packets_are_observable_and_never_released_twice() -> None:
    state = _state()
    _establish(state)
    first = _data(0, 0)
    assert len(state.ingest(_received(first)).samples) == 1

    duplicate = state.ingest(_received(first))
    assert duplicate.samples == ()
    assert duplicate.events[0].kind is StreamEventKind.DUPLICATE

    late = state.ingest(_received(_data(15, 0, fill=9)))
    assert late.samples == ()
    assert late.events[0].kind is StreamEventKind.LATE
    assert state.output_sample_offset == 4


def test_continuous_timestamp_with_inconsistent_sequence_is_ambiguous() -> None:
    state = _state()
    _establish(state)
    state.ingest(_received(_data(0, 0)))
    update = state.ingest(_received(_data(5, 4)))
    assert update.events[0].kind is StreamEventKind.AMBIGUOUS
    assert update.events[0].generation == 1
    assert update.samples == ()
    assert state.output_sample_offset == 4
    resumed = state.ingest(_received(_data(6, 8)))
    assert resumed.samples[0].generation == 1
    assert resumed.samples[0].output_sample_offset == 4


def test_forced_gap_preserves_other_bounded_future_packets() -> None:
    state = _state(reorder_window_packets=2)
    _establish(state)
    state.ingest(_received(_data(0, 0)))
    state.ingest(_received(_data(2, 8, fill=2)))

    forced = state.ingest(_received(_data(4, 16, fill=4)))
    assert [sample.payload[0] for sample in forced.samples] == [2]
    assert forced.events[0].kind is StreamEventKind.GAP
    assert forced.events[0].missing_samples == 4
    assert state.buffered_packets == 1

    final = state.flush_reorder()
    assert [sample.payload[0] for sample in final.samples] == [4]
    assert final.events[0].kind is StreamEventKind.GAP
    assert state.buffered_packets == 0


def test_periodic_identical_context_refresh_does_not_reset_generation() -> None:
    state = _state()
    first_hash = _establish(state)
    refreshed_context = _context(sequence=1, timestamp=_timestamp(4))
    refreshed = state.ingest(_received(refreshed_context, monotonic=12.0))
    assert refreshed.events[0].kind is StreamEventKind.CONTEXT_REFRESHED
    assert refreshed.events[0].context_hash == first_hash
    assert state.generation == 0


def test_identical_refresh_preserves_original_effectivity_for_delayed_data() -> None:
    state = _state(reorder_window_packets=2)
    _establish(state)
    state.ingest(_received(_data(0, 0)))
    state.ingest(_received(_context(sequence=1, timestamp=_timestamp(12)), monotonic=11.0))

    delayed = state.ingest(_received(_data(1, 4), monotonic=11.1))
    assert len(delayed.samples) == 1
    assert delayed.events == ()


def test_context_timestamp_epoch_change_is_a_descriptor_change() -> None:
    state = _state()
    _establish(state)
    changed = state.ingest(
        _received(
            _context(sequence=1, timestamp=_timestamp(kind=TimestampType.UTC)),
            monotonic=11.0,
        )
    )
    assert changed.events[0].kind is StreamEventKind.CONTEXT_CHANGED
    assert changed.events[0].generation == 1


def test_descriptor_change_resets_continuity_but_preserves_output_offset() -> None:
    state = _state()
    first_hash = _establish(state)
    state.ingest(_received(_data(0, 0)))
    changed = state.ingest(
        _received(
            _context(sequence=1, timestamp=_timestamp(4), rf_frequency_hz=402_000_000.0),
            monotonic=11.0,
        )
    )
    assert changed.events[0].kind is StreamEventKind.CONTEXT_CHANGED
    assert changed.events[0].generation == 1
    assert changed.events[0].context_hash != first_hash
    assert state.output_sample_offset == 4
    next_data = state.ingest(_received(_data(9, 4), monotonic=11.1))
    assert next_data.samples[0].generation == 1
    assert next_data.samples[0].output_sample_offset == 4


def test_expired_context_rejects_data_and_requires_new_context() -> None:
    state = _state(context_ttl_s=5.0)
    _establish(state)
    expired = state.ingest(_received(_data(0, 0), monotonic=15.001))
    assert expired.samples == ()
    assert expired.events[0].kind is StreamEventKind.CONTEXT_EXPIRED
    assert expired.events[0].generation == 1
    assert state.context_hash is None
    again = state.ingest(_received(_data(0, 0), monotonic=15.1))
    assert again.events[0].kind is StreamEventKind.DATA_WITHOUT_CONTEXT


def test_restart_clears_context_buffer_and_sequence_state() -> None:
    state = _state(reorder_window_packets=2)
    _establish(state)
    state.ingest(_received(_data(0, 0)))
    state.ingest(_received(_data(2, 8)))
    assert state.buffered_packets == 1
    restarted = state.restart("receiver process restarted")
    assert restarted.events[0].kind is StreamEventKind.RESTART
    assert restarted.events[0].generation == 1
    assert state.buffered_packets == 0
    assert state.context_hash is None
    assert (
        state.ingest(_received(_data(1, 4))).events[0].kind is StreamEventKind.DATA_WITHOUT_CONTEXT
    )


def test_version_context_is_recorded_without_authorizing_data() -> None:
    state = _state()
    version = VersionContextPacket(
        _STREAM_ID,
        0,
        _timestamp(),
        True,
        2026,
        220,
        1,
    )
    update = state.ingest(_received(version))
    assert update.events[0].kind is StreamEventKind.VERSION
    assert (
        state.ingest(_received(_data(0, 0))).events[0].kind is StreamEventKind.DATA_WITHOUT_CONTEXT
    )


def test_different_timestamp_epoch_is_rejected_without_changing_offset() -> None:
    state = _state()
    _establish(state)
    update = state.ingest(_received(_data(0, 0, kind=TimestampType.UTC)))
    assert update.samples == ()
    assert update.events[0].kind is StreamEventKind.AMBIGUOUS
    assert update.events[0].generation == 1
    assert state.output_sample_offset == 0


def test_nonintegral_sample_period_accepts_nearest_picosecond_timestamp() -> None:
    state = _state()
    _establish(state, sample_rate_hz=44_100.0)
    first = DataPacket(_STREAM_ID, 0, _timestamp(), bytes(4))
    second = DataPacket(
        _STREAM_ID,
        1,
        Timestamp(TimestampType.POSIX, _BASE_SECONDS, 22_675_737),
        bytes(4),
    )
    assert len(state.ingest(_received(first)).samples) == 1
    update = state.ingest(_received(second))
    assert len(update.samples) == 1
    assert update.events == ()


def test_wrong_session_peer_or_stream_never_enters_state() -> None:
    state = _state()
    packet = _context()
    info, packet_class = _class(packet)
    bad_keys = [
        StreamKey("other", _PEER, _STREAM_ID, info, packet_class),
        StreamKey("session", UdpPeer("127.0.0.1", 41001), _STREAM_ID, info, packet_class),
        StreamKey("session", _PEER, _STREAM_ID + 1, info, packet_class),
    ]
    for key in bad_keys:
        with pytest.raises(StreamError):
            state.ingest(ReceivedPacket(key, packet, 100, 10.0))
    assert state.context_hash is None


def test_packet_class_key_must_match_decoded_packet() -> None:
    state = _state()
    packet = _data(0, 0)
    wrong_key = StreamKey("session", _PEER, _STREAM_ID, 0, 1)
    with pytest.raises(StreamError, match="class key"):
        state.ingest(ReceivedPacket(wrong_key, packet, 100, 10.0))
    assert state.output_sample_offset == 0


def test_nonfinite_receive_clock_is_rejected_before_state_mutation() -> None:
    state = _state()
    packet = _context()
    received = replace(_received(packet), received_monotonic=float("nan"))
    with pytest.raises(StreamError, match="monotonic"):
        state.ingest(received)
    assert state.context_hash is None


@pytest.mark.parametrize("window", [-1, 8, True])
def test_reorder_window_is_capped_below_half_the_sequence_space(window: object) -> None:
    with pytest.raises(StreamError, match="reorder_window"):
        StreamPolicy("session", _PEER, _STREAM_ID, reorder_window_packets=window)  # type: ignore[arg-type]

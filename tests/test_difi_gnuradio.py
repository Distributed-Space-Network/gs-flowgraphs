"""Pure tests for the bounded DIFI/GNU Radio IQ seam adapters."""

from __future__ import annotations

import hashlib
import json
import socket
from dataclasses import replace

import numpy as np
import pytest

from difi.codec import DataPacket, ReferencePoint, StandardContextPacket, Timestamp, TimestampType
from difi.gnuradio import (
    DifiEgressAdapter,
    DifiIngressAdapter,
    DifiIqError,
    DifiUdpConsumer,
    DifiUdpProducer,
    TimestampMode,
    cf32_to_cs16,
    cs16_to_cf32,
    descriptor_for,
    parse_runtime_plan,
    require_descriptor_match,
)
from difi.timebase import SampleClockOrigin, TimeQualityEvidence
from difi.transport import LocalSendReceipt, ReceivedPacket, StreamKey, UdpPeer


def _profile(profile_id: str, role: str, *, stream_ids: list[int] | None = None) -> dict:
    consumer = role == "consumer"
    value = {
        "id": profile_id,
        "role": role,
        "wire_profile": "difi-v1.2.1-standard-flow-cs16-v1",
        "transport": "udp_ipv4_lab",
        "isolated_network": True,
        "interface": "difi0",
        "local_address": "127.0.0.1",
        "local_port": 42000 if consumer else 41000,
        "peer_address": "127.0.0.1",
        "peer_port": 41000 if consumer else 42000,
        "source_allowlist": ["127.0.0.1/32"] if consumer else [],
        "credential_ref": None,
        "stream_ids": stream_ids or [7],
        "information_class_code": 0,
        "packet_class_code": 0,
        "sample_format": "cs16",
        "sample_rate_hz": 1_000_000,
        "path_mtu": 1500,
        "max_datagram_bytes": 108,
        "context_interval_packets": 2,
        "timestamp_mode": "host_utc",
        "timestamp_epoch": "posix",
        "doppler_owner": "none",
        "reference_point": "post_channelizer",
        "queue_packets": 2,
        "reorder_packets": 1,
        "max_packet_rate": 100000,
    }
    value["profile_hash"] = hashlib.sha256(
        json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    return value


def _plan(*, source: bool = True, sinks: int = 0) -> dict:
    profiles = []
    source_id = None
    if source:
        source_id = "cloud.rx"
        profiles.append(_profile(source_id, "consumer"))
    sink_ids = []
    for index in range(sinks):
        profile_id = f"station.tx{index}"
        sink_ids.append(profile_id)
        profiles.append(_profile(profile_id, "producer"))
    return {
        "schema": "gs-difi-runtime-plan-v1",
        "session_id": "pass-1",
        "iq_source": "difi" if source else "soapy",
        "source_profile_id": source_id,
        "sink_profile_ids": sink_ids,
        "profiles": profiles,
    }


def _rehash(profile: dict) -> None:
    content = {key: value for key, value in profile.items() if key != "profile_hash"}
    profile["profile_hash"] = hashlib.sha256(
        json.dumps(content, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def _free_udp_ports() -> tuple[int, int]:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as first, socket.socket(
        socket.AF_INET, socket.SOCK_DGRAM
    ) as second:
        first.bind(("127.0.0.1", 0))
        second.bind(("127.0.0.1", 0))
        return int(first.getsockname()[1]), int(second.getsockname()[1])


def _received(packet, *, monotonic: float = 10.0) -> ReceivedPacket:
    packet_class = 1 if isinstance(packet, StandardContextPacket) else 0
    return ReceivedPacket(
        StreamKey("pass-1", UdpPeer("127.0.0.1", 41000), 7, 0, packet_class),
        packet,
        100,
        monotonic,
    )


def test_runtime_plan_is_revalidated_and_profile_hash_is_pinned() -> None:
    parsed = parse_runtime_plan(_plan(source=True, sinks=1))
    assert parsed.source is not None
    assert parsed.source.id == "cloud.rx"
    assert [sink.id for sink in parsed.sinks] == ["station.tx0"]

    tampered = _plan()
    tampered["profiles"][0]["sample_rate_hz"] = 2_000_000
    with pytest.raises(DifiIqError, match="hash"):
        parse_runtime_plan(tampered)


def test_one_complex_port_refuses_ambiguous_multiple_streams() -> None:
    plan = _plan()
    plan["profiles"][0] = _profile("cloud.rx", "consumer", stream_ids=[7, 8])
    with pytest.raises(DifiIqError, match="exactly one"):
        parse_runtime_plan(plan)


def test_cf32_cs16_q15_conversion_is_exact_and_clipping_is_counted() -> None:
    values = np.array([-1 - 1j, -0.5 + 0.25j, 0j, (32767 / 32768) + 1.5j], np.complex64)
    payload, clipped = cf32_to_cs16(values)
    restored = cs16_to_cf32(payload)
    assert clipped == 1
    np.testing.assert_array_equal(
        restored,
        np.array([-1 - 1j, -0.5 + 0.25j, 0j, (32767 / 32768) + 32767j / 32768], np.complex64),
    )


def test_descriptor_rejects_mismatch_and_double_doppler() -> None:
    profile = parse_runtime_plan(_plan()).source
    assert profile is not None
    descriptor = descriptor_for(profile, center_frequency_hz=401_500_000, bandwidth_hz=200_000)
    require_descriptor_match(descriptor, descriptor)
    with pytest.raises(DifiIqError, match="do not match"):
        require_descriptor_match(descriptor, replace(descriptor, bandwidth_hz=100_000))

    raw = _profile("cloud.rx", "consumer")
    raw["reference_point"] = "post_doppler"
    raw["doppler_owner"] = "producer"
    _rehash(raw)
    plan = _plan()
    plan["profiles"] = [raw]
    doppler_descriptor = descriptor_for(
        parse_runtime_plan(plan).source,  # type: ignore[arg-type]
        center_frequency_hz=401_500_000,
        bandwidth_hz=200_000,
    )
    with pytest.raises(DifiIqError, match="twice"):
        require_descriptor_match(doppler_descriptor, doppler_descriptor, local_doppler_applied=True)
    with pytest.raises(DifiIqError, match="representable"):
        replace(descriptor, bandwidth_hz=200_000.1)


def test_distinct_endpoint_profiles_can_share_one_exact_iq_semantics() -> None:
    parsed = parse_runtime_plan(_plan(source=True, sinks=1))
    assert parsed.source is not None
    source = descriptor_for(
        parsed.source, center_frequency_hz=401_500_000, bandwidth_hz=200_000
    )
    sink = descriptor_for(
        parsed.sinks[0], center_frequency_hz=401_500_000, bandwidth_hz=200_000
    )
    assert source.profile_id != sink.profile_id
    require_descriptor_match(source, sink)


def test_egress_never_blocks_and_counts_bounded_queue_loss() -> None:
    profile = parse_runtime_plan(_plan(source=False, sinks=1)).sinks[0]
    descriptor = descriptor_for(profile, center_frequency_hz=401_500_000, bandwidth_hz=200_000)
    sent = []

    def send(packet):
        sent.append(packet)
        return LocalSendReceipt(True, False, 100, "local only")

    adapter = DifiEgressAdapter(profile, descriptor, send)
    # 108-byte datagram permits twenty complex samples; queue capacity is two packets.
    samples = np.arange(60, dtype=np.float32).astype(np.complex64) / 64
    assert adapter.offer(samples, timestamp=Timestamp(TimestampType.POSIX, 100, 0)) == 40
    assert adapter.stats.samples_dropped == 20
    assert adapter.queued_packets == 2
    assert adapter.drain() == 2
    assert [type(packet) for packet in sent] == [
        StandardContextPacket,
        DataPacket,
        DataPacket,
    ]
    assert sent[0].context_changed is True
    assert sent[1].timestamp.fractional_picoseconds == 0
    assert sent[2].timestamp.fractional_picoseconds == 20_000_000

    with pytest.raises(DifiIqError, match="finite"):
        adapter.offer(
            np.array([complex(float("nan"), 0)], np.complex64),
            timestamp=Timestamp(TimestampType.POSIX, 100, 60_000_000),
        )


def test_egress_context_rollover_does_not_invent_a_context_change() -> None:
    raw = _profile("station.tx0", "producer")
    raw["context_interval_packets"] = 1
    _rehash(raw)
    plan = _plan(source=False)
    plan["sink_profile_ids"] = ["station.tx0"]
    plan["profiles"] = [raw]
    profile = parse_runtime_plan(plan).sinks[0]
    descriptor = descriptor_for(profile, center_frequency_hz=401_500_000, bandwidth_hz=200_000)
    contexts = []

    def send(packet):
        if isinstance(packet, StandardContextPacket):
            contexts.append(packet)
        return LocalSendReceipt(True, False, 100, "local only")

    adapter = DifiEgressAdapter(profile, descriptor, send)
    for index in range(17):
        adapter.offer(
            np.array([0j], np.complex64),
            timestamp=Timestamp(TimestampType.POSIX, 100, index * 1_000_000),
        )
        adapter.drain()
    assert len(contexts) == 17
    assert contexts[0].context_changed is True
    assert all(context.context_changed is False for context in contexts[1:])


def test_egress_coalesces_small_scheduler_offers_before_udp_submission() -> None:
    profile = parse_runtime_plan(_plan(source=False, sinks=1)).sinks[0]
    descriptor = descriptor_for(profile, center_frequency_hz=401_500_000, bandwidth_hz=200_000)
    sent = []
    adapter = DifiEgressAdapter(
        profile,
        descriptor,
        lambda packet: (
            sent.append(packet) or LocalSendReceipt(True, False, 108, "local only")
        ),
    )
    for index in range(20):
        assert adapter.offer(
            np.array([index / 64], np.complex64),
            timestamp=Timestamp(TimestampType.POSIX, 100, index * 1_000_000),
        ) == 1
    assert adapter.queued_packets == 1
    assert adapter.drain(flush_partial=False) == 1
    assert sum(isinstance(packet, DataPacket) for packet in sent) == 1


def test_hardware_required_egress_refuses_missing_or_stale_clock_evidence() -> None:
    raw = _profile("station.tx0", "producer")
    raw["timestamp_mode"] = "hardware_required"
    raw["timestamp_epoch"] = "utc"
    _rehash(raw)
    plan = _plan(source=False)
    plan["sink_profile_ids"] = ["station.tx0"]
    plan["profiles"] = [raw]
    profile = parse_runtime_plan(plan).sinks[0]
    descriptor = descriptor_for(profile, center_frequency_hz=401_500_000, bandwidth_hz=200_000)
    sent = []
    adapter = DifiEgressAdapter(
        profile,
        descriptor,
        lambda packet: (
            sent.append(packet) or LocalSendReceipt(True, False, 108, "local only")
        ),
    )
    timestamp = Timestamp(TimestampType.UTC, 2_000, 0)
    with pytest.raises(DifiIqError, match="measured sample-clock evidence"):
        adapter.offer(np.array([0j], np.complex64), timestamp=timestamp)
    quality = TimeQualityEvidence(
        "xtrx0-rx0",
        TimestampType.UTC,
        SampleClockOrigin.SDR_HARDWARE,
        1,
        True,
        True,
        True,
        2_000,
        1_999,
        2_005,
    )
    with pytest.raises(DifiIqError, match="stale"):
        adapter.offer(
            np.array([0j], np.complex64),
            timestamp=timestamp,
            quality=quality,
            observed_posix_seconds=2_006,
        )
    assert adapter.offer(
        np.array([0j], np.complex64),
        timestamp=timestamp,
        quality=quality,
        observed_posix_seconds=2_000,
    ) == 1
    assert adapter.drain() == 1
    context = next(packet for packet in sent if isinstance(packet, StandardContextPacket))
    assert context.state_event_indicator == 0xE00E0000


def test_ingress_releases_nothing_before_exact_context_then_marks_gap_reset() -> None:
    profile = parse_runtime_plan(_plan()).source
    assert profile is not None
    descriptor = descriptor_for(profile, center_frequency_hz=401_500_000, bandwidth_hz=200_000)
    resets = []
    adapter = DifiIngressAdapter("pass-1", profile, descriptor, on_decoder_reset=resets.append)
    timestamp = Timestamp(TimestampType.POSIX, 100, 0)
    data0 = DataPacket(7, 0, timestamp, b"\x00\x01\x00\x02" * 2)
    adapter.ingest(_received(data0))
    assert adapter.drain() == ()

    context = StandardContextPacket(
        7,
        0,
        timestamp,
        True,
        reference_point=ReferencePoint.IF,
        bandwidth_hz=200_000,
        if_frequency_hz=0,
        rf_frequency_hz=401_500_000,
        if_band_offset_hz=0,
        reference_level_dbm=0,
        scaling_level_db=0,
        gain_stage_1_db=0,
        gain_stage_2_db=0,
        sample_rate_hz=1_000_000,
    )
    adapter.ingest(_received(context))
    adapter.ingest(_received(data0))
    first = adapter.drain()
    assert len(first) == 1
    np.testing.assert_array_equal(
        first[0].samples,
        np.array([(1 + 2j) / 32768, (1 + 2j) / 32768], np.complex64),
    )

    # Skip two samples in source time. The stream layer emits GAP and the
    # accepted successor carries a decoder-reset boundary.
    data_gap = DataPacket(
        7,
        1,
        Timestamp(TimestampType.POSIX, 100, 4_000_000),
        b"\x00\x03\x00\x04" * 2,
    )
    update = adapter.ingest(_received(data_gap))
    assert any(event.kind.value == "gap" for event in update.events)
    second = adapter.drain()
    assert second[0].discontinuity_before is True
    assert resets == ["gap"]


def test_ingress_rejects_context_descriptor_drift() -> None:
    profile = parse_runtime_plan(_plan()).source
    assert profile is not None
    descriptor = descriptor_for(profile, center_frequency_hz=401_500_000, bandwidth_hz=200_000)
    adapter = DifiIngressAdapter("pass-1", profile, descriptor)
    packet = StandardContextPacket(
        7,
        0,
        Timestamp(TimestampType.POSIX, 100, 0),
        True,
        ReferencePoint.IF,
        100_000,
        0,
        401_500_000,
        0,
        0,
        0,
        0,
        0,
        1_000_000,
    )
    with pytest.raises(DifiIqError, match="bandwidth"):
        adapter.ingest(_received(packet))


def test_hardware_required_context_requires_utc_epoch() -> None:
    raw = _profile("cloud.rx", "consumer")
    raw["timestamp_mode"] = "hardware_required"
    raw["timestamp_epoch"] = "utc"
    _rehash(raw)
    plan = _plan()
    plan["profiles"] = [raw]
    profile = parse_runtime_plan(plan).source
    assert profile is not None and profile.timestamp_mode is TimestampMode.HARDWARE_REQUIRED
    descriptor = descriptor_for(profile, center_frequency_hz=401_500_000, bandwidth_hz=200_000)
    adapter = DifiIngressAdapter("pass-1", profile, descriptor)
    packet = StandardContextPacket(
        7,
        0,
        Timestamp(TimestampType.POSIX, 100, 0),
        True,
        ReferencePoint.IF,
        200_000,
        0,
        401_500_000,
        0,
        0,
        0,
        0,
        0,
        1_000_000,
    )
    with pytest.raises(DifiIqError, match="epoch"):
        adapter.ingest(_received(packet))


def test_bounded_udp_runtime_round_trips_context_gated_iq() -> None:
    producer_port, consumer_port = _free_udp_ports()
    plan_value = _plan(source=True, sinks=1)
    consumer_raw, producer_raw = plan_value["profiles"]
    consumer_raw["local_port"] = consumer_port
    consumer_raw["peer_port"] = producer_port
    producer_raw["local_port"] = producer_port
    producer_raw["peer_port"] = consumer_port
    _rehash(consumer_raw)
    _rehash(producer_raw)
    parsed = parse_runtime_plan(plan_value)
    assert parsed.source is not None
    source_descriptor = descriptor_for(
        parsed.source, center_frequency_hz=401_500_000, bandwidth_hz=200_000
    )
    sink_descriptor = descriptor_for(
        parsed.sinks[0], center_frequency_hz=401_500_000, bandwidth_hz=200_000
    )
    require_descriptor_match(source_descriptor, sink_descriptor)
    samples = np.tile(
        np.array([-1 - 1j, -0.5 + 0.25j, 0j, 0.75 - 0.125j], np.complex64), 10
    )
    with DifiUdpConsumer(
        "pass-1", parsed.source, source_descriptor
    ) as consumer, DifiUdpProducer(
        "pass-1", parsed.sinks[0], sink_descriptor
    ) as producer:
        assert producer.offer(
            samples, timestamp=Timestamp(TimestampType.POSIX, 100, 0)
        ) == len(samples)
        assert producer.poll() == 2
        accepted = 0
        for _ in range(20):
            accepted += consumer.poll()
            if accepted >= 3:
                break
        chunks = consumer.drain()
    assert len(chunks) == 2
    np.testing.assert_array_equal(np.concatenate([chunk.samples for chunk in chunks]), samples)

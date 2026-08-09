"""Pure tests for the bounded DIFI/GNU Radio IQ seam adapters."""

from __future__ import annotations

import hashlib
import json
import socket
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from difi.codec import (
    DataPacket,
    ReferencePoint,
    StandardContextPacket,
    Timestamp,
    TimestampType,
    VersionContextPacket,
)
from difi.continuity import replay_journal
from difi.gnuradio import (
    DifiEgressAdapter,
    DifiEgressRuntime,
    DifiIngressAdapter,
    DifiIngressRuntime,
    DifiIqError,
    DifiUdpConsumer,
    DifiUdpProducer,
    HostSampleTimeline,
    TimestampMode,
    cf32_to_cs16,
    cs16_to_cf32,
    descriptor_for,
    live_soapy_post_doppler_descriptor,
    parse_runtime_plan,
    require_descriptor_match,
)
from difi.timebase import SampleClockOrigin, TimeQualityEvidence
from difi.transport import (
    LocalSendReceipt,
    ReceivedPacket,
    StreamKey,
    TransportCounters,
    UdpPeer,
)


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


def _post_doppler_source_plan():
    plan = _plan()
    plan["profiles"][0]["reference_point"] = "post_doppler"
    plan["profiles"][0]["doppler_owner"] = "producer"
    _rehash(plan["profiles"][0])
    return plan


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


def test_live_soapy_descriptor_uses_readback_plus_realized_dsp_transform() -> None:
    raw = _profile("station.tx0", "producer")
    raw["reference_point"] = "post_doppler"
    raw["doppler_owner"] = "producer"
    _rehash(raw)
    plan = _plan(source=False)
    plan["sink_profile_ids"] = ["station.tx0"]
    plan["profiles"] = [raw]
    profile = parse_runtime_plan(plan).sinks[0]
    descriptor = live_soapy_post_doppler_descriptor(
        profile,
        {
            "frequency_hz": 401_400_000,
            "sample_rate_hz": 2_000_000,
            "bandwidth_hz": 2_000_000,
        },
        expected_capture_rate_hz=2_000_000,
        lo_offset_hz=100_000,
        channel_rate_hz=1_000_000,
    )
    assert descriptor.center_frequency_hz == 401_500_000
    assert descriptor.bandwidth_hz == descriptor.sample_rate_hz == 1_000_000

    with pytest.raises(DifiIqError, match="sample-rate readback"):
        live_soapy_post_doppler_descriptor(
            profile,
            {"frequency_hz": 401_400_000, "sample_rate_hz": 1_999_000},
            expected_capture_rate_hz=2_000_000,
            lo_offset_hz=100_000,
            channel_rate_hz=1_000_000,
        )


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


def test_host_timeline_anchors_once_and_advances_only_by_sample_index() -> None:
    profile = parse_runtime_plan(_plan(source=False, sinks=1)).sinks[0]
    calls = []

    def clock_ns() -> int:
        calls.append(None)
        return 100_000_000_123 + len(calls) * 999_000_000

    timeline = HostSampleTimeline(profile, clock_ns=clock_ns)
    first = timeline.next(250_000)
    second = timeline.next(750_000)
    third = timeline.next(1)
    assert len(calls) == 1
    assert first == Timestamp(TimestampType.POSIX, 100, 999_000_123_000)
    assert second == Timestamp(TimestampType.POSIX, 101, 249_000_123_000)
    assert third == Timestamp(TimestampType.POSIX, 101, 999_000_123_000)
    assert timeline.samples_timed == 1_000_001


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("timestamp_mode", "hardware_required", "hardware_required"),
        ("timestamp_epoch", "utc", "POSIX epoch"),
    ],
)
def test_live_host_timeline_refuses_unproved_time_contracts(
    field: str, value: str, match: str
) -> None:
    raw = _profile("station.tx0", "producer")
    raw[field] = value
    _rehash(raw)
    plan = _plan(source=False)
    plan["sink_profile_ids"] = ["station.tx0"]
    plan["profiles"] = [raw]
    with pytest.raises(DifiIqError, match=match):
        HostSampleTimeline(parse_runtime_plan(plan).sinks[0])


class _FakeProducer:
    def __init__(self, _session_id, profile, descriptor) -> None:
        self.sent = []
        self.closed = False
        self.adapter = DifiEgressAdapter(
            profile,
            descriptor,
            lambda packet: (
                self.sent.append(packet) or LocalSendReceipt(True, False, 108, "local only")
            ),
        )

    def offer(self, samples, *, timestamp):
        return self.adapter.offer(samples, timestamp=timestamp)

    def poll(self, *, max_packets, flush_partial):
        return self.adapter.drain(max_packets=max_packets, flush_partial=flush_partial)

    def flush(self, *, max_packets):
        return self.adapter.drain(max_packets=max_packets, flush_partial=True)

    def close(self) -> None:
        self.closed = True


def test_supervised_egress_fans_out_one_timeline_and_flushes() -> None:
    plan = parse_runtime_plan(_plan(source=False, sinks=2))
    descriptors = tuple(
        descriptor_for(profile, center_frequency_hz=401_500_000, bandwidth_hz=1_000_000)
        for profile in plan.sinks
    )
    runtime = DifiEgressRuntime(
        plan,
        descriptors,
        producer_factory=_FakeProducer,
        clock_ns=lambda: 100_000_000_000,
    )
    assert runtime.offer(np.zeros(7, np.complex64)) == 7
    assert runtime.offer(np.zeros(13, np.complex64)) == 13
    assert runtime.poll() == 2
    summaries = runtime.finish()
    assert all(summary["samples_offered"] == 20 for summary in summaries)
    assert all(summary["packets_locally_sent"] == 1 for summary in summaries)
    assert all(summary["samples_locally_sent"] == 20 for summary in summaries)
    assert all(summary["packets_remote_delivery_confirmed"] == 0 for summary in summaries)
    assert all(summary["samples_remote_delivery_confirmed"] == 0 for summary in summaries)
    assert all(
        summary["source_timestamp_kind"] == int(TimestampType.POSIX)
        for summary in summaries
    )
    assert all(summary["first_source_integer_seconds"] == 100 for summary in summaries)
    assert all(summary["first_source_fractional_picoseconds"] == 0 for summary in summaries)
    assert all(summary["end_source_integer_seconds"] == 100 for summary in summaries)
    assert all(summary["end_source_fractional_picoseconds"] == 20_000_000 for summary in summaries)
    for producer in runtime.producers:
        versions = [packet for packet in producer.sent if isinstance(packet, VersionContextPacket)]
        assert versions == [
            VersionContextPacket(
                stream_id=7,
                sequence=0,
                timestamp=Timestamp(TimestampType.POSIX, 100, 0),
                context_changed=True,
                year=2026,
                day_of_year=220,
                revision=1,
            )
        ]
        data = [packet for packet in producer.sent if isinstance(packet, DataPacket)]
        assert len(data) == 1
        assert data[0].timestamp == Timestamp(TimestampType.POSIX, 100, 0)
        assert producer.closed is True


def test_egress_distinguishes_remote_confirmation_from_local_submission() -> None:
    profile = parse_runtime_plan(_plan(source=False, sinks=1)).sinks[0]
    descriptor = descriptor_for(profile, center_frequency_hz=401_500_000, bandwidth_hz=200_000)
    adapter = DifiEgressAdapter(
        profile,
        descriptor,
        lambda _packet: LocalSendReceipt(True, True, 108, "test peer confirmed"),
    )

    assert adapter.offer(
        np.zeros(4, np.complex64),
        timestamp=Timestamp(TimestampType.POSIX, 100, 0),
    ) == 4
    assert adapter.drain(flush_partial=True) == 1
    assert adapter.stats.packets_locally_sent == 1
    assert adapter.stats.samples_locally_sent == 4
    assert adapter.stats.packets_remote_delivery_confirmed == 1
    assert adapter.stats.samples_remote_delivery_confirmed == 4


def test_egress_rejects_impossible_remote_confirmation_receipt() -> None:
    profile = parse_runtime_plan(_plan(source=False, sinks=1)).sinks[0]
    descriptor = descriptor_for(profile, center_frequency_hz=401_500_000, bandwidth_hz=200_000)
    adapter = DifiEgressAdapter(
        profile,
        descriptor,
        lambda _packet: LocalSendReceipt(False, True, 0, "contradictory receipt"),
    )
    adapter.offer(
        np.zeros(4, np.complex64),
        timestamp=Timestamp(TimestampType.POSIX, 100, 0),
    )

    with pytest.raises(DifiIqError, match="did not accept locally"):
        adapter.drain(flush_partial=True)


def test_supervised_egress_consumes_scheduler_input_then_surfaces_loss() -> None:
    plan = parse_runtime_plan(_plan(source=False, sinks=1))
    descriptors = (
        descriptor_for(
            plan.sinks[0], center_frequency_hz=401_500_000, bandwidth_hz=1_000_000
        ),
    )
    runtime = DifiEgressRuntime(
        plan,
        descriptors,
        producer_factory=_FakeProducer,
        clock_ns=lambda: 100_000_000_000,
    )
    # Queue holds 40 samples. The scheduler-facing call still consumes all 60;
    # the supervised poll is where the pass fails on the explicit loss.
    assert runtime.offer(np.zeros(60, np.complex64)) == 60
    with pytest.raises(RuntimeError, match="lost locally accepted IQ"):
        runtime.poll()
    runtime.close()


def test_supervised_egress_treats_cs16_clipping_as_integrity_failure() -> None:
    plan = parse_runtime_plan(_plan(source=False, sinks=1))
    descriptors = (
        descriptor_for(
            plan.sinks[0], center_frequency_hz=401_500_000, bandwidth_hz=1_000_000
        ),
    )
    runtime = DifiEgressRuntime(
        plan,
        descriptors,
        producer_factory=_FakeProducer,
        clock_ns=lambda: 100_000_000_000,
    )
    runtime.offer(np.array([2 + 0j], np.complex64))
    with pytest.raises(RuntimeError, match="lost locally accepted IQ"):
        runtime.poll()
    runtime.close()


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
        VersionContextPacket,
        StandardContextPacket,
        DataPacket,
        DataPacket,
    ]


def test_vectorized_egress_fills_partial_tail_without_converting_dropped_suffix() -> None:
    profile = parse_runtime_plan(_plan(source=False, sinks=1)).sinks[0]
    descriptor = descriptor_for(profile, center_frequency_hz=401_500_000, bandwidth_hz=200_000)
    sent = []

    def send(packet):
        sent.append(packet)
        return LocalSendReceipt(True, False, 100, "local only")

    adapter = DifiEgressAdapter(profile, descriptor, send)
    timestamp = Timestamp(TimestampType.POSIX, 100, 0)
    assert adapter.offer(np.zeros(10, np.complex64), timestamp=timestamp) == 10
    follow = np.concatenate(
        (np.zeros(30, np.complex64), np.full(20, 2 + 0j, np.complex64))
    )
    assert adapter.offer(
        follow,
        timestamp=Timestamp(TimestampType.POSIX, 100, 10_000_000),
    ) == 30
    assert adapter.stats.samples_dropped == 20
    assert adapter.stats.clipped_components == 0
    assert adapter.drain() == 2
    data = [packet for packet in sent if isinstance(packet, DataPacket)]
    assert [len(packet.payload) for packet in data] == [80, 80]
    assert isinstance(sent[0], VersionContextPacket)
    assert sent[0].context_changed is True
    assert data[0].timestamp.fractional_picoseconds == 0
    assert data[1].timestamp.fractional_picoseconds == 20_000_000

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


class _FakeConsumer:
    def __init__(
        self,
        session_id,
        profile,
        descriptor,
        *,
        on_update,
        on_decoder_reset,
    ) -> None:
        self.adapter = DifiIngressAdapter(
            session_id,
            profile,
            descriptor,
            on_update=on_update,
            on_decoder_reset=on_decoder_reset,
        )
        self.transport = SimpleNamespace(counters=TransportCounters())
        self.incoming = []
        self.closed = False

    def poll(self) -> int:
        incoming, self.incoming = self.incoming, []
        for received in incoming:
            self.transport.counters.datagrams_seen += 1
            self.transport.counters.packets_accepted += 1
            self.adapter.ingest(received)
        return len(incoming)

    def drain(self, *, max_packets):
        return self.adapter.drain(max_packets=max_packets)

    def flush_reorder(self):
        return self.adapter.flush_reorder()

    def close(self) -> None:
        self.closed = True


def _context() -> StandardContextPacket:
    return StandardContextPacket(
        7,
        0,
        Timestamp(TimestampType.POSIX, 100, 0),
        True,
        ReferencePoint.IF,
        1_000_000,
        0,
        401_500_000,
        0,
        0,
        0,
        0,
        0,
        1_000_000,
    )


def test_live_ingress_reads_bounded_cf32_without_soapy() -> None:
    plan = parse_runtime_plan(_post_doppler_source_plan())
    assert plan.source is not None
    descriptor = descriptor_for(
        plan.source, center_frequency_hz=401_500_000, bandwidth_hz=1_000_000
    )
    runtime = DifiIngressRuntime(plan, descriptor, consumer_factory=_FakeConsumer)
    samples = np.arange(8, dtype=np.float32).astype(np.complex64) / 16
    payload, _ = cf32_to_cs16(samples)
    runtime.consumer.incoming.extend(
        [_received(_context()), _received(DataPacket(7, 0, _context().timestamp, payload))]
    )
    assert runtime.poll() == 2
    np.testing.assert_array_equal(runtime.read(3), samples[:3])
    np.testing.assert_array_equal(runtime.read(20), samples[3:])
    summary = runtime.finish()
    assert summary["samples_output"] == 8
    assert summary["pending_samples"] == 0
    assert summary["source_timestamp_kind"] == int(TimestampType.POSIX)
    assert summary["first_source_integer_seconds"] == 100
    assert summary["first_source_fractional_picoseconds"] == 0
    assert summary["end_source_integer_seconds"] == 100
    assert summary["end_source_fractional_picoseconds"] == 8_000_000
    assert runtime.consumer.closed is True


def test_live_ingress_journals_every_released_span_when_recording(tmp_path) -> None:
    plan = parse_runtime_plan(_post_doppler_source_plan())
    assert plan.source is not None
    descriptor = descriptor_for(
        plan.source, center_frequency_hz=401_500_000, bandwidth_hz=1_000_000
    )
    journal = tmp_path / "capture.cf32.events.jsonl"
    runtime = DifiIngressRuntime(
        plan,
        descriptor,
        consumer_factory=_FakeConsumer,
        journal_path=journal,
    )
    samples = np.arange(8, dtype=np.float32).astype(np.complex64) / 16
    payload, _ = cf32_to_cs16(samples)
    runtime.consumer.incoming.extend(
        [_received(_context()), _received(DataPacket(7, 0, _context().timestamp, payload))]
    )
    runtime.poll()
    np.testing.assert_array_equal(runtime.read(20), samples)
    runtime.finish()

    timeline = replay_journal(journal)
    assert timeline.output_samples == len(samples)
    assert sum(span.sample_count for span in timeline.sample_spans) == len(samples)


def test_live_ingress_batches_packet_rate_journal_records(tmp_path) -> None:
    plan = parse_runtime_plan(_post_doppler_source_plan())
    assert plan.source is not None
    descriptor = descriptor_for(
        plan.source, center_frequency_hz=401_500_000, bandwidth_hz=1_000_000
    )
    journal = tmp_path / "capture.cf32.events.jsonl"
    runtime = DifiIngressRuntime(
        plan,
        descriptor,
        consumer_factory=_FakeConsumer,
        journal_path=journal,
    )
    runtime.consumer.incoming.append(_received(_context()))
    runtime.poll()
    for index in range(130):
        timestamp = Timestamp(TimestampType.POSIX, 100, index * 1_000_000)
        runtime.consumer.incoming.append(
            _received(DataPacket(7, index % 16, timestamp, b"\x00\x00\x00\x00"))
        )
        runtime.poll()
        assert runtime.read(1).size == 1
    runtime.finish()

    timeline = replay_journal(journal)
    assert timeline.output_samples == 130
    assert len(timeline.sample_spans) == 3


def test_live_ingress_fails_before_releasing_data_without_context() -> None:
    plan = parse_runtime_plan(_post_doppler_source_plan())
    assert plan.source is not None
    descriptor = descriptor_for(
        plan.source, center_frequency_hz=401_500_000, bandwidth_hz=1_000_000
    )
    runtime = DifiIngressRuntime(plan, descriptor, consumer_factory=_FakeConsumer)
    runtime.consumer.incoming.append(
        _received(DataPacket(7, 0, _context().timestamp, b"\x00\x00\x00\x00"))
    )
    with pytest.raises(RuntimeError, match="ingress runtime failed"):
        runtime.poll()
    assert runtime.read(10).size == 0
    runtime.close()


def test_live_ingress_fails_on_wrong_stream_from_the_selected_peer() -> None:
    plan = parse_runtime_plan(_post_doppler_source_plan())
    assert plan.source is not None
    descriptor = descriptor_for(
        plan.source, center_frequency_hz=401_500_000, bandwidth_hz=1_000_000
    )
    runtime = DifiIngressRuntime(plan, descriptor, consumer_factory=_FakeConsumer)
    runtime.consumer.transport.counters.stream_rejected = 1
    with pytest.raises(RuntimeError, match="ingress runtime failed"):
        runtime.poll()
    runtime.close()


def test_live_ingress_never_releases_post_gap_samples() -> None:
    plan = parse_runtime_plan(_post_doppler_source_plan())
    assert plan.source is not None
    descriptor = descriptor_for(
        plan.source, center_frequency_hz=401_500_000, bandwidth_hz=1_000_000
    )
    runtime = DifiIngressRuntime(plan, descriptor, consumer_factory=_FakeConsumer)
    runtime.consumer.incoming.extend(
        [
            _received(_context()),
            _received(DataPacket(7, 0, _context().timestamp, b"\x00\x00\x00\x00")),
        ]
    )
    runtime.poll()
    np.testing.assert_array_equal(runtime.read(1), np.array([0j], np.complex64))
    runtime.consumer.incoming.append(
        _received(
            DataPacket(
                7,
                1,
                Timestamp(TimestampType.POSIX, 100, 3_000_000),
                b"\x00\x01\x00\x01",
            )
        )
    )
    with pytest.raises(RuntimeError, match="ingress runtime failed"):
        runtime.poll()
    assert runtime.read(10).size == 0
    runtime.close()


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
    loopback_interface = socket.if_indextoname(1)
    consumer_raw["interface"] = loopback_interface
    producer_raw["interface"] = loopback_interface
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


def test_raw_runtime_never_silently_downgrades_authenticated_transport() -> None:
    raw = _profile("station.tx0", "producer")
    raw["transport"] = "authenticated_tunnel"
    raw["isolated_network"] = False
    raw["credential_ref"] = "systemd-credential:difi-cloud-out"
    _rehash(raw)
    plan_value = _plan(source=False)
    plan_value["sink_profile_ids"] = ["station.tx0"]
    plan_value["profiles"] = [raw]
    plan = parse_runtime_plan(plan_value)
    descriptor = descriptor_for(
        plan.sinks[0], center_frequency_hz=401_500_000, bandwidth_hz=1_000_000
    )
    with pytest.raises(DifiIqError, match="supervised tunnel"):
        DifiUdpProducer(plan.session_id, plan.sinks[0], descriptor)

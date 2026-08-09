"""Impaired-loopback interoperability across transport, continuity, and IQ seams."""

from __future__ import annotations

import socket
import struct
import time

import numpy as np

from difi.codec import TimestampType
from difi.gnuradio import (
    DifiIngressAdapter,
    DopplerOwner,
    IqReferencePoint,
    RuntimeProfile,
    TimestampMode,
    descriptor_for,
)
from difi.stream import StreamEventKind, StreamUpdate
from difi.transport import BoundedUdpReceiver, UdpBind, UdpPeer, UdpReceiverConfig

_HOST = "127.0.0.1"
_STREAM_ID = 7
_RATE_HZ = 1_000_000
_FRACTION_PS = 1_000_000


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((_HOST, 0))
        return int(sock.getsockname()[1])


def _header(packet_type: int, *, tsm: int, sequence: int, size_words: int) -> int:
    return (
        (packet_type << 28)
        | (1 << 27)
        | (tsm << 24)
        | (int(TimestampType.POSIX) << 22)
        | (2 << 20)
        | (sequence << 16)
        | size_words
    )


def _context_datagram() -> bytes:
    prefix = struct.pack(
        ">IIIIIQII",
        _header(4, tsm=1, sequence=0, size_words=27),
        _STREAM_ID,
        0x006A621E,
        0x00000001,
        100,
        0,
        0xFBB98000,
        100,
    )
    fields = struct.pack(
        ">QqqqhhhhQqIIQ",
        200_000 << 20,
        0,
        401_500_000 << 20,
        0,
        0,
        0,
        0,
        0,
        _RATE_HZ << 20,
        0,
        0,
        0,
        0xA00003CF00000000,
    )
    return prefix + fields


def _data_datagram(sequence: int, sample_offset: int, *, stream_id: int = _STREAM_ID) -> bytes:
    # Four independent CS16 samples, each with stable, nonzero I/Q words.
    payload = struct.pack(">hhhhhhhh", 1, -1, 2, -2, 3, -3, 4, -4)
    prefix = struct.pack(
        ">IIIIIQ",
        _header(1, tsm=0, sequence=sequence, size_words=(28 + len(payload)) // 4),
        stream_id,
        0x006A621E,
        0,
        100,
        sample_offset * _FRACTION_PS,
    )
    return prefix + payload


def _profile(receiver_port: int, peer_port: int) -> RuntimeProfile:
    return RuntimeProfile(
        id="independent-peer",
        role="consumer",
        transport="udp_ipv4_lab",
        isolated_network=True,
        interface="loopback",
        credential_ref=None,
        local_address=_HOST,
        local_port=receiver_port,
        peer_address=_HOST,
        peer_port=peer_port,
        stream_id=_STREAM_ID,
        sample_rate_hz=_RATE_HZ,
        path_mtu=1500,
        max_datagram_bytes=108,
        context_interval_packets=8,
        timestamp_mode=TimestampMode.HOST_UTC,
        timestamp_kind=TimestampType.POSIX,
        doppler_owner=DopplerOwner.NONE,
        reference_point=IqReferencePoint.POST_CHANNELIZER,
        queue_packets=8,
        reorder_packets=2,
        max_packet_rate=1000,
        profile_hash="0" * 64,
    )


def _pump(
    receiver: BoundedUdpReceiver,
    adapter: DifiIngressAdapter,
    *,
    datagrams_seen: int,
) -> list[StreamUpdate]:
    deadline = time.monotonic() + 1.0
    updates: list[StreamUpdate] = []
    while receiver.counters.datagrams_seen < datagrams_seen:
        for received in receiver.poll():
            updates.append(adapter.ingest(received))
        if time.monotonic() >= deadline:
            raise AssertionError("loopback DIFI datagram did not arrive before the test deadline")
        time.sleep(0.001)
    return updates


def test_independent_peer_survives_reorder_duplicate_and_rejected_traffic() -> None:
    receiver_port = _free_udp_port()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as independent_peer:
        independent_peer.bind((_HOST, 0))
        peer_port = int(independent_peer.getsockname()[1])
        profile = _profile(receiver_port, peer_port)
        descriptor = descriptor_for(
            profile,
            center_frequency_hz=401_500_000,
            bandwidth_hz=200_000,
        )
        receiver_config = UdpReceiverConfig(
            "interop-session",
            UdpBind(_HOST, receiver_port),
            frozenset({UdpPeer(_HOST, peer_port)}),
            frozenset({_STREAM_ID}),
            max_packet_bytes=108,
            max_datagrams_per_poll=8,
            max_datagrams_per_second=1000,
            burst_datagrams=8,
        )
        updates: list[StreamUpdate] = []
        with BoundedUdpReceiver(receiver_config) as receiver:
            adapter = DifiIngressAdapter("interop-session", profile, descriptor)
            destination = (receiver.local_peer.host, receiver.local_peer.port)

            independent_peer.sendto(_context_datagram(), destination)
            updates.extend(_pump(receiver, adapter, datagrams_seen=1))

            independent_peer.sendto(_data_datagram(0, 0), destination)
            updates.extend(_pump(receiver, adapter, datagrams_seen=2))

            independent_peer.sendto(_data_datagram(2, 8), destination)
            updates.extend(_pump(receiver, adapter, datagrams_seen=3))
            assert adapter.state.buffered_packets == 1

            independent_peer.sendto(_data_datagram(3, 12, stream_id=8), destination)
            independent_peer.sendto(bytes(28), destination)
            updates.extend(_pump(receiver, adapter, datagrams_seen=5))

            independent_peer.sendto(_data_datagram(1, 4), destination)
            updates.extend(_pump(receiver, adapter, datagrams_seen=6))

            independent_peer.sendto(_data_datagram(1, 4), destination)
            updates.extend(_pump(receiver, adapter, datagrams_seen=7))

        chunks = adapter.drain()
        assert [chunk.output_sample_offset for chunk in chunks] == [0, 4, 8]
        assert [len(chunk.samples) for chunk in chunks] == [4, 4, 4]
        expected = np.array([1 - 1j, 2 - 2j, 3 - 3j, 4 - 4j], np.complex64) / 32768
        for chunk in chunks:
            np.testing.assert_array_equal(chunk.samples, expected)
        assert adapter.stats.samples_released == 12
        assert adapter.stats.samples_dropped == 0
        assert adapter.stats.decoder_resets == 0
        assert receiver.counters.packets_accepted == 5
        assert receiver.counters.stream_rejected == 1
        assert receiver.counters.malformed == 1

    kinds = [event.kind for update in updates for event in update.events]
    assert StreamEventKind.CONTEXT_ESTABLISHED in kinds
    assert StreamEventKind.REORDERED in kinds
    assert StreamEventKind.DUPLICATE in kinds
    assert StreamEventKind.GAP not in kinds

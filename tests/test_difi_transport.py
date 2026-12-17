"""Bounded DIFI UDP transport and allowlist tests."""

from __future__ import annotations

import socket
import time
from unittest.mock import Mock

import pytest

from difi import transport
from difi.codec import DataPacket, Timestamp, TimestampType, encode_packet
from difi.transport import (
    BoundedUdpReceiver,
    BoundedUdpSender,
    DifiTransportError,
    StreamKey,
    UdpBind,
    UdpPeer,
    UdpReceiverConfig,
    UdpSenderConfig,
)

_HOST = "127.0.0.1"


def test_darwin_requires_verified_do_not_fragment(monkeypatch) -> None:
    monkeypatch.setattr(transport, "sys", Mock(platform="darwin"))
    monkeypatch.setattr(transport, "os", Mock(name="posix"))
    monkeypatch.delattr(socket, "IP_DONTFRAG", raising=False)
    sock = Mock(spec=socket.socket)
    sock.getsockopt.return_value = 1
    transport._set_ipv4_do_not_fragment(sock)
    sock.setsockopt.assert_called_once_with(socket.IPPROTO_IP, 28, 1)
    sock.getsockopt.assert_called_once_with(socket.IPPROTO_IP, 28)
    sock.getsockopt.return_value = 0
    with pytest.raises(DifiTransportError, match="did not enable"):
        transport._set_ipv4_do_not_fragment(sock)
    sock.setsockopt.side_effect = OSError("unsupported")
    with pytest.raises(DifiTransportError, match="failed to require"):
        transport._set_ipv4_do_not_fragment(sock)


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _packet(stream_id: int = 7, sequence: int = 0) -> DataPacket:
    return DataPacket(
        stream_id,
        sequence,
        Timestamp(TimestampType.POSIX, 10, sequence * 4_000_000),
        bytes.fromhex("00010002"),
    )


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind((_HOST, 0))
        return int(probe.getsockname()[1])


def _raw_sender() -> socket.socket:
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sender.bind((_HOST, 0))
    return sender


def _raw_peer(sender: socket.socket) -> UdpPeer:
    host, port = sender.getsockname()[:2]
    return UdpPeer(str(host), int(port))


def _poll_until(receiver: BoundedUdpReceiver, count: int) -> tuple:
    packets: list[object] = []
    deadline = time.monotonic() + 1.0
    while len(packets) < count and time.monotonic() < deadline:
        packets.extend(receiver.poll())
        if len(packets) < count:
            time.sleep(0.001)
    return tuple(packets)


def test_allowlisted_sender_receiver_round_trip_is_locally_unconfirmed() -> None:
    destination = UdpPeer(_HOST, _free_udp_port())
    sender_config = UdpSenderConfig(
        session_id="lab-pass-1",
        bind=UdpBind(_HOST, _free_udp_port()),
        allowed_destinations=frozenset({destination}),
    )
    with BoundedUdpSender(sender_config) as sender:
        receiver_config = UdpReceiverConfig(
            session_id="lab-pass-1",
            bind=UdpBind(destination.host, destination.port),
            allowed_peers=frozenset({sender.local_peer}),
            allowed_stream_ids=frozenset({7}),
        )
        with BoundedUdpReceiver(receiver_config) as receiver:
            receipt = sender.send_packet(_packet(), destination)
            assert receipt.locally_accepted is True
            assert receipt.remote_delivery_confirmed is False
            assert "unconfirmed" in receipt.reason
            received = _poll_until(receiver, 1)

        assert len(received) == 1
        assert received[0].packet == _packet()
        assert received[0].key.session_id == "lab-pass-1"
        assert received[0].key.peer == sender.local_peer
        assert (received[0].key.information_class, received[0].key.packet_class) == (0, 0)
        assert receiver.counters.packets_accepted == 1
        assert sender.counters.locally_sent == 1


def test_receiver_rejects_unallowlisted_peer_before_packet_state() -> None:
    destination = UdpPeer(_HOST, _free_udp_port())
    with _raw_sender() as rogue:
        allowed_but_absent = UdpPeer(_HOST, _free_udp_port())
        config = UdpReceiverConfig(
            "session",
            UdpBind(destination.host, destination.port),
            frozenset({allowed_but_absent}),
            frozenset({7}),
        )
        with BoundedUdpReceiver(config) as receiver:
            rogue.sendto(encode_packet(_packet()), (destination.host, destination.port))
            _poll_until(receiver, 1)
            assert receiver.poll() == ()
            assert receiver.counters.peer_rejected == 1
            assert receiver.counters.packets_accepted == 0


def test_receiver_rejects_unknown_stream_malformed_and_oversized_datagrams() -> None:
    destination = UdpPeer(_HOST, _free_udp_port())
    with _raw_sender() as raw:
        config = UdpReceiverConfig(
            "session",
            UdpBind(destination.host, destination.port),
            frozenset({_raw_peer(raw)}),
            frozenset({7}),
            max_packet_bytes=128,
        )
        with BoundedUdpReceiver(config) as receiver:
            raw.sendto(encode_packet(_packet(stream_id=8)), (destination.host, destination.port))
            raw.sendto(b"not-a-difi-packet", (destination.host, destination.port))
            raw.sendto(bytes(132), (destination.host, destination.port))
            deadline = time.monotonic() + 1.0
            while receiver.counters.datagrams_seen < 3 and time.monotonic() < deadline:
                receiver.poll()
                time.sleep(0.001)

            assert receiver.counters.stream_rejected == 1
            assert receiver.counters.malformed == 1
            assert receiver.counters.oversized == 1
            assert receiver.counters.packets_accepted == 0


def test_receiver_rate_and_poll_caps_are_deterministic_and_bounded() -> None:
    destination = UdpPeer(_HOST, _free_udp_port())
    clock = _Clock()
    with _raw_sender() as raw:
        config = UdpReceiverConfig(
            "session",
            UdpBind(destination.host, destination.port),
            frozenset({_raw_peer(raw)}),
            frozenset({7}),
            max_datagrams_per_poll=2,
            max_datagrams_per_second=2,
            burst_datagrams=1,
        )
        with BoundedUdpReceiver(config, clock=clock) as receiver:
            for sequence in range(3):
                raw.sendto(
                    encode_packet(_packet(sequence=sequence)),
                    (destination.host, destination.port),
                )
            first = _poll_until(receiver, 1)
            assert len(first) == 1
            assert receiver.counters.datagrams_seen == 2
            assert receiver.counters.rate_limited == 1

            clock.now += 0.5
            second = _poll_until(receiver, 1)
            assert len(second) == 1
            assert receiver.counters.datagrams_seen == 3


def test_sender_rate_limit_allowlist_and_cancellation_fail_closed() -> None:
    clock = _Clock()
    destination = UdpPeer(_HOST, _free_udp_port())
    config = UdpSenderConfig(
        "session",
        UdpBind(_HOST, _free_udp_port()),
        frozenset({destination}),
        max_datagrams_per_second=2,
        burst_datagrams=1,
    )
    with BoundedUdpSender(config, clock=clock) as sender:
        assert sender.send_packet(_packet(), destination).locally_accepted is True
        limited = sender.send_packet(_packet(sequence=1), destination)
        assert limited.locally_accepted is False
        assert limited.reason == "rate limited"
        with pytest.raises(DifiTransportError, match="allowlist"):
            sender.send_packet(_packet(), UdpPeer(_HOST, _free_udp_port()))
        clock.now += 0.5
        assert sender.send_packet(_packet(sequence=1), destination).locally_accepted is True
        sender.request_stop()
        stopped = sender.send_packet(_packet(sequence=2), destination)
        assert stopped.locally_accepted is False
        assert stopped.reason == "transport stopped"


@pytest.mark.parametrize(
    "host",
    ["localhost", "0.0.0.0", "224.0.0.1", "255.255.255.255", "::1"],
)
def test_endpoint_requires_exact_unicast_ipv4(host: str) -> None:
    with pytest.raises(DifiTransportError):
        UdpPeer(host, 1234)


def test_bind_requires_an_exact_nonzero_port() -> None:
    with pytest.raises(DifiTransportError, match=r"\[1, 65535\]"):
        UdpBind(_HOST, 0)


def test_sender_rejects_packet_ceiling_above_configured_path_mtu() -> None:
    destination = UdpPeer(_HOST, _free_udp_port())
    with pytest.raises(DifiTransportError, match="path MTU"):
        UdpSenderConfig(
            "session",
            UdpBind(_HOST, _free_udp_port()),
            frozenset({destination}),
            path_mtu_bytes=1_200,
            max_packet_bytes=1_176,
        )


def test_transport_config_requires_immutable_allowlists_and_finite_clock() -> None:
    destination = UdpPeer(_HOST, _free_udp_port())
    with pytest.raises(DifiTransportError, match="allowed_destinations"):
        UdpSenderConfig(
            "session",
            UdpBind(_HOST, _free_udp_port()),
            [destination],  # type: ignore[arg-type]
        )
    with pytest.raises(DifiTransportError, match="finite"):
        BoundedUdpSender(
            UdpSenderConfig("session", UdpBind(_HOST, _free_udp_port()), frozenset({destination})),
            clock=lambda: float("nan"),
        )

    with pytest.raises(DifiTransportError, match="UdpPeer"):
        UdpReceiverConfig(
            "session",
            UdpBind(_HOST, _free_udp_port()),
            frozenset({"127.0.0.1:1234"}),  # type: ignore[arg-type]
            frozenset({7}),
        )


def test_transport_fails_closed_when_selected_interface_cannot_be_enforced() -> None:
    destination = UdpPeer(_HOST, _free_udp_port())
    config = UdpSenderConfig(
        "session",
        UdpBind(_HOST, _free_udp_port()),
        frozenset({destination}),
        interface_name="definitely-missing-difi0",
    )
    with pytest.raises(DifiTransportError, match="does not exist"):
        BoundedUdpSender(config)

    with pytest.raises(DifiTransportError, match="canonical"):
        UdpSenderConfig(
            "session",
            UdpBind(_HOST, _free_udp_port()),
            frozenset({destination}),
            interface_name="../escape",
        )

def test_stream_key_validates_session_peer_stream_and_class_widths() -> None:
    with pytest.raises(DifiTransportError, match="session_id"):
        StreamKey("bad session", UdpPeer(_HOST, 1234), 7, 0, 0)
    with pytest.raises(DifiTransportError, match="information_class"):
        StreamKey("session", UdpPeer(_HOST, 1234), 7, 1 << 16, 0)


def test_token_bucket_rejects_a_clock_that_moves_backwards() -> None:
    destination = UdpPeer(_HOST, _free_udp_port())
    clock = _Clock()
    config = UdpSenderConfig(
        "session",
        UdpBind(_HOST, _free_udp_port()),
        frozenset({destination}),
    )
    with BoundedUdpSender(config, clock=clock) as sender:
        sender.send_packet(_packet(), destination)
        clock.now -= 1.0
        with pytest.raises(DifiTransportError, match="backwards"):
            sender.send_packet(_packet(sequence=1), destination)


def test_receiver_stop_prevents_further_socket_reads() -> None:
    destination = UdpPeer(_HOST, _free_udp_port())
    with _raw_sender() as raw:
        config = UdpReceiverConfig(
            "session",
            UdpBind(destination.host, destination.port),
            frozenset({_raw_peer(raw)}),
            frozenset({7}),
        )
        with BoundedUdpReceiver(config) as receiver:
            receiver.request_stop()
            raw.sendto(encode_packet(_packet()), (destination.host, destination.port))
            assert receiver.poll() == ()
            assert receiver.counters.datagrams_seen == 0

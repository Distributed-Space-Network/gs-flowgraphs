"""Bounded, allowlisted UDP transport for the initial DIFI lab profile.

Raw UDP has no peer authentication, confidentiality, replay protection, or
delivery acknowledgement.  This module therefore accepts only station-owned,
literal IPv4 endpoint and stream allowlists.  A successful send means that the
local kernel accepted one datagram; it never means that the peer received it.
Remote/cloud operation must wrap the same packet/stream contract in the
separately qualified protected transport.
"""

from __future__ import annotations

import errno
import ipaddress
import math
import os
import re
import socket
import struct
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

from .codec import (
    DEFAULT_MAX_PACKET_BYTES,
    DataPacket,
    DifiCodecError,
    Packet,
    StandardContextPacket,
    VersionContextPacket,
    decode_packet,
    encode_packet,
)

_IPV4_UDP_OVERHEAD_BYTES = 28
_MAX_UDP_PAYLOAD_BYTES = 65_507
_MAX_SOCKET_BUFFER_BYTES = 16 * 1024 * 1024
_MAX_DATAGRAMS_PER_POLL = 4_096
_MAX_DATAGRAMS_PER_SECOND = 1_000_000
_MAX_STREAMS = 4_096
_MAX_PEERS = 4_096
_SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
_INTERFACE_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,64}\Z")


class DifiTransportError(RuntimeError):
    """Transport configuration or socket operation is unsafe or invalid."""


@dataclass(frozen=True, slots=True, order=True)
class UdpPeer:
    """Exact unicast IPv4 host and nonzero UDP port."""

    host: str
    port: int

    def __post_init__(self) -> None:
        normalized = _validate_ipv4(self.host)
        if (
            not isinstance(self.port, int)
            or isinstance(self.port, bool)
            or not 1 <= self.port <= 65535
        ):
            raise DifiTransportError("UDP peer port must be an integer in [1, 65535]")
        object.__setattr__(self, "host", normalized)


@dataclass(frozen=True, slots=True)
class UdpBind:
    """Exact local unicast IPv4 host and nonzero UDP port."""

    host: str
    port: int

    def __post_init__(self) -> None:
        normalized = _validate_ipv4(self.host)
        if (
            not isinstance(self.port, int)
            or isinstance(self.port, bool)
            or not 1 <= self.port <= 65535
        ):
            raise DifiTransportError("UDP bind port must be an integer in [1, 65535]")
        object.__setattr__(self, "host", normalized)


@dataclass(frozen=True, slots=True, order=True)
class StreamKey:
    """Continuity identity supplied to the stream layer for one received packet."""

    session_id: str
    peer: UdpPeer
    stream_id: int
    information_class: int
    packet_class: int

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, str) or _SESSION_ID.fullmatch(self.session_id) is None:
            raise DifiTransportError(
                "stream session_id must be 1-128 safe ASCII identity characters"
            )
        if not isinstance(self.peer, UdpPeer):
            raise DifiTransportError("stream peer must be an exact UdpPeer")
        _validate_stream_id(self.stream_id)
        for name in ("information_class", "packet_class"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 0xFFFF:
                raise DifiTransportError(f"{name} must be an unsigned 16-bit integer")


@dataclass(frozen=True, slots=True)
class ReceivedPacket:
    key: StreamKey
    packet: Packet
    datagram_bytes: int
    received_monotonic: float


@dataclass(frozen=True, slots=True)
class LocalSendReceipt:
    """Result of a local UDP submission, explicitly not remote delivery evidence."""

    locally_accepted: bool
    remote_delivery_confirmed: bool
    datagram_bytes: int
    reason: str


@dataclass(slots=True)
class TransportCounters:
    datagrams_seen: int = 0
    packets_accepted: int = 0
    bytes_accepted: int = 0
    peer_rejected: int = 0
    stream_rejected: int = 0
    malformed: int = 0
    oversized: int = 0
    rate_limited: int = 0
    locally_sent: int = 0
    locally_sent_bytes: int = 0
    send_would_block: int = 0
    send_errors: int = 0


@dataclass(frozen=True, slots=True)
class UdpReceiverConfig:
    session_id: str
    bind: UdpBind
    allowed_peers: frozenset[UdpPeer]
    allowed_stream_ids: frozenset[int]
    max_packet_bytes: int = DEFAULT_MAX_PACKET_BYTES
    socket_buffer_bytes: int = 512 * 1024
    max_datagrams_per_poll: int = 64
    max_datagrams_per_second: int = 20_000
    burst_datagrams: int = 256
    interface_name: str | None = None

    def __post_init__(self) -> None:
        _validate_common_config(
            self.session_id,
            self.max_packet_bytes,
            self.socket_buffer_bytes,
            self.max_datagrams_per_second,
            self.burst_datagrams,
        )
        if not isinstance(self.bind, UdpBind):
            raise DifiTransportError("bind must be an exact UdpBind")
        _validate_interface_name(self.interface_name)
        if not isinstance(self.allowed_peers, frozenset) or not self.allowed_peers:
            raise DifiTransportError("allowed_peers must contain at least one exact endpoint")
        if len(self.allowed_peers) > _MAX_PEERS:
            raise DifiTransportError(f"allowed_peers exceeds the {_MAX_PEERS}-peer cap")
        if any(not isinstance(peer, UdpPeer) for peer in self.allowed_peers):
            raise DifiTransportError("allowed_peers entries must be exact UdpPeer values")
        if not isinstance(self.allowed_stream_ids, frozenset) or not self.allowed_stream_ids:
            raise DifiTransportError("allowed_stream_ids must not be empty")
        if len(self.allowed_stream_ids) > _MAX_STREAMS:
            raise DifiTransportError(f"allowed_stream_ids exceeds the {_MAX_STREAMS}-stream cap")
        for stream_id in self.allowed_stream_ids:
            _validate_stream_id(stream_id)
        if (
            not isinstance(self.max_datagrams_per_poll, int)
            or isinstance(self.max_datagrams_per_poll, bool)
            or not 1 <= self.max_datagrams_per_poll <= _MAX_DATAGRAMS_PER_POLL
        ):
            raise DifiTransportError(
                f"max_datagrams_per_poll must be in [1, {_MAX_DATAGRAMS_PER_POLL}]"
            )


@dataclass(frozen=True, slots=True)
class UdpSenderConfig:
    session_id: str
    bind: UdpBind
    allowed_destinations: frozenset[UdpPeer]
    path_mtu_bytes: int = 1_500
    max_packet_bytes: int = DEFAULT_MAX_PACKET_BYTES
    socket_buffer_bytes: int = 512 * 1024
    max_datagrams_per_second: int = 20_000
    burst_datagrams: int = 256
    interface_name: str | None = None

    def __post_init__(self) -> None:
        _validate_common_config(
            self.session_id,
            self.max_packet_bytes,
            self.socket_buffer_bytes,
            self.max_datagrams_per_second,
            self.burst_datagrams,
        )
        if not isinstance(self.bind, UdpBind):
            raise DifiTransportError("bind must be an exact UdpBind")
        _validate_interface_name(self.interface_name)
        if not isinstance(self.allowed_destinations, frozenset) or not self.allowed_destinations:
            raise DifiTransportError(
                "allowed_destinations must contain at least one exact endpoint"
            )
        if len(self.allowed_destinations) > _MAX_PEERS:
            raise DifiTransportError(f"allowed_destinations exceeds the {_MAX_PEERS}-peer cap")
        if any(not isinstance(peer, UdpPeer) for peer in self.allowed_destinations):
            raise DifiTransportError("allowed_destinations entries must be exact UdpPeer values")
        if (
            not isinstance(self.path_mtu_bytes, int)
            or isinstance(self.path_mtu_bytes, bool)
            or not 576 <= self.path_mtu_bytes <= 65_535
        ):
            raise DifiTransportError("path_mtu_bytes must be an integer in [576, 65535]")
        if self.max_packet_bytes > self.path_mtu_bytes - _IPV4_UDP_OVERHEAD_BYTES:
            raise DifiTransportError(
                "max_packet_bytes exceeds the configured IPv4 path MTU after UDP/IP headers"
            )


class _TokenBucket:
    def __init__(self, rate: int, burst: int, clock: Callable[[], float]) -> None:
        self._rate = float(rate)
        self._capacity = float(burst)
        self._tokens = float(burst)
        self._clock = clock
        self._last = _clock_value(clock)

    def take(self) -> bool:
        now = _clock_value(self._clock)
        if now < self._last:
            raise DifiTransportError("transport monotonic clock moved backwards")
        elapsed = max(0.0, now - self._last)
        self._last = now
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        if self._tokens < 1.0:
            return False
        self._tokens -= 1.0
        return True


class BoundedUdpReceiver:
    """Nonblocking receiver that creates no state for unallowlisted peers/streams."""

    def __init__(
        self,
        config: UdpReceiverConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.counters = TransportCounters()
        self._clock = clock
        self._stopped = False
        self._limiter = _TokenBucket(config.max_datagrams_per_second, config.burst_datagrams, clock)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._socket.setblocking(False)
            self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, config.socket_buffer_bytes)
            _bind_socket_to_interface(self._socket, config.interface_name)
            self._socket.bind((config.bind.host, config.bind.port))
        except BaseException:
            self._socket.close()
            raise
        host, port = self._socket.getsockname()[:2]
        self.local_peer = UdpPeer(str(host), int(port))

    def request_stop(self) -> None:
        self._stopped = True

    def close(self) -> None:
        self._stopped = True
        self._socket.close()

    def poll(self) -> tuple[ReceivedPacket, ...]:
        """Drain at most the configured number of datagrams without blocking."""

        if self._stopped:
            return ()
        accepted: list[ReceivedPacket] = []
        for _ in range(self.config.max_datagrams_per_poll):
            try:
                datagram, address = self._socket.recvfrom(self.config.max_packet_bytes + 1)
            except BlockingIOError:
                break
            except OSError as exc:
                if self._stopped:
                    break
                # Windows discards an oversized UDP datagram and reports
                # WSAEMSGSIZE instead of returning a truncated buffer.  POSIX
                # commonly returns max+1 bytes through the branch below.
                if exc.errno == errno.EMSGSIZE or getattr(exc, "winerror", None) == 10040:
                    self.counters.datagrams_seen += 1
                    self.counters.oversized += 1
                    continue
                raise DifiTransportError(f"DIFI UDP receive failed: {exc}") from exc
            self.counters.datagrams_seen += 1
            if len(datagram) > self.config.max_packet_bytes:
                self.counters.oversized += 1
                continue
            try:
                peer = UdpPeer(str(address[0]), int(address[1]))
            except DifiTransportError:
                self.counters.peer_rejected += 1
                continue
            if peer not in self.config.allowed_peers:
                self.counters.peer_rejected += 1
                continue
            if not self._limiter.take():
                self.counters.rate_limited += 1
                continue
            try:
                packet = decode_packet(datagram, max_packet_bytes=self.config.max_packet_bytes)
            except DifiCodecError:
                self.counters.malformed += 1
                continue
            if packet.stream_id not in self.config.allowed_stream_ids:
                self.counters.stream_rejected += 1
                continue
            info_class, packet_class = _packet_class(packet)
            accepted.append(
                ReceivedPacket(
                    key=StreamKey(
                        self.config.session_id,
                        peer,
                        packet.stream_id,
                        info_class,
                        packet_class,
                    ),
                    packet=packet,
                    datagram_bytes=len(datagram),
                    received_monotonic=_clock_value(self._clock),
                )
            )
            self.counters.packets_accepted += 1
            self.counters.bytes_accepted += len(datagram)
        return tuple(accepted)

    def __enter__(self) -> BoundedUdpReceiver:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()


class BoundedUdpSender:
    """Nonblocking allowlisted sender with bounded local admission rate."""

    def __init__(
        self,
        config: UdpSenderConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.counters = TransportCounters()
        self._stopped = False
        self._limiter = _TokenBucket(config.max_datagrams_per_second, config.burst_datagrams, clock)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._socket.setblocking(False)
            self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, config.socket_buffer_bytes)
            _set_ipv4_do_not_fragment(self._socket)
            _bind_socket_to_interface(self._socket, config.interface_name)
            self._socket.bind((config.bind.host, config.bind.port))
        except BaseException:
            self._socket.close()
            raise
        host, port = self._socket.getsockname()[:2]
        self.local_peer = UdpPeer(str(host), int(port))

    def request_stop(self) -> None:
        self._stopped = True

    def close(self) -> None:
        self._stopped = True
        self._socket.close()

    def send_packet(self, packet: Packet, destination: UdpPeer) -> LocalSendReceipt:
        if self._stopped:
            return LocalSendReceipt(False, False, 0, "transport stopped")
        if destination not in self.config.allowed_destinations:
            raise DifiTransportError("destination is not in the station-owned allowlist")
        if not self._limiter.take():
            self.counters.rate_limited += 1
            return LocalSendReceipt(False, False, 0, "rate limited")
        datagram = encode_packet(packet, max_packet_bytes=self.config.max_packet_bytes)
        try:
            sent = self._socket.sendto(datagram, (destination.host, destination.port))
        except BlockingIOError:
            self.counters.send_would_block += 1
            return LocalSendReceipt(False, False, 0, "local socket would block")
        except OSError as exc:
            self.counters.send_errors += 1
            raise DifiTransportError(f"DIFI UDP send failed: {exc}") from exc
        if sent != len(datagram):
            self.counters.send_errors += 1
            raise DifiTransportError(f"partial UDP datagram submission: {sent}/{len(datagram)}")
        self.counters.locally_sent += 1
        self.counters.locally_sent_bytes += sent
        return LocalSendReceipt(True, False, sent, "locally accepted; remote delivery unconfirmed")

    def __enter__(self) -> BoundedUdpSender:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()


def _packet_class(packet: Packet) -> tuple[int, int]:
    if isinstance(packet, DataPacket):
        return 0, 0
    if isinstance(packet, StandardContextPacket):
        return 0, 1
    if isinstance(packet, VersionContextPacket):
        return 1, 4
    raise TypeError(f"unsupported DIFI packet object {type(packet).__name__}")


def _validate_ipv4(host: str) -> str:
    if not isinstance(host, str):
        raise DifiTransportError("UDP host must be a literal IPv4 string")
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise DifiTransportError(
            "UDP host must be a literal IPv4 address; DNS names are forbidden"
        ) from exc
    if not isinstance(address, ipaddress.IPv4Address):
        raise DifiTransportError("initial DIFI UDP profile supports IPv4 only")
    if address.is_unspecified or address.is_multicast or str(address) == "255.255.255.255":
        raise DifiTransportError("UDP endpoint must be an exact unicast IPv4 address")
    return str(address)


def _validate_interface_name(name: str | None) -> None:
    if name is not None and (
        not isinstance(name, str) or _INTERFACE_NAME.fullmatch(name) is None
    ):
        raise DifiTransportError("interface_name must be a canonical local interface name")


def _bind_socket_to_interface(sock: socket.socket, name: str | None) -> None:
    """Fail closed unless the configured IPv4 socket is scoped to the named NIC."""

    if name is None:
        return
    try:
        index = socket.if_nametoindex(name)
    except OSError as exc:
        raise DifiTransportError(f"DIFI interface {name!r} does not exist") from exc
    try:
        if os.name == "nt":
            # Windows expects the interface index as a network-order ULONG.
            option = getattr(socket, "IP_UNICAST_IF", 31)
            sock.setsockopt(socket.IPPROTO_IP, option, struct.pack("!I", index))
        elif hasattr(socket, "SO_BINDTODEVICE"):
            sock.setsockopt(
                socket.SOL_SOCKET,
                socket.SO_BINDTODEVICE,
                name.encode("ascii") + b"\0",
            )
        elif hasattr(socket, "IP_BOUND_IF"):
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_BOUND_IF, index)
        else:
            raise DifiTransportError(
                "this platform cannot enforce the configured DIFI interface"
            )
    except OSError as exc:
        raise DifiTransportError(
            f"cannot bind DIFI socket to interface {name!r}: {exc}"
        ) from exc


def _validate_common_config(
    session_id: str,
    max_packet_bytes: int,
    socket_buffer_bytes: int,
    max_datagrams_per_second: int,
    burst_datagrams: int,
) -> None:
    if not isinstance(session_id, str) or _SESSION_ID.fullmatch(session_id) is None:
        raise DifiTransportError("session_id must be 1-128 safe ASCII identity characters")
    if (
        not isinstance(max_packet_bytes, int)
        or isinstance(max_packet_bytes, bool)
        or not 28 <= max_packet_bytes <= _MAX_UDP_PAYLOAD_BYTES
        or max_packet_bytes % 4
    ):
        raise DifiTransportError(
            "max_packet_bytes must be a word-aligned UDP payload in [28, 65507]"
        )
    if (
        not isinstance(socket_buffer_bytes, int)
        or isinstance(socket_buffer_bytes, bool)
        or not max_packet_bytes <= socket_buffer_bytes <= _MAX_SOCKET_BUFFER_BYTES
    ):
        raise DifiTransportError(
            f"socket_buffer_bytes must be in [{max_packet_bytes}, {_MAX_SOCKET_BUFFER_BYTES}]"
        )
    if (
        not isinstance(max_datagrams_per_second, int)
        or isinstance(max_datagrams_per_second, bool)
        or not 1 <= max_datagrams_per_second <= _MAX_DATAGRAMS_PER_SECOND
    ):
        raise DifiTransportError(
            f"max_datagrams_per_second must be in [1, {_MAX_DATAGRAMS_PER_SECOND}]"
        )
    if (
        not isinstance(burst_datagrams, int)
        or isinstance(burst_datagrams, bool)
        or not 1 <= burst_datagrams <= max_datagrams_per_second
    ):
        raise DifiTransportError("burst_datagrams must be in [1, max_datagrams_per_second]")


def _validate_stream_id(stream_id: int) -> None:
    if (
        not isinstance(stream_id, int)
        or isinstance(stream_id, bool)
        or not 0 <= stream_id <= 0xFFFFFFFF
    ):
        raise DifiTransportError("stream IDs must be unsigned 32-bit integers")


def _set_ipv4_do_not_fragment(sock: socket.socket) -> None:
    """Require the platform's IPv4 don't-fragment socket policy."""

    try:
        if os.name == "nt":
            # Windows IP_DONTFRAGMENT; Python does not expose the constant on
            # every supported Windows build.
            sock.setsockopt(socket.IPPROTO_IP, 14, 1)
            return
        if sys.platform == "darwin":
            # Darwin netinet/in.h: IP_DONTFRAG is not exported by all Python builds.
            option = getattr(socket, "IP_DONTFRAG", 28)
            sock.setsockopt(socket.IPPROTO_IP, option, 1)
            if sock.getsockopt(socket.IPPROTO_IP, option) != 1:
                raise DifiTransportError("kernel did not enable IPv4 do-not-fragment policy")
            return
        mtu_discover = getattr(socket, "IP_MTU_DISCOVER", None)
        pmtudisc_do = getattr(socket, "IP_PMTUDISC_DO", None)
        if mtu_discover is not None and pmtudisc_do is not None:
            sock.setsockopt(socket.IPPROTO_IP, mtu_discover, pmtudisc_do)
            return
    except OSError as exc:
        raise DifiTransportError("failed to require IPv4 do-not-fragment policy") from exc
    raise DifiTransportError("platform cannot enforce IPv4 do-not-fragment policy")


def _clock_value(clock: Callable[[], float]) -> float:
    value = clock()
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise DifiTransportError("transport monotonic clock must return a finite number")
    return float(value)


__all__ = [
    "BoundedUdpReceiver",
    "BoundedUdpSender",
    "DifiTransportError",
    "LocalSendReceipt",
    "ReceivedPacket",
    "StreamKey",
    "TransportCounters",
    "UdpBind",
    "UdpPeer",
    "UdpReceiverConfig",
    "UdpSenderConfig",
]

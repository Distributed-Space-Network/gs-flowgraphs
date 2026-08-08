"""Bounded per-stream DIFI context, reorder, and discontinuity state.

The four-bit packet counter is never treated as a unique continuity identity.
Decisions also use the station-owned session/peer/stream/class key, source
timestamp, context sample rate, and payload sample count.  Ambiguity becomes an
explicit discontinuity instead of guessed data.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import deque
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from .codec import DataPacket, StandardContextPacket, Timestamp, TimestampType, VersionContextPacket
from .transport import ReceivedPacket, StreamKey, UdpPeer

_PICOSECONDS_PER_SECOND = 1_000_000_000_000
_SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")


class StreamError(ValueError):
    """Configured or received stream state violates the selected profile."""


class StreamEventKind(str, Enum):
    CONTEXT_ESTABLISHED = "context_established"
    CONTEXT_REFRESHED = "context_refreshed"
    CONTEXT_CHANGED = "context_changed"
    CONTEXT_EXPIRED = "context_expired"
    VERSION = "version"
    DATA_WITHOUT_CONTEXT = "data_without_context"
    DUPLICATE = "duplicate"
    LATE = "late"
    REORDERED = "reordered"
    GAP = "gap"
    AMBIGUOUS = "ambiguous"
    RESTART = "restart"


@dataclass(frozen=True, slots=True)
class StreamPolicy:
    session_id: str
    peer: UdpPeer
    stream_id: int
    context_ttl_s: float = 5.0
    reorder_window_packets: int = 4
    max_recent_packets: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, str) or _SESSION_ID.fullmatch(self.session_id) is None:
            raise StreamError("session_id must be 1-128 safe ASCII identity characters")
        if not isinstance(self.peer, UdpPeer):
            raise StreamError("peer must be an exact UdpPeer")
        if (
            not isinstance(self.stream_id, int)
            or isinstance(self.stream_id, bool)
            or not 0 <= self.stream_id <= 0xFFFFFFFF
        ):
            raise StreamError("stream_id must be an unsigned 32-bit integer")
        if (
            isinstance(self.context_ttl_s, bool)
            or not isinstance(self.context_ttl_s, (int, float))
            or not math.isfinite(self.context_ttl_s)
            or not 0.001 <= self.context_ttl_s <= 3_600.0
        ):
            raise StreamError("context_ttl_s must be finite and in [0.001, 3600]")
        if (
            not isinstance(self.reorder_window_packets, int)
            or isinstance(self.reorder_window_packets, bool)
            or not 0 <= self.reorder_window_packets <= 7
        ):
            raise StreamError("reorder_window_packets must be in [0, 7]")
        if (
            not isinstance(self.max_recent_packets, int)
            or isinstance(self.max_recent_packets, bool)
            or not 1 <= self.max_recent_packets <= 256
        ):
            raise StreamError("max_recent_packets must be in [1, 256]")


@dataclass(frozen=True, slots=True)
class StreamEvent:
    order: int
    kind: StreamEventKind
    generation: int
    output_sample_offset: int
    source_timestamp_ps: int | None
    source_timestamp_kind: TimestampType | None = None
    missing_samples: int | None = None
    missing_packets: int | None = None
    context_hash: str | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class AcceptedSamples:
    payload: bytes
    sample_count: int
    sample_rate_hz: float
    output_sample_offset: int
    source_timestamp: Timestamp
    generation: int
    context_hash: str


@dataclass(frozen=True, slots=True)
class StreamUpdate:
    samples: tuple[AcceptedSamples, ...] = ()
    events: tuple[StreamEvent, ...] = ()


class DifiStreamState:
    """One bounded station-owned data stream and its matching context."""

    def __init__(self, policy: StreamPolicy) -> None:
        self.policy = policy
        self._context: StandardContextPacket | None = None
        self._context_hash: str | None = None
        self._context_effective_timestamp_ps: int | None = None
        self._context_received_monotonic: float | None = None
        self._version_hash: str | None = None
        self._expected_sequence: int | None = None
        self._expected_timestamp_ps: Fraction | None = None
        self._buffer: dict[tuple[int, int], DataPacket] = {}
        self._recent: deque[tuple[int, int, bytes]] = deque()
        self._recent_set: set[tuple[int, int, bytes]] = set()
        self._generation = 0
        self._output_sample_offset = 0
        self._event_order = 0

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def output_sample_offset(self) -> int:
        return self._output_sample_offset

    @property
    def buffered_packets(self) -> int:
        return len(self._buffer)

    @property
    def context_hash(self) -> str | None:
        return self._context_hash

    def ingest(self, received: ReceivedPacket) -> StreamUpdate:
        self._validate_identity(received.key)
        if (
            isinstance(received.received_monotonic, bool)
            or not isinstance(received.received_monotonic, (int, float))
            or not math.isfinite(received.received_monotonic)
        ):
            raise StreamError("received monotonic timestamp must be finite")
        packet = received.packet
        expected_class = _packet_class(packet)
        if (received.key.information_class, received.key.packet_class) != expected_class:
            raise StreamError("packet class key does not match the decoded packet object")
        if isinstance(packet, StandardContextPacket):
            return self._ingest_context(packet, received.received_monotonic)
        if isinstance(packet, VersionContextPacket):
            return self._ingest_version(packet)
        if isinstance(packet, DataPacket):
            return self._ingest_data(packet, received.received_monotonic)
        raise TypeError(f"unsupported packet object {type(packet).__name__}")

    def restart(self, detail: str = "transport/session restart") -> StreamUpdate:
        self._generation += 1
        self._context = None
        self._context_hash = None
        self._context_effective_timestamp_ps = None
        self._context_received_monotonic = None
        self._version_hash = None
        self._clear_continuity(clear_buffer=True)
        return StreamUpdate(events=(self._event(StreamEventKind.RESTART, None, detail=detail),))

    def flush_reorder(self) -> StreamUpdate:
        """Declare the oldest buffered future packet as a gap and drain successors."""

        if not self._buffer:
            return StreamUpdate()
        packet = min(
            self._buffer.values(), key=lambda item: (_timestamp_ps(item.timestamp), item.sequence)
        )
        self._buffer.pop((_timestamp_ps(packet.timestamp), packet.sequence))
        self._generation += 1
        events = [self._gap_event(packet, "reorder window flushed before missing packet arrived")]
        self._expected_sequence = None
        self._expected_timestamp_ps = None
        self._clear_recent()
        samples = [self._commit(packet, reordered=False)]
        drained_samples, drained_events = self._drain_reorder()
        samples.extend(drained_samples)
        events.extend(drained_events)
        return StreamUpdate(tuple(samples), tuple(events))

    def _ingest_context(self, packet: StandardContextPacket, received_at: float) -> StreamUpdate:
        if packet.stream_id != self.policy.stream_id:
            raise StreamError("context stream ID does not match the configured stream")
        descriptor_hash = _context_descriptor_hash(packet)
        if self._context is None:
            kind = StreamEventKind.CONTEXT_ESTABLISHED
            detail = "matching Standard Flow Signal Context established"
            self._context_effective_timestamp_ps = _timestamp_ps(packet.timestamp)
        elif descriptor_hash == self._context_hash:
            kind = StreamEventKind.CONTEXT_REFRESHED
            detail = "matching context freshness renewed"
        else:
            kind = StreamEventKind.CONTEXT_CHANGED
            detail = "context descriptor changed; continuity generation reset"
            self._generation += 1
            self._clear_continuity(clear_buffer=True)
            self._context_effective_timestamp_ps = _timestamp_ps(packet.timestamp)
        self._context = packet
        self._context_hash = descriptor_hash
        self._context_received_monotonic = received_at
        return StreamUpdate(
            events=(
                self._event(
                    kind,
                    _timestamp_ps(packet.timestamp),
                    context_hash=descriptor_hash,
                    detail=detail,
                ),
            )
        )

    def _ingest_version(self, packet: VersionContextPacket) -> StreamUpdate:
        if packet.stream_id != self.policy.stream_id:
            raise StreamError("version context stream ID does not match the configured stream")
        encoded = f"{packet.year}:{packet.day_of_year}:{packet.revision}".encode("ascii")
        self._version_hash = hashlib.sha256(encoded).hexdigest()
        return StreamUpdate(
            events=(
                self._event(
                    StreamEventKind.VERSION,
                    _timestamp_ps(packet.timestamp),
                    source_timestamp_kind=packet.timestamp.kind,
                    detail=f"version context {packet.year}/{packet.day_of_year} r{packet.revision}",
                ),
            )
        )

    def _ingest_data(self, packet: DataPacket, received_at: float) -> StreamUpdate:
        context_event = self._require_fresh_context(packet, received_at)
        if context_event is not None:
            return StreamUpdate(events=(context_event,))
        assert self._context is not None
        assert self._context_hash is not None

        if packet.timestamp.kind is not self._context.timestamp.kind:
            return self._reject_ambiguous(packet, "data and context use different timestamp epochs")

        start_ps = _timestamp_ps(packet.timestamp)
        identity = _packet_identity(packet)
        if identity in self._recent_set:
            return StreamUpdate(
                events=(
                    self._event(
                        StreamEventKind.DUPLICATE,
                        start_ps,
                        detail="already committed packet identity",
                    ),
                )
            )
        buffer_key = (start_ps, packet.sequence)
        buffered = self._buffer.get(buffer_key)
        if buffered is not None:
            if buffered.payload == packet.payload:
                return StreamUpdate(
                    events=(
                        self._event(
                            StreamEventKind.DUPLICATE,
                            start_ps,
                            detail="duplicate packet already held in reorder window",
                        ),
                    )
                )
            return self._reject_ambiguous(packet, "same timestamp/sequence carried different data")

        if self._expected_timestamp_ps is None or self._expected_sequence is None:
            sample = self._commit(packet, reordered=False)
            return StreamUpdate(samples=(sample,))

        delta_ps = Fraction(start_ps) - self._expected_timestamp_ps
        if abs(delta_ps) <= 1:
            if packet.sequence != self._expected_sequence:
                return self._reject_ambiguous(
                    packet, "timestamp is continuous but four-bit sequence is inconsistent"
                )
            sample = self._commit(packet, reordered=False)
            samples, events = self._drain_reorder()
            return StreamUpdate((sample, *samples), tuple(events))

        if delta_ps < -1:
            return StreamUpdate(
                events=(
                    self._event(
                        StreamEventKind.LATE,
                        start_ps,
                        detail="packet timestamp precedes the committed source watermark",
                    ),
                )
            )

        distance = (packet.sequence - self._expected_sequence) & 0xF
        if (
            1 <= distance <= self.policy.reorder_window_packets
            and len(self._buffer) < self.policy.reorder_window_packets
        ):
            self._buffer[buffer_key] = packet
            return StreamUpdate()

        return self._force_gap(packet, "future packet exceeded or bypassed the reorder window")

    def _require_fresh_context(self, packet: DataPacket, received_at: float) -> StreamEvent | None:
        if self._context is None or self._context_received_monotonic is None:
            return self._event(
                StreamEventKind.DATA_WITHOUT_CONTEXT,
                _timestamp_ps(packet.timestamp),
                source_timestamp_kind=packet.timestamp.kind,
                detail="data rejected before matching context",
            )
        age = received_at - self._context_received_monotonic
        if age < 0 or age > self.policy.context_ttl_s:
            self._generation += 1
            self._context = None
            expired_hash = self._context_hash
            self._context_hash = None
            self._context_effective_timestamp_ps = None
            self._context_received_monotonic = None
            self._clear_continuity(clear_buffer=True)
            return self._event(
                StreamEventKind.CONTEXT_EXPIRED,
                _timestamp_ps(packet.timestamp),
                source_timestamp_kind=packet.timestamp.kind,
                context_hash=expired_hash,
                detail="data rejected after context freshness expired",
            )
        assert self._context_effective_timestamp_ps is not None
        if _timestamp_ps(packet.timestamp) < self._context_effective_timestamp_ps:
            return self._event(
                StreamEventKind.DATA_WITHOUT_CONTEXT,
                _timestamp_ps(packet.timestamp),
                source_timestamp_kind=packet.timestamp.kind,
                detail="data timestamp predates context effectivity",
            )
        return None

    def _reject_ambiguous(self, packet: DataPacket, detail: str) -> StreamUpdate:
        self._generation += 1
        event = self._event(
            StreamEventKind.AMBIGUOUS,
            _timestamp_ps(packet.timestamp),
            source_timestamp_kind=packet.timestamp.kind,
            detail=detail,
        )
        self._clear_continuity(clear_buffer=True)
        return StreamUpdate(events=(event,))

    def _force_gap(self, packet: DataPacket, detail: str) -> StreamUpdate:
        candidates = [*self._buffer.values(), packet]
        first = min(candidates, key=lambda item: (_timestamp_ps(item.timestamp), item.sequence))
        remaining = [item for item in candidates if item is not first]
        self._buffer = {(_timestamp_ps(item.timestamp), item.sequence): item for item in remaining}
        self._generation += 1
        event = self._gap_event(first, detail)
        self._expected_sequence = None
        self._expected_timestamp_ps = None
        self._clear_recent()
        samples = [self._commit(first, reordered=False)]
        drained_samples, drained_events = self._drain_reorder()
        samples.extend(drained_samples)
        return StreamUpdate(tuple(samples), (event, *drained_events))

    def _gap_event(self, packet: DataPacket, detail: str) -> StreamEvent:
        start_ps = _timestamp_ps(packet.timestamp)
        missing_samples = self._infer_missing_samples(start_ps)
        missing_packets: int | None = None
        if self._expected_sequence is not None:
            distance = (packet.sequence - self._expected_sequence) & 0xF
            if distance:
                missing_packets = distance
        return self._event(
            StreamEventKind.GAP,
            start_ps,
            missing_samples=missing_samples,
            missing_packets=missing_packets,
            detail=detail,
        )

    def _infer_missing_samples(self, start_ps: int) -> int | None:
        if self._expected_timestamp_ps is None or self._context is None:
            return None
        delta = Fraction(start_ps) - self._expected_timestamp_ps
        if delta <= 1:
            return 0
        samples = delta * _sample_rate_fraction(self._context) / _PICOSECONDS_PER_SECOND
        nearest = _round_fraction(samples)
        represented = Fraction(nearest * _PICOSECONDS_PER_SECOND, 1) / _sample_rate_fraction(
            self._context
        )
        if abs(represented - delta) > 1:
            return None
        return max(0, nearest)

    def _commit(self, packet: DataPacket, *, reordered: bool) -> AcceptedSamples:
        assert self._context is not None
        assert self._context_hash is not None
        start_ps = _timestamp_ps(packet.timestamp)
        sample_count = len(packet.payload) // 4
        sample = AcceptedSamples(
            payload=packet.payload,
            sample_count=sample_count,
            sample_rate_hz=self._context.sample_rate_hz,
            output_sample_offset=self._output_sample_offset,
            source_timestamp=packet.timestamp,
            generation=self._generation,
            context_hash=self._context_hash,
        )
        self._output_sample_offset += sample_count
        self._expected_sequence = (packet.sequence + 1) & 0xF
        self._expected_timestamp_ps = Fraction(start_ps) + Fraction(
            sample_count * _PICOSECONDS_PER_SECOND, 1
        ) / _sample_rate_fraction(self._context)
        self._remember(_packet_identity(packet))
        if reordered:
            # The event is created by _drain_reorder so it can be returned in
            # the same ordered update as the released samples.
            pass
        return sample

    def _drain_reorder(self) -> tuple[list[AcceptedSamples], list[StreamEvent]]:
        samples: list[AcceptedSamples] = []
        events: list[StreamEvent] = []
        while self._expected_sequence is not None and self._expected_timestamp_ps is not None:
            match: tuple[tuple[int, int], DataPacket] | None = None
            for key, packet in self._buffer.items():
                if packet.sequence != self._expected_sequence:
                    continue
                if abs(Fraction(key[0]) - self._expected_timestamp_ps) <= 1:
                    match = key, packet
                    break
            if match is None:
                break
            key, packet = match
            self._buffer.pop(key)
            events.append(
                self._event(
                    StreamEventKind.REORDERED,
                    key[0],
                    detail="buffered packet released in source-time order",
                )
            )
            samples.append(self._commit(packet, reordered=True))
        return samples, events

    def _validate_identity(self, key: StreamKey) -> None:
        if key.session_id != self.policy.session_id:
            raise StreamError("packet session does not match the configured stream")
        if key.peer != self.policy.peer:
            raise StreamError("packet peer does not match the configured stream")
        if key.stream_id != self.policy.stream_id:
            raise StreamError("packet Stream ID does not match the configured stream")

    def _event(
        self,
        kind: StreamEventKind,
        source_timestamp_ps: int | None,
        *,
        source_timestamp_kind: TimestampType | None = None,
        missing_samples: int | None = None,
        missing_packets: int | None = None,
        context_hash: str | None = None,
        detail: str = "",
    ) -> StreamEvent:
        self._event_order += 1
        if source_timestamp_kind is None and source_timestamp_ps is not None and self._context:
            source_timestamp_kind = self._context.timestamp.kind
        return StreamEvent(
            order=self._event_order,
            kind=kind,
            generation=self._generation,
            output_sample_offset=self._output_sample_offset,
            source_timestamp_ps=source_timestamp_ps,
            source_timestamp_kind=source_timestamp_kind,
            missing_samples=missing_samples,
            missing_packets=missing_packets,
            context_hash=context_hash if context_hash is not None else self._context_hash,
            detail=detail,
        )

    def _remember(self, identity: tuple[int, int, bytes]) -> None:
        self._recent.append(identity)
        self._recent_set.add(identity)
        while len(self._recent) > self.policy.max_recent_packets:
            removed = self._recent.popleft()
            self._recent_set.remove(removed)

    def _clear_recent(self) -> None:
        self._recent.clear()
        self._recent_set.clear()

    def _clear_continuity(self, *, clear_buffer: bool) -> None:
        self._expected_sequence = None
        self._expected_timestamp_ps = None
        self._clear_recent()
        if clear_buffer:
            self._buffer.clear()


def _timestamp_ps(timestamp: Timestamp) -> int:
    return timestamp.integer_seconds * _PICOSECONDS_PER_SECOND + timestamp.fractional_picoseconds


def _packet_class(packet: object) -> tuple[int, int]:
    if isinstance(packet, DataPacket):
        return 0, 0
    if isinstance(packet, StandardContextPacket):
        return 0, 1
    if isinstance(packet, VersionContextPacket):
        return 1, 4
    raise StreamError(f"unsupported packet object {type(packet).__name__}")


def _sample_rate_fraction(context: StandardContextPacket) -> Fraction:
    return Fraction(str(context.sample_rate_hz))


def _round_fraction(value: Fraction) -> int:
    if value < 0:
        return -_round_fraction(-value)
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


def _packet_identity(packet: DataPacket) -> tuple[int, int, bytes]:
    digest = hashlib.blake2s(packet.payload, digest_size=16).digest()
    return packet.sequence, _timestamp_ps(packet.timestamp), digest


def _context_descriptor_hash(packet: StandardContextPacket) -> str:
    descriptor = {
        "timestamp_kind": int(packet.timestamp.kind),
        "reference_point": int(packet.reference_point),
        "bandwidth_hz": packet.bandwidth_hz,
        "if_frequency_hz": packet.if_frequency_hz,
        "rf_frequency_hz": packet.rf_frequency_hz,
        "if_band_offset_hz": packet.if_band_offset_hz,
        "reference_level_dbm": packet.reference_level_dbm,
        "scaling_level_db": packet.scaling_level_db,
        "gain_stage_1_db": packet.gain_stage_1_db,
        "gain_stage_2_db": packet.gain_stage_2_db,
        "sample_rate_hz": packet.sample_rate_hz,
        "timestamp_adjustment_fs": packet.timestamp_adjustment_fs,
        "timestamp_calibration_time": packet.timestamp_calibration_time,
        "state_event_indicator": packet.state_event_indicator,
        "bit_depth": packet.bit_depth,
        "fraction_bits": packet.fraction_bits,
    }
    canonical = json.dumps(descriptor, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


__all__ = [
    "AcceptedSamples",
    "DifiStreamState",
    "StreamError",
    "StreamEvent",
    "StreamEventKind",
    "StreamPolicy",
    "StreamUpdate",
]

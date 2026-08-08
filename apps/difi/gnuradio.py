"""Bounded DIFI adapters for the GNU Radio complex-sample boundary.

The core classes in this module deliberately do not import GNU Radio.  They
can therefore be tested on the development host and wrapped by a GNU Radio
block only on a station image.  A producer never blocks the recorder/decoder
fan-out: full queues are counted as explicit loss.  A consumer releases no IQ
until :class:`~difi.stream.DifiStreamState` has accepted matching context and
continuity.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import re
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from .codec import (
    DataPacket,
    ReferencePoint,
    StandardContextPacket,
    Timestamp,
    TimestampType,
    pack_cs16_iq,
    unpack_cs16_iq,
)
from .stream import DifiStreamState, StreamEventKind, StreamPolicy, StreamUpdate
from .timebase import SampleClockOrigin, TimeQualityEvidence
from .transport import (
    BoundedUdpReceiver,
    BoundedUdpSender,
    LocalSendReceipt,
    ReceivedPacket,
    UdpBind,
    UdpPeer,
    UdpReceiverConfig,
    UdpSenderConfig,
)

_PROFILE_KEYS = {
    "id",
    "role",
    "wire_profile",
    "transport",
    "isolated_network",
    "interface",
    "local_address",
    "local_port",
    "peer_address",
    "peer_port",
    "source_allowlist",
    "credential_ref",
    "stream_ids",
    "information_class_code",
    "packet_class_code",
    "sample_format",
    "sample_rate_hz",
    "path_mtu",
    "max_datagram_bytes",
    "context_interval_packets",
    "timestamp_mode",
    "timestamp_epoch",
    "doppler_owner",
    "reference_point",
    "queue_packets",
    "reorder_packets",
    "max_packet_rate",
    "profile_hash",
}
_PLAN_KEYS = {
    "schema",
    "session_id",
    "iq_source",
    "source_profile_id",
    "sink_profile_ids",
    "profiles",
}
_DISCONTINUITIES = {
    StreamEventKind.AMBIGUOUS,
    StreamEventKind.CONTEXT_CHANGED,
    StreamEventKind.CONTEXT_EXPIRED,
    StreamEventKind.GAP,
    StreamEventKind.RESTART,
}
_SAFE_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
_SAFE_INTERFACE = re.compile(r"[A-Za-z0-9_.:-]{1,64}\Z")
_SAFE_SESSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
_CREDENTIAL = re.compile(r"systemd-credential:[A-Za-z0-9][A-Za-z0-9_.@-]{0,63}\Z")


class DifiIqError(ValueError):
    """The runtime plan or IQ boundary is unsafe or internally inconsistent."""


class IqReferencePoint(str, Enum):
    RAW_ADC = "raw_adc"
    POST_CHANNELIZER = "post_channelizer"
    POST_DOPPLER = "post_doppler"


class TimestampMode(str, Enum):
    HARDWARE_REQUIRED = "hardware_required"
    HOST_UTC = "host_utc"


class DopplerOwner(str, Enum):
    NONE = "none"
    PRODUCER = "producer"
    CONSUMER = "consumer"


@dataclass(frozen=True, slots=True)
class RuntimeProfile:
    id: str
    role: str
    local_address: str
    local_port: int
    peer_address: str
    peer_port: int
    stream_id: int
    sample_rate_hz: int
    path_mtu: int
    max_datagram_bytes: int
    context_interval_packets: int
    timestamp_mode: TimestampMode
    timestamp_kind: TimestampType
    doppler_owner: DopplerOwner
    reference_point: IqReferencePoint
    queue_packets: int
    reorder_packets: int
    max_packet_rate: int
    profile_hash: str


@dataclass(frozen=True, slots=True)
class RuntimePlan:
    session_id: str
    iq_source: str
    source: RuntimeProfile | None
    sinks: tuple[RuntimeProfile, ...]


@dataclass(frozen=True, slots=True)
class IqStreamDescriptor:
    """Exact meaning of CF32 samples at the selected graph seam."""

    profile_id: str
    profile_hash: str
    reference_point: IqReferencePoint
    sample_rate_hz: float
    center_frequency_hz: float
    bandwidth_hz: float
    timestamp_mode: TimestampMode
    timestamp_kind: TimestampType
    doppler_owner: DopplerOwner
    transforms: tuple[str, ...]
    sample_format: str = "cf32-normalized"
    wire_format: str = "cs16-be-q1.15"

    def __post_init__(self) -> None:
        if not isinstance(self.reference_point, IqReferencePoint):
            raise DifiIqError("reference_point must be an IqReferencePoint")
        if not isinstance(self.timestamp_mode, TimestampMode):
            raise DifiIqError("timestamp_mode must be a TimestampMode")
        if not isinstance(self.timestamp_kind, TimestampType):
            raise DifiIqError("timestamp_kind must be a TimestampType")
        if not isinstance(self.doppler_owner, DopplerOwner):
            raise DifiIqError("doppler_owner must be a DopplerOwner")
        if not isinstance(self.profile_id, str) or _SAFE_ID.fullmatch(self.profile_id) is None:
            raise DifiIqError("profile_id must be a canonical profile identity")
        for name in ("sample_rate_hz", "center_frequency_hz", "bandwidth_hz"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise DifiIqError(f"{name} must be numeric")
            if not math.isfinite(float(value)) or value <= 0:
                raise DifiIqError(f"{name} must be finite and positive")
        if self.center_frequency_hz > 100e9:
            raise DifiIqError("center_frequency_hz exceeds the selected DIFI context range")
        if self.bandwidth_hz > self.sample_rate_hz:
            raise DifiIqError("bandwidth_hz must not exceed sample_rate_hz")
        for name in ("sample_rate_hz", "center_frequency_hz", "bandwidth_hz"):
            value = float(getattr(self, name))
            if int(value * (1 << 20)) / float(1 << 20) != value:
                raise DifiIqError(f"{name} is not exactly representable in DIFI Q44.20")
        if len(self.profile_hash) != 64:
            raise DifiIqError("profile_hash must be a SHA-256 hexadecimal digest")
        try:
            int(self.profile_hash, 16)
        except ValueError as exc:
            raise DifiIqError("profile_hash must be a SHA-256 hexadecimal digest") from exc
        expected_transforms = {
            IqReferencePoint.RAW_ADC: (),
            IqReferencePoint.POST_CHANNELIZER: ("lo_offset_removed", "channelized"),
            IqReferencePoint.POST_DOPPLER: (
                "lo_offset_removed",
                "channelized",
                "doppler_corrected",
            ),
        }[self.reference_point]
        if self.transforms != expected_transforms:
            raise DifiIqError("IQ transforms do not match the selected reference point")
        if self.sample_format != "cf32-normalized" or self.wire_format != "cs16-be-q1.15":
            raise DifiIqError("unsupported IQ descriptor sample format")
        if (
            self.reference_point is IqReferencePoint.POST_DOPPLER
            and self.doppler_owner is not DopplerOwner.PRODUCER
        ):
            raise DifiIqError("post_doppler samples require producer Doppler ownership")
        if self.doppler_owner is DopplerOwner.PRODUCER and (
            self.reference_point is not IqReferencePoint.POST_DOPPLER
        ):
            raise DifiIqError("producer Doppler ownership requires post_doppler samples")


@dataclass(slots=True)
class EgressStats:
    samples_offered: int = 0
    samples_queued: int = 0
    samples_dropped: int = 0
    packets_queued: int = 0
    packets_dropped: int = 0
    packets_locally_sent: int = 0
    packets_send_rejected: int = 0
    clipped_components: int = 0


@dataclass(slots=True)
class IngressStats:
    packets_seen: int = 0
    sample_packets_released: int = 0
    samples_released: int = 0
    samples_dropped: int = 0
    queue_drops: int = 0
    decoder_resets: int = 0


@dataclass(frozen=True, slots=True)
class IngressChunk:
    samples: np.ndarray
    source_timestamp: Timestamp
    output_sample_offset: int
    generation: int
    discontinuity_before: bool


@dataclass(frozen=True, slots=True)
class _EgressChunk:
    payload: bytes
    timestamp: Timestamp
    sample_count: int
    quality: TimeQualityEvidence | None


def parse_runtime_plan(plan: dict[str, object]) -> RuntimePlan:
    """Independently revalidate the private gs-client handoff.

    One GNU Radio complex port represents one channel, so this first adapter
    requires one Stream ID per selected profile.  The lower codec/transport
    layers remain multi-stream capable.
    """

    if not isinstance(plan, dict) or set(plan) != _PLAN_KEYS:
        raise DifiIqError("DIFI runtime plan has unknown or missing fields")
    if plan.get("schema") != "gs-difi-runtime-plan-v1":
        raise DifiIqError("unsupported DIFI runtime plan schema")
    session_id = plan.get("session_id")
    if not isinstance(session_id, str) or _SAFE_SESSION.fullmatch(session_id) is None:
        raise DifiIqError("session_id must be a canonical bounded identity")
    iq_source = plan.get("iq_source")
    if iq_source not in {"soapy", "file", "difi"}:
        raise DifiIqError("invalid IQ source")
    source_id = plan.get("source_profile_id")
    sink_ids = plan.get("sink_profile_ids")
    raw_profiles = plan.get("profiles")
    if source_id is not None and not isinstance(source_id, str):
        raise DifiIqError("source_profile_id must be a string or null")
    if not isinstance(sink_ids, list) or len(sink_ids) > 16 or not all(
        isinstance(value, str) for value in sink_ids
    ):
        raise DifiIqError("sink_profile_ids must be a bounded string list")
    if len(set(sink_ids)) != len(sink_ids):
        raise DifiIqError("sink_profile_ids contains duplicates")
    if iq_source == "difi" and source_id is None:
        raise DifiIqError("DIFI IQ source requires a consumer profile")
    if iq_source != "difi" and source_id is not None:
        raise DifiIqError("source profile is valid only for a DIFI IQ source")
    if not isinstance(raw_profiles, list) or len(raw_profiles) > 17:
        raise DifiIqError("profiles must be a bounded list")
    profiles: dict[str, RuntimeProfile] = {}
    for raw in raw_profiles:
        profile = _parse_profile(raw)
        if profile.id in profiles:
            raise DifiIqError("DIFI runtime plan contains duplicate profiles")
        profiles[profile.id] = profile
    expected = ([source_id] if source_id is not None else []) + sink_ids
    if list(profiles) != expected:
        raise DifiIqError("profile order/content does not match selected profile IDs")
    source = profiles.get(source_id) if source_id is not None else None
    if source is not None and source.role != "consumer":
        raise DifiIqError("DIFI source must resolve a consumer profile")
    sinks = tuple(profiles[profile_id] for profile_id in sink_ids)
    if any(profile.role != "producer" for profile in sinks):
        raise DifiIqError("DIFI sinks must resolve producer profiles")
    return RuntimePlan(session_id, str(iq_source), source, sinks)


def descriptor_for(
    profile: RuntimeProfile,
    *,
    center_frequency_hz: float,
    bandwidth_hz: float,
) -> IqStreamDescriptor:
    transforms: tuple[str, ...]
    if profile.reference_point is IqReferencePoint.RAW_ADC:
        transforms = ()
    elif profile.reference_point is IqReferencePoint.POST_CHANNELIZER:
        transforms = ("lo_offset_removed", "channelized")
    else:
        transforms = ("lo_offset_removed", "channelized", "doppler_corrected")
    return IqStreamDescriptor(
        profile_id=profile.id,
        profile_hash=profile.profile_hash,
        reference_point=profile.reference_point,
        sample_rate_hz=float(profile.sample_rate_hz),
        center_frequency_hz=float(center_frequency_hz),
        bandwidth_hz=float(bandwidth_hz),
        timestamp_mode=profile.timestamp_mode,
        timestamp_kind=profile.timestamp_kind,
        doppler_owner=profile.doppler_owner,
        transforms=transforms,
    )


def require_descriptor_match(
    expected: IqStreamDescriptor,
    actual: IqStreamDescriptor,
    *,
    local_doppler_applied: bool = False,
) -> None:
    """Reject a mismatched seam or any possible double Doppler correction."""

    expected_semantics = (
        expected.reference_point,
        expected.sample_rate_hz,
        expected.center_frequency_hz,
        expected.bandwidth_hz,
        expected.timestamp_mode,
        expected.timestamp_kind,
        expected.doppler_owner,
        expected.transforms,
        expected.sample_format,
        expected.wire_format,
    )
    actual_semantics = (
        actual.reference_point,
        actual.sample_rate_hz,
        actual.center_frequency_hz,
        actual.bandwidth_hz,
        actual.timestamp_mode,
        actual.timestamp_kind,
        actual.doppler_owner,
        actual.transforms,
        actual.sample_format,
        actual.wire_format,
    )
    if expected_semantics != actual_semantics:
        raise DifiIqError("producer and consumer IQ descriptors do not match exactly")
    if local_doppler_applied and "doppler_corrected" in actual.transforms:
        raise DifiIqError("Doppler correction would be applied twice")


def cf32_to_cs16(samples: np.ndarray) -> tuple[bytes, int]:
    """Convert normalized CF32 to network CS16 with explicit Q1.15 clipping."""

    values = np.asarray(samples)
    if values.ndim != 1 or values.size == 0 or not np.iscomplexobj(values):
        raise DifiIqError("CF32 input must be a non-empty one-dimensional complex array")
    if not np.all(np.isfinite(values.real)) or not np.all(np.isfinite(values.imag)):
        raise DifiIqError("CF32 input must contain only finite samples")
    scaled_i = np.rint(values.real.astype(np.float64) * 32768.0)
    scaled_q = np.rint(values.imag.astype(np.float64) * 32768.0)
    clipped = int(
        np.count_nonzero((scaled_i < -32768) | (scaled_i > 32767))
        + np.count_nonzero((scaled_q < -32768) | (scaled_q > 32767))
    )
    i = np.clip(scaled_i, -32768, 32767).astype(np.int16)
    q = np.clip(scaled_q, -32768, 32767).astype(np.int16)
    return pack_cs16_iq(i, q), clipped


def cs16_to_cf32(payload: bytes) -> np.ndarray:
    """Convert network CS16 Q1.15 samples to an owned native CF32 array."""

    i, q = unpack_cs16_iq(payload)
    return (i.astype(np.float32) / 32768.0 + 1j * (q.astype(np.float32) / 32768.0)).astype(
        np.complex64
    )


class DifiEgressAdapter:
    """Nonblocking CF32-to-DIFI producer with a packet-bounded queue."""

    def __init__(
        self,
        profile: RuntimeProfile,
        descriptor: IqStreamDescriptor,
        send: Callable[[DataPacket | StandardContextPacket], LocalSendReceipt],
    ) -> None:
        if profile.role != "producer" or descriptor.profile_id != profile.id:
            raise DifiIqError("egress requires its matching producer profile")
        if descriptor.sample_rate_hz != profile.sample_rate_hz:
            raise DifiIqError("egress descriptor rate does not match its profile")
        self.profile = profile
        self.descriptor = descriptor
        self.stats = EgressStats()
        self._send = send
        self._queue: deque[_EgressChunk] = deque()
        self._lock = threading.Lock()
        self._data_sequence = 0
        self._context_sequence = 0
        self._context_sent = False
        self._last_context_timestamp_ps: int | None = None
        self._data_since_context = profile.context_interval_packets
        self._max_samples = (profile.max_datagram_bytes - 28) // 4
        if self._max_samples < 1:
            raise DifiIqError("max_datagram_bytes cannot carry one DIFI IQ sample")

    @property
    def queued_packets(self) -> int:
        with self._lock:
            return len(self._queue)

    def offer(
        self,
        samples: np.ndarray,
        *,
        timestamp: Timestamp,
        quality: TimeQualityEvidence | None = None,
        observed_posix_seconds: int | None = None,
    ) -> int:
        values = np.asarray(samples)
        if values.ndim != 1 or values.size == 0 or not np.iscomplexobj(values):
            raise DifiIqError("egress samples must be a non-empty complex vector")
        if not np.all(np.isfinite(values.real)) or not np.all(np.isfinite(values.imag)):
            raise DifiIqError("egress samples must be finite, including samples that would drop")
        self._require_time_quality(timestamp, quality, observed_posix_seconds)
        self.stats.samples_offered += int(values.size)
        queued = 0
        offset = 0
        with self._lock:
            if self._queue:
                tail = self._queue[-1]
                capacity = self._max_samples - tail.sample_count
                current_timestamp = _timestamp_plus_samples(
                    timestamp, offset, self.profile.sample_rate_hz
                )
                tail_end = _timestamp_plus_samples(
                    tail.timestamp, tail.sample_count, self.profile.sample_rate_hz
                )
                if (
                    capacity > 0
                    and tail.quality == quality
                    and current_timestamp.kind is tail_end.kind
                    and abs(_timestamp_ps(current_timestamp) - _timestamp_ps(tail_end)) <= 1
                ):
                    count = min(capacity, int(values.size))
                    payload, clipped = cf32_to_cs16(values[:count])
                    self._queue[-1] = _EgressChunk(
                        tail.payload + payload,
                        tail.timestamp,
                        tail.sample_count + count,
                        tail.quality,
                    )
                    self.stats.clipped_components += clipped
                    self.stats.samples_queued += count
                    queued += count
                    offset += count
            while offset < values.size:
                count = min(self._max_samples, int(values.size) - offset)
                if len(self._queue) >= self.profile.queue_packets:
                    remaining = int(values.size) - offset
                    packets = (remaining + self._max_samples - 1) // self._max_samples
                    self.stats.packets_dropped += packets
                    self.stats.samples_dropped += remaining
                    break
                part = values[offset : offset + count]
                payload, clipped = cf32_to_cs16(part)
                chunk_timestamp = _timestamp_plus_samples(
                    timestamp, offset, self.profile.sample_rate_hz
                )
                self.stats.clipped_components += clipped
                self._queue.append(_EgressChunk(payload, chunk_timestamp, count, quality))
                self.stats.packets_queued += 1
                self.stats.samples_queued += count
                queued += count
                offset += count
        return queued

    def drain(self, *, max_packets: int | None = None, flush_partial: bool = True) -> int:
        """Submit queued data without retrying a rejected local datagram."""

        sent = 0
        limit = self.profile.queue_packets if max_packets is None else max_packets
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise DifiIqError("max_packets must be a positive integer")
        for _ in range(limit):
            with self._lock:
                if not self._queue:
                    break
                if (
                    not flush_partial
                    and len(self._queue) == 1
                    and self._queue[0].sample_count < self._max_samples
                ):
                    break
                chunk = self._queue.popleft()
            if self._context_due(chunk.timestamp):
                receipt = self._send(self._context(chunk.timestamp, chunk.quality))
                self._context_sequence = (self._context_sequence + 1) & 0xF
                if not receipt.locally_accepted:
                    self.stats.packets_send_rejected += 1
                    self.stats.samples_dropped += chunk.sample_count
                    continue
                self._context_sent = True
                self._last_context_timestamp_ps = _timestamp_ps(chunk.timestamp)
                self._data_since_context = 0
            packet = DataPacket(
                self.profile.stream_id,
                self._data_sequence,
                chunk.timestamp,
                chunk.payload,
            )
            receipt = self._send(packet)
            if receipt.locally_accepted:
                self.stats.packets_locally_sent += 1
                sent += 1
            else:
                self.stats.packets_send_rejected += 1
                self.stats.samples_dropped += chunk.sample_count
            self._data_sequence = (self._data_sequence + 1) & 0xF
            self._data_since_context += 1
        return sent

    def _context(
        self, timestamp: Timestamp, quality: TimeQualityEvidence | None
    ) -> StandardContextPacket:
        hardware_quality = self.profile.timestamp_mode is TimestampMode.HARDWARE_REQUIRED
        return StandardContextPacket(
            stream_id=self.profile.stream_id,
            sequence=self._context_sequence,
            timestamp=timestamp,
            context_changed=not self._context_sent,
            reference_point=_wire_reference(self.descriptor.reference_point),
            bandwidth_hz=self.descriptor.bandwidth_hz,
            if_frequency_hz=0.0,
            rf_frequency_hz=self.descriptor.center_frequency_hz,
            if_band_offset_hz=0.0,
            reference_level_dbm=0.0,
            scaling_level_db=0.0,
            gain_stage_1_db=0.0,
            gain_stage_2_db=0.0,
            sample_rate_hz=self.descriptor.sample_rate_hz,
            timestamp_calibration_time=(
                timestamp.integer_seconds if hardware_quality and quality else 0
            ),
            state_event_indicator=0xE00E0000 if hardware_quality else 0,
        )

    def _context_due(self, timestamp: Timestamp) -> bool:
        if self._data_since_context >= self.profile.context_interval_packets:
            return True
        if self._last_context_timestamp_ps is None:
            return True
        # StreamState expires context after five arrival-time seconds.  A
        # source-time refresh at four seconds also protects sparse streams:
        # their next data packet is preceded by fresh context.
        elapsed = _timestamp_ps(timestamp) - self._last_context_timestamp_ps
        return elapsed < 0 or elapsed >= 4_000_000_000_000

    def _require_time_quality(
        self,
        timestamp: Timestamp,
        quality: TimeQualityEvidence | None,
        observed_posix_seconds: int | None,
    ) -> None:
        if timestamp.kind is not self.profile.timestamp_kind:
            raise DifiIqError("egress timestamp epoch does not match its profile")
        if self.profile.timestamp_mode is not TimestampMode.HARDWARE_REQUIRED:
            return
        if quality is None or observed_posix_seconds is None:
            raise DifiIqError("hardware_required egress needs measured sample-clock evidence")
        if (
            quality.epoch_kind is not timestamp.kind
            or quality.sample_clock_origin is not SampleClockOrigin.SDR_HARDWARE
            or not quality.synchronized
            or not quality.traceable
            or not quality.sample_clock_locked_to_reference
        ):
            raise DifiIqError("hardware sample-clock evidence is not synchronized and traceable")
        if (
            not isinstance(observed_posix_seconds, int)
            or isinstance(observed_posix_seconds, bool)
            or not quality.measured_at_posix_seconds
            <= observed_posix_seconds
            <= quality.valid_until_posix_seconds
        ):
            raise DifiIqError("hardware sample-clock evidence is stale or from the future")


class DifiIngressAdapter:
    """Authorized DIFI-to-CF32 consumer with explicit decoder reset markers."""

    def __init__(
        self,
        session_id: str,
        profile: RuntimeProfile,
        descriptor: IqStreamDescriptor,
        *,
        on_update: Callable[[StreamUpdate], None] | None = None,
        on_decoder_reset: Callable[[str], None] | None = None,
    ) -> None:
        if profile.role != "consumer" or descriptor.profile_id != profile.id:
            raise DifiIqError("ingress requires its matching consumer profile")
        if descriptor.sample_rate_hz != profile.sample_rate_hz:
            raise DifiIqError("ingress descriptor rate does not match its profile")
        peer = UdpPeer(profile.peer_address, profile.peer_port)
        self.profile = profile
        self.descriptor = descriptor
        self.state = DifiStreamState(
            StreamPolicy(
                session_id,
                peer,
                profile.stream_id,
                reorder_window_packets=profile.reorder_packets,
                max_recent_packets=max(16, min(256, profile.queue_packets)),
            )
        )
        self.stats = IngressStats()
        self._queue: deque[IngressChunk] = deque()
        self._lock = threading.Lock()
        self._on_update = on_update
        self._on_decoder_reset = on_decoder_reset
        self._pending_reset = False

    @property
    def queued_packets(self) -> int:
        with self._lock:
            return len(self._queue)

    def ingest(self, received: ReceivedPacket) -> StreamUpdate:
        self.stats.packets_seen += 1
        if isinstance(received.packet, StandardContextPacket):
            self._require_context_match(received.packet)
        update = self.state.ingest(received)
        if self._on_update is not None:
            self._on_update(update)
        discontinuities = [event for event in update.events if event.kind in _DISCONTINUITIES]
        for event in discontinuities:
            self._mark_reset(event.kind.value)
        queue_drop = False
        with self._lock:
            discontinuity_before = self._pending_reset or bool(discontinuities)
            for accepted in update.samples:
                samples = cs16_to_cf32(accepted.payload)
                if len(self._queue) >= self.profile.queue_packets:
                    self.stats.queue_drops += 1
                    self.stats.samples_dropped += accepted.sample_count
                    self._pending_reset = True
                    queue_drop = True
                    continue
                self._queue.append(
                    IngressChunk(
                        samples=samples,
                        source_timestamp=accepted.source_timestamp,
                        output_sample_offset=accepted.output_sample_offset,
                        generation=accepted.generation,
                        discontinuity_before=discontinuity_before,
                    )
                )
                discontinuity_before = False
                self._pending_reset = False
                self.stats.sample_packets_released += 1
                self.stats.samples_released += accepted.sample_count
        if queue_drop:
            self.stats.decoder_resets += 1
            if self._on_decoder_reset is not None:
                self._on_decoder_reset("local_queue_drop")
        return update

    def drain(self, *, max_packets: int | None = None) -> tuple[IngressChunk, ...]:
        limit = self.profile.queue_packets if max_packets is None else max_packets
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise DifiIqError("max_packets must be a positive integer")
        with self._lock:
            count = min(limit, len(self._queue))
            return tuple(self._queue.popleft() for _ in range(count))

    def restart(self, detail: str = "DIFI receiver restart") -> StreamUpdate:
        update = self.state.restart(detail)
        if self._on_update is not None:
            self._on_update(update)
        self._mark_reset("restart")
        return update

    def _mark_reset(self, reason: str) -> None:
        self._pending_reset = True
        self.stats.decoder_resets += 1
        if self._on_decoder_reset is not None:
            self._on_decoder_reset(reason)

    def _require_context_match(self, packet: StandardContextPacket) -> None:
        if packet.sample_rate_hz != self.descriptor.sample_rate_hz:
            raise DifiIqError("DIFI context sample rate does not match the booked IQ seam")
        if packet.rf_frequency_hz != self.descriptor.center_frequency_hz:
            raise DifiIqError("DIFI context RF frequency does not match the booked IQ seam")
        if packet.bandwidth_hz != self.descriptor.bandwidth_hz:
            raise DifiIqError("DIFI context bandwidth does not match the booked IQ seam")
        if packet.reference_point is not _wire_reference(self.descriptor.reference_point):
            raise DifiIqError("DIFI context reference point does not match the booked IQ seam")
        if packet.timestamp.kind is not self.descriptor.timestamp_kind:
            raise DifiIqError("DIFI context timestamp epoch does not match the booked IQ seam")
        if self.descriptor.timestamp_mode is TimestampMode.HARDWARE_REQUIRED:
            required = 0xE00E0000
            if packet.state_event_indicator & required != required:
                raise DifiIqError("hardware-required DIFI context lacks asserted clock indicators")


class DifiUdpProducer:
    """Join one producer adapter to the bounded, allowlisted UDP transport.

    ``offer`` and ``poll`` are both nonblocking.  Scheduling/thread ownership
    remains with the flowgraph runtime so shutdown and health are supervised by
    the station rather than hidden in a daemon thread.
    """

    def __init__(
        self, session_id: str, profile: RuntimeProfile, descriptor: IqStreamDescriptor
    ) -> None:
        if profile.role != "producer":
            raise DifiIqError("UDP producer requires a producer profile")
        self.destination = UdpPeer(profile.peer_address, profile.peer_port)
        self.transport = BoundedUdpSender(
            UdpSenderConfig(
                session_id=session_id,
                bind=UdpBind(profile.local_address, profile.local_port),
                allowed_destinations=frozenset({self.destination}),
                path_mtu_bytes=profile.path_mtu,
                max_packet_bytes=profile.max_datagram_bytes,
                max_datagrams_per_second=profile.max_packet_rate,
                burst_datagrams=_transport_burst(profile),
            )
        )
        try:
            self.adapter = DifiEgressAdapter(
                profile,
                descriptor,
                lambda packet: self.transport.send_packet(packet, self.destination),
            )
        except BaseException:
            self.transport.close()
            raise

    def offer(
        self,
        samples: np.ndarray,
        *,
        timestamp: Timestamp,
        quality: TimeQualityEvidence | None = None,
        observed_posix_seconds: int | None = None,
    ) -> int:
        return self.adapter.offer(
            samples,
            timestamp=timestamp,
            quality=quality,
            observed_posix_seconds=observed_posix_seconds,
        )

    def poll(self, *, max_packets: int = 64, flush_partial: bool = False) -> int:
        return self.adapter.drain(max_packets=max_packets, flush_partial=flush_partial)

    def flush(self, *, max_packets: int = 64) -> int:
        """Submit a final partial packet during an explicit drain operation."""

        return self.poll(max_packets=max_packets, flush_partial=True)

    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> DifiUdpProducer:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()


class DifiUdpConsumer:
    """Join an exact peer/stream receiver to the context-gated IQ adapter."""

    def __init__(
        self,
        session_id: str,
        profile: RuntimeProfile,
        descriptor: IqStreamDescriptor,
        *,
        on_update: Callable[[StreamUpdate], None] | None = None,
        on_decoder_reset: Callable[[str], None] | None = None,
    ) -> None:
        if profile.role != "consumer":
            raise DifiIqError("UDP consumer requires a consumer profile")
        peer = UdpPeer(profile.peer_address, profile.peer_port)
        self.transport = BoundedUdpReceiver(
            UdpReceiverConfig(
                session_id=session_id,
                bind=UdpBind(profile.local_address, profile.local_port),
                allowed_peers=frozenset({peer}),
                allowed_stream_ids=frozenset({profile.stream_id}),
                max_packet_bytes=profile.max_datagram_bytes,
                max_datagrams_per_poll=min(256, profile.queue_packets),
                max_datagrams_per_second=profile.max_packet_rate,
                burst_datagrams=_transport_burst(profile),
            )
        )
        try:
            self.adapter = DifiIngressAdapter(
                session_id,
                profile,
                descriptor,
                on_update=on_update,
                on_decoder_reset=on_decoder_reset,
            )
        except BaseException:
            self.transport.close()
            raise

    def poll(self) -> int:
        accepted = self.transport.poll()
        for packet in accepted:
            self.adapter.ingest(packet)
        return len(accepted)

    def drain(self, *, max_packets: int | None = None) -> tuple[IngressChunk, ...]:
        return self.adapter.drain(max_packets=max_packets)

    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> DifiUdpConsumer:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()


def _parse_profile(raw: object) -> RuntimeProfile:
    if not isinstance(raw, dict) or set(raw) != _PROFILE_KEYS:
        raise DifiIqError("DIFI profile has unknown or missing fields")
    content = dict(raw)
    profile_hash = content.pop("profile_hash")
    canonical = json.dumps(content, separators=(",", ":"), sort_keys=True).encode("utf-8")
    expected_hash = hashlib.sha256(canonical).hexdigest()
    if not isinstance(profile_hash, str) or profile_hash != expected_hash:
        raise DifiIqError("DIFI profile hash does not match its content")
    if content["wire_profile"] != "difi-v1.2.1-standard-flow-cs16-v1":
        raise DifiIqError("unsupported DIFI wire profile")
    if content["sample_format"] != "cs16":
        raise DifiIqError("unsupported DIFI sample format")
    for name in ("information_class_code", "packet_class_code"):
        value = content[name]
        if not isinstance(value, int) or isinstance(value, bool) or value != 0:
            raise DifiIqError("unsupported DIFI data class")
    role = content["role"]
    if role not in {"producer", "consumer"}:
        raise DifiIqError("invalid DIFI profile role")
    stream_ids = content["stream_ids"]
    if not isinstance(stream_ids, list) or len(stream_ids) != 1:
        raise DifiIqError("one GNU Radio IQ port requires exactly one DIFI Stream ID")
    stream_id = _bounded_int(stream_ids[0], 1, (1 << 32) - 1, "stream_id")
    local_address = _unicast_ipv4(content["local_address"], "local_address")
    peer_address = _unicast_ipv4(content["peer_address"], "peer_address")
    local_port = _bounded_int(content["local_port"], 1, 65535, "local_port")
    peer_port = _bounded_int(content["peer_port"], 1, 65535, "peer_port")
    if (local_address, local_port) == (peer_address, peer_port):
        raise DifiIqError("local and peer DIFI endpoints must differ")
    path_mtu = _bounded_int(content["path_mtu"], 576, 9216, "path_mtu")
    max_datagram = _bounded_int(content["max_datagram_bytes"], 108, 65504, "max_datagram")
    if max_datagram % 4 or max_datagram > path_mtu - 28:
        raise DifiIqError("max_datagram_bytes violates word or path-MTU bounds")
    queue_packets = _bounded_int(content["queue_packets"], 1, 65536, "queue_packets")
    reorder_packets = _bounded_int(content["reorder_packets"], 0, 7, "reorder_packets")
    if reorder_packets >= queue_packets:
        raise DifiIqError("reorder_packets must be below queue_packets")
    transport = content["transport"]
    isolated = content["isolated_network"]
    credential = content["credential_ref"]
    if not isinstance(isolated, bool):
        raise DifiIqError("isolated_network must be boolean")
    if transport == "udp_ipv4_lab":
        if isolated is not True or credential is not None:
            raise DifiIqError("raw UDP requires an isolated network and no credential claim")
    elif transport == "authenticated_tunnel":
        if (
            isolated is not False
            or not isinstance(credential, str)
            or _CREDENTIAL.fullmatch(credential) is None
        ):
            raise DifiIqError("authenticated tunnel requires a credential reference")
    else:
        raise DifiIqError("unsupported DIFI transport")
    allowlist = content["source_allowlist"]
    if not isinstance(allowlist, list) or len(allowlist) > 64:
        raise DifiIqError("source_allowlist must be a bounded list")
    try:
        networks = [str(ipaddress.IPv4Network(item, strict=True)) for item in allowlist]
    except (ipaddress.AddressValueError, TypeError, ValueError) as exc:
        raise DifiIqError("source_allowlist requires canonical IPv4 networks") from exc
    if networks != allowlist or len(set(networks)) != len(networks):
        raise DifiIqError("source_allowlist entries must be unique and canonical")
    if role == "consumer":
        if not allowlist or not any(
            ipaddress.IPv4Address(peer_address) in ipaddress.IPv4Network(item)
            for item in networks
        ):
            raise DifiIqError("consumer peer is outside its source allowlist")
    elif allowlist:
        raise DifiIqError("producer profiles cannot define a source allowlist")
    profile_id = _bounded_text(content["id"], 1, 64, "id")
    if _SAFE_ID.fullmatch(profile_id) is None:
        raise DifiIqError("DIFI profile id is not canonical")
    interface = _bounded_text(content["interface"], 1, 64, "interface")
    if _SAFE_INTERFACE.fullmatch(interface) is None:
        raise DifiIqError("DIFI interface is not canonical")
    sample_rate = _bounded_int(content["sample_rate_hz"], 1, 250_000_000, "sample_rate_hz")
    context_interval = _bounded_int(
        content["context_interval_packets"], 1, 1_000_000, "context_interval_packets"
    )
    max_packet_rate = _bounded_int(
        content["max_packet_rate"], 1, 1_000_000, "max_packet_rate"
    )
    samples_per_packet = (max_datagram - 28) // 4
    required_data_rate = (sample_rate + samples_per_packet - 1) // samples_per_packet
    required_context_rate = (
        required_data_rate + context_interval - 1
    ) // context_interval
    if required_data_rate + required_context_rate > max_packet_rate:
        raise DifiIqError("max_packet_rate cannot carry the configured IQ and context cadence")
    try:
        timestamp_mode = TimestampMode(content["timestamp_mode"])
        timestamp_kind = TimestampType({"utc": 1, "gps": 2, "posix": 3}[content["timestamp_epoch"]])
        doppler_owner = DopplerOwner(content["doppler_owner"])
        reference_point = IqReferencePoint(content["reference_point"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DifiIqError("invalid timestamp, Doppler, or reference-point profile") from exc
    if (
        reference_point is IqReferencePoint.POST_DOPPLER
        and doppler_owner is not DopplerOwner.PRODUCER
    ):
        raise DifiIqError("post_doppler requires producer Doppler ownership")
    if (
        doppler_owner is DopplerOwner.PRODUCER
        and reference_point is not IqReferencePoint.POST_DOPPLER
    ):
        raise DifiIqError("producer Doppler ownership requires post_doppler")
    return RuntimeProfile(
        id=profile_id,
        role=role,
        local_address=local_address,
        local_port=local_port,
        peer_address=peer_address,
        peer_port=peer_port,
        stream_id=stream_id,
        sample_rate_hz=sample_rate,
        path_mtu=path_mtu,
        max_datagram_bytes=max_datagram,
        context_interval_packets=context_interval,
        timestamp_mode=timestamp_mode,
        timestamp_kind=timestamp_kind,
        doppler_owner=doppler_owner,
        reference_point=reference_point,
        queue_packets=queue_packets,
        reorder_packets=reorder_packets,
        max_packet_rate=max_packet_rate,
        profile_hash=profile_hash,
    )


def _wire_reference(reference: IqReferencePoint) -> ReferencePoint:
    return ReferencePoint.RF if reference is IqReferencePoint.RAW_ADC else ReferencePoint.IF


def _transport_burst(profile: RuntimeProfile) -> int:
    context_packets = (
        profile.queue_packets + profile.context_interval_packets - 1
    ) // profile.context_interval_packets
    # One extra context covers an initial or sparse-stream refresh.
    return min(profile.max_packet_rate, profile.queue_packets + context_packets + 1)


def _timestamp_plus_samples(timestamp: Timestamp, samples: int, rate: int) -> Timestamp:
    total = _timestamp_ps(timestamp)
    total += (samples * 1_000_000_000_000) // rate
    return Timestamp(timestamp.kind, total // 1_000_000_000_000, total % 1_000_000_000_000)


def _timestamp_ps(timestamp: Timestamp) -> int:
    return timestamp.integer_seconds * 1_000_000_000_000 + timestamp.fractional_picoseconds


def _bounded_int(value: Any, low: int, high: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise DifiIqError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _bounded_text(value: Any, low: int, high: int, name: str) -> str:
    if not isinstance(value, str) or not low <= len(value) <= high:
        raise DifiIqError(f"{name} must be a bounded string")
    return value


def _unicast_ipv4(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise DifiIqError(f"{name} must be an IPv4 literal")
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError as exc:
        raise DifiIqError(f"{name} must be an IPv4 literal") from exc
    if address.is_unspecified or address.is_multicast or int(address) == 0xFFFFFFFF:
        raise DifiIqError(f"{name} must be a specific unicast IPv4 address")
    return str(address)


__all__ = [
    "DifiEgressAdapter",
    "DifiIngressAdapter",
    "DifiIqError",
    "DifiUdpConsumer",
    "DifiUdpProducer",
    "DopplerOwner",
    "EgressStats",
    "IngressChunk",
    "IngressStats",
    "IqReferencePoint",
    "IqStreamDescriptor",
    "RuntimePlan",
    "RuntimeProfile",
    "TimestampMode",
    "cf32_to_cs16",
    "cs16_to_cf32",
    "descriptor_for",
    "parse_runtime_plan",
    "require_descriptor_match",
]

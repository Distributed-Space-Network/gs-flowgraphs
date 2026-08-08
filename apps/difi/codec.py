"""Strict, allocation-bounded DIFI v1.2.1 baseline packet codec.

The initial station profile is deliberately small: Standard Flow Signal Data
(information/packet class 0x0000/0x0000), Standard Flow Signal Context
(0x0000/0x0001), and Version Flow Signal Context (0x0001/0x0004).  It uses
real-time picosecond timestamps and link-efficient complex Cartesian signed
fixed-point IQ.  Unsupported DIFI classes fail closed.

This module only transforms datagrams and IQ arrays.  It has no socket, SDR,
radio-safety, rotor, or AksIM dependency.
"""

from __future__ import annotations

import math
import struct
from calendar import isleap
from dataclasses import dataclass
from enum import IntEnum
from typing import TypeAlias

import numpy as np

DIFI_OUI = 0x6A621E
# 1500-byte Ethernet MTU minus IPv4 (20) and UDP (8) headers.  The transport
# may configure a larger word-aligned ceiling only after its path MTU is proven.
DEFAULT_MAX_PACKET_BYTES = 1_472
_UDP_WORD_ALIGNED_MAX = 65_504
_DATA_HEADER_BYTES = 28
_CONTEXT_BYTES = 108
_VERSION_BYTES = 44
_PICOSECONDS_PER_SECOND = 1_000_000_000_000


class DifiCodecError(ValueError):
    """A packet or requested encoding violates the selected DIFI profile."""


class TimestampType(IntEnum):
    UTC = 1
    GPS = 2
    POSIX = 3


class ReferencePoint(IntEnum):
    AIR = 15
    ANTENNA = 25
    RF = 75
    IF = 100


@dataclass(frozen=True, slots=True)
class Timestamp:
    kind: TimestampType
    integer_seconds: int
    fractional_picoseconds: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, TimestampType):
            raise DifiCodecError("timestamp kind must be a TimestampType")
        _require_uint(self.integer_seconds, 32, "integer_seconds")
        _require_uint(self.fractional_picoseconds, 64, "fractional_picoseconds")
        if self.fractional_picoseconds >= _PICOSECONDS_PER_SECOND:
            raise DifiCodecError("fractional_picoseconds must be below one second")


@dataclass(frozen=True, slots=True)
class DataPacket:
    stream_id: int
    sequence: int
    timestamp: Timestamp
    payload: bytes

    def __post_init__(self) -> None:
        _require_uint(self.stream_id, 32, "stream_id")
        _require_uint(self.sequence, 4, "sequence")
        if not isinstance(self.timestamp, Timestamp):
            raise DifiCodecError("timestamp must be a Timestamp")
        if not isinstance(self.payload, bytes):
            raise DifiCodecError("payload must be immutable bytes")
        if not self.payload:
            raise DifiCodecError("data payload must not be empty")
        if len(self.payload) % 4:
            raise DifiCodecError("CS16 IQ payload must contain complete 32-bit complex samples")


@dataclass(frozen=True, slots=True)
class StandardContextPacket:
    stream_id: int
    sequence: int
    timestamp: Timestamp
    context_changed: bool
    reference_point: ReferencePoint
    bandwidth_hz: float
    if_frequency_hz: float
    rf_frequency_hz: float
    if_band_offset_hz: float
    reference_level_dbm: float
    scaling_level_db: float
    gain_stage_1_db: float
    gain_stage_2_db: float
    sample_rate_hz: float
    timestamp_adjustment_fs: int = 0
    timestamp_calibration_time: int = 0
    state_event_indicator: int = 0
    bit_depth: int = 16
    fraction_bits: int = 0

    def __post_init__(self) -> None:
        _require_uint(self.stream_id, 32, "stream_id")
        _require_uint(self.sequence, 4, "sequence")
        if not isinstance(self.timestamp, Timestamp):
            raise DifiCodecError("timestamp must be a Timestamp")
        if not isinstance(self.context_changed, bool):
            raise DifiCodecError("context_changed must be boolean")
        if not isinstance(self.reference_point, ReferencePoint):
            raise DifiCodecError("reference_point must be a ReferencePoint")
        for name in ("bandwidth_hz", "if_frequency_hz", "rf_frequency_hz"):
            value = getattr(self, name)
            _require_finite(value, name)
            if not 0 <= value <= 100e9:
                raise DifiCodecError(f"{name} must be between 0 and 100 GHz")
        _require_finite(self.if_band_offset_hz, "if_band_offset_hz")
        _require_fixed(self.if_band_offset_hz, 64, True, 20, "if_band_offset_hz")
        for name in (
            "reference_level_dbm",
            "scaling_level_db",
            "gain_stage_1_db",
            "gain_stage_2_db",
        ):
            value = getattr(self, name)
            _require_finite(value, name)
            _require_fixed(value, 16, True, 7, name)
        _require_finite(self.sample_rate_hz, "sample_rate_hz")
        if self.sample_rate_hz <= 0:
            raise DifiCodecError("sample_rate_hz must be positive")
        if self.bandwidth_hz > self.sample_rate_hz:
            raise DifiCodecError("bandwidth_hz must not exceed sample_rate_hz")
        _require_fixed(self.bandwidth_hz, 64, False, 20, "bandwidth_hz")
        _require_fixed(self.if_frequency_hz, 64, True, 20, "if_frequency_hz")
        _require_fixed(self.rf_frequency_hz, 64, True, 20, "rf_frequency_hz")
        _require_fixed(self.sample_rate_hz, 64, False, 20, "sample_rate_hz")
        _require_int_range(
            self.timestamp_adjustment_fs, -(1 << 63), (1 << 63) - 1, "timestamp_adjustment_fs"
        )
        _require_uint(self.timestamp_calibration_time, 32, "timestamp_calibration_time")
        _require_uint(self.state_event_indicator, 32, "state_event_indicator")
        if self.state_event_indicator & 0x00F00F00:
            raise DifiCodecError("state_event_indicator reserved nibbles must be zero")
        if self.bit_depth != 16:
            raise DifiCodecError("initial station DIFI profile requires 16-bit IQ components")
        if self.fraction_bits != 0:
            raise DifiCodecError("initial station DIFI profile requires fraction_bits=0")


@dataclass(frozen=True, slots=True)
class VersionContextPacket:
    stream_id: int
    sequence: int
    timestamp: Timestamp
    context_changed: bool
    year: int
    day_of_year: int
    revision: int

    def __post_init__(self) -> None:
        _require_uint(self.stream_id, 32, "stream_id")
        _require_uint(self.sequence, 4, "sequence")
        if not isinstance(self.timestamp, Timestamp):
            raise DifiCodecError("timestamp must be a Timestamp")
        if not isinstance(self.context_changed, bool):
            raise DifiCodecError("context_changed must be boolean")
        _require_int_range(self.year, 2000, 2127, "year")
        _require_int_range(self.day_of_year, 1, 366, "day_of_year")
        if self.day_of_year == 366 and not isleap(self.year):
            raise DifiCodecError("day_of_year 366 requires a leap year")
        _require_uint(self.revision, 6, "revision")


Packet: TypeAlias = DataPacket | StandardContextPacket | VersionContextPacket


def next_sequence(sequence: int) -> int:
    """Advance the DIFI four-bit sequence number with normative rollover."""

    _require_uint(sequence, 4, "sequence")
    return (sequence + 1) & 0xF


def encode_packet(packet: Packet, *, max_packet_bytes: int = DEFAULT_MAX_PACKET_BYTES) -> bytes:
    """Encode one selected-profile packet, enforcing a configured datagram ceiling."""

    limit = _validate_limit(max_packet_bytes)
    if isinstance(packet, DataPacket):
        size = _DATA_HEADER_BYTES + len(packet.payload)
        _require_size(size, limit)
        header = _encode_header(1, 0, packet.sequence, size // 4, packet.timestamp)
        return b"".join(
            (
                struct.pack(
                    ">IIIIIQ",
                    header,
                    packet.stream_id,
                    DIFI_OUI,
                    0,
                    packet.timestamp.integer_seconds,
                    packet.timestamp.fractional_picoseconds,
                ),
                packet.payload,
            )
        )
    if isinstance(packet, StandardContextPacket):
        _require_size(_CONTEXT_BYTES, limit)
        return _encode_context(packet)
    if isinstance(packet, VersionContextPacket):
        _require_size(_VERSION_BYTES, limit)
        return _encode_version(packet)
    raise TypeError(f"unsupported packet object: {type(packet).__name__}")


def decode_packet(datagram: bytes, *, max_packet_bytes: int = DEFAULT_MAX_PACKET_BYTES) -> Packet:
    """Decode one complete UDP payload and reject unsupported or ambiguous classes."""

    limit = _validate_limit(max_packet_bytes)
    if not isinstance(datagram, bytes):
        raise DifiCodecError("datagram must be immutable bytes")
    _require_size(len(datagram), limit)
    if len(datagram) < _DATA_HEADER_BYTES:
        raise DifiCodecError("datagram is shorter than the minimum DIFI header")
    if len(datagram) % 4:
        raise DifiCodecError("datagram length must be a whole number of 32-bit words")

    header, stream_id, cid, class_codes, integer_seconds, fractional = struct.unpack_from(
        ">IIIIIQ", datagram
    )
    packet_type, class_id, reserved, tsm, tsi, tsf, sequence, size_words = _decode_header(header)
    if class_id != 1 or reserved != 0:
        raise DifiCodecError("class ID must be one and reserved header bits must be zero")
    if size_words != len(datagram) // 4:
        raise DifiCodecError("declared packet size does not match the complete datagram")
    if cid != DIFI_OUI:
        raise DifiCodecError("DIFI OUI/class identifier is invalid")
    info_class = class_codes >> 16
    packet_class = class_codes & 0xFFFF
    timestamp = _decode_timestamp(tsi, tsf, integer_seconds, fractional)

    if packet_type == 1:
        if tsm != 0 or info_class != 0 or packet_class != 0:
            raise DifiCodecError("unsupported Standard Flow Signal Data header/class")
        payload = datagram[_DATA_HEADER_BYTES:]
        return DataPacket(stream_id, sequence, timestamp, payload)
    if packet_type == 4 and info_class == 0 and packet_class == 1:
        if tsm != 1 or len(datagram) != _CONTEXT_BYTES:
            raise DifiCodecError("invalid Standard Flow Signal Context header/size")
        return _decode_context(datagram, stream_id, sequence, timestamp)
    if packet_type == 4 and info_class == 1 and packet_class == 4:
        if tsm != 1 or len(datagram) != _VERSION_BYTES:
            raise DifiCodecError("invalid Version Flow Signal Context header/size")
        return _decode_version(datagram, stream_id, sequence, timestamp)
    raise DifiCodecError(
        f"unsupported DIFI packet/class 0x{packet_type:x}/0x{info_class:04x}/0x{packet_class:04x}"
    )


def pack_cs16_iq(i_samples: np.ndarray, q_samples: np.ndarray) -> bytes:
    """Pack equal-length signed integer I/Q arrays as network-order CS16 samples."""

    i = np.asarray(i_samples)
    q = np.asarray(q_samples)
    if i.ndim != 1 or q.ndim != 1 or i.shape != q.shape:
        raise DifiCodecError("I and Q must be equal-length one-dimensional arrays")
    if i.size == 0:
        raise DifiCodecError("IQ arrays must not be empty")
    if not np.issubdtype(i.dtype, np.integer) or not np.issubdtype(q.dtype, np.integer):
        raise DifiCodecError("CS16 input arrays must contain integers")
    if np.any(i < -32768) or np.any(i > 32767) or np.any(q < -32768) or np.any(q > 32767):
        raise DifiCodecError("CS16 component is outside the signed 16-bit range")
    interleaved = np.empty(i.size * 2, dtype=">i2")
    interleaved[0::2] = i
    interleaved[1::2] = q
    return interleaved.tobytes()


def unpack_cs16_iq(payload: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Unpack network-order CS16 into independent native-endian int16 I and Q arrays."""

    if not isinstance(payload, bytes) or not payload or len(payload) % 4:
        raise DifiCodecError("CS16 payload must be non-empty immutable whole complex samples")
    words = np.frombuffer(payload, dtype=">i2")
    return words[0::2].astype(np.int16), words[1::2].astype(np.int16)


def _encode_context(packet: StandardContextPacket) -> bytes:
    header = _encode_header(4, 1, packet.sequence, 27, packet.timestamp)
    prefix = struct.pack(
        ">IIIIIQII",
        header,
        packet.stream_id,
        DIFI_OUI,
        1,
        packet.timestamp.integer_seconds,
        packet.timestamp.fractional_picoseconds,
        0xFBB98000 if packet.context_changed else 0x7BB98000,
        int(packet.reference_point),
    )
    data_format = (
        (1 << 63)
        | (1 << 61)
        | (packet.fraction_bits << 44)
        | ((packet.bit_depth - 1) << 38)
        | ((packet.bit_depth - 1) << 32)
    )
    fields = struct.pack(
        ">QqqqhhhhQqIIQ",
        _encode_fixed(packet.bandwidth_hz, 20),
        _encode_fixed(packet.if_frequency_hz, 20),
        _encode_fixed(packet.rf_frequency_hz, 20),
        _encode_fixed(packet.if_band_offset_hz, 20),
        _encode_fixed(packet.reference_level_dbm, 7),
        _encode_fixed(packet.scaling_level_db, 7),
        _encode_fixed(packet.gain_stage_1_db, 7),
        _encode_fixed(packet.gain_stage_2_db, 7),
        _encode_fixed(packet.sample_rate_hz, 20),
        packet.timestamp_adjustment_fs,
        packet.timestamp_calibration_time,
        packet.state_event_indicator,
        data_format,
    )
    return prefix + fields


def _decode_context(
    datagram: bytes, stream_id: int, sequence: int, timestamp: Timestamp
) -> StandardContextPacket:
    cif, reference = struct.unpack_from(">II", datagram, 28)
    if cif not in (0xFBB98000, 0x7BB98000):
        raise DifiCodecError("unsupported Context Indicator Field")
    try:
        reference_point = ReferencePoint(reference)
    except ValueError as exc:
        raise DifiCodecError("unsupported DIFI reference point") from exc
    values = struct.unpack_from(">QqqqhhhhQqIIQ", datagram, 36)
    data_format = values[12]
    if data_format >> 63 != 1 or (data_format >> 61) & 0x3 != 1:
        raise DifiCodecError("context is not link-efficient complex Cartesian IQ")
    if (data_format >> 56) & 0x1F or (data_format >> 55) & 1:
        raise DifiCodecError("context is not non-repeating signed fixed-point IQ")
    if (data_format >> 48) & 0x7F:
        raise DifiCodecError("event/channel tags are unsupported")
    fraction_bits = (data_format >> 44) & 0xF
    packing_size = ((data_format >> 38) & 0x3F) + 1
    item_size = ((data_format >> 32) & 0x3F) + 1
    if packing_size != item_size:
        raise DifiCodecError("packed and data item sizes must match in the initial profile")
    if data_format & 0xFFFFFFFF:
        raise DifiCodecError("repeat count and vector size must be zero")
    return StandardContextPacket(
        stream_id=stream_id,
        sequence=sequence,
        timestamp=timestamp,
        context_changed=cif == 0xFBB98000,
        reference_point=reference_point,
        bandwidth_hz=_decode_fixed(values[0], 20),
        if_frequency_hz=_decode_fixed(values[1], 20),
        rf_frequency_hz=_decode_fixed(values[2], 20),
        if_band_offset_hz=_decode_fixed(values[3], 20),
        reference_level_dbm=_decode_fixed(values[4], 7),
        scaling_level_db=_decode_fixed(values[5], 7),
        gain_stage_1_db=_decode_fixed(values[6], 7),
        gain_stage_2_db=_decode_fixed(values[7], 7),
        sample_rate_hz=_decode_fixed(values[8], 20),
        timestamp_adjustment_fs=values[9],
        timestamp_calibration_time=values[10],
        state_event_indicator=values[11],
        bit_depth=item_size,
        fraction_bits=fraction_bits,
    )


def _encode_version(packet: VersionContextPacket) -> bytes:
    header = _encode_header(4, 1, packet.sequence, 11, packet.timestamp)
    version_info = (
        ((packet.year - 2000) << 25) | (packet.day_of_year << 16) | (packet.revision << 10)
    )
    return struct.pack(
        ">IIIIIQIIII",
        header,
        packet.stream_id,
        DIFI_OUI,
        0x00010004,
        packet.timestamp.integer_seconds,
        packet.timestamp.fractional_picoseconds,
        0x80000002 if packet.context_changed else 0x00000002,
        0x0000000C,
        0x00000004,
        version_info,
    )


def _decode_version(
    datagram: bytes, stream_id: int, sequence: int, timestamp: Timestamp
) -> VersionContextPacket:
    cif0, cif1, v49_version, version_info = struct.unpack_from(">IIII", datagram, 28)
    if cif0 not in (0x80000002, 0x00000002):
        raise DifiCodecError("unsupported version Context Indicator Field")
    if cif1 != 0x0000000C or v49_version != 0x00000004:
        raise DifiCodecError("version context does not identify the selected VITA 49.2 layout")
    if version_info & 0x3FF:
        raise DifiCodecError("version type and ICD version must be zero for DIFI v1.x")
    return VersionContextPacket(
        stream_id=stream_id,
        sequence=sequence,
        timestamp=timestamp,
        context_changed=cif0 == 0x80000002,
        year=2000 + ((version_info >> 25) & 0x7F),
        day_of_year=(version_info >> 16) & 0x1FF,
        revision=(version_info >> 10) & 0x3F,
    )


def _encode_header(
    packet_type: int, tsm: int, sequence: int, size_words: int, timestamp: Timestamp
) -> int:
    return (
        (packet_type << 28)
        | (1 << 27)
        | (tsm << 24)
        | (int(timestamp.kind) << 22)
        | (2 << 20)
        | (sequence << 16)
        | size_words
    )


def _decode_header(header: int) -> tuple[int, int, int, int, int, int, int, int]:
    return (
        (header >> 28) & 0xF,
        (header >> 27) & 1,
        (header >> 25) & 0x3,
        (header >> 24) & 1,
        (header >> 22) & 0x3,
        (header >> 20) & 0x3,
        (header >> 16) & 0xF,
        header & 0xFFFF,
    )


def _decode_timestamp(tsi: int, tsf: int, integer_seconds: int, fractional: int) -> Timestamp:
    if tsf != 2:
        raise DifiCodecError("initial DIFI profile requires real-time picosecond timestamps")
    try:
        kind = TimestampType(tsi)
    except ValueError as exc:
        raise DifiCodecError("TSI must identify UTC, GPS, or POSIX time") from exc
    return Timestamp(kind, integer_seconds, fractional)


def _validate_limit(value: int) -> int:
    _require_int_range(value, _DATA_HEADER_BYTES, _UDP_WORD_ALIGNED_MAX, "max_packet_bytes")
    if value % 4:
        raise DifiCodecError("max_packet_bytes must be word aligned")
    return value


def _require_size(size: int, limit: int) -> None:
    if size > limit:
        raise DifiCodecError(f"DIFI datagram is {size} bytes, above configured limit {limit}")


def _require_uint(value: int, bits: int, name: str) -> None:
    _require_int_range(value, 0, (1 << bits) - 1, name)


def _require_int_range(value: int, low: int, high: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise DifiCodecError(f"{name} must be an integer in [{low}, {high}]")


def _require_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise DifiCodecError(f"{name} must be a finite number")


def _require_fixed(value: float, bits: int, signed: bool, fraction: int, name: str) -> None:
    encoded = int(value * (1 << fraction))
    low = -(1 << (bits - 1)) if signed else 0
    high = (1 << (bits - (1 if signed else 0))) - 1
    if not low <= encoded <= high:
        raise DifiCodecError(f"{name} is outside its DIFI fixed-point field")


def _encode_fixed(value: float, fraction: int) -> int:
    return int(value * (1 << fraction))


def _decode_fixed(value: int, fraction: int) -> float:
    return value / float(1 << fraction)

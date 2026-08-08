"""Wire-level tests for the independent DIFI packet codec."""

from __future__ import annotations

import contextlib
import random
import struct

import numpy as np
import pytest

from difi.codec import (
    DataPacket,
    DifiCodecError,
    ReferencePoint,
    StandardContextPacket,
    Timestamp,
    TimestampType,
    VersionContextPacket,
    decode_packet,
    encode_packet,
    next_sequence,
    pack_cs16_iq,
    unpack_cs16_iq,
)


def _timestamp() -> Timestamp:
    return Timestamp(TimestampType.POSIX, 42, 123_456_789)


def _context(**overrides: object) -> StandardContextPacket:
    values: dict[str, object] = {
        "stream_id": 0x01020304,
        "sequence": 3,
        "timestamp": _timestamp(),
        "context_changed": True,
        "reference_point": ReferencePoint.IF,
        "bandwidth_hz": 200_000.0,
        "if_frequency_hz": 0.0,
        "rf_frequency_hz": 401_500_000.0,
        "if_band_offset_hz": 0.0,
        "reference_level_dbm": -20.0,
        "scaling_level_db": 0.0,
        "gain_stage_1_db": 0.0,
        "gain_stage_2_db": 12.5,
        "sample_rate_hz": 1_000_000.0,
        "state_event_indicator": 0xA0004000,
    }
    values.update(overrides)
    return StandardContextPacket(**values)


def test_standard_data_packet_matches_independent_literal_vector() -> None:
    # DIFI Certification v1.2.1 Standard Flow Data layout, with one CS16 IQ sample.
    expected = bytes.fromhex(
        "18ea0008"  # type=1, class-id, POSIX, picoseconds, seq=A, 8 words
        "01020304"  # stream id
        "006a621e"  # DIFI OUI
        "00000000"  # information class 0, packet class 0
        "0000002a"  # integer timestamp
        "00000000075bcd15"  # fractional picoseconds
        "7fff8000"  # I=32767, Q=-32768
    )
    packet = DataPacket(
        stream_id=0x01020304,
        sequence=10,
        timestamp=_timestamp(),
        payload=bytes.fromhex("7fff8000"),
    )
    assert encode_packet(packet) == expected
    assert decode_packet(expected) == packet


def test_cs16_network_order_round_trip_preserves_integer_extremes() -> None:
    i = np.array([-32768, -1, 0, 32767], dtype=np.int32)
    q = np.array([32767, 0, -1, -32768], dtype=np.int64)
    payload = pack_cs16_iq(i, q)
    assert payload == bytes.fromhex("80007fffffff00000000ffff7fff8000")
    actual_i, actual_q = unpack_cs16_iq(payload)
    np.testing.assert_array_equal(actual_i, i.astype(np.int16))
    np.testing.assert_array_equal(actual_q, q.astype(np.int16))


def test_context_packet_is_exactly_27_words_and_round_trips() -> None:
    packet = _context()
    encoded = encode_packet(packet)
    assert len(encoded) == 27 * 4
    first_word, stream_id, oui, class_codes = struct.unpack_from(">IIII", encoded)
    assert first_word == 0x49E3001B
    assert stream_id == 0x01020304
    assert oui == 0x006A621E
    assert class_codes == 0x00000001
    assert decode_packet(encoded) == packet


def test_version_context_uses_v121_context_packet_type_and_round_trips() -> None:
    packet = VersionContextPacket(
        stream_id=7,
        sequence=15,
        timestamp=_timestamp(),
        context_changed=False,
        year=2026,
        day_of_year=220,
        revision=5,
    )
    encoded = encode_packet(packet)
    assert len(encoded) == 11 * 4
    assert struct.unpack_from(">I", encoded)[0] == 0x49EF000B
    assert struct.unpack_from(">I", encoded, 12)[0] == 0x00010004
    assert decode_packet(encoded) == packet


@pytest.mark.parametrize("sequence", [0, 1, 14])
def test_sequence_advances(sequence: int) -> None:
    assert next_sequence(sequence) == sequence + 1


def test_sequence_rolls_over_from_15_to_zero() -> None:
    assert [next_sequence(value) for value in (14, 15, 0, 1)] == [15, 0, 1, 2]


@pytest.mark.parametrize(
    ("offset", "replacement", "message"),
    [
        (0, bytes.fromhex("08ea0008"), "unsupported"),
        (0, bytes.fromhex("10ea0008"), "class ID"),
        (0, bytes.fromhex("18fa0008"), "picosecond"),
        (8, bytes.fromhex("00000000"), "OUI"),
        (12, bytes.fromhex("00010000"), "unsupported"),
    ],
)
def test_malformed_or_unsupported_data_headers_fail_closed(
    offset: int, replacement: bytes, message: str
) -> None:
    valid = bytearray(encode_packet(DataPacket(1, 10, _timestamp(), bytes.fromhex("00010002"))))
    valid[offset : offset + len(replacement)] = replacement
    with pytest.raises(DifiCodecError, match=message):
        decode_packet(bytes(valid))


def test_declared_size_mismatch_and_trailing_bytes_are_rejected() -> None:
    valid = encode_packet(DataPacket(1, 0, _timestamp(), bytes.fromhex("00010002")))
    with pytest.raises(DifiCodecError, match="declared packet size"):
        decode_packet(valid + bytes(4))
    with pytest.raises(DifiCodecError, match="whole number"):
        decode_packet(valid + b"x")


def test_configured_bound_is_applied_before_payload_decode() -> None:
    packet = DataPacket(1, 0, _timestamp(), bytes(100))
    with pytest.raises(DifiCodecError, match="above configured limit"):
        encode_packet(packet, max_packet_bytes=64)
    encoded = encode_packet(packet)
    with pytest.raises(DifiCodecError, match="above configured limit"):
        decode_packet(encoded, max_packet_bytes=64)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("sample_rate_hz", 0.0, "positive"),
        ("sample_rate_hz", float("nan"), "finite"),
        ("bandwidth_hz", 1_000_001.0, "must not exceed"),
        ("rf_frequency_hz", 100_000_000_001.0, "100 GHz"),
        ("reference_level_dbm", 256.0, "fixed-point"),
        ("state_event_indicator", 0x00100000, "reserved"),
        ("bit_depth", 8, "requires 16-bit"),
        ("fraction_bits", 15, "fraction_bits=0"),
    ],
)
def test_context_rejects_invalid_or_unrepresentable_values(
    field: str, value: object, message: str
) -> None:
    with pytest.raises(DifiCodecError, match=message):
        _context(**{field: value})


def test_context_rejects_nonzero_reserved_state_bits_on_decode() -> None:
    encoded = bytearray(encode_packet(_context()))
    struct.pack_into(">I", encoded, 96, 0x00100000)
    with pytest.raises(DifiCodecError, match="reserved"):
        decode_packet(bytes(encoded))


def test_version_rejects_legacy_type_five_and_nonzero_icd_bits() -> None:
    encoded = bytearray(encode_packet(VersionContextPacket(1, 0, _timestamp(), True, 2026, 220, 1)))
    header = struct.unpack_from(">I", encoded)[0]
    struct.pack_into(">I", encoded, 0, header | (1 << 28))
    with pytest.raises(DifiCodecError, match="unsupported"):
        decode_packet(bytes(encoded))

    encoded = bytearray(encode_packet(VersionContextPacket(1, 0, _timestamp(), True, 2026, 220, 1)))
    encoded[-1] = 1
    with pytest.raises(DifiCodecError, match="ICD"):
        decode_packet(bytes(encoded))


def test_version_rejects_day_366_in_non_leap_year() -> None:
    with pytest.raises(DifiCodecError, match="leap year"):
        VersionContextPacket(1, 0, _timestamp(), True, 2025, 366, 1)


@pytest.mark.parametrize(
    "payload",
    [b"", b"\x00", bytes(3), np.array([1 + 2j], dtype=np.complex64)],
)
def test_cs16_unpack_rejects_ambiguous_input(payload: object) -> None:
    with pytest.raises(DifiCodecError):
        unpack_cs16_iq(payload)  # type: ignore[arg-type]


def test_cs16_pack_rejects_float_shape_and_range_errors() -> None:
    with pytest.raises(DifiCodecError, match="integers"):
        pack_cs16_iq(np.array([0.5]), np.array([0.5]))
    with pytest.raises(DifiCodecError, match="equal-length"):
        pack_cs16_iq(np.array([1, 2]), np.array([1]))
    with pytest.raises(DifiCodecError, match="outside"):
        pack_cs16_iq(np.array([32768]), np.array([0]))


@pytest.mark.parametrize(
    "timestamp",
    [
        Timestamp(TimestampType.UTC, 0, 0),
        Timestamp(TimestampType.GPS, (1 << 32) - 1, 999_999_999_999),
    ],
)
def test_all_selected_timestamp_types_and_boundaries_round_trip(timestamp: Timestamp) -> None:
    packet = DataPacket(0, 0, timestamp, bytes(4))
    assert decode_packet(encode_packet(packet)) == packet


def test_timestamp_rejects_boolean_overflow_and_one_second_fraction() -> None:
    with pytest.raises(DifiCodecError):
        Timestamp(TimestampType.POSIX, True, 0)
    with pytest.raises(DifiCodecError):
        Timestamp(TimestampType.POSIX, 1 << 32, 0)
    with pytest.raises(DifiCodecError, match="below one second"):
        Timestamp(TimestampType.POSIX, 0, 1_000_000_000_000)


def test_deterministic_malformed_datagram_corpus_never_escapes_codec_errors() -> None:
    rng = random.Random(0xD1F1)
    for _ in range(2_000):
        size = rng.randrange(0, 1_600)
        datagram = rng.randbytes(size)
        with contextlib.suppress(DifiCodecError):
            decode_packet(datagram)


def test_default_ipv4_mtu_bound_rejects_a_packet_that_would_fragment() -> None:
    # 28-byte DIFI header + 1448-byte CS16 payload = 1476-byte UDP payload.
    packet = DataPacket(1, 0, _timestamp(), bytes(1_448))
    with pytest.raises(DifiCodecError, match="above configured limit 1472"):
        encode_packet(packet)
    assert len(encode_packet(packet, max_packet_bytes=1_476)) == 1_476

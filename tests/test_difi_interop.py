"""Independent wire-layout checks for the selected DIFI v1.2.1 profile.

The helpers in this file intentionally do not call the production encoder or
decoder.  This prevents a symmetric codec defect from making a round-trip test
pass.  External-peer PCAP certification remains a separate acceptance gate.
"""

from __future__ import annotations

import struct

from difi.codec import (
    DIFI_OUI,
    DataPacket,
    ReferencePoint,
    StandardContextPacket,
    Timestamp,
    TimestampType,
    VersionContextPacket,
    decode_packet,
    encode_packet,
)


def _independent_header(
    packet_type: int,
    *,
    tsm: int,
    sequence: int,
    size_words: int,
    timestamp_kind: int,
) -> int:
    return (
        (packet_type << 28)
        | (1 << 27)
        | (tsm << 24)
        | (timestamp_kind << 22)
        | (2 << 20)
        | (sequence << 16)
        | size_words
    )


def _independent_data_datagram() -> bytes:
    payload = bytes.fromhex("80007fff0000ffff")
    header = _independent_header(
        1,
        tsm=0,
        sequence=13,
        size_words=(28 + len(payload)) // 4,
        timestamp_kind=3,
    )
    return struct.pack(
        ">IIIIIQ",
        header,
        0x10203040,
        0x006A621E,
        0,
        1_700_000_000,
        987_654_321,
    ) + payload


def _independent_prefix(datagram: bytes) -> dict[str, int]:
    header, stream_id, oui, class_codes, integer_seconds, fractional = struct.unpack_from(
        ">IIIIIQ", datagram
    )
    return {
        "packet_type": (header >> 28) & 0xF,
        "class_id": (header >> 27) & 1,
        "reserved": (header >> 25) & 0x3,
        "tsm": (header >> 24) & 1,
        "tsi": (header >> 22) & 0x3,
        "tsf": (header >> 20) & 0x3,
        "sequence": (header >> 16) & 0xF,
        "size_words": header & 0xFFFF,
        "stream_id": stream_id,
        "oui": oui,
        "information_class": class_codes >> 16,
        "packet_class": class_codes & 0xFFFF,
        "integer_seconds": integer_seconds,
        "fractional_picoseconds": fractional,
    }


def test_independently_encoded_data_is_accepted_by_production_decoder() -> None:
    packet = decode_packet(_independent_data_datagram())
    assert packet == DataPacket(
        stream_id=0x10203040,
        sequence=13,
        timestamp=Timestamp(TimestampType.POSIX, 1_700_000_000, 987_654_321),
        payload=bytes.fromhex("80007fff0000ffff"),
    )


def test_production_data_is_accepted_by_independent_parser() -> None:
    packet = DataPacket(
        stream_id=0xA0B0C0D0,
        sequence=9,
        timestamp=Timestamp(TimestampType.UTC, 1234, 5678),
        payload=bytes.fromhex("00010002ffff8000"),
    )
    datagram = encode_packet(packet)
    prefix = _independent_prefix(datagram)
    assert prefix == {
        "packet_type": 1,
        "class_id": 1,
        "reserved": 0,
        "tsm": 0,
        "tsi": 1,
        "tsf": 2,
        "sequence": 9,
        "size_words": 9,
        "stream_id": 0xA0B0C0D0,
        "oui": DIFI_OUI,
        "information_class": 0,
        "packet_class": 0,
        "integer_seconds": 1234,
        "fractional_picoseconds": 5678,
    }
    assert datagram[28:] == packet.payload


def test_production_context_is_accepted_by_independent_parser() -> None:
    packet = StandardContextPacket(
        stream_id=0x11223344,
        sequence=6,
        timestamp=Timestamp(TimestampType.GPS, 2222, 3333),
        context_changed=True,
        reference_point=ReferencePoint.IF,
        bandwidth_hz=200_000,
        if_frequency_hz=0,
        rf_frequency_hz=401_500_000,
        if_band_offset_hz=-25_000,
        reference_level_dbm=-12.5,
        scaling_level_db=1.5,
        gain_stage_1_db=2,
        gain_stage_2_db=3,
        sample_rate_hz=1_000_000,
        timestamp_adjustment_fs=-7,
        timestamp_calibration_time=123,
        state_event_indicator=0xA0004000,
    )
    datagram = encode_packet(packet)
    prefix = _independent_prefix(datagram)
    assert (prefix["packet_type"], prefix["tsm"], prefix["size_words"]) == (4, 1, 27)
    assert (prefix["information_class"], prefix["packet_class"]) == (0, 1)
    cif, reference = struct.unpack_from(">II", datagram, 28)
    fields = struct.unpack_from(">QqqqhhhhQqIIQ", datagram, 36)
    assert (cif, reference) == (0xFBB98000, int(ReferencePoint.IF))
    assert fields[0] == 200_000 << 20
    assert fields[2] == 401_500_000 << 20
    assert fields[3] == -25_000 << 20
    assert fields[4:8] == (-1600, 192, 256, 384)
    assert fields[8] == 1_000_000 << 20
    assert fields[9:12] == (-7, 123, 0xA0004000)
    assert fields[12] == 0xA00003CF00000000


def test_production_version_context_is_accepted_by_independent_parser() -> None:
    packet = VersionContextPacket(
        stream_id=77,
        sequence=15,
        timestamp=Timestamp(TimestampType.POSIX, 42, 123),
        context_changed=False,
        year=2028,
        day_of_year=366,
        revision=17,
    )
    datagram = encode_packet(packet)
    prefix = _independent_prefix(datagram)
    assert (prefix["packet_type"], prefix["tsm"], prefix["size_words"]) == (4, 1, 11)
    assert (prefix["information_class"], prefix["packet_class"]) == (1, 4)
    cif0, cif1, vita_version, version = struct.unpack_from(">IIII", datagram, 28)
    assert (cif0, cif1, vita_version) == (0x00000002, 0x0000000C, 0x00000004)
    assert (version >> 25) & 0x7F == 28
    assert (version >> 16) & 0x1FF == 366
    assert (version >> 10) & 0x3F == 17
    assert version & 0x3FF == 0

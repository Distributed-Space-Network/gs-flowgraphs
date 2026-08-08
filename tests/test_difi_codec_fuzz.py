"""Deterministic allocation-bounded mutation corpus for the DIFI codec."""

from __future__ import annotations

import random
import struct

import pytest

from difi.codec import (
    DataPacket,
    DifiCodecError,
    StandardContextPacket,
    VersionContextPacket,
    decode_packet,
)

_MAX_FUZZ_BYTES = 512


def _decode_is_bounded(payload: bytes) -> None:
    try:
        packet = decode_packet(payload, max_packet_bytes=_MAX_FUZZ_BYTES)
    except DifiCodecError:
        return
    assert isinstance(packet, (DataPacket, StandardContextPacket, VersionContextPacket))


def test_official_v121_version_context_layout_vector() -> None:
    # DIFI Consortium DIFI-Certification commit 6ee49d1, Table 4-17 and
    # packet_definitions/difi_version_v1_2_1.py.  The final word identifies
    # compiled date 2026/day 220/revision 1, undefined device type 0 and
    # DIFI-v1.x ICD code 0.
    datagram = struct.pack(
        ">11I",
        0x49E0000B,
        7,
        0x006A621E,
        0x00010004,
        100,
        0,
        0,
        0x80000002,
        0x0000000C,
        0x00000004,
        0x34DC0400,
    )

    packet = decode_packet(datagram)

    assert packet == VersionContextPacket(
        stream_id=7,
        sequence=0,
        timestamp=packet.timestamp,
        context_changed=True,
        year=2026,
        day_of_year=220,
        revision=1,
    )


def test_seeded_arbitrary_datagrams_never_escape_codec_errors() -> None:
    generator = random.Random(0xD1F1)
    for _ in range(10_000):
        size = generator.randrange(_MAX_FUZZ_BYTES + 1)
        _decode_is_bounded(generator.randbytes(size))


@pytest.mark.parametrize("size", [_MAX_FUZZ_BYTES + 1, 1024, 65_536])
def test_oversized_datagrams_fail_before_decode(size: int) -> None:
    with pytest.raises(DifiCodecError, match="above configured limit"):
        decode_packet(b"\0" * size, max_packet_bytes=_MAX_FUZZ_BYTES)

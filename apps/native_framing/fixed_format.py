"""V1 fixed-frame binary FSK RX: exact clear sync, optional K=7 FEC/whitening, mandatory CRC.

Only versioned data in the installed formats directory is loaded, never reservation paths.
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from native_framing.crc import CATALOG, CrcSpec
from native_framing.fixed import DecodedFixedFrame, FixedSoftSyncFrameDecoder
from native_framing.linecode import ccsds_randomize
from native_framing.types import DecodeDisposition, FramingProfile, Polarity, SymbolInput
from native_framing.viterbi import CONVENTIONS, ConvolutionalCode

FORMATS_DIR = Path(__file__).with_name("formats")
_KEYS = {
    "schema_version",
    "canonical",
    "label",
    "aliases",
    "sync_hex",
    "wire_bytes",
    "convolutional",
    "randomizer",
    "crc",
    "crc_range",
    "crc_offset",
    "crc_byte_order",
    "payload_range",
    "fsk_mod_index",
}


def _label(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 ._+/-]{0,79}", value):
        raise ValueError(f"invalid framing label: {value!r}")
    if value != value.strip():
        raise ValueError("unexpected whitespace in label")
    return value


def _span(value, limit, field):
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(type(n) is not int for n in value)
        or not 0 <= value[0] < value[1] <= limit
    ):
        raise ValueError(f"{field} must be a nonempty [start, end) within {limit} bytes")
    return slice(*value)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


@dataclass(frozen=True)
class FixedFormat:
    canonical: str
    label: str
    aliases: tuple[str, ...]
    sync: bytes
    wire_bytes: int
    convolutional: str
    randomizer: str
    crc: CrcSpec
    coverage: slice
    crc_offset: int
    byte_order: str
    payload: slice
    fsk_mod_index: float

    @classmethod
    def parse(cls, d: dict) -> FixedFormat:
        if not isinstance(d, dict) or set(d) != _KEYS:
            raise ValueError("missing or unexpected fixed-frame descriptor keys")
        if type(d["schema_version"]) is not int or d["schema_version"] != 1:
            raise ValueError("unsupported fixed-frame schema_version")
        canonical = _label(d["canonical"])
        if not re.fullmatch(r"[a-z][a-z0-9_]*", canonical):
            raise ValueError("canonical must be a lowercase token")
        aliases = d["aliases"]
        if not isinstance(aliases, list) or len(aliases) > 16:
            raise ValueError("aliases must be an array of at most 16 labels")
        sync = d["sync_hex"]
        if not isinstance(sync, str) or not re.fullmatch(r"(?:[a-fA-F0-9]{2}){4,16}", sync):
            raise ValueError("sync_hex must contain 4..16 whole bytes")
        wire = d["wire_bytes"]
        if type(wire) is not int or not 3 <= wire <= 1024:
            raise ValueError("wire_bytes must be an integer in 3..1024")
        fec = d["convolutional"]
        if fec not in ("none", *CONVENTIONS) or (fec != "none" and wire % 2):
            raise ValueError("unknown convolutional code or nonintegral decoded byte length")
        size = wire if fec == "none" else wire // 2
        if d["randomizer"] not in ("CCSDS", "none") or d["crc_byte_order"] not in ("big", "little"):
            raise ValueError("unknown randomizer or CRC byte order")
        if not isinstance(d["crc"], str) or d["crc"] not in CATALOG:
            raise ValueError("a known CRC is required")
        crc = CATALOG[d["crc"]]
        coverage = _span(d["crc_range"], size, "crc_range")
        payload = _span(d["payload_range"], size, "payload_range")
        offset = d["crc_offset"]
        if (
            type(offset) is not int
            or not 0 <= offset <= size - crc.byte_width
            or not (offset >= coverage.stop or offset + crc.byte_width <= coverage.start)
        ):
            raise ValueError("CRC field must fit the decoded block outside crc_range")
        if not coverage.start <= payload.start < payload.stop <= coverage.stop:
            raise ValueError("every emitted byte must be covered by the CRC")
        index = d["fsk_mod_index"]
        if type(index) not in (int, float) or not 0 < index <= 10:
            raise ValueError("fsk_mod_index must be in (0, 10]")
        return cls(
            canonical,
            _label(d["label"]),
            tuple(map(_label, aliases)),
            bytes.fromhex(sync),
            wire,
            fec,
            d["randomizer"],
            crc,
            coverage,
            offset,
            d["crc_byte_order"],
            payload,
            float(index),
        )

    @property
    def frame_symbols(self) -> int:
        return 8 * (len(self.sync) + self.wire_bytes)

    def build(self, _parameters) -> FixedSoftSyncFrameDecoder:
        code = None if self.convolutional == "none" else ConvolutionalCode(self.convolutional)

        def decode(symbols):
            bits = (
                symbols > 0
                if code is None
                else code.decode_soft(symbols, mode="truncated", start_state=0).bits
            )
            block = np.packbits(bits).tobytes()
            if self.randomizer == "CCSDS":
                block = ccsds_randomize(block)
            field = block[self.crc_offset : self.crc_offset + self.crc.byte_width]
            if self.crc.compute(block[self.coverage]) != int.from_bytes(field, self.byte_order):
                return None
            return DecodedFixedFrame(
                block[self.payload],
                metadata={
                    "convolutional": self.convolutional,
                    "randomizer": self.randomizer,
                    "crc": self.crc.name,
                    "wire_bytes": self.wire_bytes,
                },
            )

        return FixedSoftSyncFrameDecoder(
            canonical=self.canonical,
            syncword="".join(f"{b:08b}" for b in self.sync),
            capture_symbols=8 * self.wire_bytes,
            sync_threshold=0,
            hard_sync=True,
            decode_symbols=decode,
        )

    def profile(self) -> FramingProfile:
        return FramingProfile(
            canonical=self.canonical,
            advertised_label=self.label,
            aliases=self.aliases,
            disposition=DecodeDisposition.IN_PROGRESS,
            symbol_input=SymbolInput.SOFT_SYMBOLS,
            accepted_polarities=(Polarity.NORMAL, Polarity.INVERTED),
            max_retained_symbols=self.frame_symbols - 1,
            sync_policy=f"exact MSB-first {self.sync.hex()} before FEC",
            frame_length_policy=f"{self.wire_bytes} wire bytes after sync",
            transforms=(self.convolutional, self.randomizer),
            integrity_policy=self.crc.name,
            output_semantics=f"CRC-covered bytes [{self.payload.start}:{self.payload.stop}]",
            live_supported=False,
            post_pass_supported=False,
            decoder_factory=self.build,
            fixed_format=self,
        )


def load_fixed_profiles(directory: Path = FORMATS_DIR) -> tuple[FramingProfile, ...]:
    profiles = []
    for path in sorted(directory.iterdir()):
        if path.suffix != ".json":
            continue
        try:
            with path.open("rb") as stream:
                data = stream.read(8193)
            if len(data) > 8192:
                raise ValueError("descriptor exceeds 8192 bytes")
            spec = FixedFormat.parse(json.loads(data, object_pairs_hook=_unique_keys))
            profiles.append(spec.profile())
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    return tuple(profiles)

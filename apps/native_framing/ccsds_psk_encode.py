"""Offline CCSDS AOS channel coding and pulse shaping for PSK replay.

The wire conventions follow the four receive profiles in ccsds_psk.py and
the test constructions in tests/test_ccsds_psk.py (SatDump
9fee0793c7d42bea2d401d330422e18c33c126fa). No spacecraft uplink is implied.
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Iterator
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import signal

from .linecode import ccsds_randomize, differential_encode
from .profiles.ccsds import SYNCWORD
from .psk import root_raised_cosine_taps
from .rs import CcsdsReedSolomon
from .viterbi import ConvolutionalCode

FRAME_BYTES = 892
# A new receive profile or sample type must never opt into encoding implicitly.
FORMATS = {"cf32": "<f4", "cs8": "i1", "cs16le": "<i2"}
_ROLLOFF = {
    "qpsk-rs": 0.5,
    "qpsk-concat": 0.5,
    "bpsk-concat-nrzm": 0.5,
    "qpsk-dual-3/4": 0.35,
}
PROFILES = tuple(_ROLLOFF)
_ASM = int(SYNCWORD, 2).to_bytes(4, "big")
_RS = CcsdsReedSolomon(basis="dual", interleaving=4)
# Previous quadrant, input dibit -> next transmitted quadrant (before FEC).
_QUADRANTS = ((0, 2, 1, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 1, 2, 0))


def _cadu(frame: bytes, profile: str) -> bytes:
    if len(frame) != FRAME_BYTES or frame[0] >> 6 != 1:
        raise ValueError("expected an 892-byte version-1 AOS transfer frame")
    if profile == "bpsk-concat-nrzm":
        # The six-byte AOS header is clear on this link. Randomize before RS.
        wire = _RS.encode(frame[:6] + ccsds_randomize(frame[6:]))
    else:
        wire = ccsds_randomize(_RS.encode(frame))
    return _ASM + wire


def _blocks(frames: Iterable[bytes], profile: str) -> Iterator[bytes]:
    # Deterministic guard data protects the first and last frame from the
    # acquisition and traceback margins. Neither guard is a transfer frame.
    rng = np.random.default_rng(42)
    yield rng.bytes(768)
    block = bytearray()
    for frame in frames:
        block.extend(_cadu(frame, profile))
        # Three CADUs align both rate-3/4 puncture lanes without inter-frame fill.
        if len(block) == 3 * 1024:
            yield bytes(block)
            block.clear()
    pad = -len(block) % 3 if profile == "qpsk-dual-3/4" else 0
    yield bytes(block) + rng.bytes(768 + pad)


def _convolve(code: ConvolutionalCode, bits: np.ndarray, state: int) -> tuple[np.ndarray, int]:
    # K=7: carry the last six input bits, with newest in the low bit.
    encoded = code.encode(bits, mode="truncated", start_state=state)
    return np.asarray(encoded, dtype=np.uint8), int(np.packbits(bits[-6:])[0]) >> 2


def _levels(bits: np.ndarray) -> np.ndarray:
    return 2.0 * bits - 1.0


def _symbols(blocks: Iterable[bytes], profile: str) -> Iterator[np.ndarray]:
    dual = profile == "qpsk-dual-3/4"
    code = ConvolutionalCode("CCSDS uninverted" if dual else "CCSDS")
    previous = state_i = state_q = 0
    for block in blocks:
        bits = np.unpackbits(np.frombuffer(block, np.uint8))
        if profile == "bpsk-concat-nrzm":
            line = differential_encode(bits, initial=previous)
            previous = int(line[-1])
            coded, state_i = _convolve(code, line, state_i)
            yield _levels(coded)
        elif dual:
            dibits = 2 * bits[::2] + bits[1::2]
            quadrants = np.empty_like(dibits)
            for i, dibit in enumerate(dibits):
                previous = _QUADRANTS[previous][dibit]
                quadrants[i] = previous
            a, state_i = _convolve(code, quadrants >> 1, state_i)
            b, state_q = _convolve(code, quadrants & 1, state_q)
            # Puncture the same two positions on each lane, not across lanes.
            pairs = _levels(a) + 1j * _levels(b)
            yield pairs.reshape(-1, 6)[:, [0, 1, 3, 4]].ravel()
        else:
            if profile == "qpsk-concat":
                bits, state_i = _convolve(code, bits, state_i)
            yield _levels(bits[::2]) + 1j * _levels(bits[1::2])


def _aligned(chunks: Iterable[np.ndarray], period: int) -> Iterator[np.ndarray]:
    """Start each FIR block on the same rational sample grid."""
    pending = np.empty(0, dtype=np.complex128)
    for symbols in chunks:
        data = np.concatenate((pending, symbols))
        n = len(data) // period * period
        if n:
            yield data[:n]
        pending = data[n:].copy()
    if pending.size:
        yield pending


def _shape(chunks: Iterable[np.ndarray], sps: Fraction, alpha: float) -> Iterator[np.ndarray]:
    up, down = sps.numerator, sps.denominator
    if up < 4:
        up, down = 2 * up, 2 * down
    # Fixed headroom, not per-block normalization. Overlap-add the causal
    # 16-symbol FIR tail so adjacent chunks are indistinguishable from one call.
    taps = root_raised_cosine_taps(up, alpha, 16) * (0.45 * math.sqrt(up))
    tail = np.empty(0, dtype=np.complex128)
    for symbols in _aligned(chunks, down):
        iq = signal.upfirdn(taps, symbols, up=up, down=down)
        iq[: len(tail)] += tail
        count = (len(symbols) * up + down - 1) // down
        yield iq[:count]
        tail = iq[count:].copy()
    if tail.size:
        yield tail


def _pack(iq: np.ndarray, dtype: np.dtype) -> bytes:
    pairs = iq.view(np.float64)
    if not np.isfinite(pairs).all() or np.max(np.abs(pairs)) > 1:
        raise ValueError("invalid or out-of-range IQ sample")
    if dtype.kind == "i":
        pairs = np.rint(pairs * np.iinfo(dtype).max)
    return pairs.astype(dtype).tobytes()


def encode(
    source: Path,
    output: Path,
    *,
    profile: str,
    sample_rate: int,
    symbol_rate: int,
    output_format: str = "cf32",
) -> tuple[int, int]:
    """Encode consecutive AOS frames into a new IQ file; return frame and sample counts."""
    if profile not in PROFILES or output_format not in FORMATS:
        raise ValueError("unsupported CCSDS PSK profile or output format")
    if not all(type(rate) is int and 0 < rate <= 10**9 for rate in (sample_rate, symbol_rate)):
        raise ValueError("sample and symbol rates must be positive integers at most 1 GHz")
    sps = Fraction(sample_rate, symbol_rate)
    if not 1.25 <= sps <= 4 or sps.denominator > 2048 or (4 / sps).denominator > 2048:
        raise ValueError("unsupported exact sample ratio: require 1.25..4 samples per symbol")
    if not source.is_file() or output.exists():
        raise ValueError("input must be a regular file and output must not already exist")
    size = source.stat().st_size
    if not size or size % FRAME_BYTES:
        raise ValueError("input must contain complete 892-byte AOS transfer frames")
    dtype = np.dtype(FORMATS[output_format])
    alpha = _ROLLOFF[profile]
    samples = 0
    # Stage beside the destination, then publish without replacing an existing
    # file. Malformed late frames and write failures leave no partial output.
    with source.open("rb") as src, NamedTemporaryFile(dir=output.parent) as tmp:
        frames = (src.read(FRAME_BYTES) for _ in range(size // FRAME_BYTES))
        symbols = _symbols(_blocks(frames, profile), profile)
        for iq in _shape(symbols, sps, alpha):
            tmp.write(_pack(iq, dtype))
            samples += len(iq)
        if src.read(1):
            raise ValueError("input changed during encoding")
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, output)
    return size // FRAME_BYTES, samples

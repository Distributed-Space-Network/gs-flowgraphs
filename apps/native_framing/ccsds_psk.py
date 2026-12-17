"""Bounded evaluation replay of coherent PSK CCSDS AOS direct broadcasts.

Link conventions checked against SatDump 9fee0793c7d42bea2d401d330422e18c33c126fa
(resources/pipelines/{EOS,MetOp,MetOp-SG,FengYun-3}.json, viterbi_3_4.cpp and
fengyun3/diff.cpp). See the GS X-band evidence note for paths and recordings.
Independent feed-forward receiver; no SatDump runtime or mission IDs.
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import signal

from .linecode import ccsds_randomize
from .output import utc_from_sample_offset
from .profiles.ccsds import SYNCWORD, build_ccsds_rs
from .types import IntegrityStatus
from .viterbi import ConvolutionalCode

PROFILES = ("qpsk-rs", "qpsk-concat", "bpsk-concat-nrzm", "qpsk-dual-3/4")
FORMATS = {"cf32": "<f4", "cs8": "i1", "cs16le": "<i2"}
_WINDOW = 131072  # symbols, independent of recording length
_OVERLAP = 22000  # longer than a BPSK CADU plus filter, clock and traceback margins
_BITS = 8192
_ASM = np.array([1 if b == "1" else -1 for b in SYNCWORD], dtype=np.int16)


@dataclass(frozen=True)
class _Decisions:
    bits: np.ndarray
    symbols_per_bit: Fraction
    phase: int
    mapping: str

    def symbol(self, bit: int, *, end: bool = False) -> int:
        if self.symbols_per_bit == Fraction(2, 3):
            # Two decoded lanes share each symbol. Per lane the three
            # successive trellis steps occupy symbol pairs AB, -C and D-.
            group, step = divmod(bit // 2, 3)
            return self.phase + 4 * group + ((1 if end else 0), 2, 3)[step]
        if end:
            return self.phase + math.ceil((bit + 1) * self.symbols_per_bit) - 1
        return self.phase + int(bit * self.symbols_per_bit)


def _track(x: np.ndarray, block: int) -> np.ndarray:
    count = len(x) // block
    means = x[: count * block].reshape(count, block).mean(1)
    centers = np.arange(count) * block + (block - 1) / 2
    return np.interp(np.arange(len(x)), centers, np.unwrap(np.angle(means)))


def _demodulate(iq: np.ndarray, ratio: Fraction, profile: str):
    """Mth-power acquisition, matched filtering and symbol-clock line tracking."""
    order = 2 if profile == "bpsk-concat-nrzm" else 4
    a = iq - iq.mean()
    scale = a.std()
    if not scale:
        return None
    a /= scale
    spectrum = abs(np.fft.fft(a**order))
    freqs = np.fft.fftfreq(len(a))
    bins = np.flatnonzero(abs(freqs) < 0.1)
    offset = float(freqs[bins[np.argmax(spectrum[bins])]] / order)
    x = a * np.exp(-2j * np.pi * offset * np.arange(len(a)))
    x = signal.resample_poly(x, ratio.numerator, ratio.denominator)
    alpha = 0.35 if profile == "qpsk-dual-3/4" else 0.5
    freq = abs(np.fft.fftfreq(len(x))) * 4
    rrc = np.cos(np.pi / 2 * np.clip((freq - 0.5 * (1 - alpha)) / alpha, 0, 1))
    # Zero-phase RRC at four samples/symbol. Discard both FFT edges.
    x = np.fft.ifft(np.fft.fft(x) * rrc)
    line = np.tile([1, -1j, -1, 1j], (len(x) + 3) // 4)[: len(x)]
    clock = _track(abs(x) ** 2 * line, 4096)
    t = np.arange(128, len(x) - 128, 4)
    t = t - clock[t] * 2 / np.pi
    y = np.interp(t, np.arange(len(x)), x)
    ph = _track(y**order * (1 if order == 2 else -1), 256) / order
    y *= np.exp(-1j * ph)
    y /= np.sqrt(np.mean(abs(y) ** 2) / (order // 2))
    return y, t / float(ratio), offset


def _depuncture(lane: np.ndarray, phase: int) -> np.ndarray:
    # Each transmitted quartet represents (A B), (- C), (D -).
    pairs = lane[phase : phase + (len(lane) - phase) // 4 * 4].reshape(-1, 2)
    return np.column_stack((pairs, np.zeros(len(pairs)))).ravel()


def _decode(code: ConvolutionalCode, soft: np.ndarray) -> np.ndarray:
    result = code.decode_soft(soft[: len(soft) // 2 * 2], mode="truncated")
    return np.asarray(result.bits, dtype=np.uint8)


def _decisions(y: np.ndarray, profile: str) -> Iterator[_Decisions]:
    # Trellis cost resolves pair and puncture phases over equal-length prefixes.
    # The remaining absolute polarity ambiguity is handled by the RS deframer.
    code = ConvolutionalCode()
    if profile == "bpsk-concat-nrzm":
        phase = min(
            range(2), key=lambda p: code.decode_soft(y.real[p : p + 2048], mode="truncated").metric
        )
        z = _decode(code, y.real[phase:])
        yield _Decisions(z ^ np.roll(z, 1), Fraction(2), phase, "I")
    elif profile == "qpsk-dual-3/4":
        code = ConvolutionalCode("CCSDS uninverted")

        def cost(p: int) -> float:
            return sum(
                code.decode_soft(_depuncture(lane[: p + 2048], p), mode="truncated").metric
                for lane in (y.real, y.imag)
            )

        phase = min(range(4), key=cost)
        a, b = [_decode(code, _depuncture(lane, phase)) for lane in (y.real, y.imag)]
        da, db = a ^ np.roll(a, 1), b ^ np.roll(b, 1)
        # Differential dibit mapping. One inverted lane is equivalent to a swap.
        x, z = np.where(a == b, da, db), np.where(a == b, db, da)
        for label, s, t in (("IQ", x, z), ("QI", z, x)):
            yield _Decisions(np.column_stack((s, t)).ravel(), Fraction(2, 3), phase, label)
    else:
        lanes = {
            "IQ": (y.real, y.imag),
            "I-Q": (y.real, -y.imag),
            "QI": (y.imag, y.real),
            "Q-I": (y.imag, -y.real),
        }
        if profile == "qpsk-rs":
            for label, pair in lanes.items():
                yield _Decisions(np.column_stack(pair).ravel() > 0, Fraction(1, 2), 0, label)
        else:

            def distance(label: str) -> float:
                a, b = lanes[label]
                s = np.column_stack((a[:1024], b[:1024])).ravel()
                return code.decode_soft(s, mode="truncated").metric

            label = min(lanes, key=distance)
            yield _Decisions(
                _decode(code, np.column_stack(lanes[label]).ravel()), Fraction(1), 0, label
            )


def _frames(decisions: _Decisions, profile: str):
    bits = decisions.bits
    edge = 0 if profile == "qpsk-rs" else 128
    correlation = np.correlate(2 * bits.astype(np.int16) - 1, _ASM, "valid")
    starts = np.flatnonzero(abs(correlation) == len(_ASM))
    if len(starts) > 4 * (1 + len(bits) // _BITS):
        raise ValueError("excessive CCSDS sync candidates in one PSK window")
    late = profile == "bpsk-concat-nrzm"
    for start in starts.tolist():
        stop = start + _BITS
        if start < edge or stop > len(bits) - edge:
            continue
        decoder = build_ccsds_rs(
            {
                "frame_size": 892,
                "rs_interleaving": 4,
                "rs_basis": "dual",
                "scrambler": "none" if late else "CCSDS",
                "sync_threshold": 0,
            }
        )
        frames = decoder.push(bits[start:stop]) + decoder.flush()
        for frame in frames:
            if frame.integrity is not IntegrityStatus.PASSED or frame.sync_distance != 0:
                continue
            body = frame.payload
            # This NRZ-M link randomizes *before* encoding, excluding the AOS header.
            if late:
                body = body[:6] + ccsds_randomize(body[6:])
            if body[0] >> 6 == 1:  # AOS version
                yield start, body, frame


def replay(
    path: Path,
    *,
    sample_rate: float,
    symbol_rate: float,
    profile: str,
    input_format: str,
    capture_start_unix_s: float = 0,
) -> Iterator[dict]:
    """Yield AOS transfer frames, never accumulating a whole recording or its hits."""
    if profile not in PROFILES or input_format not in FORMATS:
        raise ValueError("unsupported CCSDS PSK profile or input format")
    if not all(math.isfinite(x) and 0 < x <= 1e9 for x in (sample_rate, symbol_rate)):
        raise ValueError("sample and symbol rates must be finite and positive, at most 1 GHz")
    if not math.isfinite(capture_start_unix_s) or capture_start_unix_s < 0:
        raise ValueError("invalid capture start")
    epoch = (
        datetime.fromtimestamp(capture_start_unix_s, timezone.utc) if capture_start_unix_s else None
    )
    sps = sample_rate / symbol_rate
    if not 1.25 <= sps <= 4:
        raise ValueError("CCSDS PSK replay requires 1.25..4 input samples per symbol")
    ratio = Fraction(4 / sps).limit_denominator(2048)
    if abs(float(ratio) * sps - 4) > 1e-5:
        raise ValueError("unsupported resampling ratio")
    dtype = np.dtype(FORMATS[input_format])
    width = 2 * dtype.itemsize
    size = path.stat().st_size
    if size == 0 or size % width:
        raise ValueError("expected complete interleaved I/Q pairs")
    count = size // width
    window = int(_WINDOW * sps)
    step = int((_WINDOW - _OVERLAP) * sps)
    last = -math.inf
    with path.open("rb") as stream:
        for base in range(0, count, step):
            length = min(window, count - base)
            if length < 4096 * sps:
                break
            stream.seek(base * width)
            raw = np.fromfile(stream, dtype=dtype, count=2 * length)
            if raw.size != 2 * length or not np.isfinite(raw).all():
                raise ValueError("truncated or nonfinite PSK IQ")
            demod = _demodulate(raw.astype(np.float64).view(np.complex128), ratio, profile)
            if demod is None:
                continue
            y, samples, offset = demod
            hits = []
            for d in _decisions(y, profile):
                for bit, body, frame in _frames(d, profile):
                    first = base + round(float(samples[d.symbol(bit)]))
                    end = base + round(float(samples[d.symbol(bit + _BITS - 1, end=True)]))
                    hits.append((first, end, d, body, frame))
            for first, end, d, body, frame in sorted(hits, key=lambda h: h[0]):
                # Only suppress repeat observations of the same symbol interval.
                # Identical idle frames at different offsets must survive.
                if first <= last + 2 * sps:
                    continue
                last = first
                record = {
                    "framing": "ccsds_reed_solomon",
                    "len": len(body),
                    "payload_hex": body.hex(),
                    "post_pass": True,
                    "decoder": "ccsds-psk",
                    "integrity": frame.integrity.value,
                    "polarity": frame.polarity.value,
                    "sync_distance": frame.sync_distance,
                    "corrected_symbols": frame.corrected_symbols,
                    "source_sample_offset": first,
                    "source_sample_end_offset": end,
                    "source_offset_kind": "demodulated_symbol_estimate",
                    "metadata": {
                        "profile": profile,
                        "input_format": input_format,
                        "symbol_rate_hz": symbol_rate,
                        "sample_rate_hz": sample_rate,
                        "coarse_carrier_hz": offset * sample_rate,
                        "mapping": d.mapping,
                        "phase": d.phase,
                        "rs_basis": "dual",
                        "rs_interleaving": 4,
                        "scid": int.from_bytes(body[:2], "big") >> 6 & 255,
                        "vcid": body[1] & 63,
                        "counter": int.from_bytes(body[2:5], "big"),
                    },
                }
                if epoch is not None:
                    utc = utc_from_sample_offset(epoch, first, sample_rate)
                    record.update(
                        ts=utc.timestamp(), timestamp=utc.isoformat().replace("+00:00", "Z")
                    )
                yield record
            if base + length == count:
                break

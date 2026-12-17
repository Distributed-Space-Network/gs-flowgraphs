"""Offline encoder regression tests. No radio, private files or network required."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import iq_encode
import numpy as np
import pytest
from native_framing import ccsds_psk as rx
from native_framing import ccsds_psk_encode as enc

_FIXTURES = Path(__file__).parent / "fixtures/ccsds_psk/manifest.json"
_LINKS = json.loads(_FIXTURES.read_text())
_FRAME = bytes.fromhex("422700001f00") + np.random.default_rng(42).bytes(886)
_RATES = dict(sample_rate=12000000, symbol_rate=6000000, profile="qpsk-rs")


@pytest.mark.parametrize(
    ("profile", "real", "imag"),
    [
        ("bpsk-concat-nrzm", "56e45e57a6687523efd826c6", None),
        ("qpsk-rs", "3be235", "4be753"),
        ("qpsk-concat", "12293d670775", "e06743769dc0"),
        ("qpsk-dual-3/4", "3c06b716", "0d096c07"),
    ],
)
def test_symbol_vectors_and_state(profile, real, imag):
    # Fixed with the earlier test_ccsds_psk construction helpers, not an
    # independent satellite reference. The second block must NOT reset state.
    blocks = [bytes.fromhex("1acffc"), bytes.fromhex("1d1b27")]
    symbols = np.concatenate(list(enc._symbols(blocks, profile)))
    assert np.packbits(symbols.real > 0).tobytes().hex() == real
    if imag is None:
        assert not np.any(symbols.imag)
    else:
        assert np.packbits(symbols.imag > 0).tobytes().hex() == imag
    whole = next(enc._symbols([b"".join(blocks)], profile))
    np.testing.assert_array_equal(symbols, whole)


@pytest.mark.parametrize("sps", [Fraction(5, 4), Fraction(2), Fraction(61, 35), Fraction(4)])
def test_fractional_clock_and_filter_tail(sps):
    rng = np.random.default_rng(19)
    x = rng.choice([1, -1, 1j, -1j], size=8481)
    whole = np.concatenate(list(enc._shape([x], sps, 0.5)))
    # Short chunks also exercise overlap spanning several input blocks.
    chunks = (x[a:b] for a, b in [(0, 1), (1, 4), (4, 20), (20, 606), (606, len(x))])
    split = np.concatenate(list(enc._shape(chunks, sps, 0.5)))
    assert len(whole) == int((len(x) - 1 + 16) * sps) + 1
    np.testing.assert_allclose(split, whole, rtol=0, atol=1e-14)
    assert np.isfinite(whole).all() and np.max(np.abs(whole)) < 1


@pytest.mark.parametrize("profile", enc.PROFILES)
def test_stream_is_bounded_and_never_resets_at_cadu_joins(profile):
    seen = []

    def frames():
        for i in range(7):
            seen.append(i)
            yield _FRAME

    blocks = enc._blocks(frames(), profile)
    prefix = next(blocks)
    assert not seen
    group = next(blocks)
    assert len(seen) == 3 and len(group) == 3 * 1024
    assert group.startswith(bytes.fromhex("1acffc1d"))
    chunks = [prefix, group, *blocks]
    assert len(seen) == 7
    expected = next(enc._symbols([b"".join(chunks)], profile))
    np.testing.assert_array_equal(np.concatenate(list(enc._symbols(chunks, profile))), expected)


@pytest.mark.parametrize("key", _LINKS)
def test_profile_file_loopback(tmp_path, key):
    link = _LINKS[key]
    rate = {k: link[k] for k in ("sample_rate", "symbol_rate", "profile")}
    fmt = link["format"]
    assert enc._ROLLOFF[rate["profile"]] == link["rrc_alpha"]
    assert enc.FORMATS.items() <= rx.FORMATS.items()
    frames = [_FRAME, _FRAME, _FRAME[:-1] + b"\x00", _FRAME, _FRAME]
    src, dst = tmp_path / "Frames.bin", tmp_path / "signal"
    src.write_bytes(b"".join(frames))
    count, samples = enc.encode(src, dst, output_format=fmt, **rate)
    assert count == len(frames)
    assert dst.stat().st_size == samples * 2 * np.dtype(rx.FORMATS[fmt]).itemsize
    records = list(rx.replay(dst, input_format=fmt, **rate))
    assert [bytes.fromhex(r["payload_hex"]) for r in records] == frames
    assert all(r["integrity"] == "passed" for r in records)
    assert all(r["corrected_symbols"] == r["sync_distance"] == 0 for r in records)
    offsets = [r["source_sample_offset"] for r in records]
    assert offsets == sorted(set(offsets))
    repeat = tmp_path / "repeat"
    enc.encode(src, repeat, output_format=fmt, **rate)
    assert repeat.read_bytes() == dst.read_bytes()


@pytest.mark.parametrize(
    "bad",
    [
        {"sample_rate": True},
        {"symbol_rate": 0},
        {"sample_rate": 1_000_000_001},
        {"sample_rate": 12_000_001},
        {"sample_rate": 31_000_000},
        {"symbol_rate": float("nan")},
        {"profile": "auto"},
        {"output_format": "float"},
    ],
)
def test_invalid_parameters(tmp_path, bad):
    src, dst = tmp_path / "input", tmp_path / "out"
    src.write_bytes(_FRAME)
    with pytest.raises(ValueError):
        enc.encode(src, dst, **(_RATES | bad))
    assert not dst.exists()


@pytest.mark.parametrize("data", [b"", _FRAME[:-1], _FRAME * 4 + bytes(892)])
def test_bad_input_never_publishes_partial_iq(tmp_path, data):
    src = tmp_path / "input"
    src.write_bytes(data)
    with pytest.raises(ValueError, match="892-byte"):
        enc.encode(src, tmp_path / "out", **_RATES)
    assert list(tmp_path.iterdir()) == [src]
    assert src.read_bytes() == data


def test_cli_requires_evaluation_and_preserves_files(tmp_path):
    src, dst = tmp_path / "input", tmp_path / "out"
    src.write_bytes(_FRAME)
    args = [
        "ccsds-psk",
        "--input",
        str(src),
        "--output",
        str(dst),
        "--profile",
        "qpsk-rs",
        "--sample-rate",
        "12000000",
        "--symbol-rate",
        "6000000",
    ]
    with pytest.raises(SystemExit) as exc:
        iq_encode.main(args)
    assert exc.value.code != 0 and not dst.exists()
    dst.write_bytes(b"keep")
    assert iq_encode.main([*args, "--native-evaluation"]) == 1
    assert dst.read_bytes() == b"keep"
    with pytest.raises(ValueError):
        enc.encode(src, src, **_RATES)
    assert src.read_bytes() == _FRAME


@pytest.mark.parametrize("operation", ["fsync", "link"])
def test_output_failure_never_publishes_partial_iq(tmp_path, monkeypatch, operation):
    src = tmp_path / "input"
    src.write_bytes(_FRAME * 4)

    def fail_publish(*_args):
        raise OSError("no space")

    monkeypatch.setattr(enc.os, operation, fail_publish)
    with pytest.raises(OSError, match="no space"):
        enc.encode(src, tmp_path / "other", **_RATES)
    assert list(tmp_path.iterdir()) == [src]


def test_installed_loopback_across_windows(tmp_path):
    cmake = shutil.which("cmake")
    if not cmake:
        pytest.skip("CMake unavailable")
    build, stage = tmp_path / "build", tmp_path / "bin"
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [cmake, "-S", str(root), "-B", str(build), f"-DGS_APPS_INSTALL_DIR={stage}"],
        check=True,
        capture_output=True,
    )
    subprocess.run([cmake, "--install", str(build)], check=True, capture_output=True)
    src, dst = tmp_path / "frames.bin", tmp_path / "test.cf32"
    src.write_bytes(_FRAME * 36)
    common = [
        "ccsds-psk",
        "--native-evaluation",
        "--profile",
        "qpsk-rs",
        "--sample-rate",
        "61000000",
        "--symbol-rate",
        "35000000",
    ]

    def run(script, *args):
        return subprocess.run(
            [sys.executable, "-E", "-B", str(stage / script), *common, *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            timeout=60,
        ).stdout

    assert not run("iq_encode.py", "--input", str(src), "--output", str(dst))
    raw = run("iq_decode.py", "--input", str(dst), "--input-format", "cf32")
    records = [json.loads(line) for line in raw.splitlines()]
    assert len(records) == 36
    assert all(r["payload_hex"] == _FRAME.hex() and r["integrity"] == "passed" for r in records)

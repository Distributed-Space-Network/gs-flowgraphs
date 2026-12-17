"""CCSDS PSK acquisition, integrity and optional archive replay; no network access."""

import hashlib
import json
import os
from pathlib import Path

import iq_decode
import numpy as np
import pytest
from native_framing import ccsds_psk as rx
from native_framing.linecode import ccsds_randomize
from native_framing.rs import CcsdsReedSolomon
from native_framing.viterbi import ConvolutionalCode

_MANIFEST = Path(__file__).parent / "fixtures/ccsds_psk/manifest.json"
_CAPTURES = json.loads(_MANIFEST.read_text())
_BODY = bytes.fromhex("422700001f00") + np.random.default_rng(42).bytes(886)
_ASM = bytes.fromhex("1acffc1d")


def _block(body=_BODY, late=False):
    data = body[:6] + ccsds_randomize(body[6:]) if late else body
    wire = CcsdsReedSolomon(interleaving=4).encode(data)
    return np.unpackbits(np.frombuffer(_ASM + (wire if late else ccsds_randomize(wire)), np.uint8))


def _soft(bits):
    return 2.0 * np.asarray(bits) - 1


def _qpsk(bits):
    return _soft(bits[::2]) + 1j * _soft(bits[1::2])


def _encode(bits, convention="CCSDS"):
    return np.array(ConvolutionalCode(convention).encode(bits, mode="truncated"))


def _fy_lane(bits):
    # Every consecutive pair of decoded information bits selects the next
    # quadrant relative to the preceding quadrant via the differential table.
    states = np.array([[0, 2, 1, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 1, 2, 0]])
    prev = 0
    seq = []
    for x, y in bits.reshape(-1, 2):
        prev = states[prev, 2 * x + y]
        seq.append(prev)
    q = np.array(seq)

    def puncture(lane):
        encoded = _encode(lane, "CCSDS uninverted")
        return _soft(encoded.reshape(-1, 6)[:, [0, 1, 3, 4]].ravel())

    return puncture(q >> 1) + 1j * puncture(q & 1)


@pytest.mark.parametrize("profile", rx.PROFILES)
def test_channel_coding(profile):
    rng = np.random.default_rng(8)
    block = _block(late=profile == "bpsk-concat-nrzm")
    bits = np.concatenate((rng.integers(2, size=512), block, rng.integers(2, size=512)))
    if profile == "qpsk-dual-3/4":
        y = _fy_lane(bits)[1:]
    elif profile == "bpsk-concat-nrzm":
        y = _soft(_encode(np.cumsum(bits) % 2))[1:]
    elif profile == "qpsk-concat":
        y = _qpsk(_encode(bits))
    else:
        y = _qpsk(bits)
    y = -y if profile.startswith("bpsk") else y.conj() * 1j
    hits = [body for d in rx._decisions(y, profile) for _, body, _ in rx._frames(d, profile)]
    assert hits == [_BODY]


def test_sync_and_rs_rejection():
    def hits(bits):
        return [r for d in rx._decisions(_qpsk(bits), "qpsk-rs") for r in rx._frames(d, "qpsk-rs")]

    bits = _block()
    bits[7] ^= 1
    assert not hits(bits)
    bits = _block()
    bits[32 : 32 + 16 * 32 : 32] ^= 1
    (hit,) = hits(bits)
    assert hit[1] == _BODY and hit[2].corrected_symbols == 16
    bits[32 + 16 * 32] ^= 1
    assert not hits(bits)
    assert not hits(_block(bytes(892)))


def test_overlapping_windows_and_cli(tmp_path, capsys):
    # More than one processing window, including repeated identical frames
    # and a frame straddling the FFT boundary.
    rng = np.random.default_rng(27)
    bits = np.concatenate(
        (rng.integers(2, size=1650), np.tile(_block(), 35), rng.integers(2, size=1024))
    )
    iq = np.repeat(_qpsk(bits), 2)
    iq *= np.exp(1j * (0.6 + 0.009 * np.arange(len(iq))))
    path = tmp_path / "test.cf32"
    iq.astype("<c8").tofile(path)
    args = [
        "ccsds-psk",
        "--input",
        str(path),
        "--input-format",
        "cf32",
        "--profile",
        "qpsk-rs",
        "--sample-rate",
        "24000000",
        "--symbol-rate",
        "12000000",
        "--capture-start-unix-s",
        "1000",
    ]
    with pytest.raises(SystemExit):
        iq_decode.main(args)
    assert iq_decode.main([*args, "--native-evaluation"]) == 0
    hits = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert len(hits) == 35
    for i, rec in enumerate(hits):
        assert rec["payload_hex"] == _BODY.hex() and rec["sync_distance"] == 0
        assert abs(rec["source_sample_offset"] - (1650 + i * 8192)) <= 2
        assert rec["ts"] == pytest.approx(1000 + rec["source_sample_offset"] / 24e6, abs=1e-6)
    assert not (tmp_path / "frames.jsonl").exists()


def test_invalid_and_noise(tmp_path):
    path = tmp_path / "signal"
    options = dict(sample_rate=12000000, symbol_rate=6000000, profile="qpsk-rs", input_format="cs8")
    np.random.default_rng(42).integers(-100, 101, size=50000, dtype=np.int8).tofile(path)
    assert not list(rx.replay(path, **options))
    for override in (
        dict(sample_rate=1),
        dict(symbol_rate=float("nan")),
        dict(profile="auto"),
        dict(input_format="auto"),
        dict(capture_start_unix_s=-1),
    ):
        with pytest.raises(ValueError):
            list(rx.replay(path, **(options | override)))
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="pairs"):
        list(rx.replay(path, **options))
    np.full(12000, np.nan, dtype="<c8").tofile(path)
    with pytest.raises(ValueError, match="nonfinite"):
        list(rx.replay(path, **(options | dict(input_format="cf32"))))


def test_external_manifest():
    assert {row["profile"] for row in _CAPTURES.values()} == set(rx.PROFILES)
    for field in ("file", "source", "sha256", "output_sha256"):
        assert len({row[field] for row in _CAPTURES.values()}) == len(_CAPTURES)
    for p in _CAPTURES.values():
        assert p["license"] == "CC-BY-SA-4.0" and p["receiver"]
        assert p["first_sample"] == 0 and p["samples"] == 1048576


@pytest.mark.parametrize("key", _CAPTURES)
def test_archive_replay(key):
    directory = os.getenv("GS_XBAND_IQ_DIR")
    if not directory:
        pytest.skip("set GS_XBAND_IQ_DIR for external LEO capture checks")
    p = _CAPTURES[key]
    file = Path(directory) / p["file"]
    assert file.stat().st_size == p["samples"] * 2 * np.dtype(rx.FORMATS[p["format"]]).itemsize
    assert hashlib.sha256(file.read_bytes()).hexdigest() == p["sha256"]
    records = list(
        rx.replay(
            file,
            sample_rate=p["sample_rate"],
            symbol_rate=p["symbol_rate"],
            profile=p["profile"],
            input_format=p["format"],
        )
    )
    assert len(records) == p["output_count"]
    assert sum(r["metadata"]["vcid"] != 63 for r in records) == p["non_idle"]
    assert all(r["sync_distance"] == 0 and r["corrected_symbols"] == 0 for r in records)
    offsets = [r["source_sample_offset"] for r in records]
    assert offsets == sorted(set(offsets))
    assert all("ts" not in r and r["source_sample_end_offset"] < p["samples"] for r in records)
    decoded = b"".join(bytes.fromhex(r["payload_hex"]) for r in records)
    assert hashlib.sha256(decoded).hexdigest() == p["output_sha256"]

"""Thybolt PDOT RX contract and optional private dry-run IQ replay."""

import binascii
import hashlib
import os
from pathlib import Path

import flowgraph_runtime_check
import framings
import iq_decode
import numpy as np
import pytest
from native_framing import build_decoder
from native_framing.linecode import ccsds_randomize
from native_framing.types import IntegrityStatus, Polarity
from native_framing.viterbi import ConvolutionalCode

PAYLOAD = bytes(range(202))


def test_station_reports_thybolt_when_live_path_enabled():
    assert "Thybolt PDOT" not in flowgraph_runtime_check.supported_framings(environment={})
    assert "Thybolt PDOT" in flowgraph_runtime_check.supported_framings(
        environment={"GS_NATIVE_FRAMING_LIVE": "1"}
    )


def _burst(*, bad_crc=False):
    crc = binascii.crc_hqx(PAYLOAD, 0xffff) ^ int(bad_crc)
    block = PAYLOAD + crc.to_bytes(2, "big") + bytes(range(51))
    data = np.unpackbits(np.frombuffer(ccsds_randomize(block), dtype=np.uint8))
    wire = ConvolutionalCode("NASA-DSN uninverted").encode(data, mode="truncated")
    sync = np.unpackbits(np.frombuffer(b"PDOT", dtype=np.uint8))
    return 2.0 * np.r_[sync, wire] - 1


@pytest.mark.parametrize("polarity", [1, -1])
def test_streaming_soft_decode(polarity):
    bits = _burst() * polarity
    bits[200] *= -0.15  # weak decision on the wrong side of zero
    decoder = build_decoder("PDOT")
    stream = np.r_[np.zeros(13), bits, bits]
    results = []
    for pos in range(0, len(stream), 37):
        results.extend(decoder.push(stream[pos:pos + 37]))
        assert decoder.retained_symbols <= decoder.max_retained_symbols
    assert decoder.flush() == []
    assert [(r.source_start, r.source_end) for r in results] == [(13, 4125), (4125, 8237)]
    for r in results:
        assert r.payload == PAYLOAD
        assert r.integrity is IntegrityStatus.PASSED
        assert r.sync_distance == 0
        assert r.polarity is (Polarity.NORMAL if polarity == 1 else Polarity.INVERTED)


def test_rejects_bad_sync_crc_and_partial_frames():
    wrong_sync = _burst()
    wrong_sync[0] *= -1
    decoder = build_decoder("Thybolt PDOT")
    for burst in (wrong_sync, _burst(bad_crc=True), _burst()[:-1], np.zeros(4200)):
        assert decoder.push(burst) == []
        assert decoder.flush() == []
        assert decoder.retained_symbols == 0
    assert decoder.push(_burst())[0].payload == PAYLOAD
    assert framings.to_grsatellites_framing("Thybolt PDOT") is None


def test_private_customer_iq_replay(tmp_path):
    filename = os.environ.get("GS_THYBOLT_TEST_IQ")
    if not filename:
        pytest.skip("set GS_THYBOLT_TEST_IQ to the private 19 November dry-run IQ file")
    capture = Path(filename).resolve(strict=True)
    with capture.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    assert digest == "a5f386de4aa3a5a262a6d93a4dff73a5a36fa110ec2b121acd9c008ca4511b91"
    # Keep frames.jsonl beside the temporary link. Only the ratio of these clocks is known.
    replay = tmp_path / "capture.cf32"
    replay.symlink_to(capture)
    records = iq_decode.decode_capture(
        replay, sample_rate_hz=708000, symbol_rate_hz=1700, modulation="fsk",
        framings_to_try=("Thybolt PDOT",), native_evaluation=True,
    )
    assert len(records) == 9
    assert all(r["len"] == 202 and r["crc_ok"] and r["sync_distance"] == 0 for r in records)
    payloads = b"".join(bytes.fromhex(r["payload_hex"]) for r in records)
    assert hashlib.sha256(payloads).hexdigest() == (
        "23f84a094b271e0c70d2f7e50d933751d0d1ed277d5cf04d6f2a2f10628075df"
    )


def test_large_replay_window_requires_explicit_budget(tmp_path):
    replay = tmp_path / "short.cf32"
    np.zeros(32, dtype=np.complex64).tofile(replay)
    options = dict(sample_rate_hz=2048000, symbol_rate_hz=1200, modulation="fsk",
                   framings_to_try=("Thybolt",), native_evaluation=True)
    with pytest.raises(ValueError, match="supply --window-s 7"):
        iq_decode.decode_capture(replay, **options)
    assert iq_decode.decode_capture(replay, window_s=7, **options) == []

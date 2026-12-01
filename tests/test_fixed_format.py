"""Onboard a second fixed-frame format from data, independent of any spacecraft."""

import json
from pathlib import Path

import flowgraph_runtime_check
import framings
import iq_decode
import numpy as np
import pytest
from native_framing import registry
from native_framing.fixed_format import FixedFormat, load_fixed_profiles
from native_framing.modem_matrix import RxExecution, plan_native_rx_pairing

EXAMPLE = Path(__file__).parent / "fixtures" / "fixed_format_example" / "crc_arc.json"
# CRC-16/ARC check vector: '123456789' -> 0xbb3d, stored BEFORE coverage, little endian.
WIRE = bytes.fromhex("00a6cafe3dbb") + b"123456789" + b"!"


@pytest.fixture
def catalogue(monkeypatch):
    examples = load_fixed_profiles(EXAMPLE.parent)
    assert len(examples) == 1
    monkeypatch.setattr(
        registry, "REGISTRY", registry.ProfileRegistry((*registry.REGISTRY.profiles, *examples))
    )
    return examples[0]


def _soft(wire):
    return 2.0 * np.unpackbits(np.frombuffer(wire, dtype=np.uint8)) - 1


def test_second_format_discovery_stream_and_integrity(catalogue):
    label = "lab DEMO"
    assert registry.resolve_profile(label) is catalogue
    assert framings.to_grsatellites_framing(label) is None
    assert "Example ARC" not in flowgraph_runtime_check.supported_framings(environment={})
    assert "Example ARC" in flowgraph_runtime_check.supported_framings(
        environment={"GS_NATIVE_FRAMING_LIVE": "1"}
    )
    for path in RxExecution:
        params = dict(
            sample_rate_hz=48000, capture_rate_hz=48000, symbol_rate_hz=2400, execution=path
        )
        assert not plan_native_rx_pairing(label, "fsk", **params).accepted
        assert plan_native_rx_pairing(label, "fsk", evaluation=True, **params).accepted
        assert not plan_native_rx_pairing(label, "bpsk", evaluation=True, **params).accepted
    decoder = registry.build_decoder(label)
    bad = WIRE[:7] + bytes([WIRE[7] ^ 1]) + WIRE[8:]
    stream = np.r_[_soft(bad), -_soft(WIRE), _soft(WIRE)[:-1]]
    got = [r for i in range(0, len(stream), 19) for r in decoder.push(stream[i : i + 19])]
    assert decoder.flush() == []
    assert [(r.payload, r.source_start, r.source_end) for r in got] == [(b"345678", 128, 256)]


def test_second_format_iq_replay(catalogue, tmp_path):
    # Rectangular binary FSK, 20 samples/symbol. No runtime test-payload or baud search.
    symbols = np.r_[[1, -1] * 24, _soft(WIRE), [-1, 1] * 24]
    tones = np.repeat(symbols, 20) * catalogue.fixed_format.fsk_mod_index * 2400 / 2
    iq = np.exp(2j * np.pi * np.cumsum(tones) / 48000).astype(np.complex64)
    capture = tmp_path / "example.cf32"
    iq.tofile(capture)
    results = iq_decode.decode_capture(
        capture,
        sample_rate_hz=48000,
        symbol_rate_hz=2400,
        modulation="fsk",
        framings_to_try=("Lab demo",),
        native_evaluation=True,
    )
    assert [(r["payload_hex"], r["crc_ok"]) for r in results] == [(b"345678".hex(), True)]


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": True},
        {"extra": 0},
        {"aliases": "wrong"},
        {"sync_hex": "ac1"},
        {"wire_bytes": True},
        {"wire_bytes": 1025},
        {"convolutional": "guess"},
        {"convolutional": "CCSDS", "wire_bytes": 11},
        {"randomizer": "guess"},
        {"crc": "none"},
        {"crc_byte_order": "native"},
        {"crc_range": [2, 13]},
        {"crc_offset": 11},
        {"crc_offset": 1},
        {"payload_range": [1, 9]},
        {"fsk_mod_index": float("nan")},
    ],
)
def test_invalid_descriptor_fails_closed(changes):
    spec = json.loads(EXAMPLE.read_text())
    with pytest.raises(ValueError):
        FixedFormat.parse({**spec, **changes})


def test_reject_duplicate_keys_and_routing_conflicts(catalogue, tmp_path):
    (tmp_path / "bad.json").write_text('{"label":"A","label":"B"}')
    with pytest.raises(ValueError, match="bad.json: duplicate JSON key"):
        load_fixed_profiles(tmp_path)
    remaining, error = registry._installed_registry(tmp_path)
    assert "bad.json" in error
    assert remaining.resolve("AX.25").decoder_available and remaining.resolve("PDOT") is None
    formats = registry.fixed_formats_for(("PDOT", "lab demo"))
    with pytest.raises(ValueError, match="specify mod_index"):
        registry.shared_fsk_default(formats, 0.5)
    data = json.loads(EXAMPLE.read_text())
    for alias in ("PDOT", "EnduroSat"):
        profile = FixedFormat.parse(
            {**data, "canonical": "other", "label": alias, "aliases": []}
        ).profile()
        with pytest.raises(ValueError, match="shared|already routes"):
            registry.ProfileRegistry((*registry.REGISTRY.profiles, profile))

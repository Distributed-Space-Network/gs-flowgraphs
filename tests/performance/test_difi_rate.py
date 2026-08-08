"""Software-only DIFI packetizer capacity spike.

This is deliberately not the advertised-capacity gate: NIC, GNU Radio, SDR,
and two-host measurements remain bench evidence.  It catches pathological
Python data-plane regressions while proving two independent 2 Msps producers
complete without hidden loss on the reference-code path.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import numpy as np

from difi.codec import Timestamp, TimestampType, encode_packet
from difi.gnuradio import DifiEgressAdapter, descriptor_for, parse_runtime_plan
from difi.transport import LocalSendReceipt

_SAMPLE_RATE = 2_000_000
_CHANNELS = 2
_CHUNK_SAMPLES = 32_768
_SOFTWARE_DEADLINE_S = 1.0


def _profile(profile_id: str, stream_id: int) -> dict[str, object]:
    profile: dict[str, object] = {
        "id": profile_id,
        "role": "producer",
        "wire_profile": "difi-v1.2.1-standard-flow-cs16-v1",
        "transport": "udp_ipv4_lab",
        "isolated_network": True,
        "interface": "difi0",
        "local_address": "127.0.0.1",
        "local_port": 41000 + stream_id,
        "peer_address": "127.0.0.1",
        "peer_port": 42000 + stream_id,
        "source_allowlist": [],
        "credential_ref": None,
        "stream_ids": [stream_id],
        "information_class_code": 0,
        "packet_class_code": 0,
        "sample_format": "cs16",
        "sample_rate_hz": _SAMPLE_RATE,
        "path_mtu": 1500,
        "max_datagram_bytes": 1472,
        "context_interval_packets": 128,
        "timestamp_mode": "host_utc",
        "timestamp_epoch": "posix",
        "doppler_owner": "producer",
        "reference_point": "post_doppler",
        "queue_packets": 256,
        "reorder_packets": 7,
        "max_packet_rate": 100_000,
    }
    profile["profile_hash"] = hashlib.sha256(
        json.dumps(profile, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    return profile


def _plan() -> dict[str, object]:
    profiles = [_profile(f"band-{index}", index + 1) for index in range(_CHANNELS)]
    return {
        "schema": "gs-difi-runtime-plan-v1",
        "session_id": "software-rate-spike",
        "iq_source": "soapy",
        "source_profile_id": None,
        "sink_profile_ids": [profile["id"] for profile in profiles],
        "profiles": profiles,
    }


def test_two_band_reference_packetizers_carry_one_second_without_loss() -> None:
    plan = parse_runtime_plan(_plan())
    packet_counts = [0] * _CHANNELS

    def _sender(index: int):
        def _send(packet: Any) -> LocalSendReceipt:
            assert encode_packet(packet)
            packet_counts[index] += 1
            return LocalSendReceipt(True, False, 0, "software benchmark")

        return _send

    adapters = [
        DifiEgressAdapter(
            profile,
            descriptor_for(
                profile,
                center_frequency_hz=400_000_000 + index * 1_000_000_000,
                bandwidth_hz=_SAMPLE_RATE,
            ),
            _sender(index),
        )
        for index, profile in enumerate(plan.sinks)
    ]
    chunk = np.zeros(_CHUNK_SAMPLES, dtype=np.complex64)
    chunks = (_SAMPLE_RATE + _CHUNK_SAMPLES - 1) // _CHUNK_SAMPLES
    started = time.perf_counter()
    offered = 0
    for _chunk_index in range(chunks):
        count = min(_CHUNK_SAMPLES, _SAMPLE_RATE - offered)
        timestamp = Timestamp(
            TimestampType.POSIX,
            100,
            offered * 1_000_000_000_000 // _SAMPLE_RATE,
        )
        for adapter in adapters:
            assert adapter.offer(chunk[:count], timestamp=timestamp) == count
            adapter.drain()
        offered += count
    elapsed = time.perf_counter() - started

    assert offered == _SAMPLE_RATE
    assert elapsed < _SOFTWARE_DEADLINE_S
    for index, adapter in enumerate(adapters):
        assert adapter.stats.samples_offered == _SAMPLE_RATE
        assert adapter.stats.samples_queued == _SAMPLE_RATE
        assert adapter.stats.samples_dropped == 0
        assert adapter.stats.packets_dropped == 0
        assert adapter.stats.packets_send_rejected == 0
        assert adapter.queued_packets == 0
        assert packet_counts[index] > 0
    print(  # noqa: T201 - retained by the opt-in evidence run (`pytest -s`).
        json.dumps(
            {
                "channels": _CHANNELS,
                "sample_rate_hz_each": _SAMPLE_RATE,
                "aggregate_complex_samples": _CHANNELS * _SAMPLE_RATE,
                "elapsed_s": elapsed,
                "aggregate_complex_samples_per_s": _CHANNELS * _SAMPLE_RATE / elapsed,
                "packet_counts": packet_counts,
            },
            sort_keys=True,
        )
    )

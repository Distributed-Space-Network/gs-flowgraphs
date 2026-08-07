"""Pure contract tests for hardware-neutral IQ source/sink seams."""

from __future__ import annotations

import threading
from collections.abc import Iterator

import pytest
from _iq_contract import (
    IqBurstSink,
    IqDirection,
    IqDuplexSession,
    IqSampleFormat,
    IqSource,
    IqStreamContract,
)


class _Session:
    def __init__(self) -> None:
        self.tx_active = threading.Event()

    def rx_chunks(self) -> Iterator[bytes]:
        yield b"iq"

    def transmit_burst(self, samples, *, on_first_accept=None, should_abort=None):
        if on_first_accept is not None:
            on_first_accept()
        return samples, should_abort

    def resume_rx(self) -> None:
        return None

    def request_stop(self) -> None:
        return None

    def close(self) -> None:
        return None


def test_existing_session_shape_satisfies_source_sink_and_duplex_contracts() -> None:
    session = _Session()
    assert isinstance(session, IqSource)
    assert isinstance(session, IqBurstSink)
    assert isinstance(session, IqDuplexSession)
    assert list(session.rx_chunks()) == [b"iq"]


def test_stream_contract_is_immutable_and_explicit() -> None:
    contract = IqStreamContract(
        direction=IqDirection.RX,
        sample_format=IqSampleFormat.CF32,
        sample_rate_hz=2_000_000.0,
        center_frequency_hz=401_500_000.0,
    )
    assert contract.channel_count == 1
    with pytest.raises(AttributeError):
        contract.sample_rate_hz = 1.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sample_rate_hz", 0.0),
        ("sample_rate_hz", float("nan")),
        ("sample_rate_hz", True),
        ("sample_rate_hz", "2000000"),
        ("center_frequency_hz", -1.0),
        ("center_frequency_hz", False),
        ("channel_count", 0),
        ("channel_count", True),
        ("channel_count", 1.5),
        ("direction", "rx"),
        ("sample_format", "cf32"),
    ],
)
def test_invalid_stream_shapes_fail_before_an_adapter_opens(field: str, value: object) -> None:
    values = {
        "direction": IqDirection.TX,
        "sample_format": IqSampleFormat.CS16,
        "sample_rate_hz": 2_000_000.0,
        "center_frequency_hz": 449_500_000.0,
        "channel_count": 1,
    }
    values[field] = value
    with pytest.raises(ValueError):
        IqStreamContract(**values)

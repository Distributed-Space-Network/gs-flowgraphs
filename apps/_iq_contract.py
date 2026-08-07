"""Hardware-neutral IQ stream contracts shared by local SDR and DIFI adapters.

The contracts describe data-plane shape and lifecycle only. They do not open a
device, allocate a socket, start a thread, or imply that any optional backend
has qualified RF capability.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, runtime_checkable


class IqDirection(str, Enum):
    RX = "rx"
    TX = "tx"


class IqSampleFormat(str, Enum):
    CF32 = "cf32"
    CS16 = "cs16"


@dataclass(frozen=True, slots=True)
class IqStreamContract:
    """Immutable sample-plane description at an adapter boundary."""

    direction: IqDirection
    sample_format: IqSampleFormat
    sample_rate_hz: float
    center_frequency_hz: float
    channel_count: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.direction, IqDirection):
            raise ValueError("direction must be an IqDirection")
        if not isinstance(self.sample_format, IqSampleFormat):
            raise ValueError("sample_format must be an IqSampleFormat")
        if (
            isinstance(self.sample_rate_hz, bool)
            or not isinstance(self.sample_rate_hz, (int, float))
            or not math.isfinite(self.sample_rate_hz)
            or self.sample_rate_hz <= 0
        ):
            raise ValueError("sample_rate_hz must be finite and positive")
        if (
            isinstance(self.center_frequency_hz, bool)
            or not isinstance(self.center_frequency_hz, (int, float))
            or not math.isfinite(self.center_frequency_hz)
            or self.center_frequency_hz < 0
        ):
            raise ValueError("center_frequency_hz must be finite and non-negative")
        if (
            not isinstance(self.channel_count, int)
            or isinstance(self.channel_count, bool)
            or self.channel_count < 1
        ):
            raise ValueError("channel_count must be a positive integer")


@runtime_checkable
class IqSource(Protocol):
    """Pull-based IQ source; chunks preserve the source adapter's array type."""

    def rx_chunks(self) -> Iterator[Any]: ...


@runtime_checkable
class IqBurstSink(Protocol):
    """Bounded burst sink with an observable TX-active interval."""

    tx_active: threading.Event

    def transmit_burst(
        self,
        samples: Any,
        *,
        on_first_accept: Callable[[], None] | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> Any: ...


@runtime_checkable
class IqDuplexSession(IqSource, IqBurstSink, Protocol):
    """Lifecycle common to the current local SDR and future IQ transports."""

    def resume_rx(self) -> None: ...

    def request_stop(self) -> None: ...

    def close(self) -> None: ...

"""Hardware-neutral boundary for persistent bidirectional SDR sessions.

This first slice deliberately preserves the deployed selector behaviour: every
selector continues to use the legacy Fairwaves session except an exact Soapy
``driver=limesuiteng`` field. LimeSuiteNG has a distinct adapter boundary, but
no RF implementation or capability in this release.

The selector only inspects ``sdr_args``. It never rewrites, strips, rejoins, or
otherwise normalizes the value that the selected adapter later receives.
"""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from _iq_contract import IqDuplexSession


class BidirSession(IqDuplexSession, Protocol):
    """Minimum lifecycle used by the bidirectional flowgraph."""

    tx_upsample_factor: int


class BidirAdapter(Protocol):
    """Opens one driver-specific bidirectional session."""

    adapter_id: str
    driver_key: str
    rf_capable: bool

    def open(self, args: object, params: dict[str, object]) -> BidirSession: ...


class BidirAdapterUnavailable(RuntimeError):
    """The selector matched a distinct adapter that has no RF implementation."""


class LimeCompositeError(RuntimeError):
    """The unqualified Lime composite lifecycle violated its frozen contract."""


class LimeSessionMode(str, Enum):
    LEGACY_SHARED_TR = "legacy_shared_tr"
    SIMULTANEOUS = "simultaneous"


class LimeSessionState(str, Enum):
    COLD = "cold"
    RX_ACTIVE = "rx_active"
    DUPLEX_ACTIVE = "duplex_active"
    TX_ACTIVE_RX_SUSPENDED = "tx_active_rx_suspended"
    RX_SUSPENDED = "rx_suspended"
    FAULTED = "faulted"
    CLOSED = "closed"


_SAFE_DEVICE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")


@dataclass(frozen=True, slots=True)
class LimeCompositeConfig:
    """Cold immutable profile for one future LimeSDR XTRX owner.

    This profile is intentionally not an RF qualification record. It freezes
    the software invariants that can be tested without hardware: one exact
    LimeSuiteNG device, retained direction handles, one common wire format and
    rate, explicit channels, and one selected lifecycle policy.
    """

    device_id: str
    sdr_args: str
    mode: LimeSessionMode
    sample_rate_hz: float
    sample_format: str
    rx_channels: tuple[int, ...]
    tx_channels: tuple[int, ...]
    rx_path: str
    tx_path: str

    def __post_init__(self) -> None:
        if _SAFE_DEVICE_ID.fullmatch(self.device_id) is None:
            raise ValueError("Lime composite device_id must be canonical")
        fields = [field.partition("=") for field in self.sdr_args.split(",")]
        drivers = [value for key, separator, value in fields if separator and key == "driver"]
        serials = [value for key, separator, value in fields if separator and key == "serial"]
        if drivers != ["limesuiteng"]:
            raise ValueError("Lime composite selector requires exactly one driver=limesuiteng")
        if len(serials) != 1 or not serials[0]:
            raise ValueError("Lime composite selector requires one exact nonempty serial")
        if not isinstance(self.mode, LimeSessionMode):
            raise ValueError("Lime composite mode must be a LimeSessionMode")
        if (
            isinstance(self.sample_rate_hz, bool)
            or not isinstance(self.sample_rate_hz, (int, float))
            or not math.isfinite(self.sample_rate_hz)
            or self.sample_rate_hz <= 0.0
        ):
            raise ValueError("Lime composite sample rate must be finite and positive")
        if self.sample_format != "CS16":
            raise ValueError("initial Lime composite contract requires common CS16 link format")
        for name, channels in (("RX", self.rx_channels), ("TX", self.tx_channels)):
            if not channels or len(channels) > 2 or len(set(channels)) != len(channels):
                raise ValueError(f"Lime composite {name} channels must be one or two unique lanes")
            if any(isinstance(channel, bool) or channel not in (0, 1) for channel in channels):
                raise ValueError(f"Lime composite {name} channels must be lane 0 or 1")
        if not self.rx_path or not self.tx_path:
            raise ValueError("Lime composite requires explicit global RX and TX RF paths")


class LimeCompositeDevice(Protocol):
    """Injectable cold device seam; a production binding remains bench-gated."""

    def configure(self, config: LimeCompositeConfig) -> None: ...

    def setup_stream(
        self, direction: str, sample_format: str, channels: tuple[int, ...]
    ) -> object: ...

    def activate_stream(self, handle: object) -> None: ...

    def deactivate_stream(self, handle: object) -> None: ...

    def close_stream(self, handle: object) -> None: ...

    def close_device(self) -> None: ...


class LimeCompositeLifecycle:
    """Single-owner retained-handle lifecycle for the future NG session.

    No instance of this class advertises RF capability. It provides the
    hardware-free conformance target that an installed LimeSuiteNG binding must
    pass before replacing ``_UnavailableLimeSuiteNgBidirAdapter``.
    """

    def __init__(self, config: LimeCompositeConfig, device: LimeCompositeDevice) -> None:
        self.config = config
        self._device = device
        self._lock = threading.Lock()
        self._rx_active = False
        self._tx_active = False
        self._state = LimeSessionState.COLD
        self._rx_handle: object | None = None
        self._tx_handle: object | None = None
        try:
            device.configure(config)
            self._rx_handle = device.setup_stream(
                "rx", config.sample_format, config.rx_channels
            )
            if self._rx_handle is None:
                raise LimeCompositeError("cold Lime RX setup returned no handle")
            self._tx_handle = device.setup_stream(
                "tx", config.sample_format, config.tx_channels
            )
            if self._tx_handle is None:
                raise LimeCompositeError("cold Lime TX setup returned no handle")
        except Exception as exc:
            self._state = LimeSessionState.FAULTED
            self._close_cold_handles()
            raise LimeCompositeError(f"cold Lime direction setup failed: {exc}") from exc

    @property
    def state(self) -> LimeSessionState:
        return self._state

    def start(self) -> None:
        with self._lock:
            self._require(LimeSessionState.COLD)
            try:
                self._rx_active = True  # activation failure is ambiguous; close must deactivate
                self._device.activate_stream(self._rx())
                if self.config.mode is LimeSessionMode.SIMULTANEOUS:
                    self._tx_active = True
                    self._device.activate_stream(self._tx())
                    self._state = LimeSessionState.DUPLEX_ACTIVE
                else:
                    self._state = LimeSessionState.RX_ACTIVE
            except Exception as exc:
                self._state = LimeSessionState.FAULTED
                raise LimeCompositeError(f"Lime session activation failed: {exc}") from exc

    def begin_tx(self) -> None:
        with self._lock:
            if self.config.mode is LimeSessionMode.SIMULTANEOUS:
                self._require(LimeSessionState.DUPLEX_ACTIVE)
                return
            self._require(LimeSessionState.RX_ACTIVE)
            try:
                self._device.deactivate_stream(self._rx())
                self._rx_active = False
                self._state = LimeSessionState.RX_SUSPENDED
                self._tx_active = True  # activation failure is ambiguous
                self._device.activate_stream(self._tx())
                self._state = LimeSessionState.TX_ACTIVE_RX_SUSPENDED
            except Exception as exc:
                self._state = LimeSessionState.FAULTED
                raise LimeCompositeError(f"Lime TX transition failed: {exc}") from exc

    def end_tx(self) -> None:
        with self._lock:
            if self.config.mode is LimeSessionMode.SIMULTANEOUS:
                self._require(LimeSessionState.DUPLEX_ACTIVE)
                return
            self._require(LimeSessionState.TX_ACTIVE_RX_SUSPENDED)
            try:
                self._device.deactivate_stream(self._tx())
                self._tx_active = False
                self._state = LimeSessionState.RX_SUSPENDED
            except Exception as exc:
                self._state = LimeSessionState.FAULTED
                raise LimeCompositeError(f"Lime TX deactivation failed: {exc}") from exc

    def resume_rx(self) -> None:
        with self._lock:
            if self.config.mode is LimeSessionMode.SIMULTANEOUS:
                self._require(LimeSessionState.DUPLEX_ACTIVE)
                return
            self._require(LimeSessionState.RX_SUSPENDED)
            try:
                self._rx_active = True  # activation failure is ambiguous
                self._device.activate_stream(self._rx())
                self._state = LimeSessionState.RX_ACTIVE
            except Exception as exc:
                self._state = LimeSessionState.FAULTED
                raise LimeCompositeError(f"Lime RX resume failed: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            if self._state is LimeSessionState.CLOSED:
                return
            errors: list[str] = []
            if self._tx_active:
                self._cleanup("deactivate TX", self._device.deactivate_stream, self._tx(), errors)
                self._tx_active = False
            if self._rx_active:
                self._cleanup("deactivate RX", self._device.deactivate_stream, self._rx(), errors)
                self._rx_active = False
            self._cleanup("close TX", self._device.close_stream, self._tx(), errors)
            self._cleanup("close RX", self._device.close_stream, self._rx(), errors)
            self._cleanup("close device", self._device.close_device, None, errors)
            self._state = LimeSessionState.CLOSED
            if errors:
                raise LimeCompositeError("; ".join(errors))

    def _close_cold_handles(self) -> None:
        errors: list[str] = []
        if self._tx_handle is not None:
            self._cleanup("close TX", self._device.close_stream, self._tx_handle, errors)
        if self._rx_handle is not None:
            self._cleanup("close RX", self._device.close_stream, self._rx_handle, errors)
        self._cleanup("close device", self._device.close_device, None, errors)

    @staticmethod
    def _cleanup(
        label: str,
        operation: Callable[..., None],
        handle: object | None,
        errors: list[str],
    ) -> None:
        try:
            if handle is None:
                operation()
            else:
                operation(handle)
        except Exception as exc:
            errors.append(f"{label}: {exc}")

    def _require(self, expected: LimeSessionState) -> None:
        if self._state is not expected:
            raise LimeCompositeError(
                f"Lime lifecycle requires {expected.value}, current state is {self._state.value}"
            )

    def _rx(self) -> object:
        if self._rx_handle is None:
            raise LimeCompositeError("Lime RX handle is unavailable")
        return self._rx_handle

    def _tx(self) -> object:
        if self._tx_handle is None:
            raise LimeCompositeError("Lime TX handle is unavailable")
        return self._tx_handle


def _exact_driver_values(raw_sdr_args: object) -> tuple[str, ...]:
    """Return values of exact, case-sensitive ``driver=`` fields.

    Soapy selectors are passed through as opaque values. Splitting here is only
    for adapter choice: no parsed or reconstructed selector is ever passed to a
    device constructor. Duplicate fields are retained so a selector containing
    ``driver=limesuiteng`` cannot be redirected to the legacy adapter by adding a
    second driver field.
    """

    if not isinstance(raw_sdr_args, str):
        return ()
    values: list[str] = []
    for field in raw_sdr_args.split(","):
        key, separator, value = field.partition("=")
        if separator and key == "driver":
            values.append(value)
    return tuple(values)


def select_bidir_adapter(
    raw_sdr_args: object,
    *,
    fairwaves: BidirAdapter,
    limesuiteng: BidirAdapter,
) -> BidirAdapter:
    """Select the compatibility adapter from exact driver fields.

    ``driver=limesuiteng`` is the sole opt-in selector in this milestone. It
    always selects the separate LimeSuiteNG boundary, including when another
    duplicate driver field is present. All other selectors retain the legacy
    Fairwaves behaviour for backward compatibility.
    """

    if "limesuiteng" in _exact_driver_values(raw_sdr_args):
        return limesuiteng
    return fairwaves

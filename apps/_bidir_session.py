"""Hardware-neutral boundary for persistent bidirectional SDR sessions.

This first slice deliberately preserves the deployed selector behaviour: every
selector continues to use the legacy Fairwaves session except an exact Soapy
``driver=limesuiteng`` field. LimeSuiteNG has a distinct adapter boundary, but
no RF implementation or capability in this release.

The selector only inspects ``sdr_args``. It never rewrites, strips, rejoins, or
otherwise normalizes the value that the selected adapter later receives.
"""

from __future__ import annotations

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

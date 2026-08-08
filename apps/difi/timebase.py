"""Fail-closed DIFI time quality, epoch, sample-index, and Doppler contracts.

Wire timestamps alone do not prove that IQ samples were timestamped by a
disciplined SDR clock.  This module keeps those concerns separate: a timestamp
has an epoch, while :class:`TimeQualityEvidence` states how the sample clock was
measured and for how long that evidence is valid.

Cross-epoch conversion is deliberately driven by a versioned offset table.  No
process-global or silently stale leap-second list is used.  A leap second which
has no representation in the target epoch is rejected instead of rounded onto
an adjacent second.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from .codec import StandardContextPacket, Timestamp, TimestampType

PICOSECONDS_PER_SECOND = 1_000_000_000_000
FEMTOSECONDS_PER_PICOSECOND = 1_000
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
_CALIBRATED_TIME_ENABLE = 1 << 31
_VALID_DATA_ENABLE = 1 << 30
_REFERENCE_LOCK_ENABLE = 1 << 29
_CALIBRATED_TIME_VALUE = 1 << 19
_VALID_DATA_VALUE = 1 << 18
_REFERENCE_LOCK_VALUE = 1 << 17
_MAX_SAMPLE_RATE_HZ = 100_000_000_000
_MAX_RATE_DENOMINATOR = 1 << 20
_MAX_EPOCH_SEGMENTS = 1_024
_MAX_COMMON_OFFSET_SECONDS = 1 << 40


class DifiTimeError(ValueError):
    """The time contract is incomplete, stale, ambiguous, or inconsistent."""


class SampleClockOrigin(str, Enum):
    """Where the timestamp attached to the first IQ sample was produced."""

    SDR_HARDWARE = "sdr_hardware"
    HOST_ESTIMATE = "host_estimate"


class DopplerOwner(str, Enum):
    """The one endpoint authorized to apply Doppler correction."""

    NONE = "none"
    PRODUCER = "producer"
    CONSUMER = "consumer"


@dataclass(frozen=True, slots=True)
class DopplerOwnership:
    """Pin one Doppler owner and validate the realized producer/consumer path."""

    owner: DopplerOwner

    def __post_init__(self) -> None:
        if not isinstance(self.owner, DopplerOwner):
            raise DifiTimeError("Doppler owner must be a DopplerOwner")

    def validate(self, *, producer_applies: bool, consumer_applies: bool) -> None:
        if not isinstance(producer_applies, bool) or not isinstance(consumer_applies, bool):
            raise DifiTimeError("Doppler application flags must be boolean")
        if producer_applies and consumer_applies:
            raise DifiTimeError("double Doppler correction is forbidden")
        actual = (
            DopplerOwner.PRODUCER
            if producer_applies
            else DopplerOwner.CONSUMER
            if consumer_applies
            else DopplerOwner.NONE
        )
        if actual is not self.owner:
            raise DifiTimeError(
                f"Doppler owner is {self.owner.value}, but realized path is {actual.value}"
            )


@dataclass(frozen=True, slots=True)
class PreciseTimestamp:
    """An epoch-tagged timestamp with exact, potentially sub-picosecond value."""

    kind: TimestampType
    total_picoseconds: Fraction

    def __post_init__(self) -> None:
        if not isinstance(self.kind, TimestampType):
            raise DifiTimeError("precise timestamp kind must be a TimestampType")
        if not isinstance(self.total_picoseconds, Fraction):
            raise DifiTimeError("precise timestamp value must be an exact Fraction")
        if self.total_picoseconds < 0:
            raise DifiTimeError("precise timestamp must not be negative")

    @classmethod
    def from_wire(cls, timestamp: Timestamp) -> PreciseTimestamp:
        if not isinstance(timestamp, Timestamp):
            raise DifiTimeError("wire timestamp must be a Timestamp")
        return cls(
            timestamp.kind,
            Fraction(
                timestamp.integer_seconds * PICOSECONDS_PER_SECOND
                + timestamp.fractional_picoseconds
            ),
        )

    def to_wire(self, *, tolerance_picoseconds: Fraction = Fraction(1)) -> Timestamp:
        tolerance = _nonnegative_fraction(tolerance_picoseconds, "tolerance_picoseconds")
        rounded = _round_fraction(self.total_picoseconds)
        if abs(self.total_picoseconds - rounded) > tolerance:
            raise DifiTimeError("timestamp cannot be represented within wire tolerance")
        seconds, fractional = divmod(rounded, PICOSECONDS_PER_SECOND)
        if not 0 <= seconds <= 0xFFFFFFFF:
            raise DifiTimeError("converted timestamp is outside the 32-bit wire epoch")
        return Timestamp(self.kind, seconds, fractional)


@dataclass(frozen=True, slots=True)
class EpochSegment:
    """A half-open epoch interval and its offset into a common continuous scale.

    ``common_seconds = epoch_seconds + common_offset_seconds``.  A changed
    offset represents a leap transition.  Epoch origins (for example GPS versus
    1970-based epochs) are represented by the same offset field.
    """

    kind: TimestampType
    start_seconds: int
    end_seconds: int
    common_offset_seconds: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, TimestampType):
            raise DifiTimeError("epoch segment kind must be a TimestampType")
        for name in ("start_seconds", "end_seconds", "common_offset_seconds"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise DifiTimeError(f"{name} must be an integer")
        if abs(self.common_offset_seconds) > _MAX_COMMON_OFFSET_SECONDS:
            raise DifiTimeError("common epoch offset exceeds the configured arithmetic bound")
        if not 0 <= self.start_seconds < self.end_seconds <= 1 << 32:
            raise DifiTimeError("epoch segment must be a nonempty 32-bit half-open interval")


@dataclass(frozen=True, slots=True)
class EpochOffsetTable:
    """Reviewed, expiring UTC/GPS/POSIX conversion input."""

    version: str
    valid_until_posix_seconds: int
    segments: tuple[EpochSegment, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or _SAFE_ID.fullmatch(self.version) is None:
            raise DifiTimeError("epoch table version must be a safe nonempty identifier")
        if (
            not isinstance(self.valid_until_posix_seconds, int)
            or isinstance(self.valid_until_posix_seconds, bool)
            or self.valid_until_posix_seconds < 0
        ):
            raise DifiTimeError("epoch table validity must be non-negative POSIX seconds")
        if (
            not isinstance(self.segments, tuple)
            or not self.segments
            or len(self.segments) > _MAX_EPOCH_SEGMENTS
        ):
            raise DifiTimeError("epoch table requires a bounded immutable segment tuple")
        by_kind: dict[TimestampType, list[EpochSegment]] = {}
        for segment in self.segments:
            if not isinstance(segment, EpochSegment):
                raise DifiTimeError("epoch table contains an invalid segment")
            by_kind.setdefault(segment.kind, []).append(segment)
        if set(by_kind) != set(TimestampType):
            raise DifiTimeError("epoch table must describe UTC, GPS, and POSIX")
        for items in by_kind.values():
            ordered = sorted(items, key=lambda item: item.start_seconds)
            for previous, current in zip(ordered, ordered[1:], strict=False):
                if current.start_seconds < previous.end_seconds:
                    raise DifiTimeError("epoch table segments overlap within one epoch")

    def convert(
        self,
        timestamp: PreciseTimestamp,
        target: TimestampType,
        *,
        observed_posix_seconds: int,
    ) -> PreciseTimestamp:
        """Convert exactly; stale tables and leap gaps/ambiguities fail closed."""

        if not isinstance(timestamp, PreciseTimestamp):
            raise DifiTimeError("timestamp must be a PreciseTimestamp")
        if not isinstance(target, TimestampType):
            raise DifiTimeError("target must be a TimestampType")
        _require_observation_time(observed_posix_seconds)
        if observed_posix_seconds > self.valid_until_posix_seconds:
            raise DifiTimeError("epoch offset table has expired")
        if timestamp.kind is target:
            return timestamp
        source = self._one_source_segment(timestamp)
        common = timestamp.total_picoseconds + source.common_offset_seconds * PICOSECONDS_PER_SECOND
        candidates: list[PreciseTimestamp] = []
        for segment in self.segments:
            if segment.kind is not target:
                continue
            value = common - segment.common_offset_seconds * PICOSECONDS_PER_SECOND
            if (
                segment.start_seconds * PICOSECONDS_PER_SECOND
                <= value
                < segment.end_seconds * PICOSECONDS_PER_SECOND
            ):
                candidates.append(PreciseTimestamp(target, value))
        if len(candidates) != 1:
            reason = "ambiguous" if candidates else "not representable across a leap transition"
            raise DifiTimeError(f"target epoch instant is {reason}")
        return candidates[0]

    def _one_source_segment(self, timestamp: PreciseTimestamp) -> EpochSegment:
        matches = [
            segment
            for segment in self.segments
            if segment.kind is timestamp.kind
            and segment.start_seconds * PICOSECONDS_PER_SECOND
            <= timestamp.total_picoseconds
            < segment.end_seconds * PICOSECONDS_PER_SECOND
        ]
        if len(matches) != 1:
            raise DifiTimeError("source epoch instant is outside or ambiguous in the table")
        return matches[0]


@dataclass(frozen=True, slots=True)
class TimeQualityEvidence:
    """Measured evidence for the clock which timestamps IQ samples."""

    source_id: str
    epoch_kind: TimestampType
    sample_clock_origin: SampleClockOrigin
    clock_generation: int
    synchronized: bool
    traceable: bool
    sample_clock_locked_to_reference: bool
    uncertainty_picoseconds: int
    measured_at_posix_seconds: int
    valid_until_posix_seconds: int

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, str) or _SAFE_ID.fullmatch(self.source_id) is None:
            raise DifiTimeError("time source ID must be a safe nonempty identifier")
        if not isinstance(self.epoch_kind, TimestampType):
            raise DifiTimeError("time evidence epoch must be a TimestampType")
        if not isinstance(self.sample_clock_origin, SampleClockOrigin):
            raise DifiTimeError("sample clock origin must be a SampleClockOrigin")
        if (
            not isinstance(self.clock_generation, int)
            or isinstance(self.clock_generation, bool)
            or self.clock_generation < 0
        ):
            raise DifiTimeError("clock generation must be a non-negative integer")
        for name in ("synchronized", "traceable", "sample_clock_locked_to_reference"):
            if not isinstance(getattr(self, name), bool):
                raise DifiTimeError(f"{name} must be boolean")
        if (
            not isinstance(self.uncertainty_picoseconds, int)
            or isinstance(self.uncertainty_picoseconds, bool)
            or self.uncertainty_picoseconds < 0
        ):
            raise DifiTimeError("uncertainty must be a measured non-negative integer")
        _require_observation_time(self.measured_at_posix_seconds)
        _require_observation_time(self.valid_until_posix_seconds)
        if self.valid_until_posix_seconds < self.measured_at_posix_seconds:
            raise DifiTimeError("time evidence validity ends before it was measured")


@dataclass(frozen=True, slots=True)
class DifiTimeProfile:
    """Station-owned timing requirements for one immutable DIFI profile."""

    profile_id: str
    timestamp_kind: TimestampType
    sample_rate_hz: Fraction
    max_uncertainty_picoseconds: int
    max_evidence_age_seconds: int
    max_calibration_age_seconds: int
    timestamp_tolerance_picoseconds: Fraction = Fraction(1)
    require_hardware_sample_timestamps: bool = True
    require_traceable_time: bool = True
    require_calibrated_time_indicator: bool = True
    require_valid_data_indicator: bool = True
    require_reference_lock_indicator: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.profile_id, str) or _SAFE_ID.fullmatch(self.profile_id) is None:
            raise DifiTimeError("time profile ID must be a safe nonempty identifier")
        if not isinstance(self.timestamp_kind, TimestampType):
            raise DifiTimeError("profile timestamp kind must be a TimestampType")
        if (
            not isinstance(self.sample_rate_hz, Fraction)
            or self.sample_rate_hz <= 0
            or self.sample_rate_hz > _MAX_SAMPLE_RATE_HZ
            or self.sample_rate_hz.denominator > _MAX_RATE_DENOMINATOR
        ):
            raise DifiTimeError("profile sample rate must be an exact bounded positive Fraction")
        for name in (
            "max_uncertainty_picoseconds",
            "max_evidence_age_seconds",
            "max_calibration_age_seconds",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise DifiTimeError(f"{name} must be a non-negative integer")
        tolerance = _nonnegative_fraction(
            self.timestamp_tolerance_picoseconds, "timestamp_tolerance_picoseconds"
        )
        if tolerance > PICOSECONDS_PER_SECOND:
            raise DifiTimeError("timestamp tolerance must not exceed one second")
        for name in (
            "require_hardware_sample_timestamps",
            "require_traceable_time",
            "require_calibrated_time_indicator",
            "require_valid_data_indicator",
            "require_reference_lock_indicator",
        ):
            if not isinstance(getattr(self, name), bool):
                raise DifiTimeError(f"{name} must be boolean")

    def validate_quality(
        self, evidence: TimeQualityEvidence, *, observed_posix_seconds: int
    ) -> None:
        if not isinstance(evidence, TimeQualityEvidence):
            raise DifiTimeError("time quality evidence is required")
        _require_observation_time(observed_posix_seconds)
        if evidence.epoch_kind is not self.timestamp_kind:
            raise DifiTimeError("time evidence epoch does not match the DIFI profile")
        if not evidence.synchronized:
            raise DifiTimeError("sample time is not synchronized")
        if self.require_traceable_time and not evidence.traceable:
            raise DifiTimeError("sample time is not traceable")
        if not evidence.sample_clock_locked_to_reference:
            raise DifiTimeError("SDR sample clock is not locked to the stated time reference")
        if (
            self.require_hardware_sample_timestamps
            and evidence.sample_clock_origin is not SampleClockOrigin.SDR_HARDWARE
        ):
            raise DifiTimeError("host clock discipline does not prove SDR sample timestamps")
        if evidence.uncertainty_picoseconds > self.max_uncertainty_picoseconds:
            raise DifiTimeError("measured sample-time uncertainty exceeds the profile bound")
        if observed_posix_seconds < evidence.measured_at_posix_seconds:
            raise DifiTimeError("time quality evidence is from the future")
        if observed_posix_seconds > evidence.valid_until_posix_seconds:
            raise DifiTimeError("time quality evidence has expired")
        evidence_age = observed_posix_seconds - evidence.measured_at_posix_seconds
        if evidence_age > self.max_evidence_age_seconds:
            raise DifiTimeError("time quality evidence is stale")


@dataclass(frozen=True, slots=True)
class SampleSpan:
    source_sample_index: int
    sample_count: int
    timestamp: PreciseTimestamp
    generation: int


class SampleIndexTimeline:
    """Map packet timestamps to exact session-relative source indices across gaps.

    Arrival time is used only to validate evidence freshness.  Context
    effectivity and sample indices are determined entirely from source time.
    """

    def __init__(self, profile: DifiTimeProfile) -> None:
        if not isinstance(profile, DifiTimeProfile):
            raise DifiTimeError("timeline requires a DifiTimeProfile")
        self.profile = profile
        self._context_key: tuple[object, ...] | None = None
        self._context_effective: PreciseTimestamp | None = None
        self._adjustment_picoseconds = Fraction(0)
        self._evidence: TimeQualityEvidence | None = None
        self._anchor: PreciseTimestamp | None = None
        self._generation = 0

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def established(self) -> bool:
        return self._context_effective is not None and self._evidence is not None

    def accept_context(
        self,
        context: StandardContextPacket,
        evidence: TimeQualityEvidence,
        *,
        observed_posix_seconds: int,
    ) -> None:
        if not isinstance(context, StandardContextPacket):
            raise DifiTimeError("Standard Flow Signal Context is required")
        self.profile.validate_quality(evidence, observed_posix_seconds=observed_posix_seconds)
        if context.timestamp.kind is not self.profile.timestamp_kind:
            raise DifiTimeError("context timestamp epoch does not match the profile")
        if Fraction(str(context.sample_rate_hz)) != self.profile.sample_rate_hz:
            raise DifiTimeError("context sample rate does not match the exact profile rate")
        calibration = context.timestamp_calibration_time
        if calibration == 0:
            raise DifiTimeError("timestamp calibration time is absent")
        if calibration > context.timestamp.integer_seconds:
            raise DifiTimeError("timestamp calibration time is in the future")
        calibration_age = context.timestamp.integer_seconds - calibration
        if calibration_age > self.profile.max_calibration_age_seconds:
            raise DifiTimeError("timestamp calibration is stale")
        _validate_state_indicators(context.state_event_indicator, self.profile)
        adjustment = Fraction(context.timestamp_adjustment_fs, FEMTOSECONDS_PER_PICOSECOND)
        effective = _adjusted(context.timestamp, adjustment)
        key = (
            context.timestamp.kind,
            self.profile.sample_rate_hz,
            adjustment,
            evidence.source_id,
            evidence.clock_generation,
        )
        if (
            self._context_key is not None
            and key != self._context_key
            and not context.context_changed
        ):
            raise DifiTimeError("timing context changed without the context-change indicator")
        if self._context_key is not None and key != self._context_key:
            self._generation += 1
            self._anchor = None
        if self._context_key is None or key != self._context_key:
            self._context_effective = effective
        # An identical refresh renews quality but does not move source-time
        # effectivity forward merely because it arrived later.
        self._context_key = key
        self._adjustment_picoseconds = adjustment
        self._evidence = evidence

    def map_packet(
        self,
        timestamp: Timestamp,
        sample_count: int,
        *,
        observed_posix_seconds: int,
    ) -> SampleSpan:
        if not isinstance(sample_count, int) or isinstance(sample_count, bool) or sample_count < 1:
            raise DifiTimeError("sample count must be a positive integer")
        if self._context_effective is None or self._evidence is None:
            raise DifiTimeError("sample timeline has no valid context")
        self.profile.validate_quality(self._evidence, observed_posix_seconds=observed_posix_seconds)
        if timestamp.kind is not self.profile.timestamp_kind:
            raise DifiTimeError("data timestamp epoch does not match the profile")
        adjusted = _adjusted(timestamp, self._adjustment_picoseconds)
        if adjusted.total_picoseconds < self._context_effective.total_picoseconds:
            raise DifiTimeError("data timestamp predates context effectivity")
        if self._anchor is None:
            self._anchor = adjusted
            index = 0
        else:
            elapsed = adjusted.total_picoseconds - self._anchor.total_picoseconds
            exact_index = elapsed * self.profile.sample_rate_hz / PICOSECONDS_PER_SECOND
            index = _round_fraction(exact_index)
            represented = Fraction(index * PICOSECONDS_PER_SECOND, 1) / self.profile.sample_rate_hz
            if abs(elapsed - represented) > self.profile.timestamp_tolerance_picoseconds:
                raise DifiTimeError("packet timestamp is not on the configured sample grid")
            if index < 0:
                raise DifiTimeError("packet timestamp precedes the source sample anchor")
        return SampleSpan(index, sample_count, adjusted, self._generation)

    def timestamp_for_sample(self, source_sample_index: int) -> PreciseTimestamp:
        if (
            not isinstance(source_sample_index, int)
            or isinstance(source_sample_index, bool)
            or source_sample_index < 0
        ):
            raise DifiTimeError("source sample index must be a non-negative integer")
        if self._anchor is None:
            raise DifiTimeError("sample timeline has no source anchor")
        offset = (
            Fraction(source_sample_index * PICOSECONDS_PER_SECOND, 1) / self.profile.sample_rate_hz
        )
        return PreciseTimestamp(
            self.profile.timestamp_kind, self._anchor.total_picoseconds + offset
        )

    def restart(self) -> None:
        self._generation += 1
        self._context_key = None
        self._context_effective = None
        self._adjustment_picoseconds = Fraction(0)
        self._evidence = None
        self._anchor = None


def _adjusted(timestamp: Timestamp, adjustment_picoseconds: Fraction) -> PreciseTimestamp:
    raw = PreciseTimestamp.from_wire(timestamp)
    adjusted = raw.total_picoseconds + adjustment_picoseconds
    if adjusted < 0:
        raise DifiTimeError("timestamp adjustment produces a negative instant")
    return PreciseTimestamp(raw.kind, adjusted)


def _validate_state_indicators(value: int, profile: DifiTimeProfile) -> None:
    requirements = (
        (
            profile.require_calibrated_time_indicator,
            _CALIBRATED_TIME_ENABLE,
            _CALIBRATED_TIME_VALUE,
            "calibrated-time",
        ),
        (
            profile.require_valid_data_indicator,
            _VALID_DATA_ENABLE,
            _VALID_DATA_VALUE,
            "valid-data",
        ),
        (
            profile.require_reference_lock_indicator,
            _REFERENCE_LOCK_ENABLE,
            _REFERENCE_LOCK_VALUE,
            "reference-lock",
        ),
    )
    for required, enable_mask, value_mask, name in requirements:
        if not required:
            continue
        if not value & enable_mask:
            raise DifiTimeError(f"{name} state indicator is not enabled")
        if not value & value_mask:
            raise DifiTimeError(f"{name} state indicator is not asserted")


def _round_fraction(value: Fraction) -> int:
    if value < 0:
        return -_round_fraction(-value)
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


def _nonnegative_fraction(value: object, name: str) -> Fraction:
    if not isinstance(value, Fraction) or value < 0:
        raise DifiTimeError(f"{name} must be an exact non-negative Fraction")
    return value


def _require_observation_time(value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise DifiTimeError("observation time must be non-negative integer POSIX seconds")


__all__ = [
    "DifiTimeError",
    "DifiTimeProfile",
    "DopplerOwner",
    "DopplerOwnership",
    "EpochOffsetTable",
    "EpochSegment",
    "PICOSECONDS_PER_SECOND",
    "PreciseTimestamp",
    "SampleClockOrigin",
    "SampleIndexTimeline",
    "SampleSpan",
    "TimeQualityEvidence",
]

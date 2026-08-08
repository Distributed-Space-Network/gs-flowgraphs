"""DIFI epoch, clock-quality, sample-index, and Doppler ownership tests."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import pytest

from difi.codec import ReferencePoint, StandardContextPacket, Timestamp, TimestampType
from difi.timebase import (
    DifiTimeError,
    DifiTimeProfile,
    DopplerOwner,
    DopplerOwnership,
    EpochOffsetTable,
    EpochSegment,
    PreciseTimestamp,
    SampleClockOrigin,
    SampleIndexTimeline,
    TimeQualityEvidence,
)

_NOW = 2_000
_RATE = Fraction(1_000_000)
_WIRE_SECONDS = 2_000
_GOOD_STATE = 0xE00E0000


def _profile(**overrides: object) -> DifiTimeProfile:
    values: dict[str, object] = {
        "profile_id": "difi-v1.2.1-standard-flow-cs16-v1",
        "timestamp_kind": TimestampType.POSIX,
        "sample_rate_hz": _RATE,
        "max_uncertainty_picoseconds": 5_000,
        "max_evidence_age_seconds": 10,
        "max_calibration_age_seconds": 30,
    }
    values.update(overrides)
    return DifiTimeProfile(**values)  # type: ignore[arg-type]


def _quality(**overrides: object) -> TimeQualityEvidence:
    values: dict[str, object] = {
        "source_id": "xtrx0-rx0",
        "epoch_kind": TimestampType.POSIX,
        "sample_clock_origin": SampleClockOrigin.SDR_HARDWARE,
        "clock_generation": 4,
        "synchronized": True,
        "traceable": True,
        "sample_clock_locked_to_reference": True,
        "uncertainty_picoseconds": 2_000,
        "measured_at_posix_seconds": _NOW - 1,
        "valid_until_posix_seconds": _NOW + 5,
    }
    values.update(overrides)
    return TimeQualityEvidence(**values)  # type: ignore[arg-type]


def _context(**overrides: object) -> StandardContextPacket:
    values: dict[str, object] = {
        "stream_id": 7,
        "sequence": 0,
        "timestamp": Timestamp(TimestampType.POSIX, _WIRE_SECONDS, 0),
        "context_changed": True,
        "reference_point": ReferencePoint.IF,
        "bandwidth_hz": 200_000.0,
        "if_frequency_hz": 0.0,
        "rf_frequency_hz": 401_500_000.0,
        "if_band_offset_hz": 0.0,
        "reference_level_dbm": -20.0,
        "scaling_level_db": 0.0,
        "gain_stage_1_db": 0.0,
        "gain_stage_2_db": 12.5,
        "sample_rate_hz": float(_RATE),
        "timestamp_adjustment_fs": 0,
        "timestamp_calibration_time": _WIRE_SECONDS - 2,
        "state_event_indicator": _GOOD_STATE,
    }
    values.update(overrides)
    return StandardContextPacket(**values)  # type: ignore[arg-type]


def _epoch_table(*, valid_until: int = _NOW + 10) -> EpochOffsetTable:
    # At POSIX second 100 the common-scale offset advances by one.  Common
    # second 110 is therefore the leap instant which POSIX cannot represent.
    return EpochOffsetTable(
        "iers-test-1",
        valid_until,
        (
            EpochSegment(TimestampType.POSIX, 0, 100, 10),
            EpochSegment(TimestampType.POSIX, 100, 1 << 32, 11),
            EpochSegment(TimestampType.UTC, 0, 1 << 32, 10),
            EpochSegment(TimestampType.GPS, 0, 1 << 32, 20),
        ),
    )


def test_precise_timestamp_round_trip_and_subpicosecond_tolerance() -> None:
    wire = Timestamp(TimestampType.POSIX, 42, 123)
    assert PreciseTimestamp.from_wire(wire).to_wire() == wire
    value = PreciseTimestamp(TimestampType.POSIX, Fraction(42_000_000_000_123_500, 1_000))
    assert value.to_wire().fractional_picoseconds == 124
    with pytest.raises(DifiTimeError, match="wire tolerance"):
        value.to_wire(tolerance_picoseconds=Fraction(1, 4))


def test_epoch_conversion_uses_explicit_origin_offsets_and_round_trips() -> None:
    table = _epoch_table()
    gps = PreciseTimestamp(TimestampType.GPS, Fraction(50_000_000_000_000))
    utc = table.convert(gps, TimestampType.UTC, observed_posix_seconds=_NOW)
    assert utc == PreciseTimestamp(TimestampType.UTC, Fraction(60_000_000_000_000))
    assert table.convert(utc, TimestampType.GPS, observed_posix_seconds=_NOW) == gps


def test_epoch_conversion_rejects_unrepresentable_posix_leap_instant() -> None:
    table = _epoch_table()
    leap = PreciseTimestamp(TimestampType.UTC, Fraction(100_000_000_000_000))
    with pytest.raises(DifiTimeError, match="not representable"):
        table.convert(leap, TimestampType.POSIX, observed_posix_seconds=_NOW)


def test_epoch_conversion_rejects_expired_table_before_conversion() -> None:
    table = _epoch_table(valid_until=_NOW - 1)
    value = PreciseTimestamp(TimestampType.UTC, Fraction(50_000_000_000_000))
    with pytest.raises(DifiTimeError, match="expired"):
        table.convert(value, TimestampType.GPS, observed_posix_seconds=_NOW)


def test_epoch_table_rejects_overlap_and_missing_epoch() -> None:
    with pytest.raises(DifiTimeError, match="must describe"):
        EpochOffsetTable(
            "bad",
            _NOW,
            (EpochSegment(TimestampType.POSIX, 0, 10, 0),),
        )


def test_epoch_table_rejects_unbounded_segments_and_offsets() -> None:
    segment = EpochSegment(TimestampType.POSIX, 0, 1, 0)
    with pytest.raises(DifiTimeError, match="bounded immutable"):
        EpochOffsetTable("too-many", _NOW, (segment,) * 1_025)
    with pytest.raises(DifiTimeError, match="arithmetic bound"):
        EpochSegment(TimestampType.UTC, 0, 1, (1 << 40) + 1)
    with pytest.raises(DifiTimeError, match="overlap"):
        EpochOffsetTable(
            "bad",
            _NOW,
            (
                EpochSegment(TimestampType.POSIX, 0, 10, 0),
                EpochSegment(TimestampType.POSIX, 9, 20, 0),
                EpochSegment(TimestampType.UTC, 0, 20, 0),
                EpochSegment(TimestampType.GPS, 0, 20, 0),
            ),
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"synchronized": False}, "not synchronized"),
        ({"traceable": False}, "not traceable"),
        ({"sample_clock_locked_to_reference": False}, "sample clock is not locked"),
        ({"sample_clock_origin": SampleClockOrigin.HOST_ESTIMATE}, "host clock discipline"),
        ({"uncertainty_picoseconds": 5_001}, "uncertainty"),
        ({"measured_at_posix_seconds": _NOW + 1}, "from the future"),
        ({"valid_until_posix_seconds": _NOW - 1}, "expired"),
        ({"measured_at_posix_seconds": _NOW - 11}, "stale"),
        ({"epoch_kind": TimestampType.UTC}, "epoch"),
    ],
)
def test_quality_fail_closed_cases(overrides: dict[str, object], message: str) -> None:
    quality = _quality(**overrides)
    with pytest.raises(DifiTimeError, match=message):
        _profile().validate_quality(quality, observed_posix_seconds=_NOW)


def test_quality_allows_explicit_profile_opt_out_of_hardware_and_traceability() -> None:
    profile = _profile(
        require_hardware_sample_timestamps=False,
        require_traceable_time=False,
    )
    quality = _quality(
        sample_clock_origin=SampleClockOrigin.HOST_ESTIMATE,
        traceable=False,
    )
    profile.validate_quality(quality, observed_posix_seconds=_NOW)


@pytest.mark.parametrize(
    "sample_rate",
    [Fraction(100_000_000_001), Fraction(1, (1 << 20) + 1)],
)
def test_profile_rejects_unbounded_sample_rate_arithmetic(sample_rate: Fraction) -> None:
    with pytest.raises(DifiTimeError, match="bounded positive Fraction"):
        _profile(sample_rate_hz=sample_rate)


def test_profile_rejects_more_than_one_second_timestamp_tolerance() -> None:
    with pytest.raises(DifiTimeError, match="must not exceed one second"):
        _profile(timestamp_tolerance_picoseconds=Fraction(1_000_000_000_001))


def test_sample_timeline_maps_gaps_without_compressing_source_index() -> None:
    timeline = SampleIndexTimeline(_profile())
    timeline.accept_context(_context(), _quality(), observed_posix_seconds=_NOW)
    first = timeline.map_packet(
        Timestamp(TimestampType.POSIX, _WIRE_SECONDS + 1, 0),
        4,
        observed_posix_seconds=_NOW,
    )
    after_gap = timeline.map_packet(
        Timestamp(TimestampType.POSIX, _WIRE_SECONDS + 1, 10_000_000),
        4,
        observed_posix_seconds=_NOW,
    )
    assert first.source_sample_index == 0
    assert after_gap.source_sample_index == 10
    assert timeline.timestamp_for_sample(10) == after_gap.timestamp


def test_nonintegral_sample_period_maps_with_exact_fraction_and_wire_tolerance() -> None:
    profile = _profile(sample_rate_hz=Fraction(44_100))
    timeline = SampleIndexTimeline(profile)
    timeline.accept_context(
        _context(sample_rate_hz=44_100.0, bandwidth_hz=40_000.0),
        _quality(),
        observed_posix_seconds=_NOW,
    )
    timeline.map_packet(
        Timestamp(TimestampType.POSIX, _WIRE_SECONDS + 1, 0),
        1,
        observed_posix_seconds=_NOW,
    )
    next_span = timeline.map_packet(
        Timestamp(TimestampType.POSIX, _WIRE_SECONDS + 1, 22_675_737),
        1,
        observed_posix_seconds=_NOW,
    )
    assert next_span.source_sample_index == 1
    assert timeline.timestamp_for_sample(1).total_picoseconds == Fraction(
        (_WIRE_SECONDS + 1) * 1_000_000_000_000 * 44_100 + 1_000_000_000_000,
        44_100,
    )


def test_context_adjustment_is_exact_and_effectivity_uses_source_time_not_arrival() -> None:
    timeline = SampleIndexTimeline(_profile())
    context = _context(timestamp_adjustment_fs=500)
    timeline.accept_context(context, _quality(), observed_posix_seconds=_NOW)
    with pytest.raises(DifiTimeError, match="predates context effectivity"):
        timeline.map_packet(
            Timestamp(TimestampType.POSIX, _WIRE_SECONDS - 1, 999_999_999_999),
            1,
            observed_posix_seconds=_NOW,
        )
    span = timeline.map_packet(
        Timestamp(TimestampType.POSIX, _WIRE_SECONDS, 0),
        1,
        observed_posix_seconds=_NOW,
    )
    assert span.timestamp.total_picoseconds.denominator == 2


def test_identical_context_refresh_does_not_move_effectivity_or_reset_anchor() -> None:
    timeline = SampleIndexTimeline(_profile())
    context = _context()
    timeline.accept_context(context, _quality(), observed_posix_seconds=_NOW)
    timeline.map_packet(
        Timestamp(TimestampType.POSIX, _WIRE_SECONDS + 1, 0),
        4,
        observed_posix_seconds=_NOW,
    )
    refreshed = replace(context, timestamp=Timestamp(TimestampType.POSIX, _WIRE_SECONDS + 2, 0))
    timeline.accept_context(refreshed, _quality(), observed_posix_seconds=_NOW)
    span = timeline.map_packet(
        Timestamp(TimestampType.POSIX, _WIRE_SECONDS + 1, 4_000_000),
        4,
        observed_posix_seconds=_NOW,
    )
    assert span.source_sample_index == 4
    assert span.generation == 0


def test_clock_generation_change_resets_source_anchor() -> None:
    timeline = SampleIndexTimeline(_profile())
    context = _context()
    timeline.accept_context(context, _quality(), observed_posix_seconds=_NOW)
    timeline.map_packet(
        Timestamp(TimestampType.POSIX, _WIRE_SECONDS + 1, 0),
        4,
        observed_posix_seconds=_NOW,
    )
    timeline.accept_context(
        context,
        _quality(clock_generation=5),
        observed_posix_seconds=_NOW,
    )
    span = timeline.map_packet(
        Timestamp(TimestampType.POSIX, _WIRE_SECONDS + 1, 4_000_000),
        4,
        observed_posix_seconds=_NOW,
    )
    assert span.source_sample_index == 0
    assert span.generation == 1


def test_restart_requires_fresh_context_and_quality_and_advances_generation() -> None:
    timeline = SampleIndexTimeline(_profile())
    timeline.accept_context(_context(), _quality(), observed_posix_seconds=_NOW)
    timeline.restart()
    assert timeline.generation == 1
    assert not timeline.established
    with pytest.raises(DifiTimeError, match="no valid context"):
        timeline.map_packet(
            Timestamp(TimestampType.POSIX, _WIRE_SECONDS + 1, 0),
            1,
            observed_posix_seconds=_NOW,
        )


@pytest.mark.parametrize(
    ("context", "message"),
    [
        (_context(timestamp=Timestamp(TimestampType.UTC, _WIRE_SECONDS, 0)), "epoch"),
        (_context(sample_rate_hz=2_000_000.0), "sample rate"),
        (_context(timestamp_calibration_time=0), "absent"),
        (_context(timestamp_calibration_time=_WIRE_SECONDS + 1), "future"),
        (_context(timestamp_calibration_time=_WIRE_SECONDS - 31), "stale"),
        (_context(state_event_indicator=0), "calibrated-time state indicator is not enabled"),
        (
            _context(state_event_indicator=0xE0000000),
            "calibrated-time state indicator is not asserted",
        ),
    ],
)
def test_context_contract_rejects_invalid_timing(
    context: StandardContextPacket, message: str
) -> None:
    with pytest.raises(DifiTimeError, match=message):
        SampleIndexTimeline(_profile()).accept_context(
            context, _quality(), observed_posix_seconds=_NOW
        )


def test_timing_change_requires_context_change_indicator() -> None:
    timeline = SampleIndexTimeline(_profile())
    context = _context()
    timeline.accept_context(context, _quality(), observed_posix_seconds=_NOW)
    silently_changed = replace(
        context,
        context_changed=False,
        timestamp_adjustment_fs=1_000,
    )
    with pytest.raises(DifiTimeError, match="without the context-change indicator"):
        timeline.accept_context(silently_changed, _quality(), observed_posix_seconds=_NOW)
    assert timeline.generation == 0


def test_off_grid_timestamp_is_rejected() -> None:
    timeline = SampleIndexTimeline(_profile(timestamp_tolerance_picoseconds=Fraction(0)))
    timeline.accept_context(_context(), _quality(), observed_posix_seconds=_NOW)
    timeline.map_packet(
        Timestamp(TimestampType.POSIX, _WIRE_SECONDS + 1, 0),
        1,
        observed_posix_seconds=_NOW,
    )
    with pytest.raises(DifiTimeError, match="sample grid"):
        timeline.map_packet(
            Timestamp(TimestampType.POSIX, _WIRE_SECONDS + 1, 1_000_001),
            1,
            observed_posix_seconds=_NOW,
        )


@pytest.mark.parametrize(
    ("owner", "producer", "consumer"),
    [
        (DopplerOwner.NONE, False, False),
        (DopplerOwner.PRODUCER, True, False),
        (DopplerOwner.CONSUMER, False, True),
    ],
)
def test_doppler_owner_accepts_exactly_the_selected_path(
    owner: DopplerOwner, producer: bool, consumer: bool
) -> None:
    DopplerOwnership(owner).validate(
        producer_applies=producer,
        consumer_applies=consumer,
    )


def test_doppler_owner_rejects_double_and_missing_or_wrong_correction() -> None:
    with pytest.raises(DifiTimeError, match="double Doppler"):
        DopplerOwnership(DopplerOwner.CONSUMER).validate(
            producer_applies=True,
            consumer_applies=True,
        )
    with pytest.raises(DifiTimeError, match="realized path is none"):
        DopplerOwnership(DopplerOwner.CONSUMER).validate(
            producer_applies=False,
            consumer_applies=False,
        )
    with pytest.raises(DifiTimeError, match="realized path is producer"):
        DopplerOwnership(DopplerOwner.CONSUMER).validate(
            producer_applies=True,
            consumer_applies=False,
        )

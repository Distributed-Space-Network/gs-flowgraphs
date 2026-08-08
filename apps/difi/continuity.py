"""Append-only DIFI continuity journal and bounded offline replay validation."""

from __future__ import annotations

import json
import math
import os
import re
import threading
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO

from .codec import Timestamp, TimestampType
from .stream import AcceptedSamples, StreamEvent, StreamEventKind, StreamPolicy, StreamUpdate
from .transport import UdpPeer

JOURNAL_SCHEMA = "gs-difi-cf32-events-v1"
_JOURNAL_SUFFIX = ".cf32.events.jsonl"
_MAX_LINE_BYTES = 16 * 1024
_MAX_DETAIL_CHARS = 1_024
_DEFAULT_MAX_FILE_BYTES = 64 * 1024 * 1024
_DEFAULT_MAX_RECORDS = 1_000_000
_HEX_256 = re.compile(r"[0-9a-f]{64}\Z")
_PICOSECONDS_PER_SECOND = 1_000_000_000_000
_CONTEXT_SET_KINDS = {
    StreamEventKind.CONTEXT_ESTABLISHED,
    StreamEventKind.CONTEXT_REFRESHED,
    StreamEventKind.CONTEXT_CHANGED,
}
_CONTEXT_CLEAR_KINDS = {StreamEventKind.CONTEXT_EXPIRED, StreamEventKind.RESTART}
_DISCONTINUITY_KINDS = {
    StreamEventKind.AMBIGUOUS,
    StreamEventKind.CONTEXT_CHANGED,
    StreamEventKind.CONTEXT_EXPIRED,
    StreamEventKind.GAP,
    StreamEventKind.RESTART,
}


class ContinuityJournalError(ValueError):
    """Journal creation, serialization, replay, or artifact validation failed."""


@dataclass(frozen=True, slots=True)
class ReplayedSampleSpan:
    order: int
    output_sample_offset: int
    sample_count: int
    sample_rate_hz: float
    source_timestamp: Timestamp
    generation: int
    context_hash: str
    source_payload_bytes: int


@dataclass(frozen=True, slots=True)
class ReplayedEvent:
    order: int
    stream_event_order: int
    kind: StreamEventKind
    output_sample_offset: int
    source_timestamp: Timestamp | None
    generation: int
    missing_samples: int | None
    missing_packets: int | None
    context_hash: str | None
    detail: str


@dataclass(frozen=True, slots=True)
class ReplayTimeline:
    schema: str
    session_id: str
    peer: UdpPeer
    stream_id: int
    output_samples: int
    sample_spans: tuple[ReplayedSampleSpan, ...]
    events: tuple[ReplayedEvent, ...]


class ContinuityJournal:
    """Create one exclusive append-only event journal for a CF32 artifact."""

    def __init__(
        self,
        path: Path,
        policy: StreamPolicy,
        *,
        max_file_bytes: int = _DEFAULT_MAX_FILE_BYTES,
    ) -> None:
        self.path = _validate_journal_path(path, must_exist=False)
        self.policy = policy
        if (
            not isinstance(max_file_bytes, int)
            or isinstance(max_file_bytes, bool)
            or max_file_bytes < 1
        ):
            raise ContinuityJournalError("max_file_bytes must be a positive integer")
        self._max_file_bytes = max_file_bytes
        self._bytes_written = 0
        self._lock = threading.Lock()
        self._closed = False
        self._record_order = 0
        self._next_output_sample = 0
        self._last_event_order = 0
        self._last_record_output_offset = 0
        self._last_generation = 0
        self._active_context_hash: str | None = None
        self._discontinuities: dict[tuple[int, int], ReplayedEvent] = {}
        self._previous_span: ReplayedSampleSpan | None = None
        try:
            self._file: BinaryIO = self.path.open("xb")
        except OSError as exc:
            raise ContinuityJournalError(
                f"cannot exclusively create continuity journal: {exc}"
            ) from exc
        try:
            self._write_records(
                [
                    {
                        "schema": JOURNAL_SCHEMA,
                        "record": "header",
                        "order": 0,
                        "session_id": policy.session_id,
                        "peer_host": policy.peer.host,
                        "peer_port": policy.peer.port,
                        "stream_id": policy.stream_id,
                        "output_format": "cf32-le",
                        "output_bytes_per_sample": 8,
                        "source_format": "cs16-be",
                        "source_bytes_per_sample": 4,
                    }
                ]
            )
        except BaseException:
            self._file.close()
            self.path.unlink(missing_ok=True)
            raise

    def append_update(self, update: StreamUpdate) -> int:
        """Append all events/sample spans in deterministic output-offset order."""

        with self._lock:
            self._require_open()
            entries: list[tuple[int, int, int, dict[str, object]]] = []
            for event in update.events:
                record = self._event_record(event)
                entries.append((event.output_sample_offset, 0, event.order, record))
            for index, sample in enumerate(update.samples):
                record = self._sample_record(sample)
                entries.append((sample.output_sample_offset, 1, index, record))
            entries.sort(key=lambda entry: entry[:3])

            records: list[dict[str, object]] = []
            prospective_record_order = self._record_order
            prospective_next = self._next_output_sample
            prospective_event_order = self._last_event_order
            prospective_last_offset = self._last_record_output_offset
            prospective_generation = self._last_generation
            prospective_context_hash = self._active_context_hash
            prospective_discontinuities = dict(self._discontinuities)
            prospective_previous_span = self._previous_span
            for output_offset, _priority, _tie, record in entries:
                if output_offset < prospective_last_offset:
                    raise ContinuityJournalError("journal output offsets must not regress")
                if output_offset > prospective_next:
                    raise ContinuityJournalError(
                        "journal update references an output offset beyond recorded samples"
                    )
                prospective_record_order += 1
                record["order"] = prospective_record_order
                generation = int(record["generation"])
                if generation < prospective_generation:
                    raise ContinuityJournalError("journal generation must not regress")
                prospective_generation = generation
                if record["record"] == "samples":
                    if output_offset != prospective_next:
                        raise ContinuityJournalError(
                            "sample spans must be contiguous in CF32 output order"
                        )
                    prospective_next += int(record["sample_count"])
                    span = _replay_sample(record, prospective_record_order)
                    if prospective_context_hash != span.context_hash:
                        raise ContinuityJournalError("sample span has no matching active context")
                    if prospective_previous_span is not None:
                        _require_stable_rate_for_context(prospective_previous_span, span)
                        if span.generation == prospective_previous_span.generation:
                            _require_contiguous_source_time(prospective_previous_span, span)
                        else:
                            discontinuity = prospective_discontinuities.get(
                                (span.output_sample_offset, span.generation)
                            )
                            _require_generation_discontinuity(
                                prospective_previous_span, span, discontinuity
                            )
                    prospective_previous_span = span
                else:
                    stream_order = int(record["stream_event_order"])
                    if stream_order <= prospective_event_order:
                        raise ContinuityJournalError(
                            "stream event order must increase monotonically"
                        )
                    prospective_event_order = stream_order
                    event = _replay_event(record, prospective_record_order)
                    prospective_context_hash = _updated_context_hash(
                        prospective_context_hash, event
                    )
                    if event.kind in _DISCONTINUITY_KINDS:
                        prospective_discontinuities[
                            (event.output_sample_offset, event.generation)
                        ] = event
                prospective_last_offset = output_offset
                records.append(record)
            if records:
                try:
                    self._write_records(records)
                except BaseException:
                    self._closed = True
                    self._file.close()
                    raise
                self._record_order = prospective_record_order
                self._next_output_sample = prospective_next
                self._last_event_order = prospective_event_order
                self._last_record_output_offset = prospective_last_offset
                self._last_generation = prospective_generation
                self._active_context_hash = prospective_context_hash
                self._discontinuities = prospective_discontinuities
                self._previous_span = prospective_previous_span
            return len(records)

    def sync(self) -> None:
        with self._lock:
            self._require_open()
            self._file.flush()
            os.fsync(self._file.fileno())

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._file.flush()
            self._file.close()
            self._closed = True

    def __enter__(self) -> ContinuityJournal:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def _sample_record(self, sample: AcceptedSamples) -> dict[str, object]:
        _validate_context_hash(sample.context_hash, required=True)
        output_offset = _bounded_int(
            sample.output_sample_offset, 0, (1 << 63) - 1, "output_sample_offset"
        )
        sample_count = _bounded_int(sample.sample_count, 1, (1 << 63) - 1, "sample_count")
        sample_rate_hz = _positive_finite_float(sample.sample_rate_hz, "sample_rate_hz")
        generation = _bounded_int(sample.generation, 0, (1 << 63) - 1, "generation")
        if not isinstance(sample.payload, bytes) or len(sample.payload) != sample_count * 4:
            raise ContinuityJournalError("sample span payload/count is inconsistent")
        return {
            "schema": JOURNAL_SCHEMA,
            "record": "samples",
            "output_sample_offset": output_offset,
            "sample_count": sample_count,
            "sample_rate_hz": sample_rate_hz,
            "source_payload_bytes": len(sample.payload),
            "source_timestamp": _timestamp_record(sample.source_timestamp),
            "generation": generation,
            "context_hash": sample.context_hash,
        }

    def _event_record(self, event: StreamEvent) -> dict[str, object]:
        if not isinstance(event.kind, StreamEventKind):
            raise ContinuityJournalError("stream event kind is invalid")
        event_order = _bounded_int(event.order, 1, (1 << 63) - 1, "stream_event_order")
        output_offset = _bounded_int(
            event.output_sample_offset, 0, (1 << 63) - 1, "output_sample_offset"
        )
        generation = _bounded_int(event.generation, 0, (1 << 63) - 1, "generation")
        missing_samples = _optional_nonnegative_int(event.missing_samples, "missing_samples")
        missing_packets = _optional_nonnegative_int(event.missing_packets, "missing_packets")
        if not isinstance(event.detail, str) or len(event.detail) > _MAX_DETAIL_CHARS:
            raise ContinuityJournalError("stream event detail exceeds the journal bound")
        _validate_context_hash(event.context_hash, required=False)
        source_timestamp = _event_timestamp_record(event)
        return {
            "schema": JOURNAL_SCHEMA,
            "record": "event",
            "stream_event_order": event_order,
            "event_kind": event.kind.value,
            "output_sample_offset": output_offset,
            "source_timestamp": source_timestamp,
            "generation": generation,
            "missing_samples": missing_samples,
            "missing_packets": missing_packets,
            "context_hash": event.context_hash,
            "detail": event.detail,
        }

    def _write_records(self, records: list[dict[str, object]]) -> None:
        encoded: list[bytes] = []
        for record in records:
            line = (
                json.dumps(
                    record,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                    allow_nan=False,
                ).encode("ascii")
                + b"\n"
            )
            if len(line) > _MAX_LINE_BYTES:
                raise ContinuityJournalError("serialized journal record exceeds the line bound")
            encoded.append(line)
        payload = b"".join(encoded)
        if self._bytes_written + len(payload) > self._max_file_bytes:
            raise ContinuityJournalError("continuity journal reached its configured file bound")
        written = self._file.write(payload)
        if written != len(payload):
            raise ContinuityJournalError(f"short journal write: {written}/{len(payload)} bytes")
        self._bytes_written += written
        self._file.flush()

    def _require_open(self) -> None:
        if self._closed:
            raise ContinuityJournalError("continuity journal is closed")


def replay_journal(
    path: Path,
    *,
    max_file_bytes: int = _DEFAULT_MAX_FILE_BYTES,
    max_records: int = _DEFAULT_MAX_RECORDS,
) -> ReplayTimeline:
    """Parse and validate an event journal with bounded file, line, and record work."""

    journal_path = _validate_journal_path(path, must_exist=True)
    if (
        not isinstance(max_file_bytes, int)
        or isinstance(max_file_bytes, bool)
        or max_file_bytes < 1
    ):
        raise ContinuityJournalError("max_file_bytes must be a positive integer")
    if not isinstance(max_records, int) or isinstance(max_records, bool) or max_records < 1:
        raise ContinuityJournalError("max_records must be a positive integer")
    size = journal_path.stat().st_size
    if size > max_file_bytes:
        raise ContinuityJournalError("continuity journal exceeds the configured file bound")

    header: dict[str, object] | None = None
    sample_spans: list[ReplayedSampleSpan] = []
    events: list[ReplayedEvent] = []
    expected_order = 0
    next_output_sample = 0
    last_event_order = 0
    last_generation = 0
    last_output_offset = 0
    active_context_hash: str | None = None
    discontinuities: dict[tuple[int, int], ReplayedEvent] = {}
    previous_span: ReplayedSampleSpan | None = None
    with journal_path.open("rb") as source:
        while True:
            raw = source.readline(_MAX_LINE_BYTES + 1)
            if not raw:
                break
            if len(raw) > _MAX_LINE_BYTES or not raw.endswith(b"\n"):
                raise ContinuityJournalError("journal line is oversized or unterminated")
            try:
                record = json.loads(raw.decode("ascii"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ContinuityJournalError("journal contains invalid bounded ASCII JSON") from exc
            if not isinstance(record, dict):
                raise ContinuityJournalError("journal record must be a JSON object")
            if record.get("schema") != JOURNAL_SCHEMA:
                raise ContinuityJournalError("journal schema is missing or unsupported")
            if record.get("order") != expected_order:
                raise ContinuityJournalError("journal record order is not contiguous")
            expected_order += 1
            if expected_order - 1 > max_records:
                raise ContinuityJournalError("journal exceeds the configured record bound")
            record_type = record.get("record")
            if expected_order == 1:
                if record_type != "header":
                    raise ContinuityJournalError("journal must begin with exactly one header")
                _validate_header(record)
                header = record
                continue
            if record_type == "header":
                raise ContinuityJournalError("journal contains a duplicate header")
            generation = _bounded_int(record.get("generation"), 0, (1 << 63) - 1, "generation")
            if generation < last_generation:
                raise ContinuityJournalError("journal generation regressed")
            last_generation = generation
            output_offset = _bounded_int(
                record.get("output_sample_offset"), 0, (1 << 63) - 1, "output_sample_offset"
            )
            if output_offset > next_output_sample:
                raise ContinuityJournalError("journal record skips unrecorded CF32 output")
            if output_offset < last_output_offset:
                raise ContinuityJournalError("journal output offsets regressed")
            last_output_offset = output_offset
            if record_type == "samples":
                span = _replay_sample(record, expected_order - 1)
                if span.output_sample_offset != next_output_sample:
                    raise ContinuityJournalError(
                        "journal sample spans overlap or are noncontiguous"
                    )
                if active_context_hash != span.context_hash:
                    raise ContinuityJournalError("sample span has no matching active context")
                if previous_span is not None:
                    _require_stable_rate_for_context(previous_span, span)
                    if span.generation == previous_span.generation:
                        _require_contiguous_source_time(previous_span, span)
                    else:
                        discontinuity = discontinuities.get(
                            (span.output_sample_offset, span.generation)
                        )
                        _require_generation_discontinuity(previous_span, span, discontinuity)
                next_output_sample += span.sample_count
                sample_spans.append(span)
                previous_span = span
            elif record_type == "event":
                event = _replay_event(record, expected_order - 1)
                if event.stream_event_order <= last_event_order:
                    raise ContinuityJournalError("stream event order did not increase")
                last_event_order = event.stream_event_order
                events.append(event)
                active_context_hash = _updated_context_hash(active_context_hash, event)
                if event.kind in _DISCONTINUITY_KINDS:
                    discontinuities[(event.output_sample_offset, event.generation)] = event
            else:
                raise ContinuityJournalError("journal record type is unsupported")
    if header is None:
        raise ContinuityJournalError("continuity journal is empty")
    return ReplayTimeline(
        schema=JOURNAL_SCHEMA,
        session_id=str(header["session_id"]),
        peer=UdpPeer(str(header["peer_host"]), int(header["peer_port"])),
        stream_id=int(header["stream_id"]),
        output_samples=next_output_sample,
        sample_spans=tuple(sample_spans),
        events=tuple(events),
    )


def verify_cf32_artifact(path: Path, timeline: ReplayTimeline) -> None:
    """Require one little-endian CF32 complex sample (8 bytes) per journaled output sample."""

    artifact = Path(path)
    if artifact.is_symlink() or not artifact.is_file():
        raise ContinuityJournalError("CF32 artifact must be an existing regular non-symlink file")
    expected = timeline.output_samples * 8
    actual = artifact.stat().st_size
    if actual != expected:
        raise ContinuityJournalError(
            f"CF32 artifact size {actual} does not match journaled {expected} bytes"
        )


def _validate_journal_path(path: Path, *, must_exist: bool) -> Path:
    candidate = Path(path)
    if not candidate.name.endswith(_JOURNAL_SUFFIX):
        raise ContinuityJournalError(f"continuity journal must end with {_JOURNAL_SUFFIX}")
    if must_exist:
        if candidate.is_symlink() or not candidate.is_file():
            raise ContinuityJournalError("journal must be an existing regular non-symlink file")
    else:
        if candidate.exists():
            raise ContinuityJournalError(
                "continuity journal already exists; overwrite is forbidden"
            )
        if candidate.parent.is_symlink() or not candidate.parent.is_dir():
            raise ContinuityJournalError("journal parent must be an existing non-symlink directory")
    return candidate


def _timestamp_record(timestamp: Timestamp) -> dict[str, int]:
    return {
        "kind": int(timestamp.kind),
        "integer_seconds": timestamp.integer_seconds,
        "fractional_picoseconds": timestamp.fractional_picoseconds,
    }


def _event_timestamp_record(event: StreamEvent) -> dict[str, int] | None:
    if event.source_timestamp_ps is None:
        if event.source_timestamp_kind is not None:
            raise ContinuityJournalError("timestamp kind exists without a source timestamp")
        return None
    if event.source_timestamp_kind is None:
        raise ContinuityJournalError("source timestamp requires an explicit epoch kind")
    integer_seconds, fractional = divmod(event.source_timestamp_ps, _PICOSECONDS_PER_SECOND)
    return _timestamp_record(Timestamp(event.source_timestamp_kind, integer_seconds, fractional))


def _parse_timestamp(value: object, *, required: bool) -> Timestamp | None:
    if value is None and not required:
        return None
    if not isinstance(value, dict):
        raise ContinuityJournalError("source_timestamp must be an object")
    required_keys = {"kind", "integer_seconds", "fractional_picoseconds"}
    if set(value) != required_keys:
        raise ContinuityJournalError("source_timestamp has an unexpected shape")
    try:
        kind = TimestampType(value["kind"])
        return Timestamp(kind, value["integer_seconds"], value["fractional_picoseconds"])
    except (TypeError, ValueError) as exc:
        raise ContinuityJournalError("source_timestamp is invalid") from exc


def _validate_header(record: dict[str, object]) -> None:
    expected = {
        "schema",
        "record",
        "order",
        "session_id",
        "peer_host",
        "peer_port",
        "stream_id",
        "output_format",
        "output_bytes_per_sample",
        "source_format",
        "source_bytes_per_sample",
    }
    if set(record) != expected:
        raise ContinuityJournalError("journal header has an unexpected shape")
    if record["output_format"] != "cf32-le" or record["output_bytes_per_sample"] != 8:
        raise ContinuityJournalError("journal output format is unsupported")
    if record["source_format"] != "cs16-be" or record["source_bytes_per_sample"] != 4:
        raise ContinuityJournalError("journal source format is unsupported")
    session_id = record["session_id"]
    peer_host = record["peer_host"]
    if not isinstance(session_id, str) or not isinstance(peer_host, str):
        raise ContinuityJournalError("journal header identity fields must be strings")
    try:
        peer_port = _bounded_int(record["peer_port"], 1, 65_535, "peer_port")
        stream_id = _bounded_int(record["stream_id"], 0, 0xFFFFFFFF, "stream_id")
        StreamPolicy(session_id, UdpPeer(peer_host, peer_port), stream_id)
    except (TypeError, ValueError) as exc:
        raise ContinuityJournalError("journal header identity is invalid") from exc


def _replay_sample(record: dict[str, object], order: int) -> ReplayedSampleSpan:
    expected = {
        "schema",
        "record",
        "order",
        "output_sample_offset",
        "sample_count",
        "sample_rate_hz",
        "source_payload_bytes",
        "source_timestamp",
        "generation",
        "context_hash",
    }
    if set(record) != expected:
        raise ContinuityJournalError("sample journal record has an unexpected shape")
    sample_count = _bounded_int(record["sample_count"], 1, (1 << 63) - 1, "sample_count")
    sample_rate_hz = _positive_finite_float(record["sample_rate_hz"], "sample_rate_hz")
    payload_bytes = _bounded_int(
        record["source_payload_bytes"], 4, (1 << 63) - 1, "source_payload_bytes"
    )
    if payload_bytes != sample_count * 4:
        raise ContinuityJournalError("sample journal payload/count is inconsistent")
    context_hash = _validate_context_hash(record["context_hash"], required=True)
    timestamp = _parse_timestamp(record["source_timestamp"], required=True)
    assert timestamp is not None
    return ReplayedSampleSpan(
        order,
        _bounded_int(record["output_sample_offset"], 0, (1 << 63) - 1, "output_sample_offset"),
        sample_count,
        sample_rate_hz,
        timestamp,
        _bounded_int(record["generation"], 0, (1 << 63) - 1, "generation"),
        context_hash,
        payload_bytes,
    )


def _replay_event(record: dict[str, object], order: int) -> ReplayedEvent:
    expected = {
        "schema",
        "record",
        "order",
        "stream_event_order",
        "event_kind",
        "output_sample_offset",
        "source_timestamp",
        "generation",
        "missing_samples",
        "missing_packets",
        "context_hash",
        "detail",
    }
    if set(record) != expected:
        raise ContinuityJournalError("event journal record has an unexpected shape")
    try:
        kind = StreamEventKind(record["event_kind"])
    except (TypeError, ValueError) as exc:
        raise ContinuityJournalError("event kind is unsupported") from exc
    detail = record["detail"]
    if not isinstance(detail, str) or len(detail) > _MAX_DETAIL_CHARS:
        raise ContinuityJournalError("event detail is invalid or oversized")
    return ReplayedEvent(
        order,
        _bounded_int(record["stream_event_order"], 1, (1 << 63) - 1, "stream_event_order"),
        kind,
        _bounded_int(record["output_sample_offset"], 0, (1 << 63) - 1, "output_sample_offset"),
        _parse_timestamp(record["source_timestamp"], required=False),
        _bounded_int(record["generation"], 0, (1 << 63) - 1, "generation"),
        _optional_nonnegative_int(record["missing_samples"], "missing_samples"),
        _optional_nonnegative_int(record["missing_packets"], "missing_packets"),
        _validate_context_hash(record["context_hash"], required=False),
        detail,
    )


def _bounded_int(value: object, low: int, high: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ContinuityJournalError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _optional_nonnegative_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    return _bounded_int(value, 0, (1 << 63) - 1, name)


def _positive_finite_float(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ContinuityJournalError(f"{name} must be finite and positive")
    return float(value)


def _require_contiguous_source_time(
    previous: ReplayedSampleSpan, current: ReplayedSampleSpan
) -> None:
    if current.source_timestamp.kind is not previous.source_timestamp.kind:
        raise ContinuityJournalError("source timestamp epoch changed without a discontinuity")
    previous_ps = (
        previous.source_timestamp.integer_seconds * _PICOSECONDS_PER_SECOND
        + previous.source_timestamp.fractional_picoseconds
    )
    current_ps = (
        current.source_timestamp.integer_seconds * _PICOSECONDS_PER_SECOND
        + current.source_timestamp.fractional_picoseconds
    )
    expected = Fraction(previous_ps) + Fraction(
        previous.sample_count * _PICOSECONDS_PER_SECOND, 1
    ) / Fraction(str(previous.sample_rate_hz))
    if abs(Fraction(current_ps) - expected) > 1:
        raise ContinuityJournalError("source time gap was compressed without a discontinuity")


def _require_stable_rate_for_context(
    previous: ReplayedSampleSpan, current: ReplayedSampleSpan
) -> None:
    if (
        previous.context_hash == current.context_hash
        and previous.sample_rate_hz != current.sample_rate_hz
    ):
        raise ContinuityJournalError("sample rate changed under an unchanged context hash")


def _require_generation_discontinuity(
    previous: ReplayedSampleSpan,
    current: ReplayedSampleSpan,
    event: ReplayedEvent | None,
) -> None:
    if event is None:
        raise ContinuityJournalError(
            "sample generation changed without an ordered discontinuity event"
        )
    if event.kind is not StreamEventKind.GAP:
        return
    if event.source_timestamp != current.source_timestamp:
        raise ContinuityJournalError("gap event source timestamp does not match the resumed span")
    if event.missing_samples is None:
        return
    if current.source_timestamp.kind is not previous.source_timestamp.kind:
        raise ContinuityJournalError("gap changed source timestamp epoch")
    previous_ps = (
        previous.source_timestamp.integer_seconds * _PICOSECONDS_PER_SECOND
        + previous.source_timestamp.fractional_picoseconds
    )
    current_ps = (
        current.source_timestamp.integer_seconds * _PICOSECONDS_PER_SECOND
        + current.source_timestamp.fractional_picoseconds
    )
    expected = Fraction(previous_ps) + Fraction(
        previous.sample_count * _PICOSECONDS_PER_SECOND, 1
    ) / Fraction(str(previous.sample_rate_hz))
    missing = Fraction(current_ps) - expected
    represented = Fraction(event.missing_samples * _PICOSECONDS_PER_SECOND, 1) / Fraction(
        str(previous.sample_rate_hz)
    )
    if abs(missing - represented) > 1:
        raise ContinuityJournalError("gap missing-sample count does not match source timestamps")


def _updated_context_hash(current: str | None, event: ReplayedEvent) -> str | None:
    if event.kind in _CONTEXT_SET_KINDS:
        if event.context_hash is None:
            raise ContinuityJournalError("context event is missing its descriptor hash")
        return event.context_hash
    if event.kind in _CONTEXT_CLEAR_KINDS:
        return None
    return current


def _validate_context_hash(value: object, *, required: bool) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, str) or _HEX_256.fullmatch(value) is None:
        raise ContinuityJournalError("context_hash must be a lowercase SHA-256 hex value")
    return value


__all__ = [
    "JOURNAL_SCHEMA",
    "ContinuityJournal",
    "ContinuityJournalError",
    "ReplayTimeline",
    "ReplayedEvent",
    "ReplayedSampleSpan",
    "replay_journal",
    "verify_cf32_artifact",
]

"""Persistent DIFI CF32 continuity journal and bounded replay tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from difi.codec import (
    DataPacket,
    ReferencePoint,
    StandardContextPacket,
    Timestamp,
    TimestampType,
)
from difi.continuity import (
    JOURNAL_SCHEMA,
    ContinuityJournal,
    ContinuityJournalError,
    replay_journal,
    verify_cf32_artifact,
)
from difi.stream import (
    AcceptedSamples,
    DifiStreamState,
    StreamEvent,
    StreamEventKind,
    StreamPolicy,
    StreamUpdate,
)
from difi.transport import ReceivedPacket, StreamKey, UdpPeer

_PEER = UdpPeer("127.0.0.1", 42000)
_POLICY = StreamPolicy("journal-session", _PEER, 7, reorder_window_packets=2)
_CONTEXT_HASH = "a" * 64


def _timestamp(sample_index: int = 0) -> Timestamp:
    return Timestamp(TimestampType.POSIX, 100, sample_index * 1_000_000)


def _context() -> StandardContextPacket:
    return StandardContextPacket(
        stream_id=7,
        sequence=0,
        timestamp=_timestamp(),
        context_changed=True,
        reference_point=ReferencePoint.IF,
        bandwidth_hz=200_000.0,
        if_frequency_hz=0.0,
        rf_frequency_hz=401_500_000.0,
        if_band_offset_hz=0.0,
        reference_level_dbm=-20.0,
        scaling_level_db=0.0,
        gain_stage_1_db=0.0,
        gain_stage_2_db=0.0,
        sample_rate_hz=1_000_000.0,
    )


def _data(sequence: int, sample_index: int, *, fill: int = 0) -> DataPacket:
    return DataPacket(7, sequence, _timestamp(sample_index), bytes([fill]) * 16)


def _received(
    packet: DataPacket | StandardContextPacket, monotonic: float = 10.0
) -> ReceivedPacket:
    packet_class = 0 if isinstance(packet, DataPacket) else 1
    return ReceivedPacket(
        StreamKey("journal-session", _PEER, 7, 0, packet_class),
        packet,
        100,
        monotonic,
    )


def _journal_path(tmp_path: Path, name: str = "capture") -> Path:
    return tmp_path / f"{name}.cf32.events.jsonl"


def _simple_journal(tmp_path: Path) -> Path:
    path = _journal_path(tmp_path)
    state = DifiStreamState(_POLICY)
    with ContinuityJournal(path, _POLICY) as journal:
        journal.append_update(state.ingest(_received(_context())))
        journal.append_update(state.ingest(_received(_data(0, 0))))
    return path


def _two_sample_journal(tmp_path: Path, name: str = "two-samples") -> Path:
    path = _journal_path(tmp_path, name)
    state = DifiStreamState(_POLICY)
    with ContinuityJournal(path, _POLICY) as journal:
        journal.append_update(state.ingest(_received(_context())))
        journal.append_update(state.ingest(_received(_data(0, 0))))
        journal.append_update(state.ingest(_received(_data(1, 4))))
    return path


def _gap_journal(tmp_path: Path, name: str = "gap") -> Path:
    path = _journal_path(tmp_path, name)
    state = DifiStreamState(_POLICY)
    with ContinuityJournal(path, _POLICY) as journal:
        journal.append_update(state.ingest(_received(_context())))
        journal.append_update(state.ingest(_received(_data(0, 0))))
        journal.append_update(state.ingest(_received(_data(3, 12))))
        journal.append_update(state.flush_reorder())
    return path


def _load_lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="ascii").splitlines()]


def _write_lines(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n" for record in records
        ),
        encoding="ascii",
    )


def test_journal_replay_reconstructs_sample_spans_events_gaps_and_restart(tmp_path: Path) -> None:
    path = _journal_path(tmp_path)
    state = DifiStreamState(_POLICY)
    with ContinuityJournal(path, _POLICY) as journal:
        assert journal.append_update(state.ingest(_received(_context()))) == 1
        assert journal.append_update(state.ingest(_received(_data(0, 0)))) == 1
        assert journal.append_update(state.ingest(_received(_data(2, 8, fill=2)))) == 0
        assert journal.append_update(state.ingest(_received(_data(1, 4, fill=1)))) == 3
        assert journal.append_update(state.ingest(_received(_data(5, 20, fill=5)))) == 0
        assert journal.append_update(state.flush_reorder()) == 2
        assert journal.append_update(state.restart("receiver restarted")) == 1
        journal.sync()

    timeline = replay_journal(path)
    assert timeline.schema == JOURNAL_SCHEMA
    assert timeline.session_id == "journal-session"
    assert timeline.peer == _PEER
    assert timeline.stream_id == 7
    assert timeline.output_samples == 16
    assert [span.output_sample_offset for span in timeline.sample_spans] == [0, 4, 8, 12]
    assert {span.sample_rate_hz for span in timeline.sample_spans} == {1_000_000.0}
    assert [span.source_timestamp.fractional_picoseconds for span in timeline.sample_spans] == [
        0,
        4_000_000,
        8_000_000,
        20_000_000,
    ]
    assert [event.kind for event in timeline.events] == [
        StreamEventKind.CONTEXT_ESTABLISHED,
        StreamEventKind.REORDERED,
        StreamEventKind.GAP,
        StreamEventKind.RESTART,
    ]
    gap = timeline.events[2]
    assert gap.output_sample_offset == 12
    assert gap.missing_samples == 8
    assert gap.missing_packets == 2
    assert gap.generation == 1
    assert timeline.events[-1].source_timestamp is None
    assert timeline.events[-1].generation == 2

    artifact = tmp_path / "capture.cf32"
    artifact.write_bytes(bytes(timeline.output_samples * 8))
    verify_cf32_artifact(artifact, timeline)


def test_journal_is_exclusive_suffix_constrained_and_closed_state_is_final(tmp_path: Path) -> None:
    with pytest.raises(ContinuityJournalError, match="must end"):
        ContinuityJournal(tmp_path / "events.jsonl", _POLICY)

    path = _journal_path(tmp_path)
    journal = ContinuityJournal(path, _POLICY)
    journal.close()
    journal.close()
    with pytest.raises(ContinuityJournalError, match="closed"):
        journal.append_update(StreamUpdate())
    with pytest.raises(ContinuityJournalError, match="already exists"):
        ContinuityJournal(path, _POLICY)


def test_journal_enforces_its_file_bound_while_writing(tmp_path: Path) -> None:
    reference = _journal_path(tmp_path, "reference")
    with ContinuityJournal(reference, _POLICY):
        pass
    header_bytes = reference.stat().st_size

    bounded = _journal_path(tmp_path, "bounded")
    journal = ContinuityJournal(bounded, _POLICY, max_file_bytes=header_bytes + 1)
    update = DifiStreamState(_POLICY).ingest(_received(_context()))
    with pytest.raises(ContinuityJournalError, match="file bound"):
        journal.append_update(update)
    assert bounded.stat().st_size == header_bytes

    too_small = _journal_path(tmp_path, "too-small")
    with pytest.raises(ContinuityJournalError, match="file bound"):
        ContinuityJournal(too_small, _POLICY, max_file_bytes=1)
    assert not too_small.exists()


def test_writer_rejects_noncontiguous_samples_oversized_detail_and_missing_epoch(
    tmp_path: Path,
) -> None:
    path = _journal_path(tmp_path)
    sample = AcceptedSamples(
        bytes(4),
        1,
        1_000_000.0,
        1,
        _timestamp(),
        0,
        _CONTEXT_HASH,
    )
    with ContinuityJournal(path, _POLICY) as journal:
        with pytest.raises(ContinuityJournalError, match="beyond recorded"):
            journal.append_update(StreamUpdate(samples=(sample,)))
        oversized = StreamEvent(
            1,
            StreamEventKind.RESTART,
            0,
            0,
            None,
            detail="x" * 1_025,
        )
        with pytest.raises(ContinuityJournalError, match="detail"):
            journal.append_update(StreamUpdate(events=(oversized,)))
        missing_epoch = StreamEvent(
            2,
            StreamEventKind.GAP,
            0,
            0,
            100_000_000_000_000,
            source_timestamp_kind=None,
        )
        with pytest.raises(ContinuityJournalError, match="epoch"):
            journal.append_update(StreamUpdate(events=(missing_epoch,)))


def test_rejected_multi_record_append_does_not_advance_journal_state(tmp_path: Path) -> None:
    path = _journal_path(tmp_path)
    event = StreamEvent(1, StreamEventKind.RESTART, 0, 0, None, detail="valid first record")
    invalid_sample = AcceptedSamples(bytes(4), 1, 1_000_000.0, 1, _timestamp(), 0, _CONTEXT_HASH)
    with ContinuityJournal(path, _POLICY) as journal:
        with pytest.raises(ContinuityJournalError, match="beyond recorded"):
            journal.append_update(StreamUpdate(samples=(invalid_sample,), events=(event,)))
        assert journal.append_update(StreamUpdate(events=(event,))) == 1

    records = _load_lines(path)
    assert [record["order"] for record in records] == [0, 1]
    assert replay_journal(path).events[0].detail == "valid first record"


def test_writer_rejects_compressed_source_time_before_persisting(tmp_path: Path) -> None:
    path = _journal_path(tmp_path)
    state = DifiStreamState(_POLICY)
    with ContinuityJournal(path, _POLICY) as journal:
        journal.append_update(state.ingest(_received(_context())))
        journal.append_update(state.ingest(_received(_data(0, 0))))
        assert state.context_hash is not None
        compressed = AcceptedSamples(
            bytes(4),
            1,
            1_000_000.0,
            4,
            _timestamp(5),
            0,
            state.context_hash,
        )
        with pytest.raises(ContinuityJournalError, match="compressed"):
            journal.append_update(StreamUpdate(samples=(compressed,)))

    records = _load_lines(path)
    assert [record["order"] for record in records] == [0, 1, 2]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda lines: lines[1].update(order=2), "order"),
        (lambda lines: lines[1].update(output_sample_offset=1), "skips"),
        (lambda lines: lines[1].update(context_hash="A" * 64), "context_hash"),
        (lambda lines: lines[1].update(generation=-1), "generation"),
        (lambda lines: lines[1].update(extra=True), "unexpected shape"),
        (lambda lines: lines[0].update(peer_port="42000"), "header identity"),
    ],
)
def test_replay_rejects_tampered_shape_order_offset_hash_generation_and_header_types(
    tmp_path: Path, mutation: object, message: str
) -> None:
    path = _simple_journal(tmp_path)
    lines = _load_lines(path)
    mutation(lines)  # type: ignore[operator]
    _write_lines(path, lines)
    with pytest.raises(ContinuityJournalError, match=message):
        replay_journal(path)


def test_replay_rejects_invalid_json_oversized_line_and_resource_caps(tmp_path: Path) -> None:
    invalid = _journal_path(tmp_path, "invalid")
    invalid.write_bytes(b"not-json\n")
    with pytest.raises(ContinuityJournalError, match="invalid"):
        replay_journal(invalid)

    oversized = _journal_path(tmp_path, "oversized")
    oversized.write_bytes(b"{" + b"x" * (16 * 1024) + b"}\n")
    with pytest.raises(ContinuityJournalError, match="oversized"):
        replay_journal(oversized)

    path = _simple_journal(tmp_path)
    with pytest.raises(ContinuityJournalError, match="file bound"):
        replay_journal(path, max_file_bytes=1)
    with pytest.raises(ContinuityJournalError, match="record bound"):
        replay_journal(path, max_records=1)


def test_replay_rejects_compressed_source_gap_context_mismatch_and_unmarked_generation(
    tmp_path: Path,
) -> None:
    path = _two_sample_journal(tmp_path, "compressed")
    lines = _load_lines(path)
    second_sample = lines[-1]
    timestamp = second_sample["source_timestamp"]
    assert isinstance(timestamp, dict)
    timestamp["fractional_picoseconds"] = 5_000_000
    _write_lines(path, lines)
    with pytest.raises(ContinuityJournalError, match="compressed"):
        replay_journal(path)

    path = _two_sample_journal(tmp_path, "context-mismatch")
    lines = _load_lines(path)
    lines[2]["context_hash"] = "b" * 64
    _write_lines(path, lines)
    with pytest.raises(ContinuityJournalError, match="active context"):
        replay_journal(path)

    path = _two_sample_journal(tmp_path, "generation")
    lines = _load_lines(path)
    lines[-1]["generation"] = 1
    _write_lines(path, lines)
    with pytest.raises(ContinuityJournalError, match="without an ordered discontinuity"):
        replay_journal(path)


def test_replay_binds_sample_rate_to_context_and_gap_count_to_timestamps(tmp_path: Path) -> None:
    path = _two_sample_journal(tmp_path, "rate-drift")
    lines = _load_lines(path)
    lines[-1]["sample_rate_hz"] = 2_000_000.0
    _write_lines(path, lines)
    with pytest.raises(ContinuityJournalError, match="sample rate"):
        replay_journal(path)

    path = _gap_journal(tmp_path, "gap-count")
    lines = _load_lines(path)
    gap = next(record for record in lines if record.get("event_kind") == "gap")
    gap["missing_samples"] = 7
    _write_lines(path, lines)
    with pytest.raises(ContinuityJournalError, match="missing-sample count"):
        replay_journal(path)


def test_cf32_verification_rejects_missing_or_wrong_size_artifact(tmp_path: Path) -> None:
    timeline = replay_journal(_simple_journal(tmp_path))
    missing = tmp_path / "missing.cf32"
    with pytest.raises(ContinuityJournalError, match="regular"):
        verify_cf32_artifact(missing, timeline)

    wrong = tmp_path / "wrong.cf32"
    wrong.write_bytes(bytes(timeline.output_samples * 8 - 1))
    with pytest.raises(ContinuityJournalError, match="does not match"):
        verify_cf32_artifact(wrong, timeline)

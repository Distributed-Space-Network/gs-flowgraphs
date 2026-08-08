from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _spawn_contract import build_argparser, load_difi_plan


def _plan() -> dict[str, object]:
    return {
        "schema": "gs-difi-runtime-plan-v1",
        "session_id": "pass-1",
        "iq_source": "soapy",
        "source_profile_id": None,
        "sink_profile_ids": [],
        "profiles": [],
    }


def test_legacy_parser_has_empty_difi_plan() -> None:
    args = build_argparser(prog="test", description="test").parse_args([])
    assert args.difi_plan == ""
    assert load_difi_plan(args.difi_plan) is None


def test_loads_private_versioned_plan(tmp_path: Path) -> None:
    path = tmp_path / "difi-plan.json"
    path.write_text(json.dumps(_plan()), encoding="utf-8")
    os.chmod(path, 0o600)
    assert load_difi_plan(str(path)) == _plan()


@pytest.mark.parametrize(
    "payload",
    [
        "[]",
        "not-json",
        '{"schema":"unknown"}',
    ],
)
def test_rejects_malformed_or_unknown_plan(tmp_path: Path, payload: str) -> None:
    path = tmp_path / "difi-plan.json"
    path.write_text(payload, encoding="utf-8")
    os.chmod(path, 0o600)
    with pytest.raises(ValueError):
        load_difi_plan(str(path))


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode bits are authoritative")
def test_rejects_public_plan(tmp_path: Path) -> None:
    path = tmp_path / "difi-plan.json"
    path.write_text(json.dumps(_plan()), encoding="utf-8")
    os.chmod(path, 0o644)
    with pytest.raises(PermissionError):
        load_difi_plan(str(path))


def test_rejects_directory_and_oversized_plan(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="regular file"):
        load_difi_plan(str(tmp_path))
    path = tmp_path / "difi-plan.json"
    path.write_bytes(b" " * (256 * 1024 + 1))
    os.chmod(path, 0o600)
    with pytest.raises(ValueError, match="256 KiB"):
        load_difi_plan(str(path))

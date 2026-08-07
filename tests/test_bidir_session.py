"""Backward-compatible bidirectional SDR adapter selection."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import _soapy
import _soapy_tx
import cubesat_gfsk_endurosat_bidir as bidir
import pytest
from _bidir_session import BidirAdapterUnavailable, select_bidir_adapter


class _Adapter:
    def __init__(self, adapter_id: str, driver_key: str, *, rf_capable: bool) -> None:
        self.adapter_id = adapter_id
        self.driver_key = driver_key
        self.rf_capable = rf_capable

    def open(self, args: object, params: object) -> object:
        return args, params


_FAIRWAVES = _Adapter("fairwaves-xtrx", "xtrx", rf_capable=True)
_LIMESUITENG = _Adapter("limesdr-xtrx-limesuiteng", "limesuiteng", rf_capable=False)


@pytest.mark.parametrize(
    "raw",
    [
        "driver=limesuiteng",
        "serial=001,driver=limesuiteng,channel=0",
        "driver=xtrx,driver=limesuiteng",
        "driver=limesuiteng,driver=xtrx",
    ],
)
def test_exact_limesuiteng_driver_selects_distinct_adapter(raw: str) -> None:
    selected = select_bidir_adapter(raw, fairwaves=_FAIRWAVES, limesuiteng=_LIMESUITENG)
    assert selected is _LIMESUITENG
    assert selected is not _FAIRWAVES
    assert selected.rf_capable is False


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "driver=xtrx",
        "driver=xtrx,serial=17",
        "driver=lime",
        "driver=null",
        "loopback",
        "DRIVER=limesuiteng",
        " driver=limesuiteng",
        "driver=limesuiteng ",
        "label=driver=limesuiteng",
    ],
)
def test_all_non_exact_or_existing_selectors_keep_legacy_default(raw: str) -> None:
    selected = select_bidir_adapter(raw, fairwaves=_FAIRWAVES, limesuiteng=_LIMESUITENG)
    assert selected is _FAIRWAVES


def test_file_mode_bypasses_hardware_adapter_selection(tmp_path, monkeypatch) -> None:
    rx = tmp_path / "capture.cf32"
    raw = f"file:{rx}"
    args = SimpleNamespace(sdr_args=raw, output_dir=str(tmp_path))

    def _must_not_select(*_args, **_kwargs):
        raise AssertionError("file mode attempted hardware adapter selection")

    monkeypatch.setattr(bidir, "select_bidir_adapter", _must_not_select)
    session = bidir._open_bidir_io(args, {})

    assert isinstance(session, bidir.FileBidirIo)
    assert session._rx_path == str(rx)
    assert session._tx_path == f"{tmp_path}/uplink_tx.cf32"
    assert session.tx_upsample_factor == 1
    assert not session.tx_active.is_set()
    assert session.request_stop() is None


def test_fairwaves_open_passes_raw_selector_and_arguments_unchanged(monkeypatch) -> None:
    class _RawSelector(str):
        pass

    raw = _RawSelector("driver=xtrx,serial= 17 ,opaque=a=b")
    args = SimpleNamespace(sdr_args=raw)
    params = {"uplink_hz": 449_500_000.0}
    sentinel = object()
    calls: list[tuple[object, object, object]] = []

    def _fake_legacy_ctor(got_args, got_params):
        calls.append((got_args, got_args.sdr_args, got_params))
        return sentinel

    monkeypatch.setattr(bidir, "_SoapyBidirIo", _fake_legacy_ctor)

    assert bidir._open_bidir_io(args, params) is sentinel
    assert calls == [(args, raw, params)]
    assert calls[0][1] is raw


@pytest.mark.parametrize(
    "raw",
    [
        "driver=limesuiteng",
        "serial=001,driver=xtrx,driver=limesuiteng",
    ],
)
def test_limesuiteng_never_cross_binds_to_fairwaves(raw: str, monkeypatch) -> None:
    legacy_calls: list[object] = []

    def _fake_legacy_ctor(*args):
        legacy_calls.append(args)
        raise AssertionError("LimeSuiteNG selector reached the Fairwaves constructor")

    monkeypatch.setattr(bidir, "_SoapyBidirIo", _fake_legacy_ctor)
    args = SimpleNamespace(sdr_args=raw)

    with pytest.raises(BidirAdapterUnavailable, match="not implemented or qualified"):
        bidir._open_bidir_io(args, {})
    assert legacy_calls == []
    assert bidir._LIMESUITENG_BIDIR_ADAPTER.rf_capable is False


def test_legacy_constructor_keeps_gain_validation_before_device_open(monkeypatch) -> None:
    """The adapter adds no eager hardware open and retains the cold validation order."""

    events: list[object] = []
    raw = "driver=xtrx,serial=legacy-17"

    class _FakeDevice:
        def setSampleRate(self, *_args) -> None:
            return None

        def setFrequency(self, *_args) -> None:
            return None

        def setBandwidth(self, *_args) -> None:
            return None

        def setupStream(self, *_args):
            return object()

        def activateStream(self, *_args) -> None:
            return None

        def deactivateStream(self, *_args) -> None:
            return None

        def closeStream(self, *_args) -> None:
            return None

    soapy = ModuleType("SoapySDR")
    soapy.SOAPY_SDR_RX = 0
    soapy.SOAPY_SDR_TX = 1
    soapy.SOAPY_SDR_CF32 = "CF32"
    soapy.SOAPY_SDR_CS16 = "CS16"

    def _device(selector):
        events.append(("device", selector))
        return _FakeDevice()

    soapy.Device = _device
    monkeypatch.setitem(sys.modules, "SoapySDR", soapy)

    def _merge_tx(params):
        events.append(("merge-tx", params))
        return {"sdr_gains": {"PAD": 12.0}}

    def _named(settings):
        events.append(("named-tx", settings))
        return {"PAD": 12.0}

    monkeypatch.setattr(_soapy, "merge_sdr_params_tx", _merge_tx)
    monkeypatch.setattr(_soapy, "merge_sdr_params", lambda _params: {})
    monkeypatch.setattr(
        _soapy,
        "sdr_env",
        lambda: {"capture_rate_hz": 2_000_000.0, "ppm": 0.0, "dc_removal": False},
    )
    monkeypatch.setattr(_soapy, "configure_soapy_source", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_soapy, "apply_corrections", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_soapy_tx, "named_tx_gains", _named)
    monkeypatch.setattr(_soapy_tx, "verify_named_tx_gains", lambda *_args: None)
    monkeypatch.setattr(bidir, "require_sample_rate", lambda *_args: None)

    args = SimpleNamespace(
        sdr_args=raw,
        sample_rate=124_800.0,
        center_freq_hz=401_500_000.0,
    )
    params = {"uplink_hz": 449_500_000.0}
    session = bidir._open_bidir_io(args, params)
    session.close()

    assert events[:3] == [
        ("merge-tx", params),
        ("named-tx", {"sdr_gains": {"PAD": 12.0}}),
        ("device", raw),
    ]

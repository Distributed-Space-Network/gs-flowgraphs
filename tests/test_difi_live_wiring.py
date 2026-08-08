"""Static contracts for the bench-only GNU Radio DIFI wiring."""

from __future__ import annotations

import ast
from pathlib import Path

_APPS = Path(__file__).parents[1] / "apps"


def test_producer_is_an_independent_post_doppler_channel_fanout() -> None:
    source = (_APPS / "gnuradio_satellites.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert "if difi_plan is not None and difi_plan.sinks:" in source
    assert "tb.connect(chan, _DifiEgressSink(difi_egress))" in source
    assert "live_soapy_post_doppler_descriptor(" in source
    assert source.index("recorder = PassRecorder.maybe_start") < source.index(
        "tb.connect(chan, _DifiEgressSink(difi_egress))"
    )


def test_consumer_bypasses_soapy_and_disables_local_doppler() -> None:
    source = (_APPS / "gnuradio_satellites.py").read_text(encoding="utf-8")
    assert 'if difi_plan is not None and difi_plan.iq_source == "difi":' in source
    assert "difi_ingress_source = _DifiIngressSource()" in source
    assert "src = difi_ingress_source" in source
    assert 'return "difi" if self._difi_ingress is not None else "soapy"' in source
    assert "return self._difi_ingress is None" in source
    assert 'recorder.iq_path.name + ".events.jsonl"' in source
    assert "journal_path=journal_path" in source


def test_application_supervises_pump_and_preserves_legacy_ready_shape() -> None:
    source = (_APPS / "satellite_rx.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert 'name="difi-egress-pump"' in source
    assert 'if ctx.iq_source == "difi"' in source
    assert "if difi_task is not None and difi_task.done():" in source
    assert '"event": "difi_summary"' in source
    assert '**({"difi": difi_ready} if difi_ready else {})' in source
    assert '"code": "engine-runtime-failed"' in source

"""Multi-mission decode bridge: gr-satellites -> the spawn contract (bench engine).

Makes the ground station "prepared for everything" by delegating to **gr-satellites**
(GPLv3) — the canonical library of public satellite framers/deframers (AX.25,
AX.100, Mobitex, CCSDS, GOMspace, EnduroSat, …) across AFSK/FSK/GFSK/BPSK/GMSK/…,
SatYAML-driven. We integrate it rather than reimplement it (see Document F).

This module is imported ONLY when a pass selects a gr-satellites `satellite`, so it
may import ``satellites`` (gr-satellites) at load. It builds a GNU Radio flowgraph
that demodulates + deframes the selected satellite and forwards each decoded frame
(PDU) to the data/status sockets, exactly like ``cubesat_gfsk_ax25_rx.py`` emits
``frame_received``.

Licensing: gr-satellites is GPLv3 (compatible with this repo). Do NOT pull in
gr-satnogs / satnogs-client (AGPLv3). Depend on gr-satellites (apt/pip, pinned);
do not vendor its source.

Status: BENCH-PENDING — not runnable on the dev box (needs GNU Radio + gr-satellites
+ gr-soapy). The gr-satellites embedding API has shifted across versions; the
construction call below is the documented shape and must be confirmed against the
installed version on the bench (as with ``gnuradio_gfsk.py``).

License: GPLv3 (see ../COPYING).
"""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
from dataclasses import dataclass

import compose  # decode composer (plan + race decision); numpy-only, import-safe
import framings  # framing registry (deframe dispatch); numpy-only, import-safe
import numpy as np
import pmt  # PMT is a standalone top-level module in GNU Radio 3.10 (NOT gr.pmt)
from _fallback_select import (  # pure, testable, no GNU Radio
    CHANNEL_OVERSAMPLE,
    channel_rate_for,
    grsat_live_enabled,
    no_decode_reason,
    requested_framings,
    should_build_demod,
    should_collect_hard_symbols,
    symbol_rate_hz_of,
)
from _recorder import PassRecorder
from _soapy import (
    DEFAULT_LO_OFFSET_HZ,
    apply_corrections,
    auto_lo_offset,
    capture_plan,
    configure_soapy_source,
    lo_phase_inc,
    make_decimator,
    make_lo_rotator,
    make_source,
    merge_sdr_params,
    open_analog_bandwidth,
    readback_soapy_settings,
    sdr_env,
    tune_below,
)
from gnuradio import gr
from native_framing.modem_matrix import RxExecution, plan_native_rx_pairing
from native_framing.registry import build_decoder, resolve_profile
from native_framing.runtime_queue import BoundedQueue, QueueStats, require_lossless
from native_framing.shadow_runtime import ShadowReconciler, ShadowStats
from native_framing.types import FrameResult, IntegrityStatus, Polarity, SymbolInput

# gr-satellites flowgraph component. Import name/shape may vary by version
# (e.g. ``satellites.core.gr_satellites_flowgraph``); confirm on the bench.
from satellites.core import gr_satellites_flowgraph

from difi.gnuradio import (
    DifiEgressRuntime,
    DifiIngressRuntime,
    RuntimePlan,
    descriptor_for,
    live_soapy_post_doppler_descriptor,
)

_log = logging.getLogger("gr_satellites_rx")
_FRAME_QUEUE_CAPACITY_FRAMES = 1024
_FRAME_QUEUE_CAPACITY_BYTES = 16 * 1024 * 1024
_SyncBlock = getattr(gr, "sync_block", gr.basic_block)
# Decode is fully backend-driven: demod params present -> the ONE backend-specified demod
# (built via the modem registry); only a NORAD -> gr-satellites alone. There is no
# brute-force fallback bank (GS_FALLBACK_DEMODS is deprecated and unused).


@dataclass(frozen=True)
class _DecodedFrame:
    """One live frame plus the source-domain metadata the decoder can prove."""

    source: str
    payload: bytes
    framing: str = ""
    source_start: int | None = None
    source_end: int | None = None
    source_offset_kind: str = ""
    integrity: str = ""
    polarity: str = ""
    sync_distance: float | None = None
    corrected_symbols: int | None = None


def _decoded_from_result(source: str, frame: FrameResult) -> _DecodedFrame:
    offsets_available = bool(frame.metadata.get("source_offsets_available", True))
    return _DecodedFrame(
        source=source,
        payload=frame.payload,
        framing=frame.canonical_framing,
        source_start=frame.source_start if offsets_available else None,
        source_end=frame.source_end if offsets_available else None,
        source_offset_kind="demodulated_symbol" if offsets_available else "",
        integrity=frame.integrity.value,
        polarity=frame.polarity.value,
        sync_distance=frame.sync_distance,
        corrected_symbols=frame.corrected_symbols,
    )


class _FrameSink(gr.basic_block):
    """Collects decoded frame PDUs (gr-satellites' message output) into a queue."""

    def __init__(
        self,
        framing: str = "",
        queue: BoundedQueue[_DecodedFrame] | None = None,
    ) -> None:
        gr.basic_block.__init__(self, name="frame_sink", in_sig=None, out_sig=None)
        self._framing = framing
        self._q = queue or BoundedQueue[_DecodedFrame](
            capacity_items=_FRAME_QUEUE_CAPACITY_FRAMES,
            capacity_units=_FRAME_QUEUE_CAPACITY_BYTES,
        )
        self.message_port_register_in(pmt.intern("in"))
        self.set_msg_handler(pmt.intern("in"), self._on_msg)

    def _on_msg(self, msg) -> None:  # type: ignore[no-untyped-def]
        # gr-satellites emits a PDU: (metadata, u8-vector). Extract the bytes.
        payload = pmt.cdr(msg)
        data = bytes(pmt.u8vector_elements(payload))
        self._q.offer(
            _DecodedFrame(source="gr-satellites", payload=data, framing=self._framing),
            units=len(data),
        )

    def drain(self) -> list[_DecodedFrame]:
        stats = self._q.stats()
        require_lossless(stats, label="gr-satellites frame", unit_name="bytes")
        return self._q.drain()

    @property
    def queue_stats(self) -> QueueStats:
        return self._q.stats()


class _DifiEgressSink(_SyncBlock):
    """Consume every scheduler vector while handing it to bounded DIFI queues."""

    def __init__(self, runtime: DifiEgressRuntime) -> None:
        _SyncBlock.__init__(
            self,
            name="difi_egress_sink",
            in_sig=[np.complex64],
            out_sig=None,
        )
        self._runtime = runtime

    def work(self, input_items, _output_items) -> int:  # type: ignore[no-untyped-def]
        # DifiEgressRuntime.offer never raises into the scheduler. It remembers
        # the first error and the supervised application loop reports it.
        return self._runtime.offer(input_items[0])


class _DifiIngressSource(_SyncBlock):
    """Release only continuity-approved DIFI IQ into the live graph."""

    def __init__(self) -> None:
        _SyncBlock.__init__(
            self,
            name="difi_ingress_source",
            in_sig=None,
            out_sig=[np.complex64],
        )
        self._runtime: DifiIngressRuntime | None = None

    def attach(self, runtime: DifiIngressRuntime) -> None:
        if self._runtime is not None:
            raise RuntimeError("DIFI ingress source is already attached")
        self._runtime = runtime

    def work(self, _input_items, output_items) -> int:  # type: ignore[no-untyped-def]
        if self._runtime is None:
            return 0
        samples = self._runtime.read(len(output_items[0]), wait_timeout_s=0.005)
        if not len(samples):
            return 0
        output_items[0][: len(samples)] = samples
        return len(samples)


class _SatContext:
    def __init__(
        self,
        tb: gr.top_block,
        src,
        sink: _FrameSink,
        center_hz: float,
        recorder=None,
        lo_offset_hz: float = 0.0,
        *,
        rotator=None,
        sdr_rate_hz: float = 0.0,
        fallbacks=None,
        valve_ours=None,
        valve_grsat=None,
        sdr_applied: dict | None = None,
        no_decode_reason: str = "",
        shadow_enabled: bool = False,
        frame_sinks=None,
        difi_egress: DifiEgressRuntime | None = None,
        difi_ingress: DifiIngressRuntime | None = None,
    ) -> None:
        self.tb = tb
        self.src = src
        self._sink = sink
        self._frame_sinks = list(frame_sinks or [sink])
        self._center = center_hz
        self._lo_offset = lo_offset_hz
        self._rotator = rotator  # software LO+Doppler NCO (Phase 1); None ⇒ no retune
        self._sdr_rate = sdr_rate_hz
        self.recorder = recorder  # public: the app's R-11 first-sample probe reads it
        self.sdr_applied = dict(sdr_applied or {})  # R-21: what configure/corrections applied
        # Frames come from gr-satellites (``sink``) and/or our own demod (``fallbacks``, one
        # demod for the bird's known mode). With demod params present AND the bird catalogued
        # we run BOTH (each behind a valve), and the FIRST to produce a CRC-valid frame wins:
        # we gate off the loser's valve so its chain starves (the SDR stream is shared — one
        # open, fanned out — so there is no hardware conflict, only CPU, and two chains is
        # cheap). Frames are deduped across both.
        self._fallbacks = list(fallbacks or [])
        self._valve_ours = valve_ours
        self._valve_grsat = valve_grsat
        self._winner: str | None = None
        self._shadow = (
            ShadowReconciler[_DecodedFrame](key=lambda frame: frame.payload)
            if shadow_enabled
            else None
        )
        # R2-02: did we build ANY decoder at all? A pass with no demod params (the backend
        # transmitter has a null/zero baud) and gr-satellites gated off degrades to a
        # RECORDER-ONLY graph — it captures IQ and produces exactly zero frames. That is a
        # legitimate outcome (the .cf32 can be decoded offline), but it must never be
        # reported as an ordinary successful decode pass: the operator sees a green pass and
        # no frames, with nothing saying why. The app puts these on the `ready` event.
        self._no_decode_reason = no_decode_reason
        self._difi_egress = difi_egress
        self._difi_ingress = difi_ingress

    @property
    def framing(self) -> str:
        return "fallback" if self._fallbacks else "grsatellites"

    @property
    def decode_built(self) -> bool:
        """False when the graph is RECORDER-ONLY (no decoder was constructed)."""
        return not self._no_decode_reason

    @property
    def no_decode_reason(self) -> str:
        """Why no decoder exists (empty when one does). Rides the `ready` event."""
        return self._no_decode_reason

    def start(self) -> None:
        try:
            self.tb.start()
        except BaseException:
            if self._difi_egress is not None:
                self._difi_egress.close()
            if self._difi_ingress is not None:
                self._difi_ingress.close()
            raise

    def stop(self) -> None:
        # Just stop the graph. The cf32 is on disk (unbuffered sink); the view artifacts
        # are derived AFTER the pass by gs-client (iq_views on the .cf32), so a slow/hung
        # gr-soapy teardown can't cost us the recording or the views.
        self.tb.stop()
        self.tb.wait()

    def wait(self) -> None:
        self.tb.wait()

    def poll_difi(self) -> int:
        count = self._difi_egress.poll() if self._difi_egress is not None else 0
        if self._difi_ingress is not None:
            count += self._difi_ingress.poll()
        return count

    def finish_difi(self) -> dict[str, object]:
        result: dict[str, object] = {}
        if self._difi_egress is not None:
            result["egress"] = list(self._difi_egress.finish())
        if self._difi_ingress is not None:
            result["ingress"] = self._difi_ingress.finish()
        return result

    def difi_status(self) -> dict[str, object]:
        result: dict[str, object] = {}
        if self._difi_egress is not None:
            result["egress"] = list(self._difi_egress.summaries())
        if self._difi_ingress is not None:
            result["ingress"] = self._difi_ingress.summary()
        return result

    @property
    def iq_source(self) -> str:
        return "difi" if self._difi_ingress is not None else "soapy"

    @property
    def owns_doppler(self) -> bool:
        return self._difi_ingress is None

    def drain_frames(self) -> list[_DecodedFrame]:
        # Each frame tagged with the engine that produced it (kept separate so we know who
        # decoded). ``our_frames`` carry the demod name (e.g. "gfsk2400"); gr-satellites PDUs
        # are "gr-satellites".
        our_frames: list[_DecodedFrame] = []
        our_matched: list[str] = []  # framings that produced our NEW frames (race gating input)
        for fb in list(self._fallbacks):
            got = fb.drain_frames()
            our_frames.extend(_decoded_from_result(fb.name, frame) for frame in got)
            our_matched.extend(fb.race_framings)
        gr_frames = self._sink.drain()
        # Race: the first to produce a CRC-valid frame wins; gate off the loser. Only while
        # both ran (both valves set). The decision is compose.race_winner (pure, unit-tested):
        # only a CRC/FCS/RS-gated framing may declare OUR win — checksum-less KISS "frames"
        # are products but never gate off gr-satellites (docs/10 MED-1). Ties within one
        # drain go to OUR engine (the backend-specified primary). Idempotent.
        if self._winner is None and self._valve_ours is not None and self._valve_grsat is not None:
            winner = compose.race_winner(our_matched, bool(gr_frames))
            if winner == "ours":
                self._winner = "ours"
                self._gate_off(self._valve_grsat, "gr-satellites")
            elif winner == "grsatellites":
                self._winner = "grsatellites"
                self._gate_off(self._valve_ours, "our engine")
        # Dedup WITHIN this drain only (a frame both engines decoded in the same window) — NOT
        # across drains, so genuine repeat beacons (identical payloads over time) are kept.
        if self._shadow is not None:
            return self._shadow.reconcile(our_frames, gr_frames)
        return [*our_frames, *gr_frames]

    def flush_frames(self) -> list[_DecodedFrame]:
        """Finalize streaming decoders after the stopped graph has been drained."""

        output: list[_DecodedFrame] = []
        for fb in list(self._fallbacks):
            output.extend(_decoded_from_result(fb.name, frame) for frame in fb.flush_frames())
        if self._shadow is not None:
            return self._shadow.reconcile(output, [])
        return output

    def finalize_shadow(self) -> ShadowStats | None:
        """Finalize bounded comparison accounting after the decoder flush."""

        return self._shadow.finalize() if self._shadow is not None else None

    def _gate_off(self, valve, name: str) -> None:
        if valve is None:
            return
        with contextlib.suppress(Exception):  # bench-pending: blocks.copy disabled drains input
            valve.set_enabled(False)
        _log.info("%s won; gated off %s for the rest of the pass", self._winner, name)

    def set_doppler(self, offset_hz: float) -> None:
        # Software NCO retune (gs-orbitd ephemeris → rotator), NOT a hardware LO retune: the
        # rotator shifts the +lo_offset+doppler carrier to DC. No PLL settle glitch, and it
        # composes with the fixed lo_offset. No rotator (shouldn't happen) ⇒ no-op.
        if self._rotator is not None and self._sdr_rate:
            self._rotator.set_phase_inc(lo_phase_inc(self._sdr_rate, self._lo_offset, offset_hz))


class _FallbackDemod:
    """One demodulated symbol stream feeding bounded independent deframers."""

    _LOCK_AFTER = 2  # matches of the SAME framing before locking (one CRC hit can be spurious)
    _TAIL_BITS = 4096  # carry-over so a frame straddling a drain boundary isn't lost (~2 AX.25)

    def __init__(
        self,
        name: str,
        sink,
        framing: str | None = None,
        framings_list: tuple[str, ...] = (),
        framing_parameters: dict | None = None,
        native_enabled: bool = False,
        native_framings: tuple[str, ...] | None = None,
        symbol_input: SymbolInput = SymbolInput.HARD_BITS,
    ) -> None:
        self.name = name
        self._sink = sink
        labels = framings_list or (((framing or "").strip(),) if (framing or "").strip() else ())
        self._framings = tuple(dict.fromkeys(labels))
        allowed_native = set(self._framings if native_framings is None else native_framings)
        supplied = framing_parameters or {}
        self._native_decoders: list[tuple[str, object, object]] = []
        legacy: list[str | None] = []
        for label in self._framings or (None,):
            profile = resolve_profile(label) if label else None
            if (
                native_enabled
                and label in allowed_native
                and profile is not None
                and profile.decoder_available
                and profile.symbol_input is symbol_input
            ):
                profile_parameters = {
                    key: supplied[key] for key in profile.parameters if key in supplied
                }
                self._native_decoders.append(
                    (label, profile, build_decoder(label, profile_parameters))
                )
            elif symbol_input is SymbolInput.HARD_BITS and (
                label is None or framings.normalize_framing(label) is not None
            ):
                legacy.append(label)
        self._legacy_framings = tuple(legacy)
        self._locked: dict[str | None, str | None] = {
            label: None for label in self._legacy_framings
        }
        self._hits: dict[tuple[str | None, str], int] = {}
        self._tails: dict[str | None, np.ndarray] = {
            label: np.empty(0, dtype=np.uint8) for label in self._legacy_framings
        }
        self.race_framing: str | None = None
        self.race_framings: tuple[str, ...] = ()

    def drain_frames(self) -> list[FrameResult]:
        fresh = self._sink.drain()
        results: list[FrameResult] = []
        race_labels: list[str] = []
        for _label, profile, decoder in self._native_decoders:
            decoded = decoder.push(fresh.copy())
            results.extend(decoded)
            if any(frame.integrity is IntegrityStatus.PASSED for frame in decoded):
                race_labels.append(profile.canonical)
        for label in self._legacy_framings:
            locked = self._locked[label]
            use = label or locked
            previous = self._tails[label]
            bits = np.concatenate([previous, fresh]) if previous.size else fresh
            if bits.size:
                self._tails[label] = bits[-self._TAIL_BITS :].copy()
            frames, matched = framings.deframe(bits, use)
            new_frames = list(frames)
            if previous.size:
                already, _ = framings.deframe(previous, use)
                for payload in already:
                    if payload in new_frames:
                        new_frames.remove(payload)
            if matched and new_frames:
                race_labels.append(matched)
            if matched and new_frames and label is None and locked is None:
                hit_key = (label, matched)
                self._hits[hit_key] = self._hits.get(hit_key, 0) + 1
                if self._hits[hit_key] >= self._LOCK_AFTER:
                    self._locked[label] = matched
            results.extend(
                FrameResult(
                    canonical_framing=matched or str(use or "legacy"),
                    payload=payload,
                    integrity=(
                        IntegrityStatus.PASSED
                        if framings.is_crc_gated(matched or use)
                        else IntegrityStatus.NOT_PRESENT
                    ),
                    source_start=0,
                    source_end=0,
                    polarity=Polarity.AMBIGUOUS,
                    metadata={"source_offsets_available": False},
                )
                for payload in new_frames
            )
        self.race_framings = tuple(dict.fromkeys(race_labels))
        self.race_framing = self.race_framings[0] if self.race_framings else None
        return results

    def flush_frames(self) -> list[FrameResult]:
        output: list[FrameResult] = []
        for _label, _profile, decoder in self._native_decoders:
            output.extend(decoder.flush())
        return output


# Deframing (``framings.deframe``) and the modulation→demod dispatch (``modem.build_demod``)
# live in the framing/modem registries now (docs/08 — universal modem + framing).
# ``_build_fallbacks`` just composes them: (modulation, rate) → build demod → wrap with the
# deframer. New modulations/framings register in modem.py/framings.py, not here.


def _build_fallbacks(
    tb,
    demod_src,
    sample_rate: float,
    modes=None,
    framing=None,
    framings_list: tuple[str, ...] = (),
    differential=None,
    mod_index=None,
    channel_bw_hz=None,
    framing_parameters=None,
    native_enabled=False,
) -> tuple[list[_FallbackDemod], object]:
    """Build the demod(s) tapping ``demod_src`` (already at the channel rate) and return
    ``(fallbacks, soft_tap)``: the list of our numpy-deframer fallbacks, plus the FLOAT
    soft-symbol tap of the FSK demod (or ``None``) that Phase 3 feeds to the decoupled
    gr-satellites deframers. ``modes`` is a list of ``(modulation, symbol_rate)`` tuples —
    normally the ONE the backend specified from the transmitter record — deframed with the backend
    ``framing`` (verbatim label; the framing registry normalizes). ``differential`` (bool | None)
    threads the backend's DxPSK flag to the PSK demod. Modulation coverage comes from the modem
    registry (``modem.build_demod``)."""
    import modem  # noqa: PLC0415 — lazy: pulls in gnuradio_gfsk (GNU Radio) only at decode time

    labels = framings_list or (((framing or "").strip(),) if (framing or "").strip() else ())
    out: list[_FallbackDemod] = []
    soft_tap = None  # FSK float soft-symbol tap (last one built) for the gr-satellites deframers
    for kind, rate in modes or []:
        kind = str(kind or "").strip().lower()
        if not kind:
            continue
        native_hard: list[str] = []
        native_soft: list[str] = []
        for label in labels:
            profile = resolve_profile(label)
            if not native_enabled or profile is None or not profile.decoder_available:
                continue
            pairing = plan_native_rx_pairing(
                label,
                kind,
                sample_rate_hz=sample_rate,
                symbol_rate_hz=float(rate or 0.0),
                capture_rate_hz=sample_rate,
                execution=RxExecution.LIVE,
                evaluation=True,
            )
            if not pairing.accepted:
                _log.warning(
                    "native live pairing rejected before decoder construction: %s/%s (%s)",
                    kind,
                    label,
                    pairing.reason,
                )
                continue
            target = native_hard if profile.symbol_input is SymbolInput.HARD_BITS else native_soft
            target.append(label)
        legacy_hard_enabled = (
            any(framings.normalize_framing(label) is not None for label in labels)
            if labels
            else True
        )
        native_hard_enabled = bool(native_hard)
        collect_hard = should_collect_hard_symbols(
            legacy_hard_enabled=legacy_hard_enabled,
            native_hard_enabled=native_hard_enabled,
        )
        # Guarded: a demod that can't be built for this channel (e.g. symbol_sync needs sps>1,
        # so the rate exceeds ~sample_rate/2) must NOT crash the engine or cost us the IQ
        # recording — skip it and keep the others.
        try:
            sink, soft = modem.build_demod(
                kind,
                tb,
                demod_src,
                sample_rate,
                float(rate or 0.0),
                differential=differential,
                mod_index=mod_index,
                channel_bw_hz=channel_bw_hz,
                collect_hard=collect_hard,
            )
        except Exception as e:  # noqa: BLE001 — one bad demod must not sink the rest/recording
            _log.warning("fallback demod %s@%s failed to build (%s); skipping", kind, rate, e)
            continue
        if sink is None and soft is None:
            _log.warning("fallback demod %s@%s not implemented; skipping", kind, rate)
            continue
        if sink is not None and (legacy_hard_enabled or native_hard):
            out.append(
                _FallbackDemod(
                    f"{kind}{int(rate or 0)}",
                    sink,
                    framing,
                    framings_list=labels,
                    framing_parameters=framing_parameters,
                    native_enabled=native_enabled,
                    native_framings=tuple(native_hard),
                    symbol_input=SymbolInput.HARD_BITS,
                )
            )
        if native_soft:
            if soft is None:
                _log.warning(
                    "native live soft profiles %s have no demodulator soft tap; rejecting",
                    ", ".join(native_soft),
                )
            else:
                from gnuradio_gfsk import SoftSymbolSink  # noqa: PLC0415 - GNU Radio path only

                soft_sink = SoftSymbolSink()
                tb.connect(soft, soft_sink)
                out.append(
                    _FallbackDemod(
                        f"{kind}{int(rate or 0)}-soft",
                        soft_sink,
                        framing,
                        framings_list=labels,
                        framing_parameters=framing_parameters,
                        native_enabled=native_enabled,
                        native_framings=tuple(native_soft),
                        symbol_input=SymbolInput.SOFT_SYMBOLS,
                    )
                )
        if soft is not None:
            soft_tap = soft
    return out, soft_tap


def _backend_mode(params: dict | None) -> tuple[str, float] | None:
    """The single ``(modulation, symbol_rate)`` the backend specified from the transmitter
    record's modulation + symbol rate. None when either is absent — caller then runs
    gr-satellites only. A tuple (not a concatenated string) so digit-bearing modulation names
    (``2fsk``, ``8psk``, ``qam16``) stay unambiguous.

    The symbol rate is read via :func:`symbol_rate_hz_of`, so ``baud`` / ``baudrate`` are accepted
    interchangeably with ``symbol_rate_hz`` — the demod builds whenever the rate is present under
    ANY of its names (baud == symbol rate), never dark because of a key-name mismatch."""
    p = params or {}
    kind = str(p.get("modulation") or "").strip().lower()
    rate = symbol_rate_hz_of(p)  # accepts baud/baudrate/symbol_rate_hz (all the same quantity)
    if not kind or rate <= 0:
        return None
    return (kind, rate)


def _build_grsatellites(selector, channel_rate: float, satellite):
    """Instantiate the gr-satellites flowgraph for ``satellite`` (by NORAD) or return None if
    it has no decoder (not catalogued / API drift) — non-fatal; our engine + the recording
    carry on. The caller wires it (so it can insert a valve first for the parallel race)."""
    if selector is None:
        return None
    try:
        fg = gr_satellites_flowgraph(
            samp_rate=channel_rate,
            iq=True,
            grc_block=True,
            **selector,  # gr-satellites resamples
        )
        _log.info("gr-satellites: decoder for %s (%r) @ %.0f Hz", satellite, selector, channel_rate)
        return fg
    except Exception as e:  # noqa: BLE001 — not catalogued / API drift
        _log.info("gr-satellites: no decoder for %s (%s)", satellite, e)
        return None


def make_grsat_deframers(framing) -> list[tuple[str, object]]:
    """Map framing labels → ``(label, gr-satellites deframer)`` pairs
    (``satellites.components.deframers.*``) that consume the FLOAT soft-symbol tap of OUR demod and
    emit frame PDUs on their ``out`` message port. This is the SatNOGS-robust decouple (docs/12
    Phase 3): we demodulate ONCE (connect_gfsk_demod) and reuse gr-satellites' proven deframers on
    the soft tap — NOT the monolithic ``gr_satellites_flowgraph`` that did its own demod+resample on
    raw IQ and buffer-deadlocked, starving the recorder.

    GUARDED at every step: if gr-satellites isn't importable, or a deframer ctor drifts / rejects
    its args, that entry is skipped (logged) and the rest still build — a decoder problem must never
    crash the engine or cost the IQ recording. Returns ``[]`` for a framing with no gr-satellites
    deframer (decoded by our numpy deframers, or record-only). AX.25 races both G3RUH scramblings
    (mirrors ``framings.deframe``). Do NOT NRZI/descramble upstream — each deframer does its own."""
    requested = framings.additive_grsat_deframer_plan(framing)
    if not requested:
        return []
    try:
        from satellites.components.deframers import (  # noqa: PLC0415 — bench-only (gr-satellites)
            ax25_deframer,
            ax100_deframer,
            endurosat_deframer,
            usp_deframer,
        )
    except Exception as e:  # noqa: BLE001 — no gr-satellites here → numpy deframers only
        _log.info("gr-satellites deframers unavailable (%s); our numpy deframers only", e)
        return []

    builders = {
        "ax25": lambda scramble: ax25_deframer(scramble, options=None),
        "ax100": lambda mode: ax100_deframer(mode, options=None),
        "usp": lambda: usp_deframer(options=None),
        "endurosat": lambda: endurosat_deframer(options=None),
    }
    out = []
    for label, entry in requested:
        kind, *args = entry
        try:
            decoder = builders[kind](*args)
            if decoder is not None:
                out.append((label, decoder))
        except Exception as e:  # noqa: BLE001 — API drift / bad ctor args → skip this deframer
            _log.warning("gr-satellites deframer %s%r failed (%s); skipping", kind, args, e)
    return out


def _gr_satellites_selector(satellite) -> dict | None:
    """The gr-satellites SatYAML key for ``satellite`` — a NORAD id (canonical,
    unambiguous) when it is purely numeric, else a name. Returns None for an empty /
    non-numeric-garbage id so we never hand gr-satellites a bogus string."""
    s = str(satellite or "").strip()
    if not s:
        return None
    if s.isdigit():
        return {"norad": int(s)}
    return {"name": s}


def _synthetic_satyaml_path(satellite, params: dict | None, frequency_hz: float) -> str | None:
    """Write a synthetic gr-satellites SatYAML from the backend's ``(modulation, baud, framing)``
    for a bird gr-satellites doesn't catalog, and return its path (to pass as
    ``gr_satellites_flowgraph(file=...)``) — or None when gr-satellites can't demodulate the
    modulation (QAM/APSK/OFDM/QPSK → our own modem) or a field is missing. This reuses
    gr-satellites' full demod + ~50-deframer library for NON-catalogued birds (docs/08 Ph1).
    The caller removes the temp file after the flowgraph has parsed it."""
    import grsat_synth  # noqa: PLC0415 — lazy, numpy/PyYAML only (no GNU Radio)

    p = params or {}
    s = str(satellite or "").strip()
    norad = int(s) if s.isdigit() else 0
    fd, path = tempfile.mkstemp(prefix="grsat_synth_", suffix=".yml")
    os.close(fd)
    out = grsat_synth.write_synthetic_satyaml(
        path,
        norad,
        p.get("modulation"),
        symbol_rate_hz_of(p) or None,
        p.get("framing"),
        frequency_hz,
        name=(s or None),
    )
    if out is None:
        with contextlib.suppress(OSError):
            os.remove(path)
        return None
    return out


def build_satellites_rx(
    args,
    satellite: str,
    sample_rate: float,
    params: dict | None = None,
    *,
    difi_plan: RuntimePlan | None = None,
) -> _SatContext:
    """Build an RX flowgraph for ``satellite``: gr-satellites if it has a SatYAML
    decoder for the bird, otherwise the configured fallback demods. Either way the
    wideband IQ is recorded (the priority), so an unknown bird still yields a capture.

    ``satellite`` is normally the pass's NORAD id (``satellite.noradId``); we pass it to
    gr-satellites as a clean ``norad=`` int (or ``name=`` for a non-numeric id) — never
    a bogus string. If gr-satellites has no decoder (not catalogued and not synthesizable),
    the ONE backend-specified demod (modulation + symbol_rate from params) runs alone.

    BENCH-PENDING: confirm the gr_satellites_flowgraph constructor signature and the
    decoded-frame message port name against the installed gr-satellites version.
    """
    tb = gr.top_block("gr_satellites_rx")
    sym = symbol_rate_hz_of(params)
    difi_ingress_source: _DifiIngressSource | None = None
    difi_ingress_descriptor = None
    if difi_plan is not None and difi_plan.iq_source == "difi":
        if difi_plan.source is None or difi_plan.sinks:
            raise ValueError("live DIFI ingress requires one source and no relay sinks")
        channel_rate = float(difi_plan.source.sample_rate_hz)
        if sym and channel_rate < CHANNEL_OVERSAMPLE * sym:
            raise ValueError("DIFI source sample rate is too low for the selected symbol rate")
        sdr_rate = channel_rate
        lo = 0.0
        decimate = False
        rotator = None
        sdr_applied: dict = {}
        difi_ingress_descriptor = descriptor_for(
            difi_plan.source,
            center_frequency_hz=float(args.center_freq_hz),
            bandwidth_hz=channel_rate,
        )
        difi_ingress_source = _DifiIngressSource()
        src = difi_ingress_source
        chan = src
        _log.info(
            "front-end: DIFI source=%s seam=post_doppler center=%.0f Hz channel=%.0f Hz",
            difi_plan.source.id,
            float(args.center_freq_hz),
            channel_rate,
        )
    else:
        if difi_plan is not None and difi_plan.iq_source != "soapy":
            raise ValueError("this live receiver does not support the selected IQ source")
        env = sdr_env()
        want_channel = max(float(sample_rate), CHANNEL_OVERSAMPLE * sym)
        sdr_rate, _ = capture_plan(env["capture_rate_hz"], want_channel)
        channel_rate = channel_rate_for(float(sample_rate), sym, sdr_rate)
        decimate = channel_rate < sdr_rate
        lo = auto_lo_offset(
            sdr_rate,
            channel_rate,
            env["lo_offset_hz"],
            default_offset_hz=DEFAULT_LO_OFFSET_HZ,
        )
        src = make_source(args.sdr_args)
        src.set_sample_rate(0, sdr_rate)
        open_analog_bandwidth(src, sdr_rate)
        tune_below(src, float(args.center_freq_hz), lo)
        sdr_applied = configure_soapy_source(src, merge_sdr_params(params))
        sdr_applied.update(
            apply_corrections(src, ppm=env["ppm"], dc_removal=env["dc_removal"])
        )
        _log.info(
            "front-end: center=%.0f Hz lo_offset=%.0f Hz (%s, sw-rotator) | capture=%.0f Hz "
            "channel=%.0f Hz decimate=%s | dc_removal=%s",
            float(args.center_freq_hz),
            lo,
            "ON-CENTER" if not lo else "OFFSET",
            sdr_rate,
            channel_rate,
            decimate,
            env["dc_removal"],
        )
        rotator = make_lo_rotator(sdr_rate, lo, 0.0)
        tb.connect(src, rotator)
        chan = rotator
        if decimate:
            chan = make_decimator(sdr_rate, channel_rate)
            tb.connect(rotator, chan)

    # Pre-demod IQ capture FIRST (the priority): it taps the channel independently of the
    # decoder, so a decoder problem never costs us the recording. At the CHANNEL rate.
    recorder = PassRecorder.maybe_start(args, tb, chan, sample_rate_hz=channel_rate)

    # Engine selection (per backend params). Everything taps the SAME channel stream (one SDR
    # open, fanned out — no hardware conflict). Phase 3 (docs/12) DECOUPLES gr-satellites from the
    # recording the SatNOGS-robust way: we demodulate ONCE (our connect_gfsk_demod) and feed
    #   * the hard-bit sink → our numpy deframers, and
    #   * the FLOAT soft-symbol tap → gr-satellites' own DEFRAMER components (make_grsat_deframers),
    # so BOTH decode libraries run off one demod. The frames are collected + deduped in
    # _SatContext.drain_frames (both are cheap → no valve gating needed; a CRC-less KISS hit is a
    # product but never suppresses the others). The monolithic gr_satellites_flowgraph — which did
    # its OWN demod+resample on raw IQ and buffer-DEADLOCKED, starving the recorder (cmd_70) —
    # survives ONLY for the no-demod-params catalogued case, and stays GATED (GS_GRSAT_LIVE). The
    # decoupled deframers are gated too for now, pending bench proof they can't backpressure the
    # recorder; default stays our-numpy-only + a bulletproof recording.
    from gnuradio import blocks  # noqa: PLC0415 — bench-only

    sink = _FrameSink()
    frame_sinks = [sink]
    fallbacks: list[_FallbackDemod] = []
    grsat_deframers: list = []
    selector = _gr_satellites_selector(satellite)
    framing_labels = requested_framings(params)
    framing = framing_labels[0] if framing_labels else None
    differential = (params or {}).get("differential")
    if not isinstance(differential, bool):
        differential = None  # absent/garbage → PSK demod keeps its robust default
    mode = _backend_mode(params)  # (modulation, symbol_rate) when both present
    grsat_live = grsat_live_enabled()
    native_live = os.environ.get("GS_NATIVE_FRAMING_LIVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if not grsat_live:
        _log.info(
            "gr-satellites decode gated off (GS_GRSAT_LIVE unset → the recorder can never be "
            "starved); our numpy engine only. Set GS_GRSAT_LIVE=1 to also run gr-satellites."
        )
    if native_live:
        _log.warning(
            "native framing live path enabled for bench/shadow evaluation; exact raw-sample UTC "
            "mapping remains unavailable"
        )
    native_profiles = [resolve_profile(label) for label in framing_labels]
    native_profile_available = any(
        profile is not None and profile.decoder_available for profile in native_profiles
    )
    native_pairing_available = False
    if native_live and native_profile_available and mode is not None:
        native_pairing_available = any(
            plan_native_rx_pairing(
                label,
                mode[0],
                sample_rate_hz=channel_rate,
                symbol_rate_hz=mode[1],
                capture_rate_hz=channel_rate,
                execution=RxExecution.LIVE,
                evaluation=True,
            ).accepted
            for label, profile in zip(framing_labels, native_profiles, strict=True)
            if profile is not None and profile.decoder_available
        )
    legacy_deframer_available = (
            any(framings.normalize_framing(label) is not None for label in framing_labels)
        if framing_labels
        else True
    )
    local_deframer_enabled = native_pairing_available or legacy_deframer_available
    # The monolithic flowgraph (own demod on raw IQ, deadlock-prone) is ONLY for the no-mode
    # catalogued case — with demod params we use the decoupled deframers below instead.
    fg = None
    if grsat_live and not mode:
        fg = _build_grsatellites(selector, channel_rate, satellite)
    # Spectral inversion (rfLink ``invert``): conjugate the DECODE tap only — the recorder keeps
    # the raw channel so the .cf32 is always what was actually received.
    demod_tap = chan
    if (params or {}).get("invert") is True:
        demod_tap = blocks.conjugate_cc()
        tb.connect(chan, demod_tap)
        _log.info("spectral inversion: conjugating the decode tap (recorder stays raw)")
    if should_build_demod(
        mode=mode,
        local_deframer_enabled=local_deframer_enabled,
        grsat_live=grsat_live,
    ):
        # Our demod ONCE → (numpy-deframer fallbacks, FSK float soft tap).
        fallbacks, soft = _build_fallbacks(
            tb,
            demod_tap,
            channel_rate,
            modes=[mode],
            framing=framing,
            framings_list=framing_labels,
            differential=differential,
            mod_index=(params or {}).get("mod_index"),
            channel_bw_hz=float(args.bandwidth_hz or 0) or None,
            framing_parameters=params,
            native_enabled=native_live,
        )
        # Decoupled gr-satellites deframers on the soft tap (FLOAT valve, message out → the SAME
        # sink), racing our numpy deframers off one demod. Gated; empty for a framing they don't
        # cover (our numpy engine / record-only carries it).
        if grsat_live and soft is not None:
            grsat_deframers = make_grsat_deframers(framing_labels)
            for label, decoder in grsat_deframers:
                tagged_sink = _FrameSink(label, sink._q)
                frame_sinks.append(tagged_sink)
                tb.connect(soft, blocks.copy(gr.sizeof_float), decoder)
                tb.msg_connect(decoder, "out", tagged_sink, "in")
        # No decoupled deframer covers this framing → fall back to the (gated, deadlock-prone)
        # monolithic gr_satellites_flowgraph: catalogued SatYAML, else a SYNTHETIC one from the
        # backend (modulation, baud, framing) so the FULL ~50-deframer library still applies
        # (docs/08 Ph1). The common framings (AX.25/AX100/USP/EnduroSat) never reach here — they
        # are covered above, so the target birds never touch the deadlock path.
        if grsat_live and not grsat_deframers:
            fg = _build_grsatellites(selector, channel_rate, satellite)
            if fg is None:
                synth = _synthetic_satyaml_path(satellite, params, float(args.center_freq_hz))
                if synth is not None:
                    try:
                        fg = _build_grsatellites({"file": synth}, channel_rate, satellite)
                    finally:
                        with contextlib.suppress(OSError):
                            os.remove(synth)  # gr-satellites parsed it in __init__; safe to remove
            if fg is not None:
                tb.connect(demod_tap, fg)
                tb.msg_connect(fg, "out", sink, "in")
                _log.info(
                    "gr-satellites monolithic (gated) for %s framing=%s (no decoupled deframer)",
                    satellite,
                    framing or "?",
                )
        if not fallbacks and not grsat_deframers and fg is None:
            # Nothing consumes demod_tap (demod failed to build) → terminate so start() can't abort
            # the graph (and cost the recording). connect_gfsk_demod itself connects-last, so a
            # partial chain never dangles; this covers the "build returned None" case.
            tb.connect(demod_tap, blocks.null_sink(gr.sizeof_gr_complex))
        _log.info(
            "our demod %s@%.0f on %.0f Hz channel (framing=%s)%s",
            mode[0],
            mode[1],
            channel_rate,
            ",".join(framing_labels) or "auto",
            f" + {len(grsat_deframers)} gr-satellites deframer(s)" if grsat_deframers else "",
        )
    elif fg is not None:  # no demod params → catalogued monolithic gr-satellites only (gated)
        tb.connect(demod_tap, fg)
        tb.msg_connect(fg, "out", sink, "in")
        _log.info("gr-satellites monolithic only for %s (no demod params)", satellite)
    else:
        _log.error(
            "NO DECODER BUILT for %r — this pass is RECORDER-ONLY and will produce ZERO "
            "frames. No enabled decoder consumes the requested mode/framing. The .cf32 is "
            "still captured — decode it offline (iq_decode.py) — but the pass must not be "
            "read as a successful decode.",
            satellite,
        )
    # Report the graph that was ACTUALLY constructed.  The registry composer describes theoretical
    # capability and previously logged gr-satellites(synthetic) even when GS_GRSAT_LIVE was off and
    # only the native USP decoder existed.  Keep that capability view at debug level so operators
    # cannot mistake it for an active decoder.
    local_paths = []
    for fallback in fallbacks:
        labels = [label for label, _profile, _decoder in fallback._native_decoders]
        labels.extend(str(label or "auto") for label in fallback._legacy_framings)
        local_paths.append(f"{fallback.name}[{','.join(labels) or 'symbols-only'}]")
    _log.info(
        "active decode graph: local=%s grsat_components=%d grsat_monolithic=%s",
        ",".join(local_paths) or "none",
        len(grsat_deframers),
        "on" if fg is not None else "off",
    )
    try:
        catalogued = fg is not None or bool(grsat_deframers)
        _log.debug(
            "capability-only decode plan (not the active graph): %s",
            compose.plan_decode(params, catalogued=catalogued).describe(),
        )
    except Exception as e:  # noqa: BLE001 — planning must never block decoding
        _log.debug("decode-plan compose failed (non-fatal): %s", e)
    # GNU Radio validates ALL stream ports at start(); a consumer-less tap would abort the whole
    # graph and cost us the recording. Terminate any tap that ended up without a consumer:
    #   * demod_tap: no decoder built (no-decode branch) — and when demod_tap is the conjugate block
    #     it ALWAYS needs a consumer (it's fed from chan);
    #   * chan: nothing at all downstream (decoders on a dead branch AND recording disabled).
    decode_consumers = bool(fallbacks) or fg is not None or bool(grsat_deframers)
    if not decode_consumers and demod_tap is not chan:
        tb.connect(demod_tap, blocks.null_sink(gr.sizeof_gr_complex))
    elif not decode_consumers and recorder is None:
        tb.connect(chan, blocks.null_sink(gr.sizeof_gr_complex))
    # R2-02: a graph with NO decode consumer is recorder-only. Say so out loud, on the
    # `ready` event, so the pass result cannot read as a successful decode (a green pass
    # with zero frames and no explanation is indistinguishable from a bird that was silent).
    # The reason itself is computed by a PURE helper so it is testable without GNU Radio.
    # A demod with NOTHING that can deframe it is decode-dead too: a backend framing
    # outside our local vocabulary (AX.100 / USP / Mobitex / CCSDS Concatenated…) is
    # deframable only by gr-satellites, so with it gated off every drain returns
    # nothing while the graph looks perfectly healthy.
    deframer_available = (
        bool(grsat_deframers)
        or fg is not None
        or (
            native_pairing_available
            or (
                any(
                    framings.normalize_framing(label) is not None
                    for label in framing_labels
                )
                if framing_labels
                else True
            )
        )
    )
    reason = no_decode_reason(
        has_decode_consumer=decode_consumers,
        mode=mode,
        grsat_live=grsat_live,
        framing=framing,
        deframer_available=deframer_available,
        native_deframer_available=native_profile_available,
        native_live=native_live,
    )
    # DIFI egress is another independent fan-out from the canonical channel.
    # The current graph has a combined LO+Doppler rotator before channelization,
    # so only post_doppler is an honest live seam.  Runtime queues never block
    # this scheduler branch; local loss is surfaced by ctx.poll_difi().
    difi_egress = None
    if difi_plan is not None and difi_plan.sinks:
        if difi_plan.iq_source != "soapy" or difi_plan.source is not None:
            raise ValueError("this live receiver currently supports only Soapy-to-DIFI egress")
        actual = readback_soapy_settings(src)
        descriptors = tuple(
            live_soapy_post_doppler_descriptor(
                profile,
                actual,
                expected_capture_rate_hz=sdr_rate,
                lo_offset_hz=lo,
                channel_rate_hz=channel_rate,
            )
            for profile in difi_plan.sinks
        )
        try:
            difi_egress = DifiEgressRuntime(difi_plan, descriptors)
            tb.connect(chan, _DifiEgressSink(difi_egress))
        except BaseException:
            if difi_egress is not None:
                difi_egress.close()
            raise
        _log.info(
            "DIFI egress: profiles=%s seam=post_doppler rate=%.0f center=%.6f",
            ",".join(profile.id for profile in difi_plan.sinks),
            channel_rate,
            descriptors[0].center_frequency_hz,
        )

    difi_ingress = None
    if difi_ingress_descriptor is not None:
        if difi_plan is None or difi_ingress_source is None:
            raise RuntimeError("internal DIFI ingress construction mismatch")
        journal_path = (
            recorder.iq_path.with_name(recorder.iq_path.name + ".events.jsonl")
            if recorder is not None
            else None
        )
        difi_ingress = DifiIngressRuntime(
            difi_plan,
            difi_ingress_descriptor,
            journal_path=journal_path,
        )
        try:
            difi_ingress_source.attach(difi_ingress)
        except BaseException:
            difi_ingress.close()
            raise

    # Decoupled model: both decode libraries run off our one demod, so there are no valves to gate
    # (valve_ours/valve_grsat stay None → drain_frames just collects + dedups; the race_winner
    # gating it still carries is dormant unless a future path re-introduces valves).
    return _SatContext(
        tb,
        src,
        sink,
        float(args.center_freq_hz),
        recorder,
        lo_offset_hz=lo,
        rotator=rotator,
        sdr_rate_hz=sdr_rate,
        fallbacks=fallbacks,
        sdr_applied=sdr_applied,
        no_decode_reason=reason,
        shadow_enabled=bool(fallbacks) and (bool(grsat_deframers) or fg is not None),
        frame_sinks=frame_sinks,
        difi_egress=difi_egress,
        difi_ingress=difi_ingress,
    )


__all__ = ["build_satellites_rx"]

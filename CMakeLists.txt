# gs-flowgraphs — DSN ground-station GNU Radio out-of-tree module.
#
# Phase 5: the first real Python-GR flowgraphs (NBFM RX / TX) shipped
# in ``apps/``. They are plain ``.py`` scripts driven by gr-python +
# gr-soapy at runtime — no C++ compilation needed yet. The install
# step just stages the scripts into the bin / share directories.
#
# Phase 7+ may add custom C++ blocks (``lib/``) and GRC-authored
# flowgraphs (``grc/``); both directories are reserved.
#
# Build dependencies (runtime on the bench / Renesas board):
#   * GNU Radio 3.10+ with the Python bindings
#   * gr-soapy (SoapySDR bridge) — also via gnuradio-soapy on Debian
#   * SoapySDR + at least one device-specific module (lime / xtrx /
#     loopback for dev)
#
# License: GPLv3 (see COPYING).

cmake_minimum_required(VERSION 3.16)
project(gs-flowgraphs LANGUAGES NONE)

set(GS_FLOWGRAPHS_VERSION_MAJOR 0)
set(GS_FLOWGRAPHS_VERSION_MINOR 1)
set(GS_FLOWGRAPHS_VERSION_PATCH 0)
set(GS_FLOWGRAPHS_VERSION
    "${GS_FLOWGRAPHS_VERSION_MAJOR}.${GS_FLOWGRAPHS_VERSION_MINOR}.${GS_FLOWGRAPHS_VERSION_PATCH}")

# Install path. These scripts are NOT compiled (project LANGUAGES NONE);
# ``make install`` only stages them. ``/opt/gs-flowgraphs`` is the application's
# own tree (FHS ``/opt/<pkg>``) and matches the binary paths in the client's
# waveforms.toml, so it is an ABSOLUTE path, not derived from
# CMAKE_INSTALL_PREFIX (which would give the nonsensical /usr/local/opt/...).
# Override with -DGS_APPS_INSTALL_DIR=... ; staged/packaged installs use DESTDIR=.
set(GS_APPS_INSTALL_DIR "/opt/gs-flowgraphs/bin"
    CACHE PATH "Install dir for flowgraph scripts (matches waveforms.toml)")

# All four apps in ``apps/`` are Python scripts honoring the spawn
# contract (Document A §A.7.2):
#   stub_rx.py / stub_tx.py     — placeholders for orchestrator E2E tests
#   amateur_fm_narrowband_rx.py — real NBFM receive
#   amateur_fm_narrowband_tx.py — real NBFM transmit (test-tone first cut)
# All four import _spawn_contract.py for socket / NDJSON boilerplate.
install(
  PROGRAMS
    apps/stub_rx.py
    apps/stub_tx.py
    apps/amateur_fm_narrowband_rx.py
    apps/amateur_fm_narrowband_tx.py
    apps/cubesat_gfsk_ax25_rx.py
    apps/cubesat_gfsk_ax25_tx.py
    apps/cubesat_gfsk_endurosat_bidir.py  # persistent bidirectional EnduroSat (uplink + downlink)
    apps/satellite_rx.py             # multi-mission gr-satellites receiver (bench)
    apps/flowgraph_runtime_check.py   # no-hardware installed dependency/deframer preflight
    apps/iq_views.py                 # post-pass PNG/CSV/SDF from a .cf32 (run by gs-client)
    apps/iq_decode.py                # post-pass decode of the non-live framings from a .cf32 (docs/13)
    apps/iq_encode.py                # offline only: AOS transfer frames to baseband IQ
    apps/telemetry_preview.py        # derived, operator-only payload preview sidecar
  DESTINATION ${GS_APPS_INSTALL_DIR}
)
install(
  FILES
    apps/_spawn_contract.py
    apps/_iq_contract.py               # hardware-neutral IQ source/sink/session contracts
    apps/_bidir_session.py            # bidirectional hardware adapter/session boundary
    apps/_soapy.py                   # SoapySDR gain/antenna config, shared by the GR engines
    apps/_soapy_tx.py                # shared soapy TX sink setup, imported by the TX apps
    apps/_stream.py                  # shared stream-tap/fan-out helpers, imported by the RX apps
    apps/_rateplan.py                # channel/capture rate planning, imported by RX/TX apps
    apps/_doppler.py                 # flowgraph-owned Doppler poll (docs/12), imported by satellite_rx
    apps/_recorder.py                # pre-demod IQ capture (cf32/CSV/PNG), imported by the RX engines
    apps/_fallback_select.py         # fallback demod selection (imported by gnuradio_satellites)
    apps/_uplink_frame.py            # R2-43: THE payload+framing selector, shared by BOTH TX engines
    apps/modem.py                    # modem registry: modulation -> demod chain (docs/08)
    apps/framings.py                 # framing registry: framing -> deframe (docs/08)
    apps/fec.py                      # FEC registry: randomizer/CRC/ASM/RS + bench codecs (docs/08)
    apps/compose.py                  # decode composer: rfLink -> decode plan (docs/08 Phase 4)
    apps/grsat_synth.py              # synthetic SatYAML: reuse gr-satellites deframers (docs/08 Ph1)
    apps/gnuradio_gfsk.py            # bench engine helper (imported only by --engine gnuradio)
    apps/gnuradio_hirate.py          # Tier-2 QAM/APSK/OFDM/DVB-S2 chains (docs/08; imported lazily)
    apps/gnuradio_satellites.py      # gr-satellites bridge (imported by satellite_rx at decode time)
  DESTINATION ${GS_APPS_INSTALL_DIR}
)
# Shared pure-Python DSP + AX.25 protocol library used by the cubesat apps
# (and by the gnuradio engine's deframer). Staged next to the app scripts so
# ``from gfsk_ax25 import ...`` resolves at runtime, like ``_spawn_contract``.
install(
  DIRECTORY apps/gfsk_ax25
  DESTINATION ${GS_APPS_INSTALL_DIR}
  FILES_MATCHING PATTERN "*.py"
)
install(
  DIRECTORY apps/native_framing
  DESTINATION ${GS_APPS_INSTALL_DIR}
  FILES_MATCHING PATTERN "*.py" PATTERN "formats/*.json"
)
install(
  DIRECTORY apps/native_lora
  DESTINATION ${GS_APPS_INSTALL_DIR}
  FILES_MATCHING PATTERN "*.py"
)
install(
  DIRECTORY apps/native_telemetry
  DESTINATION ${GS_APPS_INSTALL_DIR}
  FILES_MATCHING PATTERN "*.py"
)
install(
  DIRECTORY apps/difi
  DESTINATION ${GS_APPS_INSTALL_DIR}
  FILES_MATCHING PATTERN "*.py"
)

# add_subdirectory(lib) — reserved for future C++ blocks
# add_subdirectory(grc) — reserved for GRC-authored flowgraphs

message(STATUS "gs-flowgraphs ${GS_FLOWGRAPHS_VERSION} — Python flowgraphs only (Phase 5)")
message(STATUS "  install dir: ${GS_APPS_INSTALL_DIR}")

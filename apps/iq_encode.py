#!/usr/bin/env python3
"""Generate offline replay IQ from complete transfer frames. No radio or station I/O.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from native_framing.ccsds_psk_encode import FORMATS, PROFILES, encode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser(
        "ccsds-psk", help="Generate AOS PSK baseband for iq_decode.py", allow_abbrev=False
    )
    p.add_argument("--native-evaluation", required=True, action="store_true")
    p.add_argument("--profile", required=True, choices=PROFILES)
    p.add_argument("--input", type=Path, required=True, help="concatenated 892-byte AOS frames")
    p.add_argument("--output", type=Path, required=True, help="new headerless IQ file")
    p.add_argument("--output-format", choices=FORMATS, default="cf32", help="default: cf32")
    p.add_argument("--sample-rate", type=int, required=True, help="complex samples/s")
    p.add_argument("--symbol-rate", type=int, required=True, help="on-air symbols/s")
    args = parser.parse_args(argv)
    try:
        frames, samples = encode(
            args.input,
            args.output,
            profile=args.profile,
            sample_rate=args.sample_rate,
            symbol_rate=args.symbol_rate,
            output_format=args.output_format,
        )
    except (ValueError, OSError) as exc:
        print(f"CCSDS PSK encoding failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"{frames} AOS frames -> {samples} complex samples ({args.output_format}, "
        f"{args.profile}) in {args.output}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

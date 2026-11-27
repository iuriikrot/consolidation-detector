"""Local CSV-to-JSON command line; writes only the requested output file."""

import argparse
import json
from pathlib import Path

from . import analyze, load_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--interval", help="Only needed if available_at is absent, e.g. 15min")
    parser.add_argument("--as-of", help="Timezone-aware historical cutoff")
    parser.add_argument("--price-mode", choices=("raw", "continuous"), default="raw",
                        help="Continuous input retains analytical history and resets signals on contract rolls.")
    parser.add_argument("--export", choices=("analysis", "blocks", "training"), default="analysis",
                        help="Training exports only completed, accepted, uncensored full blocks.")
    args = parser.parse_args()
    result = analyze(load_csv(args.csv, interval=args.interval), as_of=args.as_of, price_mode=args.price_mode)
    payload = (result.to_dict() if args.export == "analysis" else
               result.export_blocks(training_only=args.export == "training"))
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Closed bars: {result.measurement['valid_rows']}; original calls: {result.measurement['actual_call_count']}")


if __name__ == "__main__":
    main()

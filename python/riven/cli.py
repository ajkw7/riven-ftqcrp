"""Command-line interface for reproducible Riven experiment sweeps."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from . import experiments, report, status, viz

DEFAULT_RATES = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4)


def _rates(value: str) -> list[float]:
    try:
        rates = [float(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("rates must be comma-separated numbers") from exc
    if not rates or any(not 0.0 <= rate <= 1.0 for rate in rates):
        raise argparse.ArgumentTypeError("provide one or more error rates between 0 and 1")
    return rates


def _write_records(records, output: Path | None, output_format: str) -> None:
    rows = report.with_confidence_intervals(records)
    if output_format == "json":
        content = json.dumps(rows, indent=2) + "\n"
        if output is None:
            sys.stdout.write(content)
        else:
            output.write_text(content, encoding="utf-8")
        return

    stream = output.open("w", newline="", encoding="utf-8") if output else sys.stdout
    try:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    finally:
        if output:
            stream.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run reproducible quantum error-correction experiments.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status", help="Report whether the native simulator cores are loaded.")
    bridge = subparsers.add_parser("gui-bridge", help="Serve JSON-lines requests for the Iced dashboard (iced-gui/).")
    bridge.add_argument("--once", action="store_true", help="Handle a single request, then exit.")

    sweep = subparsers.add_parser("sweep", help="Run a logical-error-rate sweep.")
    sweep.add_argument("--code", choices=experiments.CODE_CHOICES, default="bit_flip")
    sweep.add_argument("--rates", type=_rates, default=list(DEFAULT_RATES), metavar="P1,P2,...")
    sweep.add_argument("--trials", type=int, default=5_000, help="Monte Carlo trials per rate (default: 5000).")
    sweep.add_argument("--seed", type=int, default=0)
    sweep.add_argument("--distance", type=int, default=3, help="Surface-code distance (default: 3).")
    sweep.add_argument("--rounds", type=int, help="Use a multi-round surface-code sweep.")
    sweep.add_argument("--decoder", choices=experiments.DECODER_CHOICES, default="union_find")
    sweep.add_argument("--format", choices=("csv", "json"), default="csv")
    sweep.add_argument("--output", type=Path, help="Write results to this file; otherwise print to stdout.")
    sweep.add_argument("--plot", type=Path, help="Also save a threshold plot to this path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "status":
        print(json.dumps(status(), indent=2))
        return 0

    if args.command == "gui-bridge":
        from . import gui_bridge

        return gui_bridge.serve(once=args.once)

    if args.trials <= 0:
        parser.error("--trials must be greater than zero")
    if args.rounds is not None and args.rounds <= 0:
        parser.error("--rounds must be greater than zero")
    if args.rounds is not None and args.code != "surface":
        parser.error("--rounds is supported only with --code surface")

    if args.rounds is not None:
        points = experiments.run_surface_multiround_sweep(
            distance=args.distance,
            rounds=args.rounds,
            physical_error_rates=args.rates,
            trials_per_point=args.trials,
            seed=args.seed,
            decoder=args.decoder,
        )
    else:
        points = experiments.run_code_sweep(
            code=args.code,
            physical_error_rates=args.rates,
            trials_per_point=args.trials,
            seed=args.seed,
            distance=args.distance,
            decoder=args.decoder,
        )

    _write_records(points, args.output, args.format)
    note = experiments.union_find_note(points)
    if note:
        print(f"note: {note}", file=sys.stderr)
    if args.plot:
        viz.plot_threshold_curve(points, save_path=args.plot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

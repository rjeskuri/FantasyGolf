"""The fantasygolf command line. Later tasks add one Command entry to COMMANDS each."""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from fantasygolf import __version__
from fantasygolf.config import Paths
from fantasygolf.sources.international import collect_international


@dataclass(frozen=True)
class Command:
    name: str
    help: str
    handler: Callable[[argparse.Namespace], int]
    configure: Callable[[argparse.ArgumentParser], None] = lambda parser: None


def _configure_collect_international(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manual/international_sources.json"),
        help="source manifest (default: %(default)s)",
    )
    parser.add_argument("--snapshots", type=Path, help="snapshot store (default: cache/snapshots)")
    parser.add_argument(
        "--out", type=Path, help="report directory (default: reports/international)"
    )


def _collect_international(args: argparse.Namespace) -> int:
    paths = Paths.from_env()
    report = collect_international(
        args.manifest,
        args.snapshots or paths.cache / "snapshots",
        args.out or paths.reports / "international",
    )
    print(
        f"acquired {len(report.acquired_sources)} sources, "
        f"{len(report.unavailable_sources)} unavailable, "
        f"{len(report.incomplete_records)} incomplete fields, "
        f"{len(report.weak_overlap)} weakly connected circuits"
    )
    return 0


def _configure_run(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        metavar="RUN_JSON",
        help="run spec (backtest: one or a JSON list of them); docs/design.md, Research runs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        metavar="DIR",
        help="run registry: the run is registered in DIR/<run_id>/",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="replay from the input root without the network (required: runs never fetch)",
    )


def _predict(args: argparse.Namespace) -> int:
    from fantasygolf import research

    try:
        manifest = research.run(args.manifest, args.output_dir, offline=args.offline)
    except (OSError, ValueError) as exc:
        print(f"fantasygolf predict: {exc}", file=sys.stderr)
        return 1
    print(
        f"{manifest['run_id']}: {manifest['method']}, season {manifest['season']}, "
        f"{manifest['status']}; outputs in {args.output_dir / manifest['run_id']}"
    )
    return 0


def _configure_backtest(parser: argparse.ArgumentParser) -> None:
    _configure_run(parser)
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        metavar="DIR",
        help="frozen reports kfgl_form_player_forecasts.csv and kfgl_form_picks.csv (read only)",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        metavar="DIR",
        help="ledger directory (default: reports/reproduction)",
    )


def _backtest(args: argparse.Namespace) -> int:
    from fantasygolf import research

    ledger = args.ledger or Paths.from_env().reports / "reproduction"
    try:
        summary = research.reproduce(
            args.manifest, args.output_dir, args.reference, ledger, offline=args.offline
        )
    except (OSError, ValueError) as exc:
        print(f"fantasygolf backtest: {exc}", file=sys.stderr)
        return 1
    print(
        f"checked {summary['forecast_rows']} forecast and {summary['pick_rows']} pick rows of "
        f"{len(summary['runs'])} runs: {summary['discrepancies']} discrepancies; ledger in {ledger}"
    )
    return 0


COMMANDS: list[Command] = [
    Command(
        "collect-international",
        "Capture recorded international results and report their coverage.",
        _collect_international,
        _configure_collect_international,
    ),
    Command(
        "predict",
        "Register (or replay) a run: per-player forecasts and one pick per entry-form group.",
        _predict,
        _configure_run,
    ),
    Command(
        "backtest",
        "Replay runs of past seasons and check them against frozen reference reports.",
        _backtest,
        _configure_backtest,
    ),
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fantasygolf", description="Fantasy golf projections.")
    parser.add_argument("--version", action="version", version=f"fantasygolf {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")
    for command in COMMANDS:
        command.configure(sub.add_parser(command.name, help=command.help))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = next((c for c in COMMANDS if c.name == args.command), None)
    if command is None:
        parser.print_help()
        return 2
    return command.handler(args)

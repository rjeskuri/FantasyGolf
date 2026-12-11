"""The fantasygolf command line. Later tasks add one Command entry to COMMANDS each."""

import argparse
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


COMMANDS: list[Command] = [
    Command(
        "collect-international",
        "Capture recorded international results and report their coverage.",
        _collect_international,
        _configure_collect_international,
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

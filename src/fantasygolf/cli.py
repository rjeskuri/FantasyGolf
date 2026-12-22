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
    parser.add_argument(
        "--decision-at", help="write usable rounds at this ISO 8601 cutoff with offset"
    )


def _collect_international(args: argparse.Namespace) -> int:
    paths = Paths.from_env()
    report = collect_international(
        args.manifest,
        args.snapshots or paths.cache / "snapshots",
        args.out or paths.reports / "international",
        decision_at=args.decision_at,
    )
    print(
        f"acquired {len(report.acquired_sources)} sources, "
        f"{len(report.unavailable_sources)} unavailable, "
        f"{len(report.incomplete_records)} incomplete fields, "
        f"{len(report.weak_overlap)} weakly connected circuits"
    )
    return 0


def _configure_run(
    parser: argparse.ArgumentParser, manifest_help: str = "run spec; docs/design.md, Research runs"
) -> None:
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        metavar="RUN_JSON",
        help=manifest_help,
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
    parser.description = (
        "Score runs of past seasons against their outcomes, or with --reference check them "
        "against frozen reports. An analysis manifest replays instead: "
        '{"analysis": "fixed_team_replay", "rules": [...], "runs": [...]} replays the runs\' '
        'frozen picks under explicit league rules; {"analysis": "policy_replay", "seasons": '
        "[...]}, each season a trade-check manifest, replays the hold, immediate and wait roster "
        "policies against audited payouts. Optional availability notices carry player_id, kind "
        "(injury, withdrawal or return), revealed_at and effective_from with UTC offsets. "
        "An applicable return ends the absence. Independent draws use registered event forecasts "
        "or a season-allocation approximation. Forecast gaps leave affected gains blank. "
        "The later of the decision and effective times sets an action's phase and when it "
        "changes holders. Announced commitments reserve that phase's allowance. Predeclared "
        "playoff actions apply under fresh playoff allowances before the first playoff "
        "decision in scope. A missing timestamp uses the supplied time or the first event "
        "start when both are missing. "
        "Phases with incomplete payouts are unscored. "
        "Harmonized rules produce sensitivity rows; missing rules give points-only rows. "
        "See Policy replay in docs/design.md."
    )
    _configure_run(
        parser,
        "a run spec, a JSON list of them, or an analysis manifest (fixed_team_replay, "
        "policy_replay, model_comparison; docs/design.md)",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        metavar="DIR",
        help="check the runs against the frozen reports kfgl_form_player_forecasts.csv and "
        "kfgl_form_picks.csv (read only) instead of scoring them against their outcomes",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        metavar="DIR",
        help="with --reference: ledger directory (default: reports/reproduction)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        metavar="DIR",
        help="evaluation report directory (default: reports/backtest)",
    )


def _backtest(args: argparse.Namespace) -> int:
    from fantasygolf import league_replay, model_comparison, policy_replay, research

    paths = Paths.from_env()
    ledger = args.ledger or paths.reports / "reproduction"
    report = args.report or paths.reports / "backtest"
    try:
        analysis = research.analysis_of(args.manifest)
        if analysis is not None:
            if args.reference is not None:
                raise ValueError(f"--reference checks run specs, not the {analysis!r} analysis")
            if analysis == model_comparison.ANALYSIS:
                if not args.offline:
                    raise ValueError("registered model comparison requires --offline")
                report = args.report or paths.reports / "model-comparison"
                if report.resolve().is_relative_to(args.output_dir.resolve()):
                    raise ValueError("the report directory must be separate from the run registry")
                model_comparison.compare_registered_runs(args.manifest, output_root=report)
                print(f"compared registered models; report in {report}")
                return 0
            replay = (
                policy_replay.backtest_policies
                if analysis == policy_replay.ANALYSIS
                else league_replay.replay_runs
            )
            summary = replay(args.manifest, args.output_dir, report, offline=args.offline)
        elif args.reference is None:
            summary = research.evaluate_runs(
                args.manifest, args.output_dir, report, offline=args.offline
            )
        else:
            summary = research.reproduce(
                args.manifest, args.output_dir, args.reference, ledger, offline=args.offline
            )
    except (OSError, ValueError) as exc:
        print(f"fantasygolf backtest: {exc}", file=sys.stderr)
        return 1
    if analysis == policy_replay.ANALYSIS:
        labels = ", ".join(f"{s} {label}" for s, label in summary["seasons"].items())
        print(
            f"replayed {len(summary['seasons'])} seasons ({labels}) under "
            f"{', '.join(policy_replay.POLICIES)}; report in {report}"
        )
        return 0
    if analysis is not None:
        print(
            f"replayed {len(summary['runs'])} runs under {len(summary['rules'])} rule versions: "
            f"{summary['complete']} of {summary['phase_totals']} phase totals complete; "
            f"report in {report}"
        )
        return 0
    if args.reference is None:
        scored = sum(run["scored"] for run in summary["runs"])
        blocks = sum(len(block["seasons"]) for block in summary["season_blocks"])
        print(
            f"scored {scored} of {len(summary['runs'])} runs in {blocks} season blocks; "
            f"report in {report}"
        )
        return 0
    print(
        f"checked {summary['forecast_rows']} forecast and {summary['pick_rows']} pick rows of "
        f"{len(summary['runs'])} runs: {summary['discrepancies']} discrepancies; ledger in {ledger}"
    )
    return 0


def _configure_trade_check(parser: argparse.ArgumentParser) -> None:
    parser.description = (
        "Check a proposed same-group swap against holding over a registered run's scenarios: "
        "expected gain, its spread and 5-95 interval, the slot's alternatives, the allowances "
        "left and the coverage limits. An illegal trade exits 1 and writes nothing."
    )
    parser.epilog = (
        "The decision includes announced regular commitments and their spent allowances. "
        "Forecasts carry the regular roster through remaining playoff events and exclude "
        "recorded playoff actions, including those already announced. Draws are independent "
        "per player and event. The proposed trade must be decided and take effect before the "
        "playoffs. Sensitivity runs fill a missing action timestamp from the one supplied, or "
        "use the first event start for both when neither is supplied. A manifest without rules "
        "gives a points-only report. See Policy replay in docs/design.md."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        metavar="TRADE_JSON",
        help="run spec, rules, roster and trade; docs/design.md, Policy replay",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        metavar="DIR",
        help="run registry: the run is registered in DIR/<run_id>/",
    )
    parser.add_argument(
        "--report",
        type=Path,
        metavar="DIR",
        help="directory of trade_check.json (default: reports/trade-check)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="replay from the input root without the network (required: runs never fetch)",
    )


def _trade_check(args: argparse.Namespace) -> int:
    from fantasygolf import policy_replay

    report = args.report or Paths.from_env().reports / "trade-check"
    try:
        checked = policy_replay.check_trade(
            args.manifest, args.output_dir, report, offline=args.offline
        )
    except (OSError, ValueError) as exc:
        print(f"fantasygolf trade-check: {exc}", file=sys.stderr)
        return 1
    gain = checked["expected_gain"]
    verdict = "no swap evaluated" if gain is None else f"expected gain {gain:,.0f} points"
    print(f"{checked['run_id']} ({checked['label']}): {verdict}; report in {report}")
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
        "Score runs of past seasons, check them against frozen reports, or replay fixed teams "
        "and roster policies.",
        _backtest,
        _configure_backtest,
    ),
    Command(
        "trade-check",
        "Check a proposed swap against holding over a run's scenarios, with legal allowances.",
        _trade_check,
        _configure_trade_check,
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

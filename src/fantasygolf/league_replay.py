"""Fixed-team replay under explicit league rules and reconciliation with observed envelopes.

`replay_fixed_team` scores a frozen team (slot -> player_id) against audited event money under a
versioned rule set (`historical` or `harmonized`), per phase, with coverage and bounds instead of
invented totals or ranks. `compare_replays` pairs results only within one evidence label, rule
basis, rule version and scope; `reconcile_envelope` checks a replay against an observed total and
names every exception instead of adjusting the replay. `replay_runs` is the `fixed_team_replay`
analysis of `fantasygolf backtest`. docs/design.md (Fixed-team replay) documents the contracts.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from fantasygolf import research
from fantasygolf.baseline_features import MISSED_CUT
from fantasygolf.entry_form import GROUPS
from fantasygolf.event_scoring import MISSED_CUT_RULES

ANALYSIS = "fixed_team_replay"
BASES = ("historical", "harmonized")
PHASES = ("regular", "playoff")
SCOPES = ("weighted", "pga_only")
SCOPE = "weighted"  # a replay sums weighted KFGL points over its whole calendar
MANIFEST_KEYS = ("analysis", "rules", "runs")
RULE_KEYS = ("version", "basis", "calendar", "weights", "missed_cut")
KEYS = ["phase", "event_id", "player_id"]
TOTALS = ["phase", "points", "points_lo", "points_hi", "complete", "rank", "rank_reason"]
COVERAGE = ["phase", "event_id", "available", "reason"]
SLOTS = ["slot", "player_id", "phase", "points"]
PAIRS = ["team_id", "versus", "evidence", "basis", "rule_version", "phase", "diff"]
EXCEPTIONS = ["exception", "event_id", "player_id", "detail"]
LABELS = ["run_id", "rule_version", "basis", "evidence"]
FIXED_TEAM = [*LABELS, "phase", "group", "player_id", "points", "best", "regret"]
REPORT_TOTALS = [*LABELS, "scope", *TOTALS]
REPORT_COVERAGE = ["run_id", "rule_version", "phase", "event_id", "available", "reason"]


@dataclass(frozen=True)
class ReplayRules:
    """A versioned rule set: `calendar` maps event_id -> (phase, event_class), `weights` are KFGL
    points per eligible dollar by class and `missed_cut` treats missed-cut money as EventRules."""

    version: str
    basis: str
    calendar: Mapping[str, tuple[str, str]]
    weights: Mapping[str, float]
    missed_cut: str | None = None

    def __post_init__(self) -> None:
        if self.basis not in BASES:
            raise ValueError(f"basis must be one of {BASES}, got {self.basis!r}")
        if self.missed_cut not in MISSED_CUT_RULES:
            raise ValueError(
                f"missed_cut must be one of {MISSED_CUT_RULES}, got {self.missed_cut!r}"
            )
        for event_class, weight in self.weights.items():
            number = isinstance(weight, int | float) and not isinstance(weight, bool)
            if not (number and math.isfinite(weight) and weight >= 0):
                raise ValueError(f"the weight of {event_class!r} must be a number >= 0")
        calendar = {}
        for event_id, entry in self.calendar.items():
            if not isinstance(entry, tuple | list) or len(entry) != 2:
                raise ValueError(f"{event_id}: a calendar entry is (phase, event_class)")
            phase, event_class = entry
            if phase not in PHASES:
                raise ValueError(f"{event_id}: phase must be one of {PHASES}, got {phase!r}")
            if event_class not in self.weights:
                raise ValueError(f"{event_id}: no weight for event class {event_class!r}")
            calendar[event_id] = (phase, event_class)
        object.__setattr__(self, "calendar", calendar)

    def phases(self) -> list[str]:
        """The calendar's phases, regular first."""
        return [p for p in PHASES if any(phase == p for phase, _ in self.calendar.values())]


@dataclass(frozen=True)
class FixedTeam:
    """A frozen team: an anonymous `team_id`, its `evidence` label (`real` | `proxy`) and its
    `slots` (slot -> player_id). The same slots play both phases."""

    team_id: str
    evidence: str
    slots: Mapping[int, str | None]


@dataclass(frozen=True)
class ReplayCoverage:
    """The historical field: `opponents` (`team_id`, `phase`, `points`, NaN unknown) and
    `field_size`, how many opponent teams it has (None: unknown). An optional
    `payout_gaps` maps failed calendar editions to reasons from a payout audit."""

    opponents: pd.DataFrame | None = None
    field_size: int | None = None
    payout_gaps: Mapping[str, str] | None = None


@dataclass(frozen=True)
class ReplayResult:
    """One team under one rule set; docs/design.md (Fixed-team replay) has the frames. `slots`
    (`slot`, `player_id`, `phase`, `points`) and `payments` (`phase`, `event_id`, `player_id`,
    `points`: the rostered players' outcome rows) itemize the totals."""

    team_id: str
    evidence: str
    basis: str
    rule_version: str
    scope: str
    totals: pd.DataFrame
    coverage: pd.DataFrame
    slots: pd.DataFrame = field(repr=False)
    payments: pd.DataFrame = field(repr=False)


@dataclass(frozen=True)
class ObservedEnvelope:
    """An observed total of one phase: its `scope` (`weighted` | `pga_only`), `rule_version`,
    event `window`, the bounds `points_lo`..`points_hi`, optional itemized `payments` (`event_id`,
    `player_id`, `points`) and whether the team's lineup actions are all recorded."""

    phase: str
    scope: str
    rule_version: str
    window: tuple[str, ...]
    points_lo: float
    points_hi: float
    payments: pd.DataFrame | None = None
    actions_complete: bool = True

    def __post_init__(self) -> None:
        if self.scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}, got {self.scope!r}")


@dataclass(frozen=True)
class Reconciliation:
    """`points`: the replay's phase points, never adjusted; `within`: True when nothing is
    excepted and the points lie in the envelope, False when something is excepted, None when no
    verdict is possible; `exceptions`: `exception`, `event_id`, `player_id`, `detail`."""

    points: float
    within: bool | None
    exceptions: pd.DataFrame


def _all_known_sum(values: pd.Series) -> float:
    """The sum, NaN when any value is unknown."""
    return float(values.sum(min_count=len(values))) if len(values) else 0.0


def _eligible_points(event_outcomes: pd.DataFrame, rules: ReplayRules) -> pd.DataFrame:
    """The calendar's outcome rows with `phase` and `points` (NaN: unknown). Bonuses earn
    nothing; missed-cut money follows `rules.missed_cut`."""
    rows = event_outcomes.loc[event_outcomes["event_id"].isin(rules.calendar)]
    official = rows["official_usd"].astype(float)
    eligible = official.mask(rows["kind"].eq("bonus"), 0.0)
    missed = rows["kind"].eq("missed_cut")
    if rules.missed_cut == "ineligible":
        eligible = eligible.mask(missed, 0.0)
    elif rules.missed_cut is None:  # no documented rule: a paid missed cut is unknown
        eligible = eligible.mask(missed & official.ne(0), math.nan)
    phase = rows["event_id"].map(lambda e: rules.calendar[e][0])
    weight = rows["event_id"].map(lambda e: float(rules.weights[rules.calendar[e][1]]))
    scored = rows[["event_id", "player_id"]].assign(phase=phase, points=eligible * weight)
    return scored.groupby(KEYS, sort=True)["points"].agg(_all_known_sum).reset_index()


def _player_points(scored: pd.DataFrame, rules: ReplayRules, players, gaps) -> pd.DataFrame:
    """Per phase and player: the points of the phase's events, NaN when one of them has no
    outcome rows or the player's payment there is unknown; 0 for a player without rows."""
    rows = []
    for phase in rules.phases():
        missing = any(e in gaps for e, (p, _) in rules.calendar.items() if p == phase)
        mine = scored.loc[scored["phase"].eq(phase)].groupby("player_id")["points"]
        sums = mine.agg(_all_known_sum)
        for player in players:
            points = math.nan if missing else float(sums.get(player, 0.0))
            rows.append((phase, player, points))
    return pd.DataFrame(rows, columns=["phase", "player_id", "points"])


def _rank(team_id: str, phase: str, points: float, coverage: ReplayCoverage):
    """(rank, reason): 1 + the opponents with strictly more points, only for a complete total
    against a field whose every opponent total is known."""
    if math.isnan(points):
        return math.nan, "the team's total is incomplete"
    if coverage.opponents is None:
        return math.nan, "no opponent records"
    if coverage.field_size is None:
        return math.nan, "field size unknown"
    field_ = coverage.opponents.loc[coverage.opponents["phase"].eq(phase)]
    field_ = field_.loc[field_["team_id"].ne(team_id)]
    unknown = field_.loc[field_["points"].isna(), "team_id"].nunique()
    known = field_.dropna(subset=["points"])
    if unknown:
        return math.nan, f"{unknown} opponent totals unknown in {phase}"
    if known["team_id"].duplicated().any():
        return math.nan, f"an opponent has more than one {phase} total"
    if len(known) != coverage.field_size:
        return math.nan, f"{len(known)} of {coverage.field_size} opponents known in {phase}"
    return float(1 + (known["points"].astype(float) > points).sum()), ""


def replay_fixed_team(
    team: FixedTeam,
    event_outcomes: pd.DataFrame,
    *,
    rules: ReplayRules,
    coverage: ReplayCoverage,
) -> ReplayResult:
    """Replay `team` against `event_outcomes` (`event_id`, `player_id`, `kind`, `official_usd`)
    under `rules`. A vacant required slot, a calendar event without outcome rows or an unknown
    rostered payment leaves a phase incomplete: `points` NaN, `points_lo` the known points and
    `points_hi` inf. `rank` needs a complete total and every opponent in `coverage` known."""
    scored = _eligible_points(event_outcomes, rules)
    gaps = coverage.payout_gaps
    if gaps is None:
        gaps = dict.fromkeys(rules.calendar.keys() - set(scored["event_id"]), "no outcome rows")
    else:
        scored = scored.loc[~scored["event_id"].isin(gaps)]
    roster = dict.fromkeys(GROUPS) | dict(team.slots)
    players = {player for player in roster.values() if player is not None}
    vacant = sorted(slot for slot, player in roster.items() if player is None)
    payments = scored.loc[scored["player_id"].isin(players)]
    payments = payments.reset_index(drop=True)

    cover = []
    for phase in rules.phases():
        for event_id in sorted(e for e, (p, _) in rules.calendar.items() if p == phase):
            mine = payments.loc[payments["event_id"].eq(event_id)]
            unknown = sorted(mine.loc[mine["points"].isna(), "player_id"])
            if event_id in gaps:
                cover.append((phase, event_id, False, gaps[event_id]))
            elif unknown:
                cover.append((phase, event_id, False, f"unknown payment of {', '.join(unknown)}"))
            else:
                cover.append((phase, event_id, True, ""))
    cover = pd.DataFrame(cover, columns=COVERAGE)

    points = _player_points(scored, rules, sorted(players), gaps)
    points = points.set_index(["phase", "player_id"])["points"]
    slots = pd.DataFrame(
        [
            (slot, player, phase, points.get((phase, player), math.nan))
            for phase in rules.phases()
            for slot, player in sorted(roster.items())
        ],
        columns=SLOTS,
    )

    totals = []
    for phase in rules.phases():
        complete = not vacant and bool(cover.loc[cover["phase"].eq(phase), "available"].all())
        # The known points of each slot (unknown payments skipped): a lower bound, as money
        # and weights are never negative.
        known = payments.loc[payments["phase"].eq(phase)].groupby("player_id")["points"].sum()
        lo = float(sum(known.get(player, 0.0) for player in roster.values()))
        total = lo if complete else math.nan
        rank, reason = _rank(team.team_id, phase, total, coverage)
        if vacant:
            reason = "unfilled required slots: " + ", ".join(map(str, vacant))
        totals.append((phase, total, lo, lo if complete else math.inf, complete, rank, reason))
    return ReplayResult(
        team_id=team.team_id,
        evidence=team.evidence,
        basis=rules.basis,
        rule_version=rules.version,
        scope=SCOPE,
        totals=pd.DataFrame(totals, columns=TOTALS),
        coverage=cover,
        slots=slots,
        payments=payments,
    )


def compare_replays(results) -> pd.DataFrame:
    """Per phase and ordered pair of teams with the same `evidence`, `basis`, `rule_version` and
    `scope`: `diff` = points - versus points. Results of other labels or rules are never paired."""
    rows = []
    for mine in results:
        labels = (mine.evidence, mine.basis, mine.rule_version, mine.scope)
        for other in results:
            if other.team_id == mine.team_id:
                continue
            if (other.evidence, other.basis, other.rule_version, other.scope) != labels:
                continue
            theirs = other.totals.set_index("phase")["points"]
            for phase, points in zip(mine.totals["phase"], mine.totals["points"], strict=True):
                if phase in theirs.index:
                    rows.append(
                        (mine.team_id, other.team_id, mine.evidence, mine.basis,
                         mine.rule_version, phase, points - theirs[phase])
                    )  # fmt: skip
    return pd.DataFrame(rows, columns=PAIRS)


def _cents(value: float) -> int:
    return round(value * 100)


def _payment_exceptions(result: ReplayResult, observed: ObservedEnvelope) -> list[tuple]:
    """An observed payment the replay values otherwise (to the cent) or lacks, and a replay
    payment the observation lacks; a missing item is 0."""
    ours = result.payments.loc[result.payments["phase"].eq(observed.phase)]
    ours = ours.set_index(["event_id", "player_id"])["points"]
    seen = observed.payments.groupby(["event_id", "player_id"])["points"].agg(_all_known_sum)
    rows = []
    for event_id, player_id in sorted(set(ours.index) | set(seen.index)):
        replayed = float(ours.get((event_id, player_id), 0.0))
        paid = float(seen.get((event_id, player_id), 0.0))
        if math.isnan(replayed) or math.isnan(paid):
            detail = f"observed {paid:,.2f} points, replayed {replayed:,.2f}: one is unknown"
        elif _cents(replayed) != _cents(paid):
            detail = f"observed {paid:,.2f} points, replayed {replayed:,.2f}"
        else:
            continue
        rows.append(("unexplained_payment", event_id, player_id, detail))
    return rows


def reconcile_envelope(result: ReplayResult, observed: ObservedEnvelope) -> Reconciliation:
    """Check `result` against `observed` and name every exception; the replay is never adjusted.
    A scope or rule version other than the replay's is excepted without a verdict (`within`
    None), as is an incomplete replay whose bounds overlap the envelope."""
    totals = result.totals.set_index("phase")
    phase = observed.phase
    points = float(totals.at[phase, "points"]) if phase in totals.index else math.nan
    rows = []
    comparable = True
    if observed.scope != result.scope:
        detail = f"a {observed.scope} total is not comparable with a {result.scope} replay"
        rows.append(("scope_mismatch", None, None, detail))
        comparable = False
    if observed.rule_version != result.rule_version:
        detail = f"observed under {observed.rule_version}, replayed under {result.rule_version}"
        rows.append(("rule_mismatch", None, None, detail))
        comparable = False
    calendar = set(result.coverage.loc[result.coverage["phase"].eq(phase), "event_id"])
    window = set(observed.window)
    for event_id in sorted(window - calendar):
        rows.append(("window_mismatch", event_id, None, f"observed, not in the {phase} calendar"))
    for event_id in sorted(calendar - window):
        rows.append(("window_mismatch", event_id, None, f"in the {phase} calendar, not observed"))
    if not observed.actions_complete:
        detail = "lineup actions unrecorded: the observed total may count players off the slots"
        rows.append(("actions_missing", None, None, detail))
    if comparable and observed.payments is not None:
        rows += _payment_exceptions(result, observed)
    if comparable:
        lo = float(totals.at[phase, "points_lo"]) if phase in totals.index else math.nan
        hi = float(totals.at[phase, "points_hi"]) if phase in totals.index else math.nan
        if lo > observed.points_hi or hi < observed.points_lo:
            detail = f"replayed {lo:,.2f}..{hi:,.2f}, observed "
            detail += f"{observed.points_lo:,.2f}..{observed.points_hi:,.2f}"
            rows.append(("outside_envelope", None, None, detail))
    if not comparable:
        within = None
    elif rows:
        within = False
    elif math.isnan(points):
        within = None
    else:
        within = True
    return Reconciliation(
        points=points, within=within, exceptions=pd.DataFrame(rows, columns=EXCEPTIONS)
    )


def _read_manifest(data) -> tuple[list[ReplayRules], list]:
    """The rule sets and run specs of a `fixed_team_replay` manifest object."""
    if not isinstance(data, dict) or data.get("analysis") != ANALYSIS:
        raise ValueError(f"a replay manifest is an object with analysis {ANALYSIS!r}")
    if set(data) != set(MANIFEST_KEYS):
        raise ValueError(f"a replay manifest has exactly {MANIFEST_KEYS}, got {sorted(data)}")
    for key in ("rules", "runs"):
        if not isinstance(data[key], list) or not data[key]:
            raise ValueError(f"{key} must be a non-empty list")
    rules = []
    for rule in data["rules"]:
        if not isinstance(rule, dict) or set(rule) != set(RULE_KEYS):
            raise ValueError(f"every rule set has exactly {RULE_KEYS}, got {rule!r}")
        if not isinstance(rule["calendar"], dict) or not isinstance(rule["weights"], dict):
            raise ValueError(f"{rule['version']}: calendar and weights are objects")
        rules.append(ReplayRules(**rule))
    versions = [rule.version for rule in rules]
    if len(set(versions)) != len(versions):
        raise ValueError(f"rule versions must be distinct, got {versions}")
    run_ids = [spec.get("run_id") if isinstance(spec, dict) else None for spec in data["runs"]]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError(f"run_ids must be distinct, got {run_ids}")
    return rules, data["runs"]


def _season_outcomes(paid: pd.DataFrame) -> pd.DataFrame:
    """Audited payouts as event outcomes; DNS entries earned zero and are omitted."""
    paid = paid.loc[paid["pos"].ne("DNS")]
    return pd.DataFrame(
        {
            "event_id": paid["event_id"],
            "player_id": paid["player_id"],
            "kind": paid["pos"].isin(MISSED_CUT).map({True: "missed_cut", False: "position"}),
            "official_usd": paid["money"].astype(float),
        }
    )


def replay_runs(manifest: Path, output_dir: Path, report: Path, *, offline: bool) -> dict:
    """The `fixed_team_replay` analysis of `fantasygolf backtest`: run every spec of the
    manifest as `research.run` does, replay its frozen picks (`picks.csv`) against its season's
    audited payouts under every rule set, write `fixed_team.csv`, `totals.csv` and `coverage.csv`
    to `report` and return a summary. ValueError on a malformed manifest or rule set."""
    if not offline:
        raise ValueError("research runs read only their input root: run them offline")
    path = Path(manifest)
    rules, specs = _read_manifest(json.loads(path.read_text(encoding="utf-8")))
    fixed, totals, coverage, runs = [], [], [], []
    for spec in specs:
        run_manifest, record, bundle = research._run(spec, path.parent, Path(output_dir))
        picks = pd.read_csv(
            Path(output_dir) / record["run_id"] / research.PICKS, dtype={"player_id": str}
        )
        slots = picks.set_index("group")["player_id"].astype(object)
        team = FixedTeam(
            team_id=record["run_id"],
            evidence=record["evidence"],
            slots=slots.where(slots.notna(), None).to_dict(),
        )
        events = sorted({event for rule in rules for event in rule.calendar})
        audit, paid = research._scoring_evidence(bundle, record["season"], events)
        gaps = audit.loc[~audit["payout_complete"], "reason"].to_dict()
        outcomes = _season_outcomes(paid)
        form = bundle.groups.dropna(subset=["player_id"])[["group", "player_id"]]
        form = form.drop_duplicates().astype({"group": int})
        runs.append(
            {
                **{key: record[key] for key in ("run_id", "season", "evidence")},
                "status": run_manifest["status"],
            }
        )
        for rule in rules:
            result = replay_fixed_team(
                team, outcomes, rules=rule, coverage=ReplayCoverage(payout_gaps=gaps)
            )
            labels = {
                "run_id": team.team_id,
                "rule_version": rule.version,
                "basis": rule.basis,
                "evidence": team.evidence,
            }
            candidates = _player_points(
                _eligible_points(outcomes, rule), rule, sorted(set(form["player_id"])), gaps
            )
            best = (
                form.merge(candidates, on="player_id")
                .groupby(["phase", "group"])["points"]
                .agg(lambda s: s.max(skipna=False))
                .rename("best")
                .reset_index()
            )
            slots = result.slots.rename(columns={"slot": "group"}).merge(
                best, on=["phase", "group"], how="left"
            )
            slots = slots.assign(**labels, regret=slots["best"] - slots["points"])
            fixed.append(slots[FIXED_TEAM])
            totals.append(result.totals.assign(**labels, scope=result.scope)[REPORT_TOTALS])
            coverage.append(result.coverage.assign(**labels)[REPORT_COVERAGE])
    tables = {
        "fixed_team.csv": pd.concat(fixed, ignore_index=True),
        "totals.csv": pd.concat(totals, ignore_index=True),
        "coverage.csv": pd.concat(coverage, ignore_index=True),
    }
    research._write(Path(report), {name: research._csv(t) for name, t in tables.items()})
    phases = tables["totals.csv"]
    return {
        "analysis": ANALYSIS,
        "runs": runs,
        "rules": [rule.version for rule in rules],
        "phase_totals": len(phases),
        "complete": int(phases["complete"].sum()),
    }

"""Roster policies replayed without future information, and the trade check.

`replay_policy` replays one roster policy (`hold`, `immediate` or `wait`) from a roster state
through a scenario provider's calendar: one decision point at each remaining event's start, which
sees only the observations revealed by then and the provider's forecast at that time. Policies of
one seed share the provider's draws and act only through `roster.apply_action`, so locked points
stay locked. `check_trade` (`fantasygolf trade-check`) and `backtest_policies` (the
`policy_replay` analysis of `fantasygolf backtest`) run them on a registered run.
docs/design.md (Policy replay) documents the contracts and their limits.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fantasygolf import research
from fantasygolf.baseline_features import HISTORICAL_SERIES, PLAYOFF
from fantasygolf.research_inputs import InputBundle
from fantasygolf.roster import (
    Action,
    RosterError,
    RosterRules,
    RosterState,
    apply_action,
    begin_playoffs,
    start_regular,
)

ANALYSIS = "policy_replay"
POLICIES = ("hold", "immediate", "wait")
PHASES = ("regular", "playoff")
DOCUMENTED, SENSITIVITY, POINTS_ONLY = "documented", "sensitivity", "points-only"
OBSERVATION = ["revealed_at", "kind", "event_id", "player_id", "points"]
DRAW = ["draw_id", "event_id", "player_id", "points"]
MANIFEST_KEYS = ("run", "rules", "roster", "trade")
RULE_FIELDS = (
    "version", "duplicates", "regular_swaps", "playoff_swaps", "playoff_wildcards",
    "wildcard_barred_slot",
)  # fmt: skip
ACTION_KEYS = ("kind", "slot", "incoming", "effective_at", "decision_at")
DRAWS = 400  # scenario draws of a run
SHAPE = 0.5  # gamma shape of a run's per-event multipliers: coefficient of variation 1.41
INTERVAL = (0.05, 0.95)  # the quantiles of gain_lo and gain_hi
CLOCK = "T00:00:00-05:00"  # a scope event starts at midnight of its start date, US Eastern
REVEALED = pd.Timedelta(days=4)  # a scope event's results are revealed 4 days after its start
TRADE_CHECK = "trade_check.json"
BACKTEST = ["season", "policy", "phase", "realized", "realized_vs_hold", "modelled_gain", "label"]
NO_INJURIES = (
    "wait: the backtest observes audited payouts only, no dated injury evidence, so wait never "
    "acts and equals hold"
)


@dataclass(frozen=True)
class PolicyResult:
    """One replayed policy: the final `state`, the first decision's forecast `draws`, the
    `modelled` points (`draw_id`, `phase`, `points`) of its roster under them at the replayed
    events, and its `label` (`documented` | `sensitivity` | `points-only`)."""

    state: RosterState
    draws: pd.DataFrame = field(repr=False)
    modelled: pd.DataFrame = field(repr=False)
    label: str


@dataclass(frozen=True, eq=False)
class RunScenarios:
    """Scenarios centred on a registered run's forecasts. `events`: `event_id`, `phase`,
    `starts_at`; `means`: `event_id`, `player_id`, `points` (expected, NaN if unavailable).
    Draw d is the mean x a gamma(SHAPE) multiplier, rescaled so each mean over the draws is
    exactly the forecast, drawn from `seed` in one order over the whole calendar. Revealed
    results do not update the scenarios. A player with injury evidence draws 0."""

    events: pd.DataFrame
    means: pd.DataFrame
    draws: int = DRAWS

    def forecast(self, revealed: pd.DataFrame, *, decision_at: str, seed: int) -> pd.DataFrame:
        n = len(self.means)
        u = np.random.default_rng(seed).gamma(SHAPE, 1 / SHAPE, size=(self.draws, n))
        u /= u.mean(axis=0)
        frame = pd.DataFrame(
            {
                "draw_id": np.repeat(np.arange(self.draws), n),
                "event_id": np.tile(self.means["event_id"].to_numpy(), self.draws),
                "player_id": np.tile(self.means["player_id"].to_numpy(), self.draws),
                "points": (u * self.means["points"].to_numpy(dtype=float)).reshape(-1),
            }
        )
        starts = pd.to_datetime(self.events["starts_at"], utc=True)
        future = set(self.events.loc[starts.ge(pd.Timestamp(decision_at)), "event_id"])
        frame = frame.loc[frame["event_id"].isin(future)].reset_index(drop=True)
        injured = set(revealed.loc[revealed["kind"].eq("injury"), "player_id"])
        frame.loc[frame["player_id"].isin(injured), "points"] = 0.0
        return frame


def replay_policy(
    initial_state: RosterState,
    observations: pd.DataFrame,
    scenario_provider,
    *,
    policy: str,
    rules: RosterRules | None,
    seed: int,
) -> PolicyResult:
    """Replay `policy` from `initial_state` through `scenario_provider.events` (events already
    scored there are skipped). At each remaining event's start the policy sees the observations
    revealed by then and `scenario_provider.forecast(revealed, decision_at=..., seed=seed)`;
    swaps take effect then and the event is scored from its `result` rows. `rules` None runs
    points-only: no action. ValueError on an unknown policy."""
    return _replay(
        initial_state, observations, scenario_provider, policy=policy, rules=rules, seed=seed,
        ruled=rules if rules is not None else _unruled(),
    )  # fmt: skip


def _replay(
    initial_state: RosterState,
    observations: pd.DataFrame,
    scenario_provider,
    *,
    policy: str,
    rules: RosterRules | None,
    seed: int,
    ruled: RosterRules,
    recorded: tuple = (),
) -> PolicyResult:
    """`replay_policy`, with the playoffs begun and the `recorded` playoff actions
    (`(action, decision_at, undated)`, in date order) applied under `ruled` (the rules, or a
    points-only run's stand-in) at the first playoff event. One the policy's own earlier swaps
    make illegal (already held, a duplicate) is skipped."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    acting = rules is not None and policy != "hold"
    observations = observations.reset_index(drop=True)
    revealed = pd.to_datetime(observations["revealed_at"], utc=True)
    calendar = scenario_provider.events
    starts = pd.to_datetime(calendar["starts_at"], utc=True)
    order = starts.argsort(kind="stable").to_numpy()
    calendar = calendar.iloc[order]
    # Direct providers may encode zero points with omitted rows. Registered runs need a forecast.
    sparse = not isinstance(scenario_provider, RunScenarios)
    scored = {
        a.action.event_id
        for s in _phases(initial_state)
        for a in s.actions
        if a.action.kind == "score"
    }
    state, draws, holders = initial_state, None, []
    for event_id, phase, starts_at in calendar[["event_id", "phase", "starts_at"]].itertuples(
        index=False
    ):
        if event_id in scored or (phase == "regular" and state.phase == "playoff"):
            continue
        if phase == "playoff" and state.phase == "regular":
            state = begin_playoffs(state, ruled)
            for action, decided, _ in recorded:
                changed = _try(state, action, ruled, decided)
                state = state if changed is None else changed
        instant = pd.Timestamp(starts_at)
        seen = observations.loc[revealed.le(instant)]
        first = draws is None
        if first:
            draws = scenario_provider.forecast(seen, decision_at=starts_at, seed=seed)
        if acting and policy == "immediate" and first:
            value = _expected(draws, starts.ge(instant).sum(), state, rules, sparse=sparse)
            state = _immediate(state, value, rules, starts_at)
        elif acting and policy == "wait":
            injured = set(seen.loc[seen["kind"].eq("injury"), "player_id"])
            out = [slot for slot, player in sorted(state.roster.items()) if player in injured]
            if out and state.remaining["swap"] > 0:
                now = draws if first else scenario_provider.forecast(
                    seen, decision_at=starts_at, seed=seed
                )  # fmt: skip
                value = _expected(now, starts.ge(instant).sum(), state, rules, sparse=sparse)
                state = _wait(state, out, injured, value, rules, starts_at)
        at = datetime.fromisoformat(starts_at)
        holders += [(event_id, phase, _holder(changes, at)) for changes in state.tenure.values()]
        state = _score(state, observations, revealed, event_id, starts_at, ruled)
    draws = pd.DataFrame(columns=DRAW) if draws is None else draws
    return PolicyResult(
        state=state,
        draws=draws,
        modelled=_modelled(holders, draws, sparse=sparse),
        label=POINTS_ONLY if rules is None else DOCUMENTED,
    )


def check_trade(manifest: Path, output_dir: Path, report: Path, *, offline: bool) -> dict:
    """`fantasygolf trade-check`: run the manifest's run spec as `research.run` does, check its
    trade against holding over the run's draws and write `trade_check.json` to `report`; return
    the report. ValueError (a `RosterError` for an illegal trade) before anything is forecast
    or written: a timestamp without a UTC offset, a prior action or trade taking effect in the
    playoffs (checked from the regular roster only), a decision after the last scope event."""
    if not offline:
        raise ValueError("research runs read only their input root: run them offline")
    path = Path(manifest)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("trade"), dict):
        raise ValueError(f"a trade-check manifest needs a trade object with {ACTION_KEYS}")
    case = _prepare(data, path.parent, Path(output_dir))
    trade, decided, assumed = _action(data["trade"], case.first)
    prior = [("a prior action", action) for action, _, _ in case.playoff_actions]
    for what, action in [*prior, ("the trade", trade)]:
        if _late(action, case.playoff_start):
            raise ValueError(
                f"trade-check checks a trade from the regular roster: {what}, the {action.kind} "
                f"of slot {action.slot} to {action.incoming}, takes effect in the playoffs "
                f"(from {case.playoff_start})"
            )
    last = case.events["starts_at"].iloc[-1]
    if datetime.fromisoformat(decided) > datetime.fromisoformat(last):
        raise ValueError(
            f"the trade's decision_at {decided} is after the run's last scope event ({last}): "
            "no remaining scope events"
        )
    if case.rules is not None:
        traded = apply_action(case.state, trade, rules=case.rules, decision_at=decided)
    limits = case.limits + ([_assumed(trade, case.first)] if assumed else [])
    label = SENSITIVITY if assumed and case.label == DOCUMENTED else case.label
    empty = pd.DataFrame(columns=OBSERVATION)
    draws = case.provider.forecast(empty, decision_at=decided, seed=case.record["seed"])
    starts = pd.to_datetime(case.events["starts_at"], utc=True)
    events = case.events.loc[starts.ge(pd.Timestamp(decided))]
    held = _held(case.state, events)
    hold = _modelled(held, draws)
    checked = {
        "run_id": case.record["run_id"],
        "label": label,
        "trade": data["trade"],
        "draws": int(draws["draw_id"].nunique()),
        "expected_points": {
            p: research._number(s.mean(skipna=False))
            for p, s in hold.groupby("phase", sort=False)["points"]
        },
        **dict.fromkeys(("expected_gain", "gain_sd", "gain_lo", "gain_hi", "remaining")),
        "expected_gain_by_phase": {},
        "alternatives": [],
        "limits": limits,
    }
    if case.rules is not None:
        gain = _modelled(_held(traded, events), draws, against=held)
        total = gain.groupby("draw_id")["points"].sum(min_count=gain["phase"].nunique())
        if len(total) and total.notna().all():
            lo, hi = np.quantile(total, INTERVAL)
            checked.update(
                expected_gain=float(total.mean()),
                gain_sd=research._number(total.std()),
                gain_lo=float(lo),
                gain_hi=float(hi),
            )
        checked["expected_gain_by_phase"] = {
            p: research._number(s.mean(skipna=False))
            for p, s in gain.groupby("phase", sort=False)["points"]
        }
        checked["remaining"] = dict(traded.remaining)
        for incoming in case.rules.groups.get(trade.slot, ()):
            action = Action(
                kind="swap", effective_at=trade.effective_at, slot=trade.slot, incoming=incoming
            )
            other = _try(case.state, action, case.rules, decided)
            if other is not None:
                gain = _modelled(_held(other, events), draws, against=held)
                total = gain.groupby("draw_id")["points"].sum(min_count=gain["phase"].nunique())
                expected = research._number(total.mean(skipna=False))
                checked["alternatives"].append(
                    {"slot": trade.slot, "incoming": incoming, "expected_gain": expected}
                )
    research._write(Path(report), {TRADE_CHECK: research._json(checked)})
    return checked


def backtest_policies(manifest: Path, output_dir: Path, report: Path, *, offline: bool) -> dict:
    """The `policy_replay` analysis of `fantasygolf backtest`: replay every season (a trade-check
    manifest; its trade is ignored) under every policy against its audited payouts, write
    `policy_backtest.csv`, `policy_backtest_summary.csv` and `policy_backtest_limits.csv` to
    `report` and return a summary.
    ValueError on a manifest without seasons, before anything is written."""
    if not offline:
        raise ValueError("research runs read only their input root: run them offline")
    path = Path(manifest)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) - {"analysis", "seasons"}:
        raise ValueError(f"a {ANALYSIS} manifest has exactly analysis and seasons")
    if not isinstance(data.get("seasons"), list) or not data["seasons"]:
        raise ValueError(f"a {ANALYSIS} manifest needs a non-empty seasons list")
    rows, labels, limits = [], {}, []
    for entry in data["seasons"]:
        case = _prepare(entry, path.parent, Path(output_dir))
        season = case.record["season"]
        if season in labels:
            raise ValueError(f"season {season} is listed twice")
        labels[season] = case.label
        limits += [(season, limit) for limit in case.limits]
        limits.append((season, NO_INJURIES))
        audit, paid = research._scoring_evidence(case.bundle, season, case.events["event_id"])
        gaps = audit.loc[~audit["payout_complete"], "reason"]
        event_phases = case.events.set_index("event_id")["phase"]
        incomplete = set(event_phases.loc[gaps.index])
        limits.extend(
            (season, f"{event_phases[event]}: {event}: {reason}") for event, reason in gaps.items()
        )
        observations = _results(case, paid)
        replayed = {
            policy: _replay(
                case.state, observations, case.provider, policy=policy, rules=case.rules,
                seed=case.record["seed"], ruled=case.ruled, recorded=case.playoff_actions,
            )
            for policy in POLICIES
        }  # fmt: skip
        for policy, result in replayed.items():
            if result.state.regular is None:
                continue  # the playoffs never began, so no recorded playoff action applied
            applied = [a.action for a in result.state.actions]
            limits += [
                (season, f"{policy}: skipped the recorded playoff {a.kind} of slot {a.slot} to "
                 f"{a.incoming}: the policy's own earlier swaps made it illegal")
                for a, _, _ in case.playoff_actions
                if a not in applied
            ]  # fmt: skip
        holdings = {
            policy: [
                holding
                for state in _phases(result.state)
                for holding in _held(state, case.events.loc[case.events["phase"].eq(state.phase)])
            ]
            for policy, result in replayed.items()
        }
        realized = {p: _realized(r.state) for p, r in replayed.items()}
        for policy in POLICIES:
            gain = _modelled(holdings[policy], replayed[policy].draws, against=holdings["hold"])
            for phase in (p for p in PHASES if p in set(event_phases)):
                if phase in incomplete:
                    rows.append((season, policy, phase, np.nan, np.nan, np.nan, case.label))
                    continue
                points = realized[policy][phase]
                mine = gain.loc[gain["phase"].eq(phase), "points"]
                rows.append(
                    (season, policy, phase, points, points - realized["hold"][phase],
                     float(mine.mean(skipna=False)), case.label)
                )  # fmt: skip
    frame = pd.DataFrame(rows, columns=BACKTEST)
    summary = (
        frame.groupby(["policy", "phase"], sort=False)["realized_vs_hold"]
        .agg(seasons="count", mean_vs_hold="mean", sd_vs_hold="std")
        .reset_index()
    )
    research._write(
        Path(report),
        {
            "policy_backtest.csv": research._csv(frame),
            "policy_backtest_summary.csv": research._csv(summary),
            "policy_backtest_limits.csv": research._csv(
                pd.DataFrame(limits, columns=["season", "limit"])
            ),
        },
    )
    return {"analysis": ANALYSIS, "seasons": labels, "rows": len(frame)}


@dataclass(frozen=True)
class _Case:
    """One trade-check manifest prepared: its run, calendar, scenarios, rules and start state.
    `ruled` is the rules or a points-only run's stand-in; `playoff_actions` the recorded actions
    taking effect from `playoff_start` (None without a playoff event) on, kept for the playoffs."""

    record: dict
    bundle: InputBundle
    events: pd.DataFrame
    provider: RunScenarios
    rules: RosterRules | None
    ruled: RosterRules
    state: RosterState
    playoff_actions: tuple
    playoff_start: str | None
    first: str
    label: str
    limits: list[str]


def _prepare(entry, base: Path, output_dir: Path) -> _Case:
    """Run the entry's run spec, read its rules (groups from the entry form) and build the
    regular roster with its prior actions in date order; an undated one is assumed at the first
    decision point. Actions taking effect from the playoff start on are kept for the playoffs
    and checked now on the playoffs begun from this roster, so they apply there as recorded."""
    if not isinstance(entry, dict) or not {"run", "roster"} <= set(entry) <= set(MANIFEST_KEYS):
        raise ValueError(f"a trade-check manifest has run, roster and optionally {MANIFEST_KEYS}")
    roster = entry["roster"]
    if (
        not isinstance(roster, dict)
        or set(roster) - {"entry", "actions"}
        or not isinstance(roster.get("entry"), dict)
        or not isinstance(roster.get("actions", []), list)
    ):
        raise ValueError("roster is {'entry': {slot: player_id}, 'actions': [...]}")
    _, record, bundle = research._run(entry["run"], base, output_dir)
    form = bundle.groups.dropna(subset=["player_id"])
    groups = {int(g): tuple(sorted(set(p))) for g, p in form.groupby("group")["player_id"]}
    events, playoff_start = _calendar(record, bundle)
    means, unforecast = _means(record, output_dir, events)
    first = events["starts_at"].iloc[0]
    recorded = sorted(
        (_action(raw, first) for raw in roster.get("actions", [])),
        key=lambda item: datetime.fromisoformat(item[0].effective_at),
    )
    regular = [item for item in recorded if not _late(item[0], playoff_start)]
    playoff = [item for item in recorded if _late(item[0], playoff_start)]
    rules = _rules(entry["rules"], groups) if "rules" in entry else None
    ruled = rules or _unruled(groups, regular, playoff)
    state = start_regular({int(slot): p for slot, p in roster["entry"].items()}, ruled)
    for action, decided, _ in regular:
        state = apply_action(state, action, rules=ruled, decision_at=decided)
    trial = begin_playoffs(state, ruled)
    for action, decided, _ in playoff:
        trial = apply_action(trial, action, rules=ruled, decision_at=decided)
    limits = [
        f"draws: {DRAWS} scenarios centred on run {record['run_id']}'s {record['method']} "
        f"forecasts (cutoff {record['cutoff']}), split over its scope events by purse x weight "
        f"and drawn independently per player and event (gamma shape {SHAPE}); not a joint "
        "full-field simulation, and results or injuries revealed later do not update them",
        f"calendar: the run's {len(events)} scope events, {first[:10]} to "
        f"{events['starts_at'].iloc[-1][:10]}; the trade is checked from the regular roster",
    ]
    if unforecast:
        limits.append(f"forecast unavailable: {', '.join(unforecast)}")
    if rules is None:
        limits.append(
            "points-only: no documented rules, so allowances are unknown, recorded actions "
            "apply as recorded and no swap is evaluated"
        )
    if playoff:
        limits.append(
            f"recorded playoff actions: {len(playoff)} taking effect from the playoff start "
            f"({playoff_start}) apply when the playoffs begin, under the playoff allowances"
        )
    limits += [_assumed(action, first) for action, _, undated in recorded if undated]
    assumed = any(undated for _, _, undated in recorded)
    label = POINTS_ONLY if rules is None else SENSITIVITY if assumed else DOCUMENTED
    provider = RunScenarios(events=events[["event_id", "phase", "starts_at"]], means=means)
    return _Case(
        record, bundle, events, provider, rules, ruled, state, tuple(playoff), playoff_start,
        first, label, limits,
    )  # fmt: skip


def _calendar(record: dict, bundle: InputBundle) -> tuple[pd.DataFrame, str | None]:
    """The run's scope events in start order with `phase` (playoff from the season's first
    series-027 event, in the scope or the schedule, on) and `starts_at`, and the playoff start
    (`starts_at` of that event's date; None without one)."""
    events = pd.DataFrame(record["scope"]["events"])
    events["start_date"] = pd.to_datetime(events["start_date"])
    schedule = bundle.features["schedules"]
    listed = pd.concat(
        [
            events[["event_id", "start_date"]],
            schedule.loc[schedule["year"].eq(record["season"]), ["event_id", "start_date"]],
        ]
    )
    series = listed["event_id"].map(lambda e: HISTORICAL_SERIES.get(e, str(e)[-3:]))
    playoff = listed.loc[series.eq(PLAYOFF), "start_date"].min()
    events["phase"] = np.where(events["start_date"].ge(playoff), "playoff", "regular")
    events["starts_at"] = events["start_date"].dt.strftime("%Y-%m-%d") + CLOCK
    start = None if pd.isna(playoff) else playoff.strftime("%Y-%m-%d") + CLOCK
    ordered = events.sort_values(["start_date", "event_id"], kind="stable")
    return ordered.reset_index(drop=True), start


def _means(record: dict, output_dir: Path, events: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Each candidate's expected points at each scope event: the run's forecast x the event's
    share of the scope budget (purse x weight). Missing forecasts stay NaN."""
    forecasts = pd.read_csv(
        Path(output_dir) / record["run_id"] / research.FORECASTS, dtype={"player_id": str}
    )
    budget = events["purse"] * events["weight"]
    share = budget / budget.sum() if budget.sum() > 0 else budget * 0.0
    means = forecasts[["player_id", "expected_points"]].merge(
        events[["event_id"]].assign(share=share), how="cross"
    )
    means["points"] = means["expected_points"] * means["share"]
    unforecast = sorted(forecasts.loc[forecasts["expected_points"].isna(), "player_id"])
    return means[["event_id", "player_id", "points"]], unforecast


def _rules(raw, groups: dict) -> RosterRules:
    if not isinstance(raw, dict) or "version" not in raw or set(raw) - set(RULE_FIELDS):
        raise ValueError(f"rules hold {RULE_FIELDS} with a version; groups are the entry form's")
    for key in RULE_FIELDS[2:]:
        value = raw.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"rules {key} must be a whole number >= 0, got {value!r}")
    return RosterRules(groups=groups, **raw)


def _unruled(groups: dict | None = None, regular=(), playoff=()) -> RosterRules:
    """The stand-in of a points-only run: group eligibility only and as many swaps (and playoff
    wildcards) as the `regular` and `playoff` recorded actions hold, so they apply as recorded
    and no other action can."""
    kinds = [action.kind for action, _, _ in playoff]
    return RosterRules(
        version=POINTS_ONLY, groups=groups or {}, regular_swaps=len(regular),
        playoff_swaps=kinds.count("swap"), playoff_wildcards=kinds.count("wildcard"),
        wildcard_barred_slot=0,
    )  # fmt: skip


def _action(raw, first: str) -> tuple[Action, str, bool]:
    """(action, decision_at, undated): an action without `effective_at` or `decision_at` is
    assumed at the first decision point `first`. ValueError on a timestamp that is not ISO 8601
    with a UTC offset."""
    if not isinstance(raw, dict) or "kind" not in raw or set(raw) - set(ACTION_KEYS):
        raise ValueError(f"an action holds {ACTION_KEYS}, got {raw!r}")
    undated = raw.get("effective_at") is None or raw.get("decision_at") is None
    for key in () if undated else ("effective_at", "decision_at"):
        try:
            offset = datetime.fromisoformat(raw[key]).tzinfo
        except (TypeError, ValueError):
            offset = None
        if offset is None:
            raise ValueError(
                f"{key} of the {raw['kind']} of slot {raw.get('slot')} must be an ISO 8601 "
                f"timestamp with a UTC offset, got {raw[key]!r}"
            )
    action = Action(
        kind=raw["kind"],
        effective_at=first if undated else raw["effective_at"],
        slot=raw.get("slot"),
        incoming=raw.get("incoming"),
    )
    return action, first if undated else raw["decision_at"], undated


def _late(action: Action, playoff_start: str | None) -> bool:
    """Whether `action` takes effect in the playoffs: at or after `playoff_start`."""
    if playoff_start is None:
        return False
    return datetime.fromisoformat(action.effective_at) >= datetime.fromisoformat(playoff_start)


def _assumed(action: Action, first: str) -> str:
    return (
        f"sensitivity: the undated {action.kind} of slot {action.slot} to {action.incoming} is "
        f"assumed at the first decision point, {first}"
    )


def _results(case: _Case, paid: pd.DataFrame) -> pd.DataFrame:
    """Audited KFGL points as `result` observations, revealed after the event starts."""
    events = case.events.set_index("event_id")
    revealed = paid["event_id"].map(lambda e: pd.Timestamp(events.at[e, "starts_at"]) + REVEALED)
    return pd.DataFrame(
        {
            "revealed_at": revealed.map(lambda t: t.isoformat()),
            "kind": "result",
            "event_id": paid["event_id"],
            "player_id": paid["player_id"],
            "points": research._kfgl_money(paid) * paid["event_id"].map(events["weight"]),
        },
        columns=OBSERVATION,
    ).reset_index(drop=True)


def _immediate(state, value: pd.Series, rules: RosterRules, at: str) -> RosterState:
    """Same-group swaps by decreasing expected gain, positive only, one per slot."""
    gains = sorted(
        (value[holder] - value[incoming], slot, incoming)
        for slot, holder in state.roster.items()
        if holder in value
        for incoming in rules.groups.get(slot, ())
        if incoming != holder and incoming in value
    )
    swapped = set()
    for loss, slot, incoming in gains:
        if loss >= 0 or state.remaining["swap"] < 1:
            break
        action = Action(kind="swap", effective_at=at, slot=slot, incoming=incoming)
        changed = None if slot in swapped else _try(state, action, rules, at)
        if changed is not None:
            state, swapped = changed, swapped | {slot}
    return state


def _wait(state, slots, injured: set, value: pd.Series, rules: RosterRules, at: str):
    """Each injured incumbent's slot to the same-group player with the highest expected points
    (above 0, without injury evidence)."""
    for slot in slots:
        options = sorted(
            (-value[p], p)
            for p in rules.groups.get(slot, ())
            if p != state.roster[slot] and p not in injured and p in value
        )
        for negative, incoming in options:
            if negative >= 0 or state.remaining["swap"] < 1:
                break
            action = Action(kind="swap", effective_at=at, slot=slot, incoming=incoming)
            changed = _try(state, action, rules, at)
            if changed is not None:
                state = changed
                break
    return state


def _try(state, action: Action, rules: RosterRules, decided: str) -> RosterState | None:
    try:
        return apply_action(state, action, rules=rules, decision_at=decided)
    except RosterError:
        return None


def _score(state, observations, revealed, event_id: str, starts_at: str, rules) -> RosterState:
    """The event scored from its `result` rows, decided when the last of them was revealed."""
    rows = (
        observations["kind"].eq("result")
        & observations["event_id"].eq(event_id)
        & observations["points"].notna()
    )
    if not rows.any():
        return state
    points = observations.loc[rows].set_index("player_id")["points"].astype(float)
    action = Action(
        kind="score", effective_at=starts_at, event_id=event_id, points=points.to_dict()
    )
    decided = observations.at[revealed[rows].idxmax(), "revealed_at"]
    return apply_action(state, action, rules=rules, decision_at=decided)


def _expected(draws: pd.DataFrame, events: int, state, rules, *, sparse: bool) -> pd.Series:
    """Expected points of players with coverage over the remaining events and draws."""
    n = draws["draw_id"].nunique()
    totals = draws.groupby("player_id")["points"].agg(["sum", "count", "size"])
    required = totals["size"] if sparse else n * events
    value = (totals["sum"] / n).where(totals["count"].eq(required))
    if sparse:
        players = set(state.roster.values()).union(*rules.groups.values())
        value = value.reindex(sorted(players), fill_value=0.0)
    return value.dropna()


def _holder(changes, at: datetime) -> str:
    return next(player for start, player in reversed(changes) if start is None or start <= at)


def _held(state: RosterState, events: pd.DataFrame) -> list[tuple]:
    """(event_id, phase, player_id) per slot: who holds it at each event's start."""
    return [
        (event_id, phase, _holder(changes, datetime.fromisoformat(starts_at)))
        for event_id, phase, starts_at in events[["event_id", "phase", "starts_at"]].itertuples(
            index=False
        )
        for changes in state.tenure.values()
    ]


def _modelled(
    holders: list[tuple], draws: pd.DataFrame, *, against=(), sparse=False
) -> pd.DataFrame:
    """Points by draw and phase, or a paired difference after shared holdings cancel."""
    terms = Counter(holders)
    terms.subtract(against)
    held = pd.DataFrame(
        [(*key, slots) for key, slots in terms.items() if slots],
        columns=["event_id", "phase", "player_id", "slots"],
    )
    joined = held.merge(draws[DRAW], on=["event_id", "player_id"])
    joined["points"] *= joined["slots"]
    totals = joined.groupby(["draw_id", "phase"])["points"].agg(["sum", "count", "size"])
    phases = {phase for _, phase, _ in holders}
    index = pd.MultiIndex.from_product(
        [sorted(set(draws["draw_id"])), [p for p in PHASES if p in phases]],
        names=["draw_id", "phase"],
    )
    totals = totals.reindex(index, fill_value=0)
    phase_size = index.get_level_values("phase").map(held.groupby("phase").size()).fillna(0)
    required = totals["size"] if sparse else phase_size
    points = totals["sum"].astype(float).where(totals["count"].eq(required))
    return points.rename("points").reset_index()


def _phases(state: RosterState) -> list[RosterState]:
    return [state] if state.regular is None else [state.regular, state]


def _realized(state: RosterState) -> dict[str, float]:
    return {s.phase: float(sum(e.points for e in s.earned)) for s in _phases(state)}

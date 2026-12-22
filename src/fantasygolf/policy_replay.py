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
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fantasygolf import research
from fantasygolf.baseline_features import HISTORICAL_SERIES, PLAYOFF, _decision_cutoff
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
from fantasygolf.sources.snapshots import _instant

ANALYSIS = "policy_replay"
POLICIES = ("hold", "immediate", "wait")
PHASES = ("regular", "playoff")
DOCUMENTED, SENSITIVITY, POINTS_ONLY = "documented", "sensitivity", "points-only"
OBSERVATION = ["revealed_at", "kind", "event_id", "player_id", "points"]
DRAW = ["draw_id", "event_id", "player_id", "points"]
AVAILABILITY = ("injury", "withdrawal", "return")
MANIFEST_KEYS = ("run", "rules", "roster", "trade", "availability")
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
NO_INJURIES = "wait: without dated availability evidence, wait makes no policy swaps"


@dataclass(frozen=True)
class PolicyResult:
    """One replayed policy: the final `state`, the first decision's forecast `draws`, the
    `modelled` points (`draw_id`, `phase`, `points`) of its roster under the `event_draws`
    at each event's decision, and its coverage `label`."""

    state: RosterState
    draws: pd.DataFrame = field(repr=False)
    modelled: pd.DataFrame = field(repr=False)
    label: str
    event_draws: pd.DataFrame | None = field(default=None, repr=False)
    sparse: bool = True  # Omitted rows mean zero for direct providers that use sparse draws.


@dataclass(frozen=True, eq=False)
class RunScenarios:
    """Scenarios centred on a registered run's forecasts. `events`: `event_id`, `phase`,
    `starts_at`; `means`: `event_id`, `player_id`, `points` (expected, NaN if unavailable).
    Draw d is the mean x a gamma(SHAPE) multiplier, rescaled so each mean over the draws is
    exactly the forecast, drawn from `seed` in one order over the whole calendar. Revealed
    results do not update the scenarios. An active absence zeros available draws."""

    events: pd.DataFrame
    means: pd.DataFrame
    draws: int = DRAWS
    _cached_draws: tuple[int, pd.DataFrame] | None = field(default=None, init=False, repr=False)

    def forecast(self, revealed: pd.DataFrame, *, decision_at: str, seed: int) -> pd.DataFrame:
        instant = pd.Timestamp(decision_at)
        starts = pd.to_datetime(self.events["starts_at"], utc=True, format="ISO8601")
        future = self.events.loc[starts.ge(instant), "event_id"]
        base = self._draws(seed)
        frame = base.loc[base["event_id"].isin(future)].reset_index(drop=True)
        if absent := _absent(revealed, instant):
            frame.loc[frame["player_id"].isin(absent) & frame["points"].notna(), "points"] = 0.0
        return frame

    def _draws(self, seed: int) -> pd.DataFrame:
        cached = self._cached_draws
        if cached is not None and cached[0] == seed:
            return cached[1]
        n = len(self.means)
        u = np.random.default_rng(seed).gamma(SHAPE, 1 / SHAPE, size=(self.draws, n))
        u /= u.mean(axis=0)
        draws = pd.DataFrame(
            {
                "draw_id": np.repeat(np.arange(self.draws), n),
                "event_id": np.tile(self.means["event_id"].to_numpy(), self.draws),
                "player_id": np.tile(self.means["player_id"].to_numpy(), self.draws),
                "points": (u * self.means["points"].to_numpy(dtype=float)).reshape(-1),
            }
        )
        object.__setattr__(self, "_cached_draws", (seed, draws))
        return draws


def _absent(observations: pd.DataFrame, instant: pd.Timestamp) -> set[str]:
    notices = observations.loc[observations["kind"].isin(AVAILABILITY)]
    revealed = pd.to_datetime(notices["revealed_at"], utc=True, format="ISO8601")
    effective = pd.to_datetime(
        notices.get("effective_from", notices["revealed_at"]), utc=True, format="ISO8601"
    ).fillna(revealed)
    known = notices.assign(revealed=revealed, effective=effective)
    latest = (
        known.loc[revealed.le(instant) & effective.le(instant)]
        .sort_values(["effective", "revealed"])
        .drop_duplicates("player_id", keep="last")
    )
    return set(latest.loc[latest["kind"].ne("return"), "player_id"])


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
    regular_actions: tuple = (),
    playoff_actions: tuple = (),
) -> PolicyResult:
    """Reserve announced actions before each event's decision and score effective holders."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    acting = rules is not None and policy != "hold"
    observations = observations.reset_index(drop=True)
    revealed = pd.to_datetime(observations["revealed_at"], utc=True, format="ISO8601")
    calendar = scenario_provider.events
    starts = pd.to_datetime(calendar["starts_at"], utc=True, format="ISO8601")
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
    state, draws, holders, forecasts = initial_state, None, [], []
    pending = {"regular": deque(regular_actions), "playoff": deque(playoff_actions)}
    for event_id, phase, starts_at in calendar[["event_id", "phase", "starts_at"]].itertuples(
        index=False
    ):
        if event_id in scored or (phase == "regular" and state.phase == "playoff"):
            continue
        instant = pd.Timestamp(starts_at)
        if phase == "playoff" and state.phase == "regular":
            # Regular actions can be declared after the last regular event in the scope.
            state = _apply_recorded(state, pending["regular"], ruled, instant)
            state = begin_playoffs(state, ruled, starts_at=starts_at)
        state = _apply_recorded(state, pending[phase], ruled, instant)
        at = datetime.fromisoformat(starts_at)
        roster = state.roster_at(at)
        seen = observations.loc[revealed.le(instant)]
        now = scenario_provider.forecast(seen, decision_at=starts_at, seed=seed)
        forecasts.append(now.loc[now["event_id"].eq(event_id)])
        first = draws is None
        if first:
            draws = now
        if acting and policy == "immediate" and first:
            value = _expected(now, starts.ge(instant).sum(), roster, rules, sparse=sparse)
            state = _immediate(state, roster, value, rules, starts_at)
        elif acting and policy == "wait":
            injured = _absent(seen, instant)
            out = [slot for slot, player in sorted(roster.items()) if player in injured]
            if out and state.remaining["swap"] > 0:
                value = _expected(now, starts.ge(instant).sum(), roster, rules, sparse=sparse)
                state = _wait(state, out, injured, value, rules, starts_at)
        holders += [(event_id, phase, player) for player in state.roster_at(at).values()]
        state = _score(state, observations, revealed, event_id, starts_at, ruled)
    draws = pd.DataFrame(columns=DRAW) if draws is None else draws
    event_draws = pd.concat(forecasts, ignore_index=True) if forecasts else draws
    return PolicyResult(
        state=state,
        draws=draws,
        modelled=_modelled(holders, event_draws, sparse=sparse),
        label=POINTS_ONLY if rules is None else DOCUMENTED,
        event_draws=event_draws,
        sparse=sparse,
    )


def check_trade(manifest: Path, output_dir: Path, report: Path, *, offline: bool) -> dict:
    """`fantasygolf trade-check`: run the manifest's run spec as `research.run` does, check its
    trade against holding over the run's draws and write `trade_check.json` to `report`; return
    the report. ValueError (a `RosterError` for an illegal trade) before anything is forecast
    or written: a timestamp without a UTC offset, a playoff trade, a decision after the last
    scope event. Forecasts carry the regular roster through any remaining playoff events."""
    if not offline:
        raise ValueError("research runs read only their input root: run them offline")
    path = Path(manifest)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("trade"), dict):
        raise ValueError(f"a trade-check manifest needs a trade object with {ACTION_KEYS}")
    case = _prepare(data, path.parent, Path(output_dir))
    trade, decided, assumption = _action(data["trade"], case.first)
    if _in_playoffs(trade.effective_at, case.playoff_start):
        raise ValueError("trade-check checks a trade from the regular roster, before the playoffs")
    last = case.events["starts_at"].iloc[-1]
    if datetime.fromisoformat(decided) > datetime.fromisoformat(last):
        raise ValueError(
            f"the trade's decision_at {decided} is after the run's last scope event ({last}): "
            "no remaining scope events"
        )
    _check_forecast_cutoff(case.record, decided)
    state = case.state
    for action, known_at, _ in case.regular_actions:
        if pd.Timestamp(known_at) > pd.Timestamp(decided):
            break
        state = apply_action(state, action, rules=case.ruled, decision_at=known_at)
    if case.rules is not None:
        traded = apply_action(state, trade, rules=case.rules, decision_at=decided)
    limits = [
        *case.limits,
        "trade-check carries the regular roster through remaining playoff events and excludes "
        "recorded playoff actions from the forecast, including those already announced",
    ]
    if assumption:
        limits.append(assumption)
    label = SENSITIVITY if assumption and case.label == DOCUMENTED else case.label
    draws = case.provider.forecast(case.availability, decision_at=decided, seed=case.record["seed"])
    starts = pd.to_datetime(case.events["starts_at"], utc=True)
    events = case.events.loc[starts.ge(pd.Timestamp(decided))]
    held = _held(state, events)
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
            other = _try(state, action, case.rules, decided)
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
        _check_forecast_cutoff(case.record, case.first)
        season = case.record["season"]
        if season in labels:
            raise ValueError(f"season {season} is listed twice")
        labels[season] = case.label
        limits += [(season, limit) for limit in case.limits]
        if case.availability.empty:
            limits.append((season, NO_INJURIES))
        trial = case.state
        for actions in (case.regular_actions, case.playoff_actions):
            for action, decided, _ in actions:
                trial = apply_action(trial, action, rules=case.ruled, decision_at=decided)
            if trial.phase == "regular":
                trial = begin_playoffs(trial, case.ruled)
        audit, paid = research._scoring_evidence(case.bundle, season, case.events["event_id"])
        gaps = audit.loc[~audit["payout_complete"], "reason"]
        event_phases = case.events.set_index("event_id")["phase"]
        incomplete = set(event_phases.loc[gaps.index])
        limits.extend(
            (season, f"{event_phases[event]}: {event}: {reason}") for event, reason in gaps.items()
        )
        observations = pd.concat([_results(case, paid), case.availability], ignore_index=True)
        replayed = {
            policy: _replay(
                case.state, observations, case.provider, policy=policy, rules=case.rules,
                seed=case.record["seed"], ruled=case.ruled,
                regular_actions=case.regular_actions, playoff_actions=case.playoff_actions,
            )
            for policy in POLICIES
        }  # fmt: skip
        for policy, result in replayed.items():
            applied = [a.action for state in _phases(result.state) for a in state.actions]
            limits += [
                (season, f"{policy}: skipped the recorded {a.kind} of slot {a.slot} to "
                 f"{a.incoming} at {a.effective_at}")
                for a, _, _ in case.regular_actions + case.playoff_actions if a not in applied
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
            gain = _modelled(
                holdings[policy], replayed["hold"].event_draws, against=holdings["hold"]
            )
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
        frame.groupby(["policy", "phase", "label"], sort=False)["realized_vs_hold"]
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
    taking effect from `playoff_start` (None without a playoff event) on."""

    record: dict
    bundle: InputBundle
    events: pd.DataFrame
    provider: RunScenarios
    rules: RosterRules | None
    ruled: RosterRules
    state: RosterState
    availability: pd.DataFrame
    regular_actions: tuple
    playoff_actions: tuple
    playoff_start: str | None
    first: str
    label: str
    limits: list[str]


def _prepare(entry, base: Path, output_dir: Path) -> _Case:
    """Read the run and entry, grouping actions by effective phase in decision order."""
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
    registered, record, bundle = research._run(entry["run"], base, output_dir)
    form = bundle.groups.dropna(subset=["player_id"])
    groups = {int(g): tuple(sorted(set(p))) for g, p in form.groupby("group")["player_id"]}
    events, playoff_start = _calendar(record, bundle)
    first = events["starts_at"].iloc[0]
    recorded = sorted(
        (_action(raw, first) for raw in roster.get("actions", [])),
        key=lambda item: (
            datetime.fromisoformat(item[1]),
            datetime.fromisoformat(item[0].effective_at),
        ),
    )
    regular, playoff = [], []
    for item in recorded:
        phase_actions = playoff if _in_playoffs(item[0].effective_at, playoff_start) else regular
        phase_actions.append(item)
    raw_rules = entry.get("rules", {})
    rules = _rules(raw_rules, groups) if "rules" in entry else None
    harmonized = rules is not None and raw_rules.get("basis") == "harmonized"
    ruled = rules or _unruled(groups, regular, playoff)
    state = start_regular({int(slot): p for slot, p in roster["entry"].items()}, ruled)
    availability = _availability(entry.get("availability", []))
    weekly = research.EVENT_FORECASTS in registered["outputs"]
    means = _means(output_dir / record["run_id"], events, set(form["player_id"]), weekly=weekly)
    limits = [
        f"draws: {DRAWS} scenarios centred on run {record['run_id']}'s {record['method']} "
        f"forecasts (cutoff {record['cutoff']}), independent per player and event (gamma shape "
        f"{SHAPE}); availability can zero or restore means, and results do not refit them",
        "forecast basis: registered event expectations"
        if weekly
        else "forecast basis: season-allocation approximation by purse x weight",
        f"calendar: the run's {len(events)} scope events, {first[:10]} to "
        f"{events['starts_at'].iloc[-1][:10]}",
    ]
    gaps = means.loc[means["points"].isna()].groupby("event_id")["player_id"].agg(", ".join)
    limits.extend(f"forecast unavailable for {event}: {ids}" for event, ids in gaps.items())
    if rules is None:
        limits.append(
            "points-only: no documented rules, so allowances are unknown, recorded actions "
            "apply as recorded and no swap is evaluated"
        )
    if harmonized:
        limits.append("sensitivity: supplied harmonized roster rules")
    assumptions = [assumption for _, _, assumption in recorded if assumption]
    limits += assumptions
    assumed = harmonized or bool(assumptions)
    label = POINTS_ONLY if rules is None else SENSITIVITY if assumed else DOCUMENTED
    provider = RunScenarios(events=events[["event_id", "phase", "starts_at"]], means=means)
    return _Case(
        record, bundle, events, provider, rules, ruled, state, availability, tuple(regular),
        tuple(playoff), playoff_start, first, label, limits,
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


def _means(directory: Path, events: pd.DataFrame, players: set, *, weekly: bool) -> pd.DataFrame:
    artifact = research.EVENT_FORECASTS if weekly else research.FORECASTS
    forecast = pd.read_csv(directory / artifact, dtype={"player_id": str})
    index = pd.MultiIndex.from_product(
        [events["event_id"], sorted(players | set(forecast["player_id"]))],
        names=["event_id", "player_id"],
    )
    if weekly:
        points = forecast.set_index(index.names)["expected_points"].reindex(index)
    else:
        calendar = events.set_index("event_id")
        budget = pd.to_numeric(calendar["purse"], errors="coerce") * calendar["weight"]
        total = budget.sum()
        share = budget / (total if np.isfinite(total) and total > 0 else np.nan)
        points = index.get_level_values("player_id").map(
            forecast.set_index("player_id")["expected_points"]
        ) * index.get_level_values("event_id").map(share)
        points = pd.Series(points, index=index)
    return points.rename("points").reset_index()


def _rules(raw, groups: dict) -> RosterRules:
    if not isinstance(raw, dict) or "version" not in raw or set(raw) - {*RULE_FIELDS, "basis"}:
        raise ValueError(f"rules hold {RULE_FIELDS} with a version; groups are the entry form's")
    if raw.get("basis", "historical") not in ("historical", "harmonized"):
        raise ValueError("rules basis must be historical or harmonized")
    for key in RULE_FIELDS[2:]:
        value = raw.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"rules {key} must be a whole number >= 0, got {value!r}")
    return RosterRules(groups=groups, **{key: raw[key] for key in RULE_FIELDS if key in raw})


def _availability(raw) -> pd.DataFrame:
    columns = ["player_id", "kind", "revealed_at", "effective_from"]
    if not isinstance(raw, list):
        raise ValueError("availability must be a list of dated notices")
    rows = []
    for notice in raw:
        if (
            not isinstance(notice, dict)
            or set(notice) != set(columns)
            or notice["kind"] not in AVAILABILITY
            or not isinstance(notice["player_id"], str)
        ):
            raise ValueError(f"availability notices need {columns} and a kind in {AVAILABILITY}")
        for key in ("revealed_at", "effective_from"):
            _instant(notice[key], key)
        player = notice["player_id"].removeprefix("pgatour:")
        if not player.isascii() or not player.isdecimal():
            raise ValueError(f"invalid availability player_id {notice['player_id']!r}")
        rows.append({**notice, "player_id": "pgatour:" + player.zfill(5)})
    return pd.DataFrame(rows, columns=[*OBSERVATION, "effective_from"])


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


def _action(raw, first: str) -> tuple[Action, str, str | None]:
    """Return an action, its decision time and any timestamp assumption for the limits."""
    if not isinstance(raw, dict) or "kind" not in raw or set(raw) - set(ACTION_KEYS):
        raise ValueError(f"an action holds {ACTION_KEYS}, got {raw!r}")
    kind, slot, incoming = raw["kind"], raw.get("slot"), raw.get("incoming")
    effective, decided = raw.get("effective_at"), raw.get("decision_at")
    assumed = []
    for key, value in (("effective_at", effective), ("decision_at", decided)):
        if value is None:
            assumed.append(key)
        else:
            _instant(value, f"{key} of the {kind} of slot {slot}")
    decided = decided or effective or first
    effective = effective or decided
    limit = None
    if assumed:
        fields = " and ".join(assumed)
        limit = (
            f"sensitivity: assumed {fields} = {decided} for the {kind} of slot {slot} to {incoming}"
        )
    action = Action(
        kind=kind,
        effective_at=max((effective, decided), key=datetime.fromisoformat),
        slot=slot,
        incoming=incoming,
    )
    return action, decided, limit


def _in_playoffs(at: str, playoff_start: str | None) -> bool:
    if playoff_start is None:
        return False
    return datetime.fromisoformat(at) >= datetime.fromisoformat(playoff_start)


def _check_forecast_cutoff(record: dict, decision_at: str) -> None:
    cutoff = _decision_cutoff(record["cutoff"], record["spec"].get("target_season"))
    if cutoff.tzinfo is None:
        cutoff = pd.Timestamp(cutoff.date().isoformat() + CLOCK)
    if cutoff > pd.Timestamp(decision_at):
        raise ValueError(f"run {record['run_id']} cutoff {record['cutoff']} is after {decision_at}")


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


def _immediate(state, roster, value: pd.Series, rules: RosterRules, at: str) -> RosterState:
    """Same-group swaps by decreasing expected gain, positive only, one per slot."""
    gains = sorted(
        (value[holder] - value[incoming], slot, incoming)
        for slot, holder in roster.items()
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
            (-value[p], p) for p in rules.groups.get(slot, ()) if p not in injured and p in value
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


def _apply_recorded(
    state: RosterState, pending: deque, rules: RosterRules, instant: pd.Timestamp
) -> RosterState:
    """Apply this phase's known commitments, skipping conflicts with earlier policy swaps."""
    while pending and pd.Timestamp(pending[0][1]) <= instant:
        action, decided, _ = pending.popleft()
        changed = _try(state, action, rules, decided)
        state = state if changed is None else changed
    return state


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


def _expected(draws: pd.DataFrame, events: int, roster, rules, *, sparse: bool) -> pd.Series:
    """Expected points of players with coverage over the remaining events and draws."""
    n = draws["draw_id"].nunique()
    totals = draws.groupby("player_id")["points"].agg(["sum", "count", "size"])
    required = totals["size"] if sparse else n * events
    value = (totals["sum"] / n).where(totals["count"].eq(required))
    if sparse:
        players = set(roster.values()).union(*rules.groups.values())
        value = value.reindex(sorted(players), fill_value=0.0)
    return value.dropna()


def _held(state: RosterState, events: pd.DataFrame) -> list[tuple]:
    """(event_id, phase, player_id) per slot: who holds it at each event's start."""
    return [
        (event_id, phase, holder)
        for event_id, phase, starts_at in events[["event_id", "phase", "starts_at"]].itertuples(
            index=False
        )
        for holder in state.roster_at(datetime.fromisoformat(starts_at)).values()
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

"""Replay registered calendar and purse scenarios independently of historical scoring."""

from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from math import isfinite

import numpy as np
import pandas as pd

from fantasygolf.event_draws import MONEY, UNSUPPORTED
from fantasygolf.event_scoring import SCORING_TOUR, EventRules
from fantasygolf.pl_forecast import ORDERING_VERSION, EventSetup, simulate_pl
from fantasygolf.weekly_choice import NO_START, sample_fields


def _number(value, name, *, positive=False):
    number = float(value)
    if isinstance(value, bool) or not isfinite(number) or number < 0 or (positive and number == 0):
        bound = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {bound}")
    return number


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _paid_schedule(rows):
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        raise ValueError("paid_schedule must be a list of payout rows")
    schedule = pd.DataFrame(
        rows, columns=["kind", "position", "player_id", "amount_usd", "evidence"]
    )
    if not schedule["kind"].isin(["position", "missed_cut", "bonus"]).all():
        raise ValueError("unsupported paid_schedule kind")
    position = schedule.loc[schedule["kind"].eq("position"), "position"].astype(float)
    if not (np.isfinite(position) & position.ge(1) & position.eq(np.floor(position))).all():
        raise ValueError("position payouts require positive whole positions")
    bonus_players = schedule.loc[schedule["kind"].eq("bonus"), "player_id"]
    if bonus_players.isna().any() or bonus_players.eq("").any():
        raise ValueError("bonus payouts require a player_id")
    amounts = schedule["amount_usd"].astype(float)
    if not (np.isfinite(amounts) & amounts.ge(0)).all():
        raise ValueError("paid_schedule amounts must be finite and nonnegative")
    return schedule.assign(amount_usd=amounts)


def _base_events(events):
    if not isinstance(events, list) or not events:
        raise ValueError("sensitivity needs a nonempty events list")
    calendar, setups = [], {}
    for event in events:
        event_id = event["event_id"]
        if (
            not isinstance(event_id, str)
            or not event_id
            or event_id == NO_START
            or event_id in setups
        ):
            raise ValueError("sensitivity needs distinct, nonempty event IDs")
        rules = EventRules(**event["rules"])
        if not isinstance(rules.tours, (list, tuple)) or SCORING_TOUR not in rules.tours:
            raise ValueError(f"event {event_id!r} excludes the scoring tour")
        if not isinstance(rules.weights, Mapping) or rules.event_class not in rules.weights:
            raise ValueError(f"event {event_id!r} lacks a weight for its event class")
        _number(rules.weights[rules.event_class], "event class weight")
        setups[event_id] = EventSetup(
            rules=rules,
            paid_schedule=_paid_schedule(event["paid_schedule"]),
            cut=event.get("cut"),
            p_withdraw=event.get("p_withdraw", 0.0),
            p_tie=event.get("p_tie", 0.0),
            mechanism_version=event.get("mechanism_version", "sensitivity-v1"),
        )
        calendar.append(
            (
                event_id,
                date.fromisoformat(event["week"]).isoformat(),
                _integer(event["capacity"], "capacity"),
                _number(event["purse_usd"], "base purse_usd", positive=True),
            )
        )
    columns = ["event_id", "week", "capacity", "purse_usd"]
    return pd.DataFrame(calendar, columns=columns).set_index("event_id", drop=False), setups


def _scenario_events(calendar, setups, overrides):
    if not isinstance(overrides, Mapping) or set(overrides) - set(setups):
        raise ValueError("scenario overrides must be keyed by registered event IDs")
    calendar, setups = calendar.copy(), setups.copy()
    for event_id, changes in overrides.items():
        if not isinstance(changes, Mapping) or set(changes) - {"week", "purse_usd"}:
            raise ValueError(f"event {event_id!r} supports only week and purse_usd overrides")
        if "week" in changes:
            calendar.at[event_id, "week"] = date.fromisoformat(changes["week"]).isoformat()
        if "purse_usd" in changes:
            purse = _number(changes["purse_usd"], "scenario purse_usd", positive=True)
            scale = purse / calendar.at[event_id, "purse_usd"]
            setup = setups[event_id]
            schedule = setup.paid_schedule
            scaled = schedule["amount_usd"] * scale
            if not isfinite(scale) or not np.isfinite(scaled).all():
                raise ValueError(f"event {event_id!r} has nonfinite scaled payouts")
            setups[event_id] = replace(setup, paid_schedule=schedule.assign(amount_usd=scaled))
            calendar.at[event_id, "purse_usd"] = purse
    return calendar, setups


def _probabilities(weights, calendar, no_start):
    options = weights.loc[weights["weight"].gt(0)].merge(
        calendar[["week"]], left_on="event_id", right_index=True, validate="many_to_one"
    )
    players = ["player_id", "week"]
    # Rescale before summing to keep normalization finite even for large weights.
    maximum = options.groupby(players)["weight"].transform("max").clip(lower=no_start)
    weights = options["weight"] / maximum
    rest = no_start / maximum
    total = weights.groupby([options[col] for col in players]).transform("sum") + rest
    starts = options[[*players, "event_id"]].assign(probability=weights / total)
    rests = starts.assign(event_id=NO_START, probability=rest / total).drop_duplicates(players)
    return pd.concat([starts, rests], ignore_index=True)


def replay_sensitivity(spec, read_csv, groups) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return settled starts and one expected-points pick per resolved group and scenario.

    `read_csv(path, required_columns)` reads frozen inputs relative to the registration. Supply
    `groups` for `spec["comparison_set"]`. Expectations use all registered draws. Positions and
    fields are aligned for purse-only changes, while calendar changes can alter both.
    """
    try:
        if spec["simulator"] != ORDERING_VERSION:
            raise ValueError("unsupported sensitivity simulator")
        seed = _integer(spec["seed"], "seed")
        draws = _integer(spec["draws"], "draws", minimum=1)
        no_start = _number(spec["no_start_weight"], "no_start_weight")
        comparison_set = spec["comparison_set"]
        if not isinstance(comparison_set, str) or not comparison_set:
            raise ValueError("comparison_set must be a nonempty ID")
        scenarios = spec["scenarios"]
        if not isinstance(scenarios, Mapping) or scenarios.get("base") != {}:
            raise ValueError("sensitivity requires an unmodified base scenario")
        if any(not isinstance(name, str) or not name for name in scenarios):
            raise ValueError("sensitivity requires nonempty scenario names")
        calendar, setups = _base_events(spec["events"])
        choice_path, strengths_path = spec["choice_weights"], spec["strengths"]
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"malformed sensitivity registration: {exc}") from exc

    columns = ["player_id", "event_id", "weight"]
    weights = read_csv(choice_path, tuple(columns))[columns]
    weights = weights.assign(weight=weights["weight"].astype(float))
    if (
        weights["player_id"].isna().any()
        or weights["player_id"].eq("").any()
        or not weights["event_id"].isin(calendar.index).all()
        or weights.duplicated(["player_id", "event_id"]).any()
        or not (np.isfinite(weights["weight"]) & weights["weight"].ge(0)).all()
    ):
        raise ValueError("choice weights need distinct player/event pairs and finite weights >= 0")
    strengths = read_csv(strengths_path, ("player_id", "strength"))
    groups = groups[["group", "player_id"]].dropna().drop_duplicates()
    groups = groups.loc[groups["player_id"].ne("")]

    draw_frames, pick_frames = [], []
    for name in ("base", *(name for name in scenarios if name != "base")):
        try:
            scenario_calendar, scenario_setups = _scenario_events(calendar, setups, scenarios[name])
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"sensitivity scenario {name!r}: {exc}") from exc
        probabilities = _probabilities(weights, scenario_calendar, no_start)
        fields = sample_fields(probabilities, scenario_calendar, seed=seed, draws=draws)
        simulated = simulate_pl(fields, strengths, scenario_setups, seed=seed)
        unsupported = simulated.coverage.loc[simulated.coverage["disposition"].eq(UNSUPPORTED)]
        if not unsupported.empty:
            event = unsupported.iloc[0]
            raise ValueError(
                f"sensitivity scenario {name!r}, event {event.event_id!r}: {event.reason}"
            )
        results = simulated.results
        money = results[MONEY].astype(float)
        bad = results.loc[~results["available"].eq(True) | ~np.isfinite(money).all(axis=1)]
        if not bad.empty:
            row = bad.iloc[0]
            reason = row.reason or "nonfinite settlement"
            raise ValueError(f"sensitivity scenario {name!r}, event {row.event_id!r}: {reason}")

        labels = {"comparison_set": comparison_set, "scenario": name}
        purse = results["event_id"].map(scenario_calendar["purse_usd"])
        draw_frames.append(results.assign(**labels, seed=seed, purse_usd=purse))
        expected = money["points"].groupby(results["player_id"]).sum() / draws
        candidates = groups.assign(expected_points=groups["player_id"].map(expected).fillna(0.0))
        winners = candidates.sort_values(
            ["expected_points", "player_id"], ascending=[False, True]
        ).drop_duplicates("group")
        if name == "base":
            base_players = winners.set_index("group")["player_id"]
        hold = winners["group"].map(base_players)
        hold_points = hold.map(expected).fillna(0.0)
        pick_frames.append(
            winners.assign(
                **labels,
                base_player_id=hold,
                hold_expected_points=hold_points,
                modelled_gain=winners["expected_points"] - hold_points,
                changed=winners["player_id"].ne(hold),
            )
        )
    return pd.concat(draw_frames, ignore_index=True), pd.concat(pick_frames, ignore_index=True)

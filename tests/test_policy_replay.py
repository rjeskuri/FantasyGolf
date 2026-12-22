"""Policy replay: `fantasygolf.policy_replay` and the `fantasygolf trade-check` command.

The contract these tests pin (docs/design.md documents it). Rosters, actions, allowances and
locked points are the roster state machine's (`fantasygolf.roster`); every id is synthetic.

`replay_policy(initial_state, observations, scenario_provider, *, policy, rules, seed)
-> PolicyResult` replays one roster policy from `initial_state` (a `RosterState`, possibly with
points already earned and locked) through the provider's calendar:

- `scenario_provider.events`: the calendar, `event_id`, `phase` (`regular` | `playoff`) and
  `starts_at` (ISO 8601 with offset). An event already scored in `initial_state` is not replayed.
- One decision point per remaining event, at its start. A decision sees only the observations
  revealed by then and `scenario_provider.forecast(revealed, *, decision_at, seed)`: `revealed`
  is the observation rows (same columns) with `revealed_at` at or before `decision_at`, `seed`
  is replay_policy's own. The forecast holds joint draws, `draw_id`, `event_id`, `player_id`,
  `points`, of the events starting at or after `decision_at`. An action is applied with
  `roster.apply_action` and counts from that event on.
- `observations`: dated evidence, `revealed_at` (ISO 8601 with offset), `kind` (`result` |
  `injury`), `event_id`, `player_id`, `points`. `result` rows are a player's realized KFGL
  points at an event; the replay scores each replayed event from them with a `score` action, so
  points stay locked to whoever held the slot when the event started. An `injury` row is
  evidence, from `revealed_at` on, that the player will not play.
- The first playoff event begins the playoffs (`roster.begin_playoffs`): the roster carries,
  allowances are fresh and points are separate.
- `rules`: the `RosterRules` every action must satisfy. None (no documented rules) runs
  points-only: no action is taken and the result is labelled `points-only`.

Policies (`policy`; any other name raises ValueError):

- `hold`: never acts.
- `immediate`: at the first decision point, applies same-group swaps by decreasing expected
  gain (the mean over the forecast's draws of the incoming player's points minus the
  incumbent's at the remaining events), positive gains only, at most one per slot, while swaps
  remain.
- `wait`: keeps its allowance until evidence arrives: at each decision point, an incumbent with
  injury evidence revealed by then is swapped for the same-group player with the highest
  expected points in that decision's forecast, while swaps remain.

`PolicyResult`:

- `state`: the final `RosterState` (`earned`, `remaining`, `actions`; `.regular` once the
  playoffs began).
- `draws`: the first decision point's forecast, as the provider drew it.
- `modelled`: `draw_id`, `phase`, `points`: per draw, the points the policy's roster earns at
  the replayed events of each phase under `draws`.
- `label`: `points-only` (or `sensitivity`) when rules or dated actions are missing; a run with
  rules is labelled otherwise.

`fantasygolf trade-check --manifest TRADE_JSON --output-dir DIR --offline` reads
`{"run": a run spec (as predict), "rules": the RosterRules fields but groups, "roster":
{"entry": {slot: player_id}, "actions": [dated prior actions]}, "trade": {"kind", "slot",
"incoming", "effective_at", "decision_at"}}`, where actions and the trade carry
`roster.Action`'s fields plus `decision_at` and the entry form's groups are the rules' groups.
It registers (or replays) the run in DIR as predict does and writes one `trade_check.json` (under
the reports root, `FANTASYGOLF_REPORTS`): `expected_gain`, `gain_sd`, `gain_lo`, `gain_hi` (the
trade against holding), `remaining` (allowances after the trade), `alternatives` (`slot`,
`incoming`, `expected_gain`; every legal same-group swap of the traded slot among them), `limits`
(its coverage limits) and `label`. An illegal trade exits nonzero with the reason on stderr and
writes no report; a manifest without `rules` still runs, labelled `sensitivity` or `points-only`.

Labelled runs. A prior action without `effective_at` (undated) is not refused: it is applied at
the first decision point as an explicit assumption, the run is labelled `sensitivity` and its
`limits` name each undated action (its slot and incoming player). A manifest without `rules`
is labelled `points-only` and evaluates no swap. With rules and every action dated, neither label.

`fantasygolf backtest --manifest M --output-dir DIR --report REP --offline` with `M` = `{"analysis":
"policy_replay", "seasons": [...]}` (dispatched by `research.analysis_of`) replays every season,
a trade-check manifest whose `trade` is optional and ignored, under hold, immediate and wait.
Realized points are the season's audited payouts in KFGL points (money x scope weight); scope
events are playoff from the season's first series-027 event (`baseline_features.PLAYOFF`) on.
It returns 0 and writes to REP `policy_backtest.csv` (one row per season x policy x phase:
`season`, `policy`, `phase`, `realized`, `realized_vs_hold` = realized minus hold's in the same
season and phase, `modelled_gain` = the mean modelled gain over hold across the shared draws,
`label`: the season's `sensitivity` or `points-only`, neither for a dated, ruled season) and
`policy_backtest_summary.csv` (one row per policy x phase: `policy`, `phase`, `seasons`,
`mean_vs_hold`, `sd_vs_hold`, the mean and sample sd of `realized_vs_hold` across seasons). A
manifest with no seasons exits nonzero with the reason on stderr and writes no report.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from fantasygolf.cli import main
from fantasygolf.policy_replay import RunScenarios
from fantasygolf.roster import Action, RosterRules, apply_action, start_regular
from fantasygolf.sources.snapshots import freeze_selection, load_records, select_as_of
from test_research_cli import (
    DRAFT_CUTOFF,
    DRAFT_UTC,
    EVENT_FORECASTS,
    NAME,
    OK,
    PURSE,
    SCOPE_2027,
    build_inputs,
    draft_routes,
    draft_snapshot,
    pid,
    predict,
    schedule_entry,
    spec_of,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {g: tuple(f"g{g:02d}p{k}" for k in range(1, 5)) for g in range(1, 21)}
PLAYERS = sorted(p for group in GROUPS.values() for p in group)
ENTRY = {g: f"g{g:02d}p1" for g in range(1, 21)}
RULES = RosterRules(version="policy-test-1", groups=GROUPS, duplicates="rejected")
SEED = 7
OBSERVATION = ["revealed_at", "kind", "event_id", "player_id", "points"]


def at(day: str, time: str = "07:00") -> str:
    """A 2027 month-day and time, Eastern: at("02-04") is 7am on 4 February."""
    return f"2027-{day}T{time}:00-05:00"


def calendar(*events) -> pd.DataFrame:
    return pd.DataFrame(events, columns=["event_id", "phase", "starts_at"])


def result(event_id: str, revealed: str, points: dict) -> list[tuple]:
    return [(revealed, "result", event_id, player, float(p)) for player, p in points.items()]


def injury(player_id: str, revealed: str) -> list[tuple]:
    return [(revealed, "injury", None, player_id, math.nan)]


def observed(*chunks) -> pd.DataFrame:
    return pd.DataFrame([row for chunk in chunks for row in chunk], columns=OBSERVATION)


def table(events, means: dict) -> dict:
    """The same points in every draw: (event_id, player_id) -> (lo, hi) with lo == hi."""
    return {(e, p): (float(v), float(v)) for e in events for p, v in means.items()}


@dataclass(frozen=True, eq=False)
class Provider:
    """The tests' scenario model. Draw d of (event, player) is lo + (hi - lo) x u, u read from
    `seed` in one fixed order over the whole calendar, so a forecast never depends on when it is
    asked; `table` maps (event_id, player_id) -> (lo, hi) and everyone else draws 0. A player
    with injury evidence in `revealed` draws 0. Evidence revealed after `decision_at` is a leak."""

    events: pd.DataFrame
    table: dict
    n: int = 4

    def forecast(self, revealed, *, decision_at, seed):
        now = pd.Timestamp(decision_at)
        late = [r for r in revealed.get("revealed_at", []) if pd.Timestamp(r) > now]
        assert not late, f"the forecast at {decision_at} was shown evidence revealed at {late}"
        draws = scenario(self, seed)
        future = [
            e
            for e, start in zip(self.events["event_id"], self.events["starts_at"], strict=True)
            if pd.Timestamp(start) >= now
        ]
        draws = draws.loc[draws["event_id"].isin(future)].copy()
        if len(revealed):
            injured = set(revealed.loc[revealed["kind"].eq("injury"), "player_id"])
            draws.loc[draws["player_id"].isin(injured), "points"] = 0.0
        return draws.reset_index(drop=True)


def scenario(provider: Provider, seed: int) -> pd.DataFrame:
    """Every draw of every calendar event and player, as `Provider.forecast` draws them."""
    events = list(provider.events["event_id"])
    bounds = np.array(
        [[provider.table.get((e, p), (0.0, 0.0)) for p in PLAYERS] for e in events], dtype=float
    )
    u = np.random.default_rng(seed).random((provider.n, len(events), len(PLAYERS)))
    points = bounds[..., 0] + (bounds[..., 1] - bounds[..., 0]) * u
    index = pd.MultiIndex.from_product(
        [range(provider.n), events, PLAYERS], names=["draw_id", "event_id", "player_id"]
    )
    return pd.DataFrame({"points": points.reshape(-1)}, index=index).reset_index()


def replay(initial, observations, provider, *, policy, rules=RULES, seed=SEED):
    from fantasygolf.policy_replay import replay_policy  # the module this ticket adds

    return replay_policy(initial, observations, provider, policy=policy, rules=rules, seed=seed)


def phases(state) -> list:
    return [state] if state.regular is None else [state.regular, state]


def credits(state) -> dict[tuple[str, int], str]:
    """(event_id, slot) -> the player whose points the slot locked there."""
    return {(e.event_id, e.slot): e.player_id for phase in phases(state) for e in phase.earned}


def realized(state) -> dict[str, float]:
    return {phase.phase: sum(float(e.points) for e in phase.earned) for phase in phases(state)}


def swaps(state) -> list:
    return [a for phase in phases(state) for a in phase.actions if a.action.kind == "swap"]


def by_draw(result_) -> dict[tuple[int, str], float]:
    frame = result_.modelled
    assert not frame.duplicated(["draw_id", "phase"]).any(), "one modelled row per draw and phase"
    return {
        (int(d), phase): float(points)
        for d, phase, points in zip(frame["draw_id"], frame["phase"], frame["points"], strict=True)
    }


def points_of(draws: pd.DataFrame, events) -> dict[tuple[int, str, str], float]:
    rows = draws.loc[draws["event_id"].isin(events) & draws["points"].ne(0)]
    return {
        (int(d), e, p): float(x)
        for d, e, p, x in zip(
            rows["draw_id"], rows["event_id"], rows["player_id"], rows["points"], strict=True
        )
    }


# ---------------------------------------------------------------- a two-period example

TWO = calendar(("E1", "regular", at("02-04")), ("E2", "regular", at("03-04")))
# Forecast points per event, the same in every draw. Gains over both events: slot 3
# 2 x (40 - 10) = 60, slot 5 2 x (45 - 20) = 50, slot 7 2 x (50 - 30) = 40; slot 9's
# alternative is worse (20 < 50). Everyone else forecasts 0.
MEANS = {
    "g01p1": 5, "g03p1": 10, "g03p2": 40, "g05p1": 20, "g05p3": 45,
    "g07p1": 30, "g07p2": 50, "g09p1": 50, "g09p2": 20,
}  # fmt: skip
# Realized points differ from the forecasts: only foresight would know g09p2 outscores g09p1.
TWO_RESULTS = observed(
    result(
        "E1",
        at("02-08"),
        {"g01p1": 7, "g03p1": 12, "g03p2": 35, "g05p1": 18, "g05p3": 50,
         "g07p1": 25, "g07p2": 60, "g09p1": 40, "g09p2": 90},
    ),
    result(
        "E2",
        at("03-08"),
        {"g01p1": 3, "g03p1": 9, "g03p2": 41, "g05p1": 22, "g05p3": 30,
         "g07p1": 33, "g07p2": 44, "g09p1": 52, "g09p2": 95},
    ),
)  # fmt: skip


def two_period():
    return Provider(events=TWO, table=table(("E1", "E2"), MEANS))


@pytest.mark.parametrize(
    ("case", "policy", "allowed", "taken", "points", "modelled"),
    [
        # E1 7 + 12 + 18 + 25 + 40 = 102, E2 3 + 9 + 22 + 33 + 52 = 119; forecast 2 x 115.
        ("hold", "hold", 2, set(), 221.0, 230.0),
        # The best gain only: E1 7 + 35 + 18 + 25 + 40 = 125, E2 3 + 41 + 22 + 33 + 52 = 151.
        ("one swap allowed", "immediate", 1, {(3, "g03p2")}, 276.0, 290.0),
        # E1 7 + 35 + 50 + 25 + 40 = 157, E2 3 + 41 + 30 + 33 + 52 = 159; forecast 2 x 170.
        ("two swaps allowed", "immediate", 2, {(3, "g03p2"), (5, "g05p3")}, 316.0, 340.0),
        # E1 7 + 35 + 50 + 60 + 40 = 192, E2 3 + 41 + 30 + 44 + 52 = 170; forecast 2 x 190.
        (
            "three swaps allowed",
            "immediate",
            3,
            {(3, "g03p2"), (5, "g05p3"), (7, "g07p2")},
            362.0,
            380.0,
        ),
    ],
    ids=["hold", "one-swap", "two-swaps", "three-swaps"],
)
def test_hold_and_immediate_swap_match_exact_small_example(
    case, policy, allowed, taken, points, modelled
):
    rules = RosterRules(
        version=f"policy-test-{allowed}", groups=GROUPS, duplicates="rejected",
        regular_swaps=allowed,
    )  # fmt: skip
    start = start_regular(ENTRY, rules)
    outcome = replay(start, TWO_RESULTS, two_period(), policy=policy, rules=rules)

    assert outcome.state.phase == "regular", case
    made = swaps(outcome.state)
    assert {(a.action.slot, a.action.incoming) for a in made} == taken, f"{case}: swaps"
    assert len(made) == len(taken), f"{case}: one swap per slot"
    assert dict(outcome.state.remaining) == {"swap": allowed - len(taken), "wildcard": 0}, case
    assert realized(outcome.state) == pytest.approx({"regular": points}), f"{case}: realized"
    # Both events are scored from the observations, each credited to the slot's holder then.
    assert {event for event, _ in credits(outcome.state)} == {"E1", "E2"}, case
    for slot, incoming in taken:
        assert credits(outcome.state)[("E1", slot)] == incoming, f"{case}: swap counts from E1"

    per_draw = by_draw(outcome)
    assert set(per_draw) == {(d, "regular") for d in range(4)}, f"{case}: one row per draw"
    assert list(per_draw.values()) == [pytest.approx(modelled)] * 4, f"{case}: modelled points"
    assert outcome.label not in ("points-only", "sensitivity"), case
    assert dict(start.remaining) == {"swap": allowed, "wildcard": 0}, "the input was mutated"


# ---------------------------------------------------------------- waiting and foresight

THREE = calendar(
    ("E1", "regular", at("02-04")), ("E2", "regular", at("03-04")), ("E3", "regular", at("04-01"))
)
WAIT_MEANS = {"g03p1": 40, "g03p2": 30, "g03p3": 10, "g07p1": 50, "g07p2": 30, "g07p3": 20}
SLOT3 = [
    result(e, at(day), {"g03p1": a, "g03p2": b, "g03p3": c})
    for e, day, a, b, c in (
        ("E1", "02-08", 25, 31, 1), ("E2", "03-08", 26, 32, 2), ("E3", "04-05", 27, 33, 3)
    )
]  # fmt: skip


def slot7(incumbent_points: float, other_points: float) -> list:
    """Realized results of g07p2 and g07p3 at every event."""
    return [
        result(e, at(day), {"g07p2": incumbent_points, "g07p3": other_points})
        for e, day in (("E1", "02-08"), ("E2", "03-08"), ("E3", "04-05"))
    ]


def three_period():
    return Provider(events=THREE, table=table(("E1", "E2", "E3"), WAIT_MEANS))


def test_wait_can_use_later_revealed_injury_without_foresight():
    start = start_regular(ENTRY, RULES)
    events = ["E1", "E2", "E3"]

    # The wait responds at the first decision point after slot 3's injury is revealed, never
    # before: g03p2 (forecast 30) replaces g03p1 (forecast 40 until the evidence) from then on.
    for case, revealed, first in (
        ("revealed before E1", at("01-25", "09:00"), "E1"),
        ("revealed between E1 and E2", at("02-20", "09:00"), "E2"),
        ("revealed between E2 and E3", at("03-20", "09:00"), "E3"),
        ("never revealed", None, None),
    ):
        evidence = injury("g03p1", revealed) if revealed else []
        outcome = replay(start, observed(evidence, *SLOT3), three_period(), policy="wait")
        held = [credits(outcome.state)[(e, 3)] for e in events]
        swapped = events.index(first) if first else len(events)
        assert held == ["g03p1"] * swapped + ["g03p2"] * (3 - swapped), case
        made = swaps(outcome.state)
        assert [(a.action.slot, a.action.incoming) for a in made] == (
            [(3, "g03p2")] if first else []
        ), case
        assert dict(outcome.state.remaining) == {"swap": 1 if first else 2, "wildcard": 0}, case
        for applied in made:
            assert pd.Timestamp(applied.decision_at) >= pd.Timestamp(revealed), (
                f"{case}: decided before the evidence was revealed"
            )

    # The immediate rule acts once, before the evidence, so it never reacts to it.
    later = observed(injury("g03p1", at("02-20", "09:00")), *SLOT3)
    immediate = replay(start, later, three_period(), policy="immediate")
    assert [credits(immediate.state)[(e, 3)] for e in events] == ["g03p1"] * 3
    assert swaps(immediate.state) == []

    # Slot 7's g07p1 is ruled out before E1. Hidden then: g07p2's injury (revealed 20 Feb) and
    # results that favour g07p3. The E1 choice reads the forecast, g07p2 (30) over g07p3 (20),
    # whatever the hidden future; the later injury is answered once it is revealed.
    known = injury("g07p1", at("01-20", "09:00"))
    hidden = observed(known, injury("g07p2", at("02-20", "09:00")), *slot7(5, 500))
    perturbed = observed(known, *slot7(500, 5))
    outcomes = {}
    for case, observations, held, spent in (
        ("hidden injury, g07p3 scores", hidden, ["g07p2", "g07p3", "g07p3"], 2),
        ("no injury, g07p2 scores", perturbed, ["g07p2"] * 3, 1),
    ):
        outcome = replay(start, observations, three_period(), policy="wait")
        assert [credits(outcome.state)[(e, 7)] for e in events] == held, case
        assert outcome.state.remaining["swap"] == 2 - spent, case
        outcomes[case] = outcome
    opening = [
        (a.action.slot, a.action.incoming, a.action.effective_at, a.decision_at)
        for a in (swaps(o.state)[0] for o in outcomes.values())
    ]
    assert opening[0] == opening[1], "the E1 action changed with outcomes hidden at E1"
    assert opening[0][:2] == (7, "g07p2")

    with pytest.raises(ValueError):
        replay(start, hidden, three_period(), policy="oracle")


# ---------------------------------------------------------------- shared draws, locked points

SEASON = calendar(
    ("E0", "regular", at("01-14")),
    ("E1", "regular", at("02-04")),
    ("E2", "regular", at("03-04")),
    ("P1", "playoff", at("08-12")),
)
REPLAYED = ("E1", "E2", "P1")
# g03p2 always outdraws g03p1 (20..30 against 0..10, and 0 in the playoff), so the immediate rule
# swaps slot 3 at E1 for any seed; no other move gains anything in either phase.
SHARED = {
    **{(e, "g03p1"): (0.0, 10.0) for e in ("E1", "E2")},
    **{(e, "g03p2"): (20.0, 30.0) for e in REPLAYED},
    **{(e, "g01p1"): (0.0, 5.0) for e in REPLAYED},
}
E0_POINTS = {"g01p1": 5.0, "g03p1": 50.0, "g03p2": 999.0}  # g03p2 is not rostered at E0
SEASON_RESULTS = observed(
    result("E0", at("01-18"), E0_POINTS),
    result("E1", at("02-08"), {"g01p1": 4, "g03p1": 8, "g03p2": 27}),
    result("E2", at("03-08"), {"g01p1": 2, "g03p1": 6, "g03p2": 23}),
    result("P1", at("08-16"), {"g01p1": 3, "g03p1": 70, "g03p2": 21}),
)


def test_policies_share_draws_and_preserve_locked_points():
    provider = Provider(events=SEASON, table=SHARED, n=40)
    start = apply_action(
        start_regular(ENTRY, RULES),
        Action(kind="score", effective_at=at("01-14"), event_id="E0", points=E0_POINTS),
        rules=RULES,
        decision_at=at("01-18"),
    )
    locked = sorted((e.slot, e.player_id, e.event_id, float(e.points)) for e in start.earned)
    assert locked == [(1, "g01p1", "E0", 5.0), (3, "g03p1", "E0", 50.0)]

    hold = replay(start, SEASON_RESULTS, provider, policy="hold")
    swap = replay(start, SEASON_RESULTS, provider, policy="immediate")

    # One set of joint draws, the provider's for this seed, behind both policies.
    expected = points_of(scenario(provider, SEED), REPLAYED)
    assert points_of(hold.draws, REPLAYED) == pytest.approx(expected), "hold's draws"
    assert points_of(swap.draws, REPLAYED) == pytest.approx(expected), "immediate's draws"
    reseeded = replay(start, SEASON_RESULTS, provider, policy="hold", seed=SEED + 1)
    assert points_of(reseeded.draws, REPLAYED) != points_of(hold.draws, REPLAYED)

    # The policies differ only by the swap: per draw, its gain is g03p2 - g03p1 at the replayed
    # events of each phase, the roster carried into the playoffs.
    draws = scenario(provider, SEED).set_index(["draw_id", "event_id", "player_id"])["points"]
    gain = {
        (d, "regular"): sum(draws[(d, e, "g03p2")] - draws[(d, e, "g03p1")] for e in ("E1", "E2"))
        for d in range(provider.n)
    }
    gain |= {
        (d, "playoff"): draws[(d, "P1", "g03p2")] - draws[(d, "P1", "g03p1")]
        for d in range(provider.n)
    }
    modelled_hold, modelled_swap = by_draw(hold), by_draw(swap)
    assert set(modelled_hold) == set(modelled_swap) == set(gain)
    assert {k: modelled_swap[k] - modelled_hold[k] for k in gain} == pytest.approx(gain)

    # Locked points stay where they were earned: E0 is g03p1's in both, never g03p2's.
    assert [(a.action.slot, a.action.incoming) for a in swaps(swap.state)] == [(3, "g03p2")]
    assert swaps(hold.state) == []
    for name, outcome in (("hold", hold), ("immediate", swap)):
        state = outcome.state
        assert state.phase == "playoff" and state.regular is not None, name
        e0 = sorted(
            (e.slot, e.player_id, e.event_id, float(e.points))
            for e in state.regular.earned
            if e.event_id == "E0"
        )
        assert e0 == locked, f"{name}: the locked E0 points moved"
        assert dict(state.remaining) == {"swap": 3, "wildcard": 1}, f"{name}: fresh playoffs"
    assert [credits(swap.state)[(e, 3)] for e in ("E0", *REPLAYED)] == [
        "g03p1", "g03p2", "g03p2", "g03p2",
    ]  # fmt: skip
    assert [credits(hold.state)[(e, 3)] for e in ("E0", *REPLAYED)] == ["g03p1"] * 4
    assert dict(swap.state.regular.remaining) == {"swap": 1, "wildcard": 0}
    assert dict(hold.state.regular.remaining) == {"swap": 2, "wildcard": 0}

    # Realized, per phase: hold 55 + (4 + 8) + (2 + 6) and 3 + 70; immediate 55 + (4 + 27) +
    # (2 + 23) and 3 + 21.
    assert realized(hold.state) == pytest.approx({"regular": 75.0, "playoff": 73.0})
    assert realized(swap.state) == pytest.approx({"regular": 111.0, "playoff": 24.0})


def test_missing_rules_give_a_labelled_points_only_run():
    start = start_regular(ENTRY, RULES)
    control = replay(start, TWO_RESULTS, two_period(), policy="immediate")
    assert swaps(control.state), "control: with rules the immediate rule swaps"
    assert control.label not in ("points-only", "sensitivity")

    unruled = replay(start, TWO_RESULTS, two_period(), policy="immediate", rules=None)
    assert unruled.label == "points-only"
    assert swaps(unruled.state) == [], "a swap was recommended without documented rules"
    assert realized(unruled.state) == pytest.approx({"regular": 221.0}), "the held points"


# ---------------------------------------------------------------- fantasygolf trade-check

TRADE_RULES = {
    "version": "kfgl-test-1",
    "duplicates": "rejected",
    "regular_swaps": 2,
    "playoff_swaps": 3,
    "playoff_wildcards": 1,
    "wildcard_barred_slot": 19,
}


def swap_of(slot: int, incoming: str, effective: str, decided: str) -> dict:
    return {
        "kind": "swap",
        "slot": slot,
        "incoming": incoming,
        "effective_at": f"{effective}T00:00:00-05:00",
        "decision_at": f"{decided}T12:00:00-05:00",
    }


PRIOR = [swap_of(2, pid(2, 2), "2027-01-05", "2027-01-04")]
SPENT = [*PRIOR, swap_of(4, pid(4, 2), "2027-01-06", "2027-01-05")]
# Group 1: pid(1, 1) earned 300k in 2026, pid(1, 2) 200k, pid(1, 3) 900k (test_research_cli).
TRADE = swap_of(1, pid(1, 3), "2027-01-12", "2027-01-10")


@pytest.fixture
def work(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    directory = tmp_path / "work"
    build_inputs(directory / "inputs")
    return directory


def write_trade(work: Path, name: str, *, trade=TRADE, actions=PRIOR, rules=TRADE_RULES) -> Path:
    manifest = {
        "run": spec_of(run_id="trade-2027"),
        "roster": {"entry": {str(g): pid(g, 1) for g in range(1, 21)}, "actions": actions},
        "trade": trade,
    }
    if rules is not None:
        manifest["rules"] = rules
    path = work / name
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def trade_check(manifest: Path, out: Path) -> int:
    argv = ["trade-check", "--manifest", str(manifest), "--output-dir", str(out), "--offline"]
    try:
        code = main(argv)
    except SystemExit as exc:
        code = exc.code
    return 0 if code is None else code


def reports(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("trade_check.json")}


def test_public_trade_check_reports_gain_and_legal_state(work, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    monkeypatch.setenv("FANTASYGOLF_REPORTS", str(tmp_path / "reports-legal"))
    code = trade_check(write_trade(work, "trade.json"), out)
    assert code == 0, capsys.readouterr().err
    capsys.readouterr()
    written = reports(tmp_path)
    assert len(written) == 1, f"one trade_check.json, got {sorted(map(str, written))}"
    report = json.loads(next(iter(written.values())))

    gain = report["expected_gain"]
    # A season-total forecast scales the $600k prior earnings difference by the scope budget.
    budget = sum(e["purse"] * e["weight"] for e in SCOPE_2027)
    assert gain == pytest.approx(600_000 / PURSE[2026] * budget)
    assert math.isfinite(report["gain_sd"]) and report["gain_sd"] > 0, "no uncertainty"
    assert report["gain_lo"] <= report["gain_hi"]
    # The prior swap and the trade spend both regular swaps.
    assert report["remaining"] == {"swap": 0, "wildcard": 0}
    options = {
        a["incoming"]: a["expected_gain"] for a in report["alternatives"] if int(a["slot"]) == 1
    }
    assert set(options) == {pid(1, 2), pid(1, 3)}, "the legal same-group swaps of slot 1"
    assert options[pid(1, 3)] == pytest.approx(gain)
    assert options[pid(1, 2)] < 0 < options[pid(1, 3)], "200k in for 300k out loses"
    assert report["limits"], "no coverage limits reported"

    before = reports(tmp_path)
    errors = {}
    for case, manifest in (
        ("cross-group", write_trade(work, "cross.json", trade={**TRADE, "incoming": pid(2, 1)})),
        ("no swap left", write_trade(work, "spent.json", actions=SPENT)),
    ):
        monkeypatch.setenv("FANTASYGOLF_REPORTS", str(tmp_path / f"reports-{case}"))
        code = trade_check(manifest, out)
        errors[case] = capsys.readouterr().err
        assert code != 0, f"{case}: an illegal trade was checked"
        assert errors[case].strip() and "Traceback" not in errors[case], case
        assert reports(tmp_path) == before, f"{case}: an illegal trade wrote a report"
    assert pid(2, 1) in errors["cross-group"], "the refusal names the ineligible player"

    # Without documented rules the check still runs, explicitly labelled.
    monkeypatch.setenv("FANTASYGOLF_REPORTS", str(tmp_path / "reports-unruled"))
    assert trade_check(write_trade(work, "unruled.json", rules=None), out) == 0
    changed = {p: data for p, data in reports(tmp_path).items() if before.get(p) != data}
    assert len(changed) == 1, "the unruled check wrote no report"
    assert json.loads(next(iter(changed.values())))["label"] in ("sensitivity", "points-only")

    # After the first event, the season approximation counts only the remaining weighted purses.
    late = swap_of(1, pid(1, 3), "2027-03-11", "2027-03-10")
    manifest = write_trade(work, "late-seasonal.json", trade=late)
    case = json.loads(manifest.read_text(encoding="utf-8"))
    checked = run_trade(work, "late-seasonal", case, out, capsys)
    remaining_budget = sum(e["purse"] * e["weight"] for e in SCOPE_2027[1:])
    assert checked["expected_gain"] == pytest.approx(600_000 / PURSE[2026] * remaining_budget)
    assert any("approximat" in limit.lower() for limit in checked["limits"])


LABELLED = ("sensitivity", "points-only")
# PRIOR's swap as the league records might hold it: no effective or decision time.
UNDATED = {"kind": "swap", "slot": 2, "incoming": pid(2, 2)}


def test_undated_actions_and_missing_rules_give_labelled_trade_checks(
    work, tmp_path, monkeypatch, capsys
):
    out = tmp_path / "out"
    checked = {}
    for case, manifest in (
        ("dated", write_trade(work, "dated.json")),
        ("undated", write_trade(work, "undated.json", actions=[UNDATED])),
        (
            "null dates",
            write_trade(
                work, "nulls.json", actions=[{**UNDATED, "effective_at": None, "decision_at": None}]
            ),
        ),
        ("no rules", write_trade(work, "unruled.json", rules=None)),
    ):
        root = tmp_path / f"reports-{case}"
        monkeypatch.setenv("FANTASYGOLF_REPORTS", str(root))
        code = trade_check(manifest, out)
        assert code == 0, f"{case}: {capsys.readouterr().err}"
        written = reports(root)
        assert len(written) == 1, f"{case}: one trade_check.json, got {sorted(map(str, written))}"
        checked[case] = json.loads(next(iter(written.values())))

    # Rules and dated actions: a historical check, not a labelled one.
    assert checked["dated"]["label"] not in LABELLED
    # An undated prior action is assumed at the first decision point, never refused or
    # silently dated: the check is a sensitivity run whose limits name that action.
    for case in ("undated", "null dates"):
        report = checked[case]
        assert report["label"] == "sensitivity", case
        limits = json.dumps(report["limits"])
        assert pid(2, 2) in limits, f"{case}: the limits do not name the undated incoming player"
        assert re.search(r"slot\W{0,4}2\b", limits, re.IGNORECASE), f"{case}: nor its slot"
    # Without documented rules no swap is evaluated: points-only, with its limits.
    assert checked["no rules"]["label"] == "points-only"
    assert checked["no rules"]["limits"], "a points-only check reports no limits"


def test_trade_check_is_documented(capsys):
    with pytest.raises(SystemExit) as info:
        main(["trade-check", "--help"])
    assert info.value.code == 0
    usage = capsys.readouterr().out
    for option in ("--manifest", "--output-dir", "--offline"):
        assert option in usage, f"trade-check --help lacks {option}"
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "trade-check" in capsys.readouterr().out

    design = (ROOT / "docs" / "design.md").read_text(encoding="utf-8")
    match = re.search(
        r"^## [^\n]*`fantasygolf\.policy_replay`[^\n]*\n(.*?)(?=^## |\Z)",
        design,
        re.MULTILINE | re.DOTALL,
    )
    assert match, "docs/design.md has no section for fantasygolf.policy_replay"
    for name in ("replay_policy", "PolicyResult", "trade-check", "hold", "immediate", "wait"):
        assert name in match.group(1), f"the policy section does not document {name}"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    rows = [r for r in readme.splitlines() if r.startswith("|") and "fantasygolf trade-check" in r]
    assert len(rows) == 1 and "| available |" in rows[0] and "--manifest" in rows[0], rows


# ---------------------------------------------------------------- policy backtest

POLICIES = ("hold", "immediate", "wait")
PHASES = ("regular", "playoff")
# The archive (test_research_cli) pays only R{season}001; these pay R{season}027, the season's
# first playoff event (series 027, starting on the schedule's August date).
PLAYOFF_MONEY = {
    2025: {pid(1, 1): 1_000_000, pid(2, 2): 400_000, pid(9, 3): 800_000, pid(14, 1): 0},
    2026: {
        pid(1, 1): 2_000_000, pid(2, 2): 600_000, pid(3, 3): 700_000,
        pid(9, 1): 300_000, pid(9, 3): 1_500_000,
    },
}  # fmt: skip
# The scope: the counted event at weight 1 and the playoff event at weight 2.
SCOPES = {
    season: [
        {"event_id": f"R{season}001", "start_date": counted, "purse": float(PURSE[season]),
         "weight": 1.0},
        {"event_id": f"R{season}027", "start_date": playoff, "purse": 20_000_000.0,
         "weight": 2.0},
    ]
    for season, counted, playoff in ((2025, "2025-01-16", "2025-08-14"),
                                     (2026, "2026-01-15", "2026-08-13"))
}  # fmt: skip
# Hold's realized KFGL points (money x scope weight) by hand: the entry is pid(g, 1) in every
# slot, slot 2 swapped to pid(2, 2) before the first event and carried into the playoffs.
# 2026 regular: 300k + 100k + 50k + 700k + 150k + 120k + 330k + 0 + 650k + 500k + 40k + 0
# + 270k + 60k + 33k + 445k + 98k + 0 + 140k + 52k; playoff 2 x (2.0M + 0.6M + 0.3M).
# 2025 regular: 500k + 300k + 0 (pid(6, 1)) + 700k; playoff 2 x (1.0M + 0.4M + 0 (pid(14, 1))).
HOLD = {
    (2026, "regular"): 4_038_000.0,
    (2026, "playoff"): 5_800_000.0,
    (2025, "regular"): 1_500_000.0,
    (2025, "playoff"): 2_800_000.0,
}


def add_playoff_payouts(inputs: Path) -> None:
    con = duckdb.connect(str(inputs / "fantasygolf.duckdb"))
    try:
        for season, money in PLAYOFF_MONEY.items():
            ranked = sorted(money.items(), key=lambda item: (-item[1], item[0]))
            con.executemany(
                "INSERT INTO pga_archive.tournament_results VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (season, f"R{season}027", NAME[p], "CUT" if m == 0 else str(i), p, float(m), OK)
                    for i, (p, m) in enumerate(ranked, start=1)
                ],
            )
            path = inputs / "raw" / "analytics-schedules" / f"{season}.json"
            schedule = json.loads(path.read_text(encoding="utf-8"))
            schedule["data"][1]["purse"] = f"${sum(money.values()):,}"
            write_json(path, schedule)
    finally:
        con.close()


def dated_swap(season: int) -> dict:
    return swap_of(2, pid(2, 2), f"{season}-01-05", f"{season}-01-04")


def season_of(season: int, *, actions, rules=TRADE_RULES, trade=None) -> dict:
    """One season of a policy backtest: a trade-check manifest of that season's run."""
    entry = {
        "run": spec_of(
            run_id=f"policy-{season}",
            cutoff=f"{season - 1}-12-01",
            scope={"events": SCOPES[season]},
        ),
        "roster": {"entry": {str(g): pid(g, 1) for g in range(1, 21)}, "actions": actions},
    }
    if rules is not None:
        entry["rules"] = rules
    if trade is not None:
        entry["trade"] = trade
    return entry


def policy_backtest(work: Path, name: str, manifest: dict, out: Path, report: Path) -> int:
    path = work / name
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    argv = [
        "backtest", "--manifest", str(path), "--output-dir", str(out),
        "--report", str(report), "--offline",
    ]  # fmt: skip
    try:
        code = main(argv)
    except SystemExit as exc:
        code = exc.code
    return 0 if code is None else code


def season_rows(report: Path) -> dict[tuple[int, str, str], dict]:
    frame = pd.read_csv(report / "policy_backtest.csv")
    keys = [
        (int(s), str(p), str(ph))
        for s, p, ph in zip(frame["season"], frame["policy"], frame["phase"], strict=True)
    ]
    assert len(set(keys)) == len(keys), "one row per season, policy and phase"
    return dict(zip(keys, frame.to_dict("records"), strict=True))


def every(seasons) -> set:
    return {(s, policy, phase) for s in seasons for policy in POLICIES for phase in PHASES}


def test_policy_backtest_reports_paired_phases_and_season_variation(work, tmp_path, capsys):
    add_playoff_payouts(work / "inputs")
    out, report = tmp_path / "out", tmp_path / "report"
    seasons = [
        # The 2026 trade (slot 1 to pid(1, 3), 900k against 300k) is ignored by every policy.
        season_of(
            2026,
            actions=[dated_swap(2026)],
            trade=swap_of(1, pid(1, 3), "2026-01-12", "2026-01-10"),
        ),
        season_of(2025, actions=[dated_swap(2025)]),
    ]
    manifest = {"analysis": "policy_replay", "seasons": seasons}
    code = policy_backtest(work, "policies.json", manifest, out, report)
    assert code == 0, capsys.readouterr().err
    rows = season_rows(report)
    assert set(rows) == every((2026, 2025))

    for (season, policy, phase), row in rows.items():
        key = f"{season} {policy} {phase}"
        hold = rows[(season, "hold", phase)]
        assert row["realized_vs_hold"] == pytest.approx(row["realized"] - hold["realized"]), key
        assert row["label"] not in LABELLED, f"{key}: a dated, ruled season was labelled"
    # Hold's points, phase by phase: the regular and playoff events are never summed.
    for (season, phase), points in HOLD.items():
        hold = rows[(season, "hold", phase)]
        assert hold["realized"] == pytest.approx(points), f"{season} {phase}: hold's points"
        assert hold["realized_vs_hold"] == pytest.approx(0.0, abs=1e-9)
        assert hold["modelled_gain"] == pytest.approx(0.0, abs=1e-9)
    # 2025's money makes swaps forecast to gain in 2026: the immediate rule spends its last
    # regular swap on one, for a modelled gain and a realized difference from hold.
    swap = rows[(2026, "immediate", "regular")]
    assert swap["modelled_gain"] > 0, "the immediate swap was not modelled to gain"
    assert swap["realized_vs_hold"] != pytest.approx(0.0, abs=1e-9), "immediate replayed hold"

    # Season-level variation: the mean and sample sd of the paired differences across seasons.
    summary = pd.read_csv(report / "policy_backtest_summary.csv")
    keyed = dict(
        zip(zip(summary["policy"], summary["phase"], strict=True), summary.to_dict("records"),
            strict=True)
    )  # fmt: skip
    assert len(keyed) == len(summary), "one summary row per policy and phase"
    assert set(keyed) == {(policy, phase) for policy in POLICIES for phase in PHASES}
    for (policy, phase), row in keyed.items():
        paired = [rows[(season, policy, phase)]["realized_vs_hold"] for season in (2026, 2025)]
        assert int(row["seasons"]) == 2, (policy, phase)
        assert row["mean_vs_hold"] == pytest.approx(float(np.mean(paired)), abs=1e-6), policy
        assert row["sd_vs_hold"] == pytest.approx(float(np.std(paired, ddof=1)), abs=1e-6), policy

    # A policy backtest with no season is refused, not reported.
    for case, refused in (
        ("empty", {"analysis": "policy_replay", "seasons": []}),
        ("missing", {"analysis": "policy_replay"}),
    ):
        where = tmp_path / f"refused-{case}"
        code = policy_backtest(work, f"{case}.json", refused, out, where)
        error = capsys.readouterr().err
        assert code != 0, f"{case}: a backtest without seasons ran"
        assert error.strip() and "Traceback" not in error, case
        assert not (where / "policy_backtest.csv").exists(), f"{case}: a report was written"


@pytest.mark.parametrize("gap", ["no-board", "one-of-two-boards", "null-money"])
def test_incomplete_phase_is_absent_from_paired_summary(work, tmp_path, capsys, gap):
    inputs = work / "inputs"
    add_playoff_payouts(inputs)
    current = season_of(2026, actions=[dated_swap(2026)])
    missing_event = "R2026027"
    if gap == "one-of-two-boards":
        missing_event = "R2026028"
        path = inputs / "raw" / "analytics-schedules" / "2026.json"
        schedule = json.loads(path.read_text(encoding="utf-8"))
        schedule["data"].append(
            schedule_entry(
                missing_event, "Synthetic Final", 2026, "Aug 20 - 23", 800_000, "2000 pts"
            )
        )
        write_json(path, schedule)
        event = {"event_id": missing_event, "start_date": "2026-08-20", "purse": 800_000,
                 "weight": 2.0}  # fmt: skip
        current["run"]["scope"] = {"events": [*SCOPES[2026], event]}
    elif gap == "no-board":
        with duckdb.connect(str(inputs / "fantasygolf.duckdb")) as con:
            con.execute(
                "DELETE FROM pga_archive.tournament_results WHERE event_id = ?", [missing_event]
            )
    else:
        with duckdb.connect(str(inputs / "fantasygolf.duckdb")) as con:
            con.execute(
                "UPDATE pga_archive.tournament_results SET money_usd = NULL "
                "WHERE event_id = ? AND player_id = ?",
                [missing_event, pid(9, 3)],
            )
    seasons = [current, season_of(2025, actions=[dated_swap(2025)])]
    manifest = {"analysis": "policy_replay", "seasons": seasons}
    out, report = tmp_path / "out", tmp_path / "report"

    code = policy_backtest(work, "partial.json", manifest, out, report)
    assert code == 0, capsys.readouterr().err
    rows = season_rows(report)
    assert set(rows) == every((2025, 2026))
    summary = pd.read_csv(report / "policy_backtest_summary.csv").set_index(["policy", "phase"])
    for policy in POLICIES:
        incomplete = rows[(2026, policy, "playoff")]
        assert pd.isna(incomplete["realized"]), "an incomplete playoff produced an exact total"
        assert pd.isna(incomplete["realized_vs_hold"]), "an incomplete pair produced a gain"
        assert pd.isna(incomplete["modelled_gain"])
        assert pd.notna(rows[(2026, policy, "regular")]["realized"])
        assert summary.loc[(policy, "regular"), "seasons"] == 2
        playoff = summary.loc[(policy, "playoff")]
        assert playoff["seasons"] == 1
        assert playoff["mean_vs_hold"] == pytest.approx(
            rows[(2025, policy, "playoff")]["realized_vs_hold"]
        )
        assert pd.isna(playoff["sd_vs_hold"])
    assert rows[(2026, "hold", "regular")]["realized"] == pytest.approx(4_038_000.0)
    assert rows[(2025, "hold", "playoff")]["realized"] == pytest.approx(2_800_000.0)
    limits = pd.read_csv(report / "policy_backtest_limits.csv")
    reasons = limits.loc[limits["season"].eq(2026), "limit"]
    reason = "payout" if gap == "null-money" else "missing"
    assert reasons[reasons.str.contains(missing_event)].str.contains(reason, case=False).any()


def test_policy_backtest_scores_documented_non_earners_as_zero(work, tmp_path, capsys):
    inputs = work / "inputs"
    add_playoff_payouts(inputs)
    with duckdb.connect(str(inputs / "fantasygolf.duckdb")) as con:
        # A $25k paid cut and a documented DNS both earn no league points. Fund the official
        # missed-cut payment from an unrostered player so the board still matches the purse.
        con.executemany(
            'UPDATE pga_archive.tournament_results SET "Position" = ?, money_usd = ? '
            "WHERE event_id = 'R2026001' AND player_id = ?",
            [("MISSED CUT", 25_000, pid(8, 1)), ("DNS", 0, pid(18, 1)), ("14", 175_000, pid(1, 2))],
        )
    season = season_of(2026, actions=[dated_swap(2026)])
    manifest = {"analysis": "policy_replay", "seasons": [season]}
    out, report = tmp_path / "out", tmp_path / "report"

    code = policy_backtest(work, "non-earners.json", manifest, out, report)
    assert code == 0, capsys.readouterr().err
    rows = season_rows(report)
    hold = rows[(2026, "hold", "regular")]
    assert hold["realized"] == pytest.approx(4_038_000.0)
    assert hold["realized_vs_hold"] == 0.0
    assert rows[(2026, "hold", "playoff")]["realized"] == pytest.approx(5_800_000.0)


# Hold's points with the bare entry (no prior swap), every policy's in a points-only season:
# 2026 regular 4,038k - 100k (pid(2, 2)) + 800k (pid(2, 1)); playoff 2 x (2.0M + 0.3M).
ENTRY_ONLY_2026 = {"regular": 4_738_000.0, "playoff": 4_600_000.0}


def test_policy_backtest_labels_sensitivity_and_points_only_seasons(work, tmp_path, capsys):
    add_playoff_payouts(work / "inputs")
    out, report = tmp_path / "out", tmp_path / "report"
    seasons = [
        # No documented rules in the season whose forecasts favour swaps (see the dated test).
        season_of(2026, actions=[], rules=None),
        # Rules, but the prior swap is undated.
        season_of(2025, actions=[UNDATED]),
    ]
    manifest = {"analysis": "policy_replay", "seasons": seasons}
    code = policy_backtest(work, "labelled.json", manifest, out, report)
    assert code == 0, capsys.readouterr().err
    rows = season_rows(report)
    assert set(rows) == every((2026, 2025))

    for (season, policy, phase), row in rows.items():
        expected = {2026: "points-only", 2025: "sensitivity"}[season]
        assert row["label"] == expected, f"{season} {policy} {phase}"
    # Points-only: every policy earns the entry's points; no swap is evaluated or modelled.
    for policy in POLICIES:
        for phase, points in ENTRY_ONLY_2026.items():
            row = rows[(2026, policy, phase)]
            assert row["realized"] == pytest.approx(points), f"{policy} {phase}"
            assert row["realized_vs_hold"] == pytest.approx(0.0, abs=1e-9), f"{policy} {phase}"
            assert row["modelled_gain"] == pytest.approx(0.0, abs=1e-9), f"{policy} {phase}"
    # Sensitivity: the undated swap is assumed at the first decision point, so hold earns what
    # the dated swap earned.
    for phase in PHASES:
        assert rows[(2025, "hold", phase)]["realized"] == pytest.approx(HOLD[(2025, phase)]), phase


def notice(player: str, kind: str, revealed: str, *, effective: str | None = None) -> dict:
    """A normalized availability observation after joining the snapshot's reveal time."""
    return {
        "player_id": player,
        "kind": kind,
        "revealed_at": f"{revealed}T12:00:00-05:00",
        "effective_from": f"{effective or revealed}T12:00:00-05:00",
    }


def add_regular_event(inputs: Path, event: str, day: str, money: dict[str, int]) -> dict:
    year = int(event[1:5])
    purse = sum(money.values())
    path = inputs / "raw" / "analytics-schedules" / f"{year}.json"
    schedule = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"data": []}
    iso_day = pd.Timestamp(day)
    display = f"{iso_day:%b} {iso_day.day} - {iso_day.day + 3}"
    schedule["data"].append(
        schedule_entry(event, "Fictional Open", year, display, purse, "500 pts")
    )
    write_json(path, schedule)
    with duckdb.connect(str(inputs / "fantasygolf.duckdb")) as con:
        con.executemany(
            "INSERT INTO pga_archive.tournament_results VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (year, event, NAME[player], str(rank), player, paid, OK)
                for rank, (player, paid) in enumerate(money.items(), start=1)
            ],
        )
    return {"event_id": event, "start_date": day, "purse": purse, "weight": 1.0}


@pytest.fixture
def dated_policy(work):
    extra = add_regular_event(
        work / "inputs", "R2026072", "2026-02-05",
        {pid(4, 3): 60_000, pid(2, 1): 40_000, pid(4, 1): 30_000,
         pid(4, 2): 30_000, pid(2, 2): 10_000},
    )  # fmt: skip
    case = season_of(2026, actions=[])
    case["run"]["scope"] = {"events": [SCOPES[2026][0], extra]}
    return case


def run_policy(work, name, case, out, capsys):
    report = out.parent / name
    manifest = {"analysis": "policy_replay", "seasons": [case]}
    code = policy_backtest(work, f"{name}.json", manifest, out, report)
    assert code == 0, capsys.readouterr().err
    return season_rows(report)


def run_trade(work, name, case, out, capsys):
    path = work / f"{name}.json"
    report = out.parent / name
    write_json(path, case)
    code = main([
        "trade-check", "--manifest", str(path), "--output-dir", str(out),
        "--offline", "--report", str(report),
    ])  # fmt: skip
    assert code == 0, capsys.readouterr().err
    return json.loads((report / "trade_check.json").read_text(encoding="utf-8"))


PLAYOFF_OPENER_SWAP = swap_of(9, pid(9, 3), "2026-08-13", "2026-08-12")


@pytest.mark.parametrize(
    ("action", "playoff_gain"),
    [
        pytest.param(
            {**PLAYOFF_OPENER_SWAP, "kind": "wildcard", "slot": 3},
            3_000_000,
            id="wildcard",
        ),
        pytest.param(PLAYOFF_OPENER_SWAP, 2_400_000, id="same-group-swap"),
    ],
)
def test_predeclared_playoff_action_preserves_regular_points_and_swap(
    work, tmp_path, capsys, action, playoff_gain
):
    add_playoff_payouts(work / "inputs")
    case = season_of(
        2026,
        actions=[dated_swap(2026), action],
        rules={**TRADE_RULES, "regular_swaps": 1, "playoff_swaps": 1},
    )
    rows = run_policy(work, "playoff-opener", case, tmp_path / "out", capsys)
    assert rows[(2026, "hold", "regular")]["realized"] == HOLD[(2026, "regular")]
    # The opener weights the entrant's $1.5M at 2. The wildcard replaces a non-earner
    # in slot 3, and the same-group swap replaces slot 9's $300k earner.
    assert rows[(2026, "hold", "playoff")]["realized"] == HOLD[(2026, "playoff")] + playoff_gain


def test_predeclared_playoff_swap_requires_a_playoff_allowance(work, tmp_path, capsys):
    add_playoff_payouts(work / "inputs")
    case = season_of(2026, actions=[PLAYOFF_OPENER_SWAP], rules={**TRADE_RULES, "playoff_swaps": 0})
    report = tmp_path / "report"
    code = policy_backtest(
        work, "no-playoff-swaps.json", {"analysis": "policy_replay", "seasons": [case]},
        tmp_path / "out", report,
    )  # fmt: skip
    assert code == 1, "the playoff swap used an available regular swap"
    assert "no swap left in the playoff phase" in capsys.readouterr().err
    assert not (report / "policy_backtest.csv").exists()


def test_predeclared_playoff_swap_leaves_regular_trade_available(work, tmp_path, capsys):
    add_playoff_payouts(work / "inputs")
    # The noon declaration is already known when checking the last regular swap at 1 p.m.
    trade = {
        **swap_of(4, pid(4, 2), "2026-08-12", "2026-08-12"),
        "decision_at": "2026-08-12T13:00:00-05:00",
        "effective_at": "2026-08-12T18:00:00-05:00",
    }
    case = season_of(
        2026,
        actions=[PLAYOFF_OPENER_SWAP],
        rules={**TRADE_RULES, "regular_swaps": 1, "playoff_swaps": 1},
        trade=trade,
    )
    result = run_trade(work, "last-regular-trade", case, tmp_path / "out", capsys)
    assert result["remaining"] == {"swap": 0, "wildcard": 0}


def test_policy_manifest_uses_dated_absence_and_return(work, dated_policy, tmp_path, capsys):
    incumbent = pid(2, 1)
    absent = notice(incumbent, "injury", "2026-01-22")
    recovered = notice(incumbent, "return", "2026-01-29")
    late_reveal = notice(incumbent, "injury", "2026-02-06", effective="2026-01-22")
    late_effect = notice(incumbent, "injury", "2026-01-22", effective="2026-02-06")
    upcoming_return = {**recovered, "effective_from": "2026-02-06T17:00:00Z"}
    out = tmp_path / "out"
    baseline = run_policy(work, "healthy", dated_policy, out, capsys)
    assert baseline[(2026, "wait", "regular")]["realized"] == 4_808_000
    # The late event pays $40k to the incumbent and $10k to the only replacement. The early
    # event is unchanged, so switching at the late event costs exactly $30k in realized points.
    cases = [
        ("absence", [absent], -30_000),
        ("recovered", [recovered, absent], 0),
        ("not-yet-revealed", [late_reveal], 0),
        ("not-yet-effective", [late_effect], 0),
        ("return-not-yet-effective", [absent, upcoming_return], -30_000),
        ("relapse", [notice(incumbent, "injury", "2026-02-03"), recovered, absent], -30_000),
    ]
    differences = {}
    for name, evidence, _ in cases:
        rows = run_policy(work, name, {**dated_policy, "availability": evidence}, out, capsys)
        assert rows[(2026, "hold", "regular")]["realized"] == 4_808_000
        differences[name] = rows[(2026, "wait", "regular")]["realized_vs_hold"]
    assert differences == {name: gain for name, _, gain in cases}


def test_future_action_and_return_do_not_change_earlier_choice(
    work, dated_policy, tmp_path, capsys
):
    out = tmp_path / "out"
    first = notice(pid(4, 1), "injury", "2026-01-10")
    returned = notice(pid(4, 1), "return", "2026-01-22")
    future = swap_of(4, pid(4, 3), "2026-02-05", "2026-02-04")
    with_future = {**dated_policy["roster"], "actions": [future]}
    baseline = {**dated_policy, "availability": [first]}
    cases = {
        "baseline": baseline,
        "later-return": {**baseline, "availability": [first, returned]},
        "later-swap": {**baseline, "roster": with_future},
    }
    trade = swap_of(4, pid(4, 2), "2026-01-15", "2026-01-14")
    no_notice = {**dated_policy, "trade": trade}
    check = run_trade(work, "opening-trade", no_notice, out, capsys)
    later_action = run_trade(
        work, "opening-trade-future-swap", {**no_notice, "roster": with_future}, out, capsys
    )
    assert later_action["remaining"] == check["remaining"] == {"swap": 1, "wildcard": 0}
    assert later_action["expected_gain"] == check["expected_gain"]

    checked = {
        name: run_trade(work, f"trade-{name}", {**case, "trade": trade}, out, capsys)
        for name, case in cases.items()
    }
    for name, check in checked.items():
        assert check["remaining"] == {"swap": 1, "wildcard": 0}, name
        for field in ("expected_gain", "gain_sd", "gain_lo", "gain_hi"):
            assert check[field] == checked["baseline"][field], (name, field)
    assert checked["baseline"]["expected_gain"] > 0

    # The wait swap takes $100k instead of $700k at the first event. At the second event
    # the two original candidates earn the same. The future recorded swap to the $60k
    # player affects both policies only there, so it cannot change that first-event difference.
    for name, case in cases.items():
        rows = run_policy(work, f"replay-{name}", case, out, capsys)
        assert rows[(2026, "wait", "regular")]["realized_vs_hold"] == -600_000, name
        assert rows[(2026, "hold", "regular")]["realized"] == (
            4_838_000 if name == "later-swap" else 4_808_000
        ), name


PENDING_SWAP = swap_of(2, pid(2, 2), "2026-02-05", "2026-01-10")
LATER_DECISION_ONLY = {**UNDATED, "decision_at": "2026-02-04T12:00:00-05:00"}


@pytest.mark.parametrize(
    ("recorded", "allowed", "remaining", "label"),
    [
        pytest.param(PENDING_SWAP, 1, None, None, id="reserved-last-swap"),
        pytest.param(PENDING_SWAP, 2, 0, "documented", id="one-unreserved-swap"),
        pytest.param(LATER_DECISION_ONLY, 1, 0, "sensitivity", id="future-decision-only"),
    ],
)
def test_trade_check_counts_only_declared_swap_commitments(
    work, dated_policy, tmp_path, capsys, recorded, allowed, remaining, label
):
    case = {
        **dated_policy,
        "rules": {**TRADE_RULES, "regular_swaps": allowed},
        "roster": {**dated_policy["roster"], "actions": [recorded]},
        "trade": swap_of(4, pid(4, 2), "2026-01-21", "2026-01-20"),
    }
    path, report = work / "pending-trade.json", tmp_path / "report"
    write_json(path, case)
    code = main([
        "trade-check", "--manifest", str(path), "--output-dir", str(tmp_path / "out"),
        "--offline", "--report", str(report),
    ])  # fmt: skip
    written = report / "trade_check.json"
    if remaining is None:
        assert code == 1, "a Jan 10 declaration already reserved the only swap by Jan 20"
        assert "no swap left" in capsys.readouterr().err
        assert not written.exists()
    else:
        assert code == 0, capsys.readouterr().err
        checked = json.loads(written.read_text(encoding="utf-8"))
        assert checked["remaining"] == {"swap": remaining, "wildcard": 0}
        assert checked["label"] == label


@pytest.mark.parametrize(("allowed", "wait_gain"), [(1, 0), (2, -600_000)])
def test_wait_reserves_pending_swap_but_scores_by_effective_time(
    work, dated_policy, tmp_path, capsys, allowed, wait_gain
):
    case = {
        **dated_policy,
        "rules": {**TRADE_RULES, "regular_swaps": allowed},
        "roster": {**dated_policy["roster"], "actions": [PENDING_SWAP]},
        "availability": [notice(pid(4, 1), "injury", "2026-01-13")],
    }
    rows = run_policy(work, "pending-replay", case, tmp_path / "out", capsys)
    # Slot 2 keeps the incumbent's $800k at the Jan 15 event. On Feb 5 the incoming
    # player earns $10k in place of $40k, reducing the $4.808M fixed-entry total by $30k.
    assert rows[(2026, "hold", "regular")]["realized"] == 4_778_000
    # Wait can replace the injured slot 4 incumbent only if it has a second swap. This
    # costs $600k in January and changes nothing in February, when both earn $30k.
    wait = rows[(2026, "wait", "regular")]
    assert wait["realized_vs_hold"] == wait_gain
    assert wait["realized"] == 4_778_000 + wait_gain


@pytest.mark.parametrize(
    "recorded",
    [
        pytest.param(LATER_DECISION_ONLY, id="decision-only"),
        pytest.param(
            {**UNDATED, "effective_at": PENDING_SWAP["effective_at"]}, id="effective-only"
        ),
    ],
)
@pytest.mark.parametrize("label", ["sensitivity", "points-only"])
def test_partial_swap_date_preserves_earlier_event_points(
    work, dated_policy, tmp_path, capsys, recorded, label
):
    case = {
        **dated_policy,
        "roster": {**dated_policy["roster"], "actions": [recorded]},
    }
    if label == "points-only":
        del case["rules"]
    rows = run_policy(work, "partial-swap", case, tmp_path / "out", capsys)
    hold = rows[(2026, "hold", "regular")]
    assert hold["label"] == label
    # Only the Feb 5 event uses the new holder. Retroactive dating would also lose $700k
    # from slot 2 at the Jan 15 event.
    assert hold["realized"] == 4_778_000


@pytest.fixture
def frozen_events(tmp_path):
    work = tmp_path / "weekly"
    inputs = build_inputs(work / "inputs", seasons=(2024, 2025, 2026))
    # A second historical event gives the event model both starts and non-starts to train on.
    add_regular_event(
        inputs, "R2026013", "2026-03-05", {pid(3, 3): 2_000_000, pid(14, 1): 1_000_000}
    )
    roster = {str(group): pid(group, 1) for group in range(1, 21)}
    events = [
        add_regular_event(inputs, "R2027071", "2027-01-21", {pid(4, 1): 1_000_000}),
        add_regular_event(inputs, "R2027072", "2027-01-28", {pid(4, 3): 1_000_000}),
    ]
    archive = work / "evidence"
    # The tied group-4 candidates have matching histories. The two like-priced regular events
    # exclude opposite candidates, so their equal season means occur at different events.
    for event, excluded in zip(events, (pid(4, 3), pid(4, 1)), strict=True):
        eid = event["event_id"]
        draft_snapshot(archive, f"{eid}/purse", event["purse"])
        routes = draft_routes(excluded)
        if event == events[1]:
            # The third group member has points at the early event only. A weighted-purse
            # split would make him the best late replacement, ahead of the actual choice.
            routes["exclusions"][0]["players"].append(pid(4, 2).removeprefix("pgatour:"))
        draft_snapshot(archive, f"{eid}/routes", routes)
    selection = freeze_selection(archive, DRAFT_UTC, select_as_of(load_records(archive), DRAFT_UTC))
    run = spec_of(
        run_id="event-policy", method="weekly-choice-v1", target_season=2027,
        cutoff=DRAFT_CUTOFF, draft_evidence=selection.relative_to(work).as_posix(),
        scope={"events": [
            {k: e[k] for k in ("event_id", "start_date", "weight")} | {"event_class": "regular"}
            for e in events
        ]},
    )  # fmt: skip
    spec = work / "event-run.json"
    write_json(spec, run)
    out = tmp_path / "out"
    assert predict(spec, out) == 0
    case = {"run": run, "rules": TRADE_RULES, "roster": {"entry": roster, "actions": []}}
    means = pd.read_csv(out / run["run_id"] / EVENT_FORECASTS)
    return work, out, case, means.set_index(["event_id", "player_id"])["expected_points"]


def test_trade_check_uses_frozen_event_means(frozen_events, capsys):
    work, out, case, means = frozen_events
    early, late = "R2027071", "R2027072"
    incumbent, candidate = pid(4, 1), pid(4, 3)
    # The registered artifact is the input contract of the consumers under test.
    remaining = means.loc[(late, candidate)]
    assert remaining > 0
    assert means.loc[(early, incumbent)] == pytest.approx(remaining)
    assert means.loc[(late, incumbent)] == means.loc[(early, candidate)] == 0.0
    assert means.loc[(early, pid(4, 2))] > remaining and means.loc[(late, pid(4, 2))] == 0.0

    trade = swap_of(4, candidate, "2027-01-28", "2027-01-27")
    proposed = {**case, "trade": trade}
    report = run_trade(work, "one-event-trade", proposed, out, capsys)
    alternate_entry = {**case["roster"]["entry"], "4": candidate}
    reverse = {**proposed, "trade": {**trade, "incoming": incumbent},
               "roster": {**case["roster"], "entry": alternate_entry}}  # fmt: skip
    reverse_report = run_trade(work, "one-event-reverse", reverse, out, capsys)
    early_trade = {**trade, "decision_at": at("01-20")}
    early_report = run_trade(
        work, "same-trade-earlier", {**case, "trade": early_trade}, out, capsys
    )
    # A dated absence makes wait enact the same change at the second event. The two workflows
    # use the same frozen remaining mean and replay keeps the million already earned at event 1.
    with_absence = {**case, "availability": [notice(incumbent, "injury", "2027-01-25")]}
    assert report["expected_gain"] == pytest.approx(remaining)
    assert reverse_report["expected_gain"] == pytest.approx(-remaining)
    assert report["gain_sd"] == pytest.approx(reverse_report["gain_sd"])
    assert report["gain_lo"] == pytest.approx(-reverse_report["gain_hi"])
    assert report["gain_hi"] == pytest.approx(-reverse_report["gain_lo"])
    for field in ("expected_gain", "gain_sd", "gain_lo", "gain_hi"):
        assert early_report[field] == pytest.approx(report[field])
    rows = run_policy(work, "event-replay", with_absence, out, capsys)
    wait = rows[(2027, "wait", "regular")]
    assert wait["realized"] == 2_000_000
    assert wait["realized_vs_hold"] == 1_000_000
    assert wait["modelled_gain"] == pytest.approx(report["expected_gain"])


def test_unforecast_player_has_no_exact_trade_gain(work, tmp_path, capsys):
    out = tmp_path / "out"
    unknown, known = pid(3, 2), pid(3, 3)
    proposed = swap_of(3, unknown, "2027-03-11", "2027-03-10")
    manifest = write_trade(work, "unknown.json", trade=proposed, actions=[])
    case = json.loads(manifest.read_text(encoding="utf-8"))
    # The January 1 preseason cohort excludes the form-only player. The other candidates
    # earned $50k (incumbent) and $400k (other alternative) in 2026.
    case["run"]["cutoff"] = "2027-01-01"
    remaining_share = sum(e["purse"] * e["weight"] for e in SCOPE_2027[1:]) / PURSE[2026]
    absent = notice(known, "injury", "2027-03-01")
    returned = notice(known, "return", "2027-03-09")
    for label, extra, known_gain in (
        ("healthy", {}, 350_000 * remaining_share),
        ("absent", {"availability": [absent]}, -50_000 * remaining_share),
        ("returned", {"availability": [returned, absent]}, 350_000 * remaining_share),
    ):
        report = run_trade(work, label, {**case, **extra}, out, capsys)
        assert report["expected_gain"] is None
        assert report["gain_sd"] is None
        assert report["expected_gain_by_phase"].get("regular") is None
        assert any(unknown in limit for limit in report["limits"])
        options = {row["incoming"]: row["expected_gain"] for row in report["alternatives"]}
        assert options.get(unknown) is None
        assert options[known] == pytest.approx(known_gain)


def test_trade_gap_is_limited_to_remaining_events(frozen_events, capsys):
    work, out, case, _ = frozen_events
    run = case["run"]
    # No major purse or prior matching edition exists in this frozen selection. Before it the
    # proposed swap is unsupported. Once it has started the later priced event still has a mean.
    gap = {"event_id": "R2027014", "start_date": "2027-01-25", "weight": 1, "event_class": "major"}
    case = {**case, "run": {**run, "run_id": "event-gap", "scope": {
        "events": [*run["scope"]["events"], gap],
    }}}  # fmt: skip
    incumbent, incoming = case["roster"]["entry"]["4"], pid(4, 3)
    before = swap_of(4, incoming, "2027-01-25", "2027-01-24")
    after = swap_of(4, incoming, "2027-01-28", "2027-01-27")
    unsupported = run_trade(work, "gap-ahead", {**case, "trade": before}, out, capsys)
    assert unsupported["expected_gain"] is None
    alternatives = {row["incoming"]: row["expected_gain"] for row in unsupported["alternatives"]}
    assert alternatives[incoming] is None

    # The added event competes for starts. The first trade check registers the new forecast.
    forecast = pd.read_csv(out / case["run"]["run_id"] / EVENT_FORECASTS)
    late_means = forecast.loc[forecast["event_id"].eq("R2027072")].set_index("player_id")[
        "expected_points"
    ]
    expected = late_means.loc[incoming] - late_means.loc[incumbent]
    assert expected > 0

    supported = run_trade(work, "gap-past", {**case, "trade": after}, out, capsys)
    gain = supported["expected_gain"]
    assert isinstance(gain, (int, float)) and gain > 0
    assert gain == pytest.approx(expected)


@pytest.mark.parametrize("priced", [False, True], ids=["unpriced", "priced-control"])
def test_season_allocation_reports_unpriced_event_as_unavailable(frozen_events, capsys, priced):
    work, out, case, _ = frozen_events
    run = case["run"]
    # The frozen selection has no purse or historical major fallback for this event.
    gap = {"event_id": "R2027014", "start_date": "2027-01-25", "weight": 1, "event_class": "major"}
    event = run["scope"]["events"][1] if priced else gap
    case = {**case, "run": {
        **run, "run_id": "season-gap", "method": "earnings-lag1", "scope": {"events": [event]},
    }}  # fmt: skip
    incoming = pid(1, 3)  # $900k last year, versus $300k for the incumbent.
    trade = swap_of(1, incoming, event["start_date"], "2027-01-24")
    checked = run_trade(work, "season-forecast", {**case, "trade": trade}, out, capsys)
    gain = checked["expected_gain"]
    alternatives = {row["incoming"]: row["expected_gain"] for row in checked["alternatives"]}
    if priced:
        assert gain is not None and math.isfinite(gain) and gain > 0
        assert alternatives[incoming] == pytest.approx(gain)
    else:
        assert gain is None
        assert checked["gain_sd"] is None
        assert checked["expected_gain_by_phase"]["regular"] is None
        assert alternatives[incoming] is None
        assert any(gap["event_id"] in limit for limit in checked["limits"])


def test_run_scenarios_recovery_preserves_seeded_event_draws():
    events = calendar(("E1", "regular", at("02-04")), ("E2", "regular", at("03-04")))
    means = pd.DataFrame(
        [("E1", "g03p1", 30), ("E2", "g03p1", 20), ("E2", "g03p2", 10)],
        columns=["event_id", "player_id", "points"],
    )
    provider = RunScenarios(events, means, draws=12)
    absent = injury("g03p1", at("02-20"))
    recovered = [(at("02-28"), "return", None, "g03p1", math.nan)]

    def draw(evidence, when, seed=SEED):
        frame = provider.forecast(evidence, decision_at=when, seed=seed)
        return frame.set_index(["event_id", "player_id", "draw_id"])["points"].sort_index()

    before = draw(observed(), at("02-04")).loc["E2"]
    during = draw(observed(absent), at("03-04")).loc["E2"]
    after = draw(observed(recovered, absent), at("03-04")).loc["E2"]
    assert before.loc["g03p1"].mean() == pytest.approx(20)
    assert during.loc["g03p1"].eq(0).all()
    pd.testing.assert_series_equal(before.loc["g03p2"], during.loc["g03p2"])
    pd.testing.assert_series_equal(before, after)
    assert not before.equals(draw(observed(), at("03-04"), seed=SEED + 1).loc["E2"])


def test_harmonized_and_unruled_policy_runs_remain_distinct(work, tmp_path, capsys):
    add_playoff_payouts(work / "inputs")
    out, report = tmp_path / "out", tmp_path / "labelled"
    hypothetical = season_of(2026, actions=[], rules={**TRADE_RULES, "basis": "harmonized"})
    historical = season_of(2025, actions=[dated_swap(2025)])
    unruled = {k: v for k, v in hypothetical.items() if k != "rules"}
    rows = run_policy(work, "without-rules", unruled, out, capsys)
    for (_, _, phase), row in rows.items():
        assert row["label"] == "points-only"
        assert row["realized"] == ENTRY_ONLY_2026[phase]
        assert row["realized_vs_hold"] == row["modelled_gain"] == 0

    manifest = {"analysis": "policy_replay", "seasons": [hypothetical, historical]}
    code = policy_backtest(work, "harmonized.json", manifest, out, report)
    assert code == 0, capsys.readouterr().err
    rows = season_rows(report)
    for (season, _, _), row in rows.items():
        assert row["label"] == {2025: "documented", 2026: "sensitivity"}[season]
    assumed = rows[(2026, "immediate", "regular")]
    assert assumed["modelled_gain"] > 0
    assert assumed["realized_vs_hold"] != 0
    summary = pd.read_csv(report / "policy_backtest_summary.csv")
    assert summary["seasons"].max() == 1, "documented history and sensitivity were pooled"

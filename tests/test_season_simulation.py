"""Shared season trajectories and event payouts: `fantasygolf.season_simulation` (#47).

The contract these tests pin (docs/design.md, "Season simulation", documents it). No schema named
`EventDraws` existed before this ticket (the Plackett-Luce challenger, #46, names the same type
for its own draws): these tests define it. Every frame is a pandas DataFrame.

`Cut(after_round: int, top: int)`: after `after_round` rounds, the entrants with the `top` lowest
totals over those rounds, and every entrant tied with the `top`-th, make the cut ("top N and
ties"). Only entrants who completed `after_round` rounds are counted and ranked.

`EventSpec(...)`, built by keyword: one calendar event's explicit inputs, never inferred from
outcomes.

- `event_id`, `date` (`YYYY-MM-DD`, the date whose skill-path value the event's entrants play at)
  and `format_version` (the competition format's version, copied onto every row).
- `rules`: an `event_scoring.EventRules` (rule version, event class, weights, `format`,
  missed-cut rule). `format` other than `individual` and `team` is unsupported.
- `paid_schedule`: the documented paid schedule in `settle_event`'s form (`kind` `position` |
  `missed_cut` | `bonus`, `position`, `player_id` (bonus rows), `amount_usd` (per partner at a
  team event), `evidence`). `purse_usd` is the advertised purse: reported, never used to scale a
  payment, so a documented schedule that pays more than it is paid as documented.
- `rounds` and `cut` (a `Cut`, or None: no cut, every entrant who completes the rounds finishes).
- Strokes: a round's strokes are whole numbers, the rounded sum of the entrant's skill (his skill
  path at `date`), `course_effect`, a course shock N(0, `course_sd`^2) drawn once per draw and
  event and shared by every entrant and round, a form shock N(0, `event_sd`^2) drawn once per
  draw, event and entrant and shared by his rounds, and round noise N(0, `round_sd`^2) per round.
  With every sd 0 a player of integer skill s scores s + `course_effect` in each round.
- `withdrawal_rate`: the probability that an entrant withdraws before completing the event (0:
  none, 1: every entrant).

`finish_event(scores, event: EventSpec) -> DataFrame`: the event kernel on exact round scores.
`scores` has `player_id`, `round` (1..`rounds`), `strokes`; a round without a row was not played.
One row per entrant:

- `status`: `cut` (completed the cut round outside the line; later rounds, even when supplied,
  are never played), `withdrawn` (stopped before the cut round, or made the cut and did not
  complete the rounds) or `finished`.
- `position`: finishers only, 1 + the finishers with strictly fewer strokes, so ties share the
  best position; NaN otherwise. A withdrawn entrant never occupies a position.
- `rounds_played`, `strokes` (over the rounds played) and `cut_strokes` (over the rounds through
  the cut round, for every entrant who completed it at a cut event; NaN otherwise).
- Money through `event_scoring.settle_event`: a tie of n at position p pools the documented
  amounts of p..p+n-1 and splits them evenly, positions past the schedule pay 0, a cut entrant
  gets the missed-cut payment under the rule's eligibility, a withdrawn entrant gets nothing.
  `official_usd` is purse money only (position or missed cut); a documented bonus for an entrant
  is `bonus_usd`, never in `official_usd`, `eligible_usd` or `points`. `points` =
  `eligible_usd * weights[event_class]`; `available` and `reason` as `settle_event`.

`simulate_season(fields, skill_paths, event_rules, *, seed: int, mode: str = "preseason")
-> EventDraws`

- `fields`: the starts of every draw as `weekly_choice.sample_fields` returns them (`draw_id`,
  `week`, `event_id`, `player_id`), plus `team_id` on a team event's rows (the team is its unit:
  partners share one score, status and position, and each partner receives the documented
  per-partner amount once).
- `skill_paths`: as `round_skill.draw_skill_paths` returns them (`draw_id`, `player_id`, `date`,
  `skill`; other columns allowed). A started player's skill in draw d at event e is his path's
  value at (d, e's date): one shared trajectory per player and draw.
- `event_rules`: a sequence of `EventSpec`, in any order.
- ValueError on a start at an event without a spec, a start without a skill-path value, or a
  player starting two events of one week in one draw. `mode` is `preseason` (sampled fields) or
  `actual_field` (actual-field diagnostics); anything else is a ValueError.
- Shared randomness: every shock is keyed by (seed, draw_id, event_id[, player_id]), never by row
  order, so reordering the inputs, passing other players' paths (a roster alternative's
  candidates) or adding an entrant elsewhere leaves a player's strokes in a draw unchanged. The
  same seed returns the same frames.

`EventDraws` has `results`, `coverage`, `mode` and `seed`. `results` has one row per start of
`fields`, none added or dropped: `draw_id`, `week`, `event_id`, `player_id`, `team_id`, `skill`
and `finish_event`'s columns, with `rule_version` and `format_version`. An unsupported format
keeps its rows with `available` False, NaN `position`, `strokes`, `official_usd` and `points`
and a `reason` naming the format: no fabricated result, no silent deletion. `coverage` has one
row per spec: `event_id`, `format`, `disposition` (`simulated` | `unsupported_format`) and
`reason`.

Ruling: a withdrawn entrant is paid nothing (no missed-cut payment either) and is not ranked.
Ruling: a cut entrant's rounds after the cut round are not played, whatever `scores` holds.
Ruling: bonuses are paid to entrants only and reported in `bonus_usd`.
"""

# noqa: I001 until fantasygolf.season_simulation exists, ruff files it under third-party imports.
from __future__ import annotations  # noqa: I001

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fantasygolf import pl_forecast, research
from fantasygolf.event_scoring import EventRules
from fantasygolf.round_skill import SkillFit, draw_skill_paths
from fantasygolf.season_simulation import (
    Cut,
    EventDraws,
    EventSpec,
    finish_event,
    simulate_season,
)
from fantasygolf.weekly_choice import NO_START, sample_fields

FIXTURE = Path(__file__).parent / "fixtures" / "season" / "competition.json"
DATA = json.loads(FIXTURE.read_text(encoding="utf-8"))
VERSION = DATA["rules"]["version"]
WEIGHTS = DATA["rules"]["weights"]
EVENTS = DATA["events"]
SCHEDULE_COLUMNS = ["kind", "position", "player_id", "amount_usd", "evidence"]

W1, W2, W3 = "2027-01-04", "2027-01-11", "2027-01-18"  # Mondays
D1, D2, D3 = "2027-01-07", "2027-01-14", "2027-01-21"  # the events' first days
KEY = ["draw_id", "event_id", "player_id"]
nan = math.nan
KERNEL_COLUMNS = {
    "player_id",
    "status",
    "position",
    "rounds_played",
    "strokes",
    "cut_strokes",
    "official_usd",
    "bonus_usd",
    "eligible_usd",
    "points",
    "available",
    "reason",
}
RESULT_COLUMNS = KERNEL_COLUMNS | {
    "draw_id",
    "week",
    "event_id",
    "team_id",
    "skill",
    "rule_version",
    "format_version",
}
COVERAGE_COLUMNS = {"event_id", "format", "disposition", "reason"}
KEEP = object()


def schedule(name: str) -> pd.DataFrame:
    return pd.DataFrame(EVENTS[name]["schedule"], columns=SCHEDULE_COLUMNS)


def spec(
    name: str,
    event_id: str,
    *,
    date: str,
    cut=KEEP,
    course_effect: float = 0.0,
    course_sd: float = 0.0,
    event_sd: float = 0.0,
    round_sd: float = 0.0,
    withdrawal_rate: float = 0.0,
) -> EventSpec:
    """The fixture event `name` as `event_id`; every input passed explicitly."""
    data = EVENTS[name]
    cut = data["cut"] if cut is KEEP else cut
    return EventSpec(
        event_id=event_id,
        date=date,
        rules=EventRules(
            version=VERSION,
            event_class=data["event_class"],
            weights=WEIGHTS,
            format=data["format"],
            missed_cut=data["missed_cut"],
        ),
        paid_schedule=schedule(name),
        purse_usd=float(data["advertised_purse_usd"]),
        rounds=data["rounds"],
        cut=Cut(**cut) if cut else None,
        course_effect=course_effect,
        course_sd=course_sd,
        event_sd=event_sd,
        round_sd=round_sd,
        withdrawal_rate=withdrawal_rate,
        format_version=data["format_version"],
    )


def start(draw: int, week: str, event: str, player: str, team: str | None = None) -> dict:
    row = {"draw_id": draw, "week": week, "event_id": event, "player_id": player}
    return row if team is None else {**row, "team_id": team}


def path(draw: int, player: str, date: str, skill: float) -> dict:
    return {"draw_id": draw, "player_id": player, "date": date, "skill": float(skill)}


def same(actual, expected) -> bool:
    """Equal numbers, both NaN counting as equal."""
    if isinstance(expected, float) and math.isnan(expected):
        return actual is None or (isinstance(actual, float) and math.isnan(actual))
    return actual == pytest.approx(expected)


def by_key(results: pd.DataFrame) -> pd.DataFrame:
    return results.sort_values(KEY, kind="stable").reset_index(drop=True)


def keys(frame: pd.DataFrame) -> set:
    rows = frame[["draw_id", "week", "event_id", "player_id"]].itertuples(index=False)
    return {(int(d), str(w), str(e), str(p)) for d, w, e, p in rows}


# --- The kernel on exact round scores --------------------------------------------------------

EXACT_ROUNDS = {
    "a": (68, 70, 70, 69),
    "b": (70, 70, 68, 70),
    "c": (71, 69, 69, 69),
    "d": (69, 72, 71, 70),  # holds the documented 50 bonus
    "e": (72, 70, 70, 70),
    "f": (70, 72, 72, 74),
    "g": (73, 69, 69),  # stops before round 4
    "h": (74, 70, 71, 72),
    "i": (71, 73, 70, 70),
    "j": (75,),  # stops before round 2
    "k": (76, 72, 75, 75),
}
# 36-hole totals: a 138, b 140, c 140, d 141, e 142, f 142, g 142, h 144, i 144, k 148; j has none.
CUT_STROKES = {
    "a": 138,
    "b": 140,
    "c": 140,
    "d": 141,
    "e": 142,
    "f": 142,
    "g": 142,
    "h": 144,
    "i": 144,
    "j": nan,
    "k": 148,
}
# Per player: status, position, rounds played, strokes, official_usd, points (regular: 0.5 a
# dollar; missed cuts are ineligible), then the documented paid total. The advertised purse is
# 2400 and every case pays more, as documented.
CUT_CASES = {
    "top5_and_ties": (
        {"after_round": 2, "top": 5},  # the 5th best total is 142: e, f and g tie on the line
        {
            "a": ("finished", 1, 4, 277, 1000.0, 500.0),
            "b": ("finished", 2, 4, 278, 500.0, 250.0),  # T2 pools 2nd and 3rd: (600 + 400) / 2
            "c": ("finished", 2, 4, 278, 500.0, 250.0),
            "d": ("finished", 4, 4, 282, 200.0, 100.0),  # T4 pools 4th and 5th: (250 + 150) / 2
            "e": ("finished", 4, 4, 282, 200.0, 100.0),
            "f": ("finished", 6, 4, 288, 100.0, 50.0),
            "g": ("withdrawn", nan, 3, 211, 0.0, 0.0),  # made the cut, never finished: unranked
            "h": ("cut", nan, 2, 144, 20.0, 0.0),  # his rounds 3 and 4 are never played
            "i": ("cut", nan, 2, 144, 20.0, 0.0),
            "j": ("withdrawn", nan, 1, 75, 0.0, 0.0),  # no 36-hole total: not in the cut count
            "k": ("cut", nan, 2, 148, 20.0, 0.0),
        },
        2610.0,  # 2500 position money + 3 missed cuts x 20 + d's 50 bonus
    ),
    "top4_and_ties": (
        {"after_round": 2, "top": 4},  # the 4th best total is 141
        {
            "a": ("finished", 1, 4, 277, 1000.0, 500.0),
            "b": ("finished", 2, 4, 278, 500.0, 250.0),
            "c": ("finished", 2, 4, 278, 500.0, 250.0),
            "d": ("finished", 4, 4, 282, 250.0, 125.0),  # 4th alone now
            "e": ("cut", nan, 2, 142, 20.0, 0.0),
            "f": ("cut", nan, 2, 142, 20.0, 0.0),
            "g": ("cut", nan, 2, 142, 20.0, 0.0),  # cut before he could withdraw
            "h": ("cut", nan, 2, 144, 20.0, 0.0),
            "i": ("cut", nan, 2, 144, 20.0, 0.0),
            "j": ("withdrawn", nan, 1, 75, 0.0, 0.0),
            "k": ("cut", nan, 2, 148, 20.0, 0.0),
        },
        2420.0,  # 2250 + 6 missed cuts x 20 + 50
    ),
    "no_cut": (
        None,  # every entrant who completes four rounds finishes
        {
            "a": ("finished", 1, 4, 277, 1000.0, 500.0),
            "b": ("finished", 2, 4, 278, 500.0, 250.0),
            "c": ("finished", 2, 4, 278, 500.0, 250.0),
            "d": ("finished", 4, 4, 282, 200.0, 100.0),
            "e": ("finished", 4, 4, 282, 200.0, 100.0),
            "i": ("finished", 6, 4, 284, 100.0, 50.0),
            "h": ("finished", 7, 4, 287, 80.0, 40.0),
            "f": ("finished", 8, 4, 288, 0.0, 0.0),  # past the documented schedule
            "k": ("finished", 9, 4, 298, 0.0, 0.0),
            "g": ("withdrawn", nan, 3, 211, 0.0, 0.0),
            "j": ("withdrawn", nan, 1, 75, 0.0, 0.0),
        },
        2630.0,  # 2580 position money + 50
    ),
}


def exact_scores() -> pd.DataFrame:
    rows = [
        {"player_id": player, "round": r, "strokes": strokes}
        for player, rounds in EXACT_ROUNDS.items()
        for r, strokes in enumerate(rounds, start=1)
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("case", list(CUT_CASES))
def test_exact_round_scores_determine_cut_ties_and_payouts(case):
    cut, expected, documented = CUT_CASES[case]
    event = spec("exact_cut", "exact", date=D1, cut=cut)
    out = finish_event(exact_scores(), event)

    assert KERNEL_COLUMNS <= set(out.columns)
    assert sorted(out["player_id"]) == sorted(EXACT_ROUNDS), "one row per entrant"
    rows = out.set_index("player_id")
    for player, (status, position, played, strokes, official, points) in expected.items():
        row = rows.loc[player]
        assert row["status"] == status, player
        assert same(row["position"], float(position)), (player, row["position"])
        assert row["rounds_played"] == played, player
        assert row["strokes"] == strokes, player
        assert row["official_usd"] == pytest.approx(official), player
        assert row["points"] == pytest.approx(points), player
        # Missed-cut money is ineligible under these rules; every other paid dollar is eligible.
        eligible = 0.0 if status == "cut" else official
        assert row["eligible_usd"] == pytest.approx(eligible), player
        # The bonus is paid beside the purse money and never scores.
        assert row["bonus_usd"] == pytest.approx(50.0 if player == "d" else 0.0), player
        if cut is not None:
            assert same(row["cut_strokes"], float(CUT_STROKES[player])), player
    assert out["available"].all()

    paid = out["official_usd"].sum() + out["bonus_usd"].sum()
    assert round(paid * 100) == round(documented * 100)
    assert paid > EVENTS["exact_cut"]["advertised_purse_usd"], "paid as documented, not the purse"


# --- No-cut, team and withdrawal rules through the simulator ---------------------------------

# Zero noise: a round's strokes are skill + course effect. The no-cut event plays at course +1.
NC_SKILLS = {
    0: {"n1": 68, "n2": 69, "n3": 69, "n4": 71, "n5": 74, "n6": 76},
    1: {"n1": 68, "n2": 69, "n3": 69, "n4": 71, "n5": 74, "n6": 66},  # n6's path is good in draw 1
}
# Per draw and player: position, strokes, official_usd (schedule 500, 300, 200, 100).
NC_EXPECTED = {
    0: {
        "n1": (1, 276, 500.0),
        "n2": (2, 280, 250.0),
        "n3": (2, 280, 250.0),
        "n4": (4, 288, 100.0),
        "n5": (5, 300, 0.0),  # finished past the schedule: retained, unpaid
        "n6": (6, 308, 0.0),
    },
    1: {
        "n6": (1, 268, 500.0),
        "n1": (2, 276, 300.0),
        "n2": (3, 280, 150.0),
        "n3": (3, 280, 150.0),
        "n4": (5, 288, 0.0),
        "n5": (6, 300, 0.0),
    },
}
TEAMS = {"A": ("t1", "t2"), "B": ("t3", "t4"), "C": ("t5", "t6"), "D": ("t7", "t8")}
TEAM_SKILLS = {0: {"A": 67, "B": 68, "C": 68, "D": 70}, 1: {"A": 67, "B": 68, "C": 68, "D": 66}}
# Per draw and team: position and each partner's official_usd (per partner 400, 250, 150, 80).
TEAM_EXPECTED = {
    0: {"A": (1, 400.0), "B": (2, 200.0), "C": (2, 200.0), "D": (4, 80.0)},
    1: {"D": (1, 400.0), "A": (2, 250.0), "B": (3, 115.0), "C": (3, 115.0)},
}
WD_PLAYERS = ("n1", "n2", "n3")


def fixed_season() -> tuple[pd.DataFrame, pd.DataFrame, list[EventSpec]]:
    specs = [
        spec("no_cut_signature", "nc", date=D1, course_effect=1.0),
        spec("team_classic", "team", date=D2),
        spec("withdrawn_open", "wd", date=D3, withdrawal_rate=1.0),
    ]
    starts, paths = [], []
    for draw in (0, 1):
        for player, skill in NC_SKILLS[draw].items():
            starts.append(start(draw, W1, "nc", player))
            paths.append(path(draw, player, D1, skill))
        for team, partners in TEAMS.items():
            for player in partners:
                starts.append(start(draw, W2, "team", player, team))
                paths.append(path(draw, player, D2, TEAM_SKILLS[draw][team]))
        for player in WD_PLAYERS:
            starts.append(start(draw, W3, "wd", player))
            paths.append(path(draw, player, D3, 70))
    return pd.DataFrame(starts), pd.DataFrame(paths), specs


def test_no_cut_and_team_events_follow_documented_rules():
    fields, paths, specs = fixed_season()
    draws = simulate_season(fields, paths, specs, seed=3)
    results = draws.results
    assert RESULT_COLUMNS <= set(results.columns)
    assert len(results) == len(fields)
    assert (results["rule_version"] == VERSION).all()

    nc = results[results["event_id"] == "nc"]
    # No cut: every entrant stays, plays four rounds and finishes, paid or not.
    assert (nc["status"] == "finished").all()
    assert (nc["rounds_played"] == 4).all()
    assert (nc["format_version"] == EVENTS["no_cut_signature"]["format_version"]).all()
    for draw, expected in NC_EXPECTED.items():
        rows = nc[nc["draw_id"] == draw].set_index("player_id")
        assert sorted(rows.index) == sorted(expected), "no-cut entrants retained"
        for player, (position, strokes, official) in expected.items():
            assert rows.loc[player, "position"] == position, (draw, player)
            assert rows.loc[player, "strokes"] == strokes, (draw, player)
            assert rows.loc[player, "official_usd"] == pytest.approx(official), (draw, player)
            assert rows.loc[player, "points"] == pytest.approx(official * WEIGHTS["signature"])
        assert rows["official_usd"].sum() == pytest.approx(1100.0)  # above the 1000 purse

    team = results[results["event_id"] == "team"]
    for draw, expected in TEAM_EXPECTED.items():
        rows = team[team["draw_id"] == draw]
        assert len(rows) == 8 and rows["player_id"].is_unique, "one row per partner"
        for team_id, (position, official) in expected.items():
            partners = rows[rows["team_id"] == team_id]
            assert sorted(partners["player_id"]) == sorted(TEAMS[team_id]), (draw, team_id)
            assert (partners["status"] == "finished").all()
            assert (partners["position"] == position).all(), (draw, team_id)
            assert partners["strokes"].nunique() == 1, "partners post one team score"
            # Each partner receives the per-partner amount once: never halved, never doubled.
            assert partners["official_usd"].tolist() == pytest.approx([official, official])
            assert partners["points"].tolist() == pytest.approx([official * WEIGHTS["regular"]] * 2)
        # Four teams fill four per-partner places: 2 x (400 + 250 + 150 + 80).
        assert rows["official_usd"].sum() == pytest.approx(1760.0)

    # Withdrawal rate 1: every entrant is kept, withdrawn, unranked and paid nothing.
    wd = results[results["event_id"] == "wd"]
    assert len(wd) == 2 * len(WD_PLAYERS)
    assert (wd["status"] == "withdrawn").all()
    assert wd["position"].isna().all()
    assert (wd["official_usd"] == 0).all() and (wd["points"] == 0).all()
    assert wd["available"].all(), "a withdrawal's zero is known, not missing"


# --- The season: sampled joint fields and persistent skill paths ------------------------------

# event_id -> fixture event, week, date and the explicit noise and withdrawal inputs
NOISE = {"course_sd": 0.5, "event_sd": 1.0, "round_sd": 2.5}
SEASON = {
    "cut": ("season_cut", W1, D1, {**NOISE, "course_effect": 0.5, "withdrawal_rate": 0.1}),
    "opp": ("season_opposite", W1, D1, {**NOISE, "course_effect": 0.0, "withdrawal_rate": 0.0}),
    "sig": ("season_signature", W2, D2, {**NOISE, "course_effect": -0.5, "withdrawal_rate": 0.0}),
    "mp": ("season_match_play", W3, D3, {**NOISE, "course_effect": 0.0, "withdrawal_rate": 0.0}),
}
PLAYERS = tuple(f"p{k:02d}" for k in range(1, 13))
# Never in the sampled fields: a00 is the entrant added in one draw, r1 and r2 are two roster
# alternatives' candidates whose paths a request may carry.
OTHERS = ("a00", "r1", "r2")
CAPACITIES = pd.DataFrame({"event_id": ["cut"], "capacity": [9]})


def season_specs() -> list[EventSpec]:
    return [
        spec(name, event_id, date=date, **inputs)
        for event_id, (name, _, date, inputs) in SEASON.items()
    ]


def season_probabilities() -> pd.DataFrame:
    rows = []
    for k, player in enumerate(PLAYERS, start=1):
        week_one = {"cut": 0.7, "opp": 0.2, NO_START: 0.1}
        week_two = {"sig": 0.9, NO_START: 0.1} if player == "p03" else {"sig": 0.8, NO_START: 0.2}
        weeks = [(W1, week_one), (W2, week_two)]
        if k <= 8:
            weeks.append((W3, {"mp": 0.6, NO_START: 0.4}))
        for week, options in weeks:
            rows += [
                {"player_id": player, "week": week, "event_id": event, "probability": p}
                for event, p in options.items()
            ]
    return pd.DataFrame(rows)


def season_inputs(draws: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Joint fields from `sample_fields` and skill paths from `draw_skill_paths`."""
    fields = sample_fields(season_probabilities(), CAPACITIES, seed=4, draws=draws)
    players = PLAYERS + OTHERS
    skills = pd.DataFrame(
        {
            "player_id": players,
            "date": pd.Timestamp("2026-12-01"),
            "mean": np.linspace(67.0, 72.5, len(players)),
            "sd": 0.5,
        }
    )
    fit = SkillFit(
        fit_before="2026-12-02",
        skills=skills,
        course_effects=pd.DataFrame(columns=["effect", "sd", "rounds"]),
        hyperparameters={
            "population_mean": 71.0,
            "population_sd": 2.0,
            "drift_sd": 0.5,
            "round_sd": 2.5,
        },
        diagnostics={"status": "ok"},
    )
    calendar = pd.DataFrame(
        [(player, date) for player in players for date in (D1, D2, D3)],
        columns=["player_id", "date"],
    )
    return fields, draw_skill_paths(fit, calendar, seed=8, draws=draws)


def test_shared_player_draws_are_identical_across_rosters():
    fields, paths = season_inputs(30)
    specs = season_specs()

    # Roster alternative A's request carries its candidate r1's path, B's carries r2's, with
    # every input reordered. Neither candidate starts, so no scenario may move.
    run_a = simulate_season(fields, paths[paths["player_id"] != "r2"], specs, seed=2027)
    run_b = simulate_season(
        fields.sample(frac=1.0, random_state=1),
        paths[paths["player_id"] != "r1"].sample(frac=1.0, random_state=2),
        list(reversed(specs)),
        seed=2027,
    )
    a, b = by_key(run_a.results), by_key(run_b.results)
    pd.testing.assert_frame_equal(a, b[a.columns])

    def roster_points(results: pd.DataFrame, roster) -> pd.Series:
        held = results[results["player_id"].isin(roster)]
        return held.groupby(["draw_id", "player_id"])["points"].sum()

    shared = ("p01", "p05")
    pd.testing.assert_series_equal(
        roster_points(a, shared + ("p02",)).xs("p01", level="player_id"),
        roster_points(b, shared + ("p03",)).xs("p01", level="player_id"),
    )

    # An entrant added to one draw's opposite field: everyone else keeps his strokes there, and
    # every other scenario stays exactly as it was.
    opp = a[a["event_id"] == "opp"].groupby("draw_id").size()
    draw = int(opp[opp >= 2].index[0])
    extra = pd.DataFrame([start(draw, W1, "opp", "a00")])
    run_c = simulate_season(pd.concat([fields, extra], ignore_index=True), paths, specs, seed=2027)
    c = by_key(run_c.results)
    added = c["player_id"] == "a00"
    assert added.sum() == 1 and c.loc[added, "status"].item() == "finished"
    c = c[~added].reset_index(drop=True)
    pd.testing.assert_frame_equal(a[KEY], c[KEY])
    touched = (a["draw_id"] == draw) & (a["event_id"] == "opp")
    pd.testing.assert_frame_equal(a[~touched], c.loc[~touched, a.columns])
    underlying = ["skill", "rounds_played", "strokes", "status"]
    pd.testing.assert_frame_equal(a.loc[touched, underlying], c.loc[touched, underlying])


def check_event(rows: pd.DataFrame, name: str) -> float:
    """Re-derive one supported individual event of one draw from its own strokes and the
    documented rules; returns the documented paid total it must reconcile to."""
    data = EVENTS[name]
    rounds, cut = data["rounds"], data["cut"]
    r = rows.set_index("player_id")
    assert r.index.is_unique
    played = r["rounds_played"]
    status = pd.Series("withdrawn", index=r.index, dtype=object)
    if cut:
        done = r["cut_strokes"].notna()
        assert (played[done] >= cut["after_round"]).all()
        assert (played[~done] < cut["after_round"]).all()
        ordered = np.sort(r.loc[done, "cut_strokes"].to_numpy(dtype=float))
        line = ordered[min(cut["top"], len(ordered)) - 1] if len(ordered) else -np.inf
        made = done & (r["cut_strokes"] <= line)
        status[done & ~made] = "cut"
        status[made & (played == rounds)] = "finished"
        missed = status == "cut"
        assert (played[missed] == cut["after_round"]).all(), "a cut entrant plays on"
        assert (r.loc[missed, "strokes"] == r.loc[missed, "cut_strokes"]).all()
    else:
        status[played == rounds] = "finished"
    assert r["status"].tolist() == status.tolist(), "status is not the documented cut rule's"

    finished = status == "finished"
    strokes = r.loc[finished, "strokes"]
    position = strokes.map(lambda s: 1 + int((strokes < s).sum()))
    assert r["position"].isna().equals(~finished)
    assert (r.loc[finished, "position"] == position).all(), "positions are not tied-best"

    table = schedule(name)
    places = table[table["kind"] == "position"]
    pay = dict(zip(places["position"].astype(int), places["amount_usd"], strict=True))
    mc = float(table.loc[table["kind"] == "missed_cut", "amount_usd"].sum())
    official = pd.Series(0.0, index=r.index)
    for p, block in position.groupby(position):
        pooled = sum(pay.get(k, 0.0) for k in range(int(p), int(p) + len(block)))
        official[block.index] = pooled / len(block)
    official[status == "cut"] = mc
    eligible = official.copy()
    if data["missed_cut"] == "ineligible":
        eligible[status == "cut"] = 0.0
    bonus = pd.Series(0.0, index=r.index)
    for row in table[table["kind"] == "bonus"].itertuples(index=False):
        if row.player_id in bonus.index:
            bonus[row.player_id] = row.amount_usd
    weight = WEIGHTS[data["event_class"]]
    np.testing.assert_allclose(r["official_usd"], official)
    np.testing.assert_allclose(r["eligible_usd"], eligible)
    np.testing.assert_allclose(r["points"], eligible * weight)
    np.testing.assert_allclose(r["bonus_usd"], bonus)

    paid_places = sum(pay.get(k, 0.0) for k in range(1, int(finished.sum()) + 1))
    documented = paid_places + mc * int((status == "cut").sum()) + bonus.sum()
    paid = r["official_usd"].sum() + r["bonus_usd"].sum()
    assert round(paid * 100) == round(documented * 100), "paid total off the schedule"
    return documented


def test_seed_and_payoff_constraints_hold_for_whole_season():
    fields, paths = season_inputs(60)
    specs = season_specs()
    first = simulate_season(fields, paths, specs, seed=17)
    again = simulate_season(fields, paths, specs, seed=17)
    other = simulate_season(fields, paths, specs, seed=18)

    assert isinstance(first, EventDraws)
    assert first.seed == 17 and first.mode == "preseason"
    pd.testing.assert_frame_equal(first.results, again.results)
    pd.testing.assert_frame_equal(first.coverage, again.coverage)
    moved = (
        by_key(first.results)
        .merge(by_key(other.results), on=KEY)
        .dropna(subset=["strokes_x", "strokes_y"])
    )
    assert (moved["strokes_x"] != moved["strokes_y"]).any(), "the seed changes nothing"

    results = first.results
    assert RESULT_COLUMNS <= set(results.columns)
    # The draws keep the sampled fields: every start once, nothing added or dropped, and no
    # player in two events of one week.
    assert keys(results) == keys(fields) and len(results) == len(fields)
    assert not results.duplicated(["draw_id", "week", "player_id"]).any()

    # One shared trajectory: each start plays at its player's path value on the event's date.
    dates = {event_id: date for event_id, (_, _, date, _) in SEASON.items()}
    supported = results[results["event_id"] != "mp"]
    played_at = supported.assign(date=supported["event_id"].map(dates)).merge(
        paths[["draw_id", "player_id", "date", "skill"]],
        on=["draw_id", "player_id", "date"],
        how="left",
        suffixes=("", "_path"),
        validate="m:1",
    )
    np.testing.assert_allclose(played_at["skill"], played_at["skill_path"])

    coverage = first.coverage
    assert COVERAGE_COLUMNS <= set(coverage.columns)
    assert sorted(coverage["event_id"]) == sorted(SEASON)
    disposition = dict(zip(coverage["event_id"], coverage["disposition"], strict=True))
    assert disposition == {
        "cut": "simulated",
        "opp": "simulated",
        "sig": "simulated",
        "mp": "unsupported_format",
    }

    assert supported["available"].all()
    finished = supported[supported["status"] == "finished"]
    assert (finished["strokes"] % 1 == 0).all(), "a round's strokes are whole"
    assert (supported["strokes"].dropna() % 1 == 0).all()

    documented = {}
    for (draw, event_id), rows in supported.groupby(["draw_id", "event_id"]):
        documented[(draw, event_id)] = check_event(rows, SEASON[event_id][0])

    # The rules were exercised, not skipped: ties, cuts and withdrawals happen, only where
    # configured, and the signature event pays past its advertised purse as documented.
    ties = finished.duplicated(["draw_id", "event_id", "position"], keep=False)
    assert ties.any(), "integer strokes never tied"
    status_by_event = supported.groupby("event_id")["status"].agg(set)
    assert {"finished", "cut", "withdrawn"} <= status_by_event["cut"]
    assert status_by_event["opp"] == {"finished"} and status_by_event["sig"] == {"finished"}
    purse = EVENTS["season_signature"]["advertised_purse_usd"]
    assert any(total > purse for (_, e), total in documented.items() if e == "sig")
    bonus = supported[supported["bonus_usd"] > 0]
    assert set(bonus["player_id"]) == {"p03"} and set(bonus["event_id"]) == {"sig"}


# --- Noise layers, unsupported formats and explicit inputs ------------------------------------


def test_noise_layers_combine_course_form_and_round_noise():
    draws = 2000
    skills = {"s1": 70.0, "s2": 70.0, "s3": 64.0}
    fields = pd.DataFrame(
        [start(d, W1, "noise", player) for d in range(draws) for player in skills]
    )
    paths = pd.DataFrame(
        [path(d, player, D1, skill) for d in range(draws) for player, skill in skills.items()]
    )
    event = spec(
        "season_opposite",
        "noise",
        date=D1,
        course_effect=1.5,
        course_sd=1.0,
        event_sd=1.5,
        round_sd=2.0,
    )
    results = simulate_season(fields, paths, [event], seed=99).results
    strokes = results.pivot(index="draw_id", columns="player_id", values="strokes")
    assert strokes.notna().all().all() and (strokes % 1 == 0).all().all()

    # Mean round: skill + course effect.
    for player, skill in skills.items():
        assert strokes[player].mean() / 4 == pytest.approx(skill + 1.5, abs=0.2), player
    # Four-round total: the course shock and the form shock count once per event (x 4 rounds),
    # round noise once per round, plus rounding to whole strokes.
    total_sd = math.sqrt(16 * 1.0**2 + 16 * 1.5**2 + 4 * 2.0**2 + 4 / 12)
    for player in ("s1", "s2"):
        assert strokes[player].std() == pytest.approx(total_sd, abs=0.5), player
    # Two equal players in one draw share the course shock, so it cancels from their gap.
    gap_sd = math.sqrt(2 * (16 * 1.5**2 + 4 * 2.0**2 + 4 / 12))
    assert (strokes["s1"] - strokes["s2"]).std() == pytest.approx(gap_sd, abs=0.6)


def test_unsupported_format_carries_a_coverage_disposition():
    players = ("n1", "n2", "n3", "n4")
    starts, paths = [], []
    for draw in range(3):
        for k, player in enumerate(players):
            starts += [start(draw, W1, "opp", player), start(draw, W2, "mp", player)]
            paths += [path(draw, player, D1, 68 + k), path(draw, player, D2, 68 + k)]
    specs = [
        spec("season_opposite", "opp", date=D1),
        spec("season_match_play", "mp", date=D2),
    ]
    draws = simulate_season(pd.DataFrame(starts), pd.DataFrame(paths), specs, seed=5)

    coverage = draws.coverage.set_index("event_id")
    assert coverage.loc["opp", "disposition"] == "simulated"
    assert coverage.loc["mp", "disposition"] == "unsupported_format"
    assert coverage.loc["mp", "format"] == "match_play"
    assert "match_play" in coverage.loc["mp", "reason"]

    results = draws.results
    mp = results[results["event_id"] == "mp"]
    assert len(mp) == 3 * len(players), "match-play entrants silently dropped"
    assert not mp["available"].any()
    for column in ("position", "strokes", "official_usd", "points"):
        assert mp[column].isna().all(), f"a fabricated {column} for match play"
    assert mp["reason"].str.contains("match_play").all()
    opp = results[results["event_id"] == "opp"]
    assert opp["available"].all() and (opp["status"] == "finished").all()
    assert (opp.groupby("draw_id")["official_usd"].sum() == 400.0).all()


def test_inputs_are_explicit_and_actual_fields_are_labelled():
    fields, paths, specs = fixed_season()
    preseason = simulate_season(fields, paths, specs, seed=3)
    actual = simulate_season(fields, paths, specs, seed=3, mode="actual_field")
    assert preseason.mode == "preseason" and actual.mode == "actual_field"
    columns = sorted(RESULT_COLUMNS)
    pd.testing.assert_frame_equal(
        by_key(preseason.results)[columns], by_key(actual.results)[columns]
    )
    with pytest.raises(ValueError):
        simulate_season(fields, paths, specs, seed=3, mode="realized")

    # A start at an event without a spec: no rules to invent.
    ghost = pd.concat([fields, pd.DataFrame([start(0, W2, "ghost", "n1")])], ignore_index=True)
    with pytest.raises(ValueError):
        simulate_season(ghost, paths, specs, seed=3)
    # A start without a skill-path value at the event's date in its draw.
    missing = (paths["draw_id"] == 1) & (paths["player_id"] == "n4") & (paths["date"] == D1)
    with pytest.raises(ValueError):
        simulate_season(fields, paths[~missing], specs, seed=3)
    # A player in two events of one week in one draw.
    twin = spec("withdrawn_open", "nc2", date=D1)
    double = pd.concat([fields, pd.DataFrame([start(0, W1, "nc2", "n1")])], ignore_index=True)
    with pytest.raises(ValueError):
        simulate_season(double, paths, [*specs, twin], seed=3)


@pytest.mark.parametrize("model", ["season", "pl"])
def test_shared_event_draw_schema_and_registration(model, tmp_path):
    events = [
        (W1, spec("season_cut", "cut", date=D1, cut={"after_round": 2, "top": 3})),
        (W2, spec("season_opposite", "wd", date=D2, withdrawal_rate=1.0)),
        (W3, spec("season_match_play", "mp", date=D3)),
    ]
    skills = {"a": 75, "b": 71, "c": 68, "d": 73, "e": 68}
    fields = pd.DataFrame(
        [
            start(d, week, event.event_id, p)
            for d in (2, 0)
            for week, event in events
            for p in skills
        ]
    )
    seed = 37
    if model == "season":
        paths = pd.DataFrame(
            [
                path(d, p, event.date, skill)
                for d in (2, 0)
                for _, event in events
                for p, skill in skills.items()
            ]
        )
        mode = "actual_field"
        draws = simulate_season(fields, paths, [e for _, e in events], seed=seed, mode=mode)
    else:
        strengths = pd.DataFrame({"player_id": list(skills), "strength": [1.0] * len(skills)})
        setups = {
            e.event_id: pl_forecast.EventSetup(
                rules=e.rules,
                paid_schedule=e.paid_schedule,
                cut=3 if e.event_id == "cut" else None,
                p_withdraw=e.withdrawal_rate,
                mechanism_version=f"{e.event_id}-mechanisms-v1",
            )
            for _, e in events
        }
        mode = "preseason"
        draws = pl_forecast.simulate_pl(fields, strengths, setups, seed=seed)

    # The documented PL projection can be selected from either model, with room for extras.
    columns = [
        *KEY, "week", "status", "order", "position", "official_usd", "eligible_usd", "points",
        "available", "reason", "rule_version", "mechanism_version", "ordering_version",
    ]  # fmt: skip
    missing = set(columns) - set(draws.results.columns)
    assert not missing, f"missing result columns: {sorted(missing)}"
    results = draws.results[columns]
    pd.testing.assert_frame_equal(results[[*KEY, "week"]], fields[[*KEY, "week"]])
    assert results["rule_version"].eq(VERSION).all()

    played = results[results["event_id"] == "cut"]
    for _, rows in played.sort_values("order").groupby("draw_id"):
        assert rows["order"].tolist() == [1, 2, 3, 4, 5]
        assert rows["status"].tolist() == ["finished"] * 3 + ["cut"] * 2
        places = rows["position"].tolist()
        assert places[:3] == ([1, 1, 3] if model == "season" else [1, 2, 3])
        assert pd.isna(places[3:]).all()
    withdrawn = results[results["event_id"] == "wd"]
    assert withdrawn["status"].eq("withdrawn").all()
    assert withdrawn[["order", "position"]].isna().all().all()

    for column in ("mechanism_version", "ordering_version"):
        values = played[column]
        assert values.map(lambda value: isinstance(value, str) and bool(value.strip())).all()
    if model == "season":
        assert played["ordering_version"].ne(pl_forecast.ORDERING_VERSION).all()
        assert results.loc[results["event_id"] == "mp", "order"].isna().all()
    else:
        assert results["ordering_version"].eq(pl_forecast.ORDERING_VERSION).all()
        assert results["mechanism_version"].tolist() == [
            f"{event_id}-mechanisms-v1" for event_id in fields["event_id"]
        ]

    missing = [name for name in ("coverage", "mode", "seed") if not hasattr(draws, name)]
    assert not missing, f"missing draw metadata: {missing}"
    assert (draws.seed, draws.mode) == (seed, mode)
    coverage = draws.coverage.set_index("event_id")
    assert coverage["disposition"].to_dict() == {
        "cut": "simulated",
        "wd": "simulated",
        "mp": "unsupported_format",
    }
    assert coverage.index.is_unique
    assert coverage["format"].to_dict() == {
        "cut": "individual",
        "wd": "individual",
        "mp": "match_play",
    }
    assert "match_play" in coverage.loc["mp", "reason"]

    directory = research.register_draws(draws, tmp_path, model)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    draw_key = ["seed", *KEY]
    assert (manifest["seed"], manifest["mode"], manifest["key"]) == (seed, mode, draw_key)
    saved = pd.read_csv(directory / "draws.csv")
    expected = by_key(results).assign(seed=seed)
    pd.testing.assert_frame_equal(saved[draw_key], expected[draw_key])
    assert set(columns) <= set(saved.columns)
    np.testing.assert_allclose(saved["order"], expected["order"])
    saved_coverage = pd.read_csv(directory / "coverage.csv").set_index("event_id")
    assert saved_coverage["disposition"].to_dict() == coverage["disposition"].to_dict()


def test_research_lists_both_event_draw_simulators():
    assert pl_forecast.simulate_pl in research.SIMULATORS.values()
    assert simulate_season in research.SIMULATORS.values()

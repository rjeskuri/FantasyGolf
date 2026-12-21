"""Mutually exclusive weekly starts and legal fields: `fantasygolf.weekly_choice` (#44).

The contract these tests pin (docs/design.md, "Weekly choice", describes it):

`NO_START` (str): the `event_id` of the no-start outcome in every probability frame.

`fit_choice(history, *, fit_before: str) -> ChoiceModel`

- `history`: one row per player, week and event he could have played that week (his choice
  set): `player_id` (str), `week` (str, `YYYY-MM-DD`, the Monday of the Monday-Sunday week),
  `event_id` (str), `event_class` (`major`, `signature` or `regular`), `status` (the access
  status known at that week's decision: `listed`, `alternate`, `possible` or `excluded`; missing
  when there was none) and `started` (bool). He started at most one event a week; a player-week
  without a start is a no start.
- Only rows whose `week` is strictly before `fit_before` (`YYYY-MM-DD`) are read: a row on or
  after it changes nothing.
- The model is a weekly categorical choice over a player's possible events plus no start,
  partially pooled: a short history is pulled toward the population, and a player without
  history gets the population's choice.

`predict_choices(model, candidates, evidence) -> DataFrame`

- `candidates`: one row per player, week and possible event: `player_id`, `week`, `event_id`,
  `event_class`.
- `evidence`: the access statuses known at the decision (as `access/<cutoff>.csv`): `player_id`,
  `event_id`, `status`. A player and event without a row is unknown access.
- Returns one row per candidate row plus one `NO_START` row per player and week: `player_id`,
  `week` (as given), `event_id`, `probability`. A player-week's probabilities lie in [0, 1] and
  sum to one.
- Only an `excluded` row sets an event's probability to exactly 0, for that player at that event
  only. No row (no tour membership, not on a published field), `possible` or `alternate` never
  does: a major keeps a positive probability.

`sample_fields(probabilities, capacities, *, seed: int, draws: int) -> DataFrame`

- `probabilities`: `predict_choices`' frame. Two optional columns make a row conditional: a row
  with a `route_event` is open to its player only in a draw where he started `route_event` in
  an earlier week and that start earned the route, with probability `p_route` (the simulated
  result). Its `probability` is his choice given the route is open; in a draw where it is not
  open he is never placed there. A route event in the same or a later week is not decided yet
  and never opens the row. A row without a `route_event` is unconditional.
- `capacities`: `event_id`, `capacity` (the most starters). An event without a row is uncapped.
- Returns the starts of every draw: `draw_id` (in 0 to draws - 1), `week`, `event_id`,
  `player_id`. A `(draw_id, week, player_id)` appears at most once (a `NO_START` row, if one is
  written, is that player-week's row). No draw places more than `capacity` players at an event;
  when more choose it than it holds, which of them get the slots varies between draws. Without
  capacities or routes each player-week is one draw from its probabilities, so a row's sampled
  share approaches its probability. The same seed returns the same frame.

`compare_participation(base, learned, performance, outcomes, groups, cohorts, *, season: int)`

Compares three participation variants under one conditional performance forecast:

- `base`: event-base-v1's marginal starts, `player_id`, `week`, `event_id`, `p_start` (events
  independent, so a week may sum above one): the variant `base`.
- `capped`: `base` with each player's `p_start` in one week divided by max(1, their sum), the
  opportunity-capped-v1 rule (docs/design.md, `cap_week`).
- `learned`: `predict_choices`' frame; its event rows' `probability` is the variant's `p_start`
  and its `NO_START` rows are no start.
- `performance`: `player_id`, `event_id`, `points_if_started`, the conditional payout every
  variant shares. `outcomes` and `groups` are `research_evaluation.evaluate`'s frames; `cohorts`
  is `player_id`, `cohort` (first-time and returning cardholders, established players,
  major-heavy entrants).

It returns a report with:

- `forecasts`: one row per `method` (`base`, `capped`, `learned`), `player_id` and `event_id`
  (no `NO_START` row): `p_start`, `points_if_started` (the performance frame's), `expected_points`
  = p_start x points_if_started, and `comparison_key`. Every row of a report has the same key,
  which covers what the variants must share: the season, events, entry-form groups and the
  conditional performance, never the participation frames.
- `count_calibration`: one row per `method` and `cohort`: `players`, `expected_starts` (the sum
  of the members' `p_start`) and `realized_starts` (their `outcomes` rows of the season with
  `entered`).
- `evaluation`: `research_evaluation.evaluate`'s report of each method's season rows (a player's
  `expected_points` summed over events): its `decisions`, `common_set` and paired `pairs`.

The history is the synthetic choice fixture `tests/fixtures/weekly_choice/history.csv`: twelve
weeks of 2024, a regular event each week and a major in weeks four and nine; `h01` starts 11 of
12 weeks, `h02` one, `h03` to `h06` six each, and `h07` has a single week, a start. Every other
frame is built here; expected values follow from the rules above.
"""

# noqa: I001 until fantasygolf.weekly_choice exists, ruff files it under third-party imports.
from __future__ import annotations  # noqa: I001

import functools
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fantasygolf.weekly_choice import (
    NO_START,
    compare_participation,
    fit_choice,
    predict_choices,
    sample_fields,
)
from test_research_cli import (
    DRAFT_CLASS_MEAN,
    DRAFT_EXCLUDED,
    DRAFT_MATCHING,
    DRAFT_PUBLISHED,
    DRAFT_UNKNOWN,
    EVENT_FORECASTS,
    NAME,
    RUN_ID,
    WEEKLY_CHOICES,
    build_draft_run,
    pid,
    predict,
)

FIXTURE = Path(__file__).parent / "fixtures" / "weekly_choice" / "history.csv"
FIT_BEFORE = "2025-01-06"  # a Monday: the week starting on it is already after the cutoff
FIELDS = ["draw_id", "week", "event_id", "player_id"]
CHOICE = ["player_id", "week", "event_id", "probability"]
NO_CAPACITY = pd.DataFrame(columns=["event_id", "capacity"])
VARIANTS = ("base", "capped", "learned")


# ---------------------------------------------------------------- builders


def load_history() -> pd.DataFrame:
    text = {c: str for c in ("player_id", "week", "event_id", "event_class", "status")}
    return pd.read_csv(FIXTURE, dtype=text)


@functools.cache
def fitted():
    return fit_choice(load_history(), fit_before=FIT_BEFORE)


def candidates(players, weeks: dict) -> pd.DataFrame:
    """Every player in `players` may play every event of `weeks` (week -> [(event, class)])."""
    rows = [
        {"player_id": player, "week": week, "event_id": event, "event_class": kind}
        for player in players
        for week, events in weeks.items()
        for event, kind in events
    ]
    return pd.DataFrame(rows)


def evidence(*rows) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=["player_id", "event_id", "status"])


def prob(frame: pd.DataFrame, player: str, event: str) -> float:
    hit = frame.loc[frame["player_id"].eq(player) & frame["event_id"].eq(event), "probability"]
    assert len(hit) == 1, f"{len(hit)} rows for {player} at {event}"
    return float(hit.iloc[0])


def no_start(frame: pd.DataFrame, player: str, week: str) -> float:
    hit = frame.loc[
        frame["player_id"].eq(player) & frame["week"].eq(week) & frame["event_id"].eq(NO_START),
        "probability",
    ]
    assert len(hit) == 1, f"{len(hit)} no-start rows for {player} in {week}"
    return float(hit.iloc[0])


def assert_vectors(probs: pd.DataFrame, cands: pd.DataFrame) -> None:
    """One row per candidate plus one no-start row per player-week, each vector summing to 1."""
    keys = list(zip(probs["player_id"], probs["week"], probs["event_id"], strict=True))
    weeks = set(zip(cands["player_id"], cands["week"], strict=True))
    expected = set(zip(cands["player_id"], cands["week"], cands["event_id"], strict=True))
    expected |= {(player, week, NO_START) for player, week in weeks}
    assert len(keys) == len(set(keys)), "a player, week and event appear twice"
    assert set(keys) == expected
    assert probs["probability"].between(0.0, 1.0).all()
    totals = probs.groupby(["player_id", "week"])["probability"].sum()
    assert len(totals) == len(weeks)
    assert totals.to_numpy() == pytest.approx(np.ones(len(totals)), abs=1e-9)


def assert_one_row_per_player_week(fields: pd.DataFrame) -> None:
    twice = fields.duplicated(["draw_id", "week", "player_id"], keep=False)
    assert not twice.any(), f"a player in two events in one week:\n{fields.loc[twice].head()}"


def starts(fields: pd.DataFrame) -> pd.DataFrame:
    return fields.loc[fields["event_id"].ne(NO_START)]


def canon(frame: pd.DataFrame, columns) -> pd.DataFrame:
    return frame[columns].sort_values(columns, kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- choices and draws

WEEKS = {
    "2025-01-06": [("A1", "regular"), ("A2", "regular")],  # two events compete
    "2025-01-13": [("B1", "regular")],
    "2025-01-20": [("C1", "major"), ("C2", "regular")],  # a major and its opposite field
}


def test_weekly_choice_includes_no_start_and_one_event():
    cands = candidates(("h01", "h02", "h07", "n01"), WEEKS)
    probs = predict_choices(fitted(), cands, evidence(("h01", "C1", "listed")))
    assert set(CHOICE) <= set(probs.columns)
    assert_vectors(probs, cands)

    draws = 1000
    fields = sample_fields(probs, NO_CAPACITY, seed=11, draws=draws)
    assert set(FIELDS) <= set(fields.columns)
    assert set(fields["draw_id"]) <= set(range(draws))
    assert_one_row_per_player_week(fields)
    played = starts(fields)
    options = set(zip(cands["player_id"], cands["week"], cands["event_id"], strict=True))
    assert set(zip(played["player_id"], played["week"], played["event_id"], strict=True)) <= options

    # No capacity and no route: each player-week is one draw from its own vector.
    share = played.groupby(["player_id", "week", "event_id"]).size() / draws
    for row in probs.loc[probs["event_id"].ne(NO_START)].itertuples():
        sampled = share.get((row.player_id, row.week, row.event_id), 0.0)
        assert sampled == pytest.approx(row.probability, abs=0.07), (row.player_id, row.event_id)

    again = sample_fields(probs, NO_CAPACITY, seed=11, draws=draws)
    pd.testing.assert_frame_equal(again, fields)
    other = sample_fields(probs, NO_CAPACITY, seed=12, draws=draws)
    assert not canon(other, FIELDS).equals(canon(fields, FIELDS)), "the seed changes nothing"


MAJOR_WEEKS = {
    "2025-04-07": [("MAS", "major"), ("OPP", "regular")],
    "2025-04-14": [("RBC", "regular")],
}
UNKNOWN_ACCESS = {  # n01 has no history: none of these is a documented exclusion at MAS
    "no evidence: no tour membership, not on a published field": (),
    "a possible route": (("n01", "MAS", "possible"),),
    "an alternate: an unconfirmed commitment": (("n01", "MAS", "alternate"),),
    "excluded at another event": (("n01", "OPP", "excluded"),),
}


def test_documented_exclusion_differs_from_unknown_access():
    cands = candidates(("n01", "h03"), MAJOR_WEEKS)
    excluded = predict_choices(fitted(), cands, evidence(("n01", "MAS", "excluded")))
    assert_vectors(excluded, cands)
    assert prob(excluded, "n01", "MAS") == 0.0
    # The exclusion is that player's at that event only.
    assert prob(excluded, "n01", "OPP") > 0.0
    assert prob(excluded, "n01", "RBC") > 0.0
    assert prob(excluded, "h03", "MAS") > 0.0
    fields = sample_fields(excluded, NO_CAPACITY, seed=3, draws=300)
    assert not (fields["player_id"].eq("n01") & fields["event_id"].eq("MAS")).any()

    for label, rows in UNKNOWN_ACCESS.items():
        probs = predict_choices(fitted(), cands, evidence(*rows))
        assert_vectors(probs, cands)
        assert prob(probs, "n01", "MAS") > 0.0, label
        assert prob(probs, "h03", "MAS") > 0.0, label
    other_event = evidence(*UNKNOWN_ACCESS["excluded at another event"])
    assert prob(predict_choices(fitted(), cands, other_event), "n01", "OPP") == 0.0


def test_registered_participation_preserves_weekly_probability_mass(tmp_path):
    spec = build_draft_run(tmp_path / "draft")
    out = tmp_path / "out"
    assert predict(spec, out) == 0, "the weekly-choice method must be available to registered runs"

    run_dir = out / RUN_ID
    probs = pd.read_csv(run_dir / WEEKLY_CHOICES)
    simultaneous, following = "2027-01-18", "2027-01-25"  # Monday of each event week
    cands = candidates(
        NAME,
        {
            simultaneous: [(DRAFT_PUBLISHED, "regular"), (DRAFT_MATCHING, "regular")],
            following: [(DRAFT_CLASS_MEAN, "regular")],
        },
    )
    assert_vectors(probs, cands)
    assert prob(probs, DRAFT_EXCLUDED, DRAFT_PUBLISHED) == 0
    assert prob(probs, DRAFT_EXCLUDED, DRAFT_MATCHING) > 0
    assert 0 < no_start(probs, DRAFT_EXCLUDED, simultaneous) < 1
    assert prob(probs, DRAFT_EXCLUDED, DRAFT_CLASS_MEAN) == 0
    assert no_start(probs, DRAFT_EXCLUDED, following) == 1
    assert prob(probs, DRAFT_UNKNOWN, DRAFT_PUBLISHED) > 0
    assert prob(probs, DRAFT_UNKNOWN, DRAFT_MATCHING) > 0
    assert 0 < no_start(probs, DRAFT_UNKNOWN, simultaneous) < 1

    # Both players have unknown access in the following week. The first started every fixture
    # event, whereas the second started only the 2026 Synthetic Open.
    assert prob(probs, pid(3, 3), DRAFT_CLASS_MEAN) > prob(probs, pid(1, 2), DRAFT_CLASS_MEAN)

    events = pd.read_csv(run_dir / EVENT_FORECASTS).set_index(["player_id", "event_id"])
    starts = probs.loc[probs["event_id"].ne(NO_START)].set_index(["player_id", "event_id"])
    pd.testing.assert_series_equal(
        events["p_start"].sort_index(),
        starts["probability"].sort_index(),
        check_names=False,
        check_exact=False,
    )


W1, W2, W3, W4 = "2025-03-03", "2025-03-10", "2025-03-17", "2025-03-24"
CAPPED_PLAYERS = tuple(f"c{k:02d}" for k in range(1, 9))
OPEN_PLAYERS = tuple(f"o{k:02d}" for k in range(1, 6))
CAPACITIES = pd.DataFrame({"event_id": ["CAP", "MAJ"], "capacity": [3, 100]})


def week_rows(player, week, options: dict, routes: dict | None = None) -> list[dict]:
    """A player-week's vector; `routes` maps an event to its (route_event, p_route)."""
    routes = routes or {}
    return [
        {
            "player_id": player,
            "week": week,
            "event_id": event,
            "probability": p,
            "route_event": routes.get(event, (None, math.nan))[0],
            "p_route": routes.get(event, (None, math.nan))[1],
        }
        for event, p in options.items()
    ]


def joint_probabilities() -> pd.DataFrame:
    rows = []
    for player in CAPPED_PLAYERS:  # eight want a three-player field
        rows += week_rows(player, W1, {"CAP": 0.9, NO_START: 0.1})
    for player in OPEN_PLAYERS:  # an uncapped field the same week
        rows += week_rows(player, W1, {"OPEN": 1.0, NO_START: 0.0})
    rows += week_rows("q01", W2, {"QUAL": 0.5, NO_START: 0.5})
    rows += week_rows("q01", W3, {"MAJ": 0.8, NO_START: 0.2}, {"MAJ": ("QUAL", 0.5)})
    rows += week_rows("q02", W3, {"MAJ": 0.8, NO_START: 0.2}, {"MAJ": ("LATE", 1.0)})
    rows += week_rows("q02", W4, {"LATE": 1.0, NO_START: 0.0})
    rows += week_rows("q03", W3, {"MAJ": 0.8, NO_START: 0.2})  # no route: a control
    return pd.DataFrame(rows)


def test_joint_fields_respect_capacity_and_conditional_qualification():
    draws = 2000
    fields = sample_fields(joint_probabilities(), CAPACITIES, seed=5, draws=draws)
    assert_one_row_per_player_week(fields)
    played = starts(fields)

    def field(event: str) -> pd.DataFrame:
        return played.loc[played["event_id"].eq(event)]

    def per_draw(event: str) -> pd.Series:
        return field(event).groupby("draw_id").size().reindex(range(draws), fill_value=0)

    # Limited slots: never oversubscribed, filled, and not always by the same players.
    assert per_draw("CAP").max() <= 3
    assert (per_draw("CAP") == 3).mean() >= 0.99
    assert set(field("CAP")["player_id"]) == set(CAPPED_PLAYERS)
    assert (per_draw("OPEN") == len(OPEN_PLAYERS)).all(), "an event without a capacity was capped"

    # q01 reaches MAJ (week 3) only through his simulated result at QUAL (week 2).
    def draws_of(player: str, event: str) -> set:
        return set(field(event).loc[lambda f: f["player_id"].eq(player), "draw_id"])

    qualifier, major = draws_of("q01", "QUAL"), draws_of("q01", "MAJ")
    assert major <= qualifier, "q01 played MAJ without starting QUAL earlier that draw"
    assert len(qualifier) / draws == pytest.approx(0.5, abs=0.05)  # the later route changes nothing
    assert len(major) / len(qualifier) == pytest.approx(0.5 * 0.8, abs=0.07)  # p_route x choice
    # A route decided only after MAJ's week never opens it.
    assert draws_of("q02", "MAJ") == set()
    assert len(draws_of("q02", "LATE")) == draws
    assert len(draws_of("q03", "MAJ")) / draws == pytest.approx(0.8, abs=0.05)


def test_fit_choice_pools_short_histories_and_reads_only_weeks_before_fit_before():
    week = "2025-03-03"
    cands = candidates(("h01", "h02", "h07", "n01"), {week: [("P1", "regular")]})
    probs = predict_choices(fitted(), cands, evidence())
    assert_vectors(probs, cands)
    ns = {player: no_start(probs, player, week) for player in ("h01", "h02", "h07", "n01")}
    # h07's one start in one week is pulled toward the population, not believed outright.
    assert ns["h01"] < ns["h07"] < ns["h02"]
    # n01 has no history: the population's choice lies between the extremes.
    assert ns["h01"] < ns["n01"] < ns["h02"]

    def extra(weeks, prefix) -> pd.DataFrame:  # h02 and n01 start every one of `weeks`
        return pd.DataFrame(
            [
                {
                    "player_id": player,
                    "week": day,
                    "event_id": f"{prefix}{k:02d}",
                    "event_class": "regular",
                    "status": np.nan,
                    "started": True,
                }
                for player in ("h02", "n01")
                for k, day in enumerate(weeks)
            ]
        )

    after = [str(d.date()) for d in pd.date_range(FIT_BEFORE, periods=8, freq="7D")]
    before = [str(d.date()) for d in pd.date_range("2024-06-03", periods=8, freq="7D")]
    late = fit_choice(pd.concat([load_history(), extra(after, "L")]), fit_before=FIT_BEFORE)
    pd.testing.assert_frame_equal(
        canon(predict_choices(late, cands, evidence()), CHOICE),
        canon(probs, CHOICE),
        check_exact=False,
        rtol=1e-9,
        atol=1e-12,
    )
    early = fit_choice(pd.concat([load_history(), extra(before, "E")]), fit_before=FIT_BEFORE)
    assert no_start(predict_choices(early, cands, evidence()), "h02", week) < ns["h02"]


# ---------------------------------------------------------------- variant comparison

SEASON = 2025
EVENT_WEEK = {"E1": "2025-04-07", "E2": "2025-04-07", "E3": "2025-04-14"}
PLAYERS = ("pa", "pb", "pc", "pd")
BASE = {"pa": {"E1": 0.8, "E2": 0.8}, "pb": {"E3": 0.9}, "pc": {"E3": 0.5}, "pd": {"E1": 0.6}}
LEARNED = {"pa": {"E1": 0.3, "E2": 0.3}, "pb": {"E3": 0.95}, "pc": {"E3": 0.2}, "pd": {"E1": 0.9}}
PAYOUT = {"pa": 100.0, "pb": 120.0, "pc": 100.0, "pd": 50.0}  # points if started, any event
GROUPS = {1: ("pa", "pb"), 2: ("pc", "pd")}
COHORTS = {
    "pa": "established",
    "pb": "established",
    "pc": "first_time_cardholder",
    "pd": "returning_cardholder",
}


def base_frame(starts: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"player_id": p, "week": w, "event_id": e, "p_start": starts[p].get(e, 0.0)}
            for p in PLAYERS
            for e, w in EVENT_WEEK.items()
        ]
    )


def learned_frame(starts: dict) -> pd.DataFrame:
    rows = []
    for player in PLAYERS:
        for week in sorted(set(EVENT_WEEK.values())):
            mine = {e: starts[player].get(e, 0.0) for e, w in EVENT_WEEK.items() if w == week}
            rows += [
                {"player_id": player, "week": week, "event_id": e, "probability": p}
                for e, p in {**mine, NO_START: 1.0 - sum(mine.values())}.items()
            ]
    return pd.DataFrame(rows)


def performance_frame(payout: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"player_id": p, "event_id": e, "points_if_started": payout[p]}
            for p in PLAYERS
            for e in EVENT_WEEK
        ]
    )


def group_frame(groups: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"season": SEASON, "evidence": "real", "group": g, "player_id": p}
            for g, players in groups.items()
            for p in players
        ]
    )


def outcome(event, player, points, finish, *, entered=True) -> dict:
    return {
        "season": SEASON,
        "event_id": event,
        "player_id": player,
        "entered": entered,
        "made_cut": not math.isnan(finish),
        "finish": finish,
        "points": points,
    }


OUTCOMES = pd.DataFrame(
    [
        outcome("E1", "pa", 50.0, 20.0),
        outcome("E3", "pb", 90.0, 8.0),
        outcome("E3", "pc", 10.0, 40.0),
        outcome("E1", "pc", 0.0, math.nan, entered=False),  # DNS: listed, never started
        outcome("E1", "pd", 70.0, 12.0),
    ]
)


def compare(*, base=BASE, learned=LEARNED, payout=PAYOUT, groups=GROUPS):
    return compare_participation(
        base=base_frame(base),
        learned=learned_frame(learned),
        performance=performance_frame(payout),
        outcomes=OUTCOMES,
        groups=group_frame(groups),
        cohorts=pd.DataFrame({"player_id": list(COHORTS), "cohort": list(COHORTS.values())}),
        season=SEASON,
    )


def forecast_column(report, column: str) -> pd.Series:
    return report.forecasts.set_index(["method", "player_id", "event_id"])[column]


def key_of(report) -> str:
    keys = set(report.forecasts["comparison_key"])
    assert len(keys) == 1, f"the variants of one report have keys {keys}"
    key = keys.pop()
    assert isinstance(key, str) and key
    return key


def picks(report) -> dict:
    decisions = report.evaluation.decisions
    return {
        (row.method, row.group): (row.player_id, row.points)
        for row in decisions.itertuples(index=False)
    }


def test_heldout_comparison_keeps_conditional_payout_fixed():
    first = compare()
    changed_base = {**BASE, "pd": {"E1": 0.2}}
    changed_learned = {**LEARNED, "pa": {"E1": 0.45, "E2": 0.45}, "pb": {"E3": 0.5}}
    second = compare(base=changed_base, learned=changed_learned)

    for report in (first, second):
        assert set(report.forecasts["method"]) == set(VARIANTS)
        points = forecast_column(report, "points_if_started")
        for method in VARIANTS:
            for player in PLAYERS:
                for event in EVENT_WEEK:
                    assert points[(method, player, event)] == PAYOUT[player], (method, player)
        p_start = forecast_column(report, "p_start")
        expected = forecast_column(report, "expected_points")
        assert expected.to_numpy() == pytest.approx((p_start * points).to_numpy())

    # Only participation changed: performance, the comparison key and the common set did not.
    assert key_of(first) == key_of(second)
    columns = ["timing", "evidence", "season", "group", "player_id", "included"]
    pd.testing.assert_frame_equal(
        canon(first.evaluation.common_set, columns), canon(second.evaluation.common_set, columns)
    )
    assert forecast_column(first, "p_start")[("learned", "pa", "E1")] == pytest.approx(0.3)
    assert forecast_column(second, "p_start")[("learned", "pa", "E1")] == pytest.approx(0.45)
    assert forecast_column(second, "p_start")[("base", "pd", "E1")] == pytest.approx(0.2)
    assert picks(first)[("learned", 1)] == ("pb", 90.0)
    assert picks(second)[("learned", 1)] == ("pa", 50.0)  # 90 expected points beat pb's 60

    # What the variants must share is in the key.
    assert key_of(compare(payout={**PAYOUT, "pb": 60.0})) != key_of(first)
    assert key_of(compare(groups={1: ("pa", "pd"), 2: ("pb", "pc")})) != key_of(first)


def test_variant_report_has_count_calibration_and_paired_decisions():
    report = compare()
    assert NO_START not in set(report.forecasts["event_id"])
    p_start = forecast_column(report, "p_start")
    capped = {("pa", "E1"): 0.5, ("pa", "E2"): 0.5, ("pb", "E3"): 0.9, ("pd", "E1"): 0.6}
    for (player, event), value in capped.items():  # 0.8 + 0.8 in one week: divided by 1.6
        assert p_start[("capped", player, event)] == pytest.approx(value), (player, event)
    assert p_start[("base", "pa", "E1")] == pytest.approx(0.8)
    assert p_start[("learned", "pa", "E1")] == pytest.approx(0.3)
    assert p_start[("learned", "pb", "E3")] == pytest.approx(0.95)

    calibration = report.count_calibration.set_index(["method", "cohort"])
    expected = {  # (players, expected starts, realized starts); pc's DNS is no start
        ("base", "established"): (2, 1.6 + 0.9, 2),
        ("base", "first_time_cardholder"): (1, 0.5, 1),
        ("base", "returning_cardholder"): (1, 0.6, 1),
        ("capped", "established"): (2, 1.0 + 0.9, 2),
        ("capped", "first_time_cardholder"): (1, 0.5, 1),
        ("capped", "returning_cardholder"): (1, 0.6, 1),
        ("learned", "established"): (2, 0.6 + 0.95, 2),
        ("learned", "first_time_cardholder"): (1, 0.2, 1),
        ("learned", "returning_cardholder"): (1, 0.9, 1),
    }
    for key, (players, expected_starts, realized_starts) in expected.items():
        row = calibration.loc[key]
        assert row["players"] == players, key
        assert row["expected_starts"] == pytest.approx(expected_starts), key
        assert row["realized_starts"] == realized_starts, key

    # Expected points: base pa 160 > pb 108; capped pa 100 < pb 108; learned pa 60 < pb 114;
    # pc 50 > pd 30 in base and capped, pc 20 < pd 45 learned.
    assert picks(report) == {
        ("base", 1): ("pa", 50.0),
        ("capped", 1): ("pb", 90.0),
        ("learned", 1): ("pb", 90.0),
        ("base", 2): ("pc", 10.0),
        ("capped", 2): ("pc", 10.0),
        ("learned", 2): ("pd", 70.0),
    }
    pairs = report.evaluation.pairs.set_index(["method", "versus"])["points_diff_mean"]
    assert pairs[("capped", "base")] == pytest.approx(100.0 - 60.0)
    assert pairs[("learned", "base")] == pytest.approx(160.0 - 60.0)
    assert pairs[("learned", "capped")] == pytest.approx(160.0 - 100.0)
    assert pairs[("base", "learned")] == pytest.approx(60.0 - 160.0)

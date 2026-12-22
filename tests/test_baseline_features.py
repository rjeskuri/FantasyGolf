"""Incumbent preseason features: `fantasygolf.baseline_features`.

The contract these tests pin (docs/design.md, the `fantasygolf.baseline_features` section):

`build_features(bundle: InputBundle, *, decision_at: str, mode: str = "incumbent-v1")
-> FeatureBundle` rebuilds the frozen incumbent preseason panel and its pathway design from task
2's normalized inputs (`fantasygolf.research_inputs.InputBundle`), without the reference
checkout's analytics or pathways modules. `FeatureBundle` holds three DataFrames with the same
rows, one per cohort member and season, keyed by `year` (int, the season forecast) and
`player_id`:

- `features`: what is known before the season. No outcome column (`exposure`, `share_bps`,
  `starts`, `major_starts`, `points`, `conditional_bps`, `target_sg`, `money`) is a feature;
  no column name is in both `features` and `labels`.
- `labels`: that season's realized outcomes. Known (a zero included) when the season has payout
  coverage, unknown (missing, never 0) when it has none.
- `evidence`: boolean masks named like the feature columns they cover: True where the value rests
  on observed inputs (a documented zero included), False where it was imputed or its input is
  unavailable.

Seasons and cutoffs. `decision_at` is an ISO date; the decision season is the first season
starting after it (2024 for 2023-12-01) and the last row built. Season Y's row uses only what was
known by min(1 January Y, decision_at): status, graduates and Korn Ferry results by `known_on`.
Lags and skill come from seasons Y-3..Y-1, ranked seasons from every season before Y. The cohort
of season Y is chosen before its outcomes: players with a payout start or a strokes-gained season
in Y-3..Y-1, graduates of Y announced by the cutoff and, in the decision season only, the
entry-form candidates.

`incumbent-v1` (frozen from the reference `analytics.make_panel`, `annual_outcomes`, `schedules`,
`payout_audit` and `pathways.pathway_features` / `design`):

- Events before the season's first playoff event (series 027); weight 1.0 regular, 0.75 major
  (series 014, 026, 033, 100), 0.6 THE PLAYERS (series 011). An event counts only when its paid
  total is within 97-103% of its purse, no paid row is unresolved and the purse is positive.
  A missed cut (`CUT`, `MC`) earns 0 KFGL money; a `DNS` row is no start. Per season the budget
  is the sum of purse x weight over counted events; `exposure` = entered budget / budget,
  `share_bps` = 1e4 x points / budget, `conditional_bps` = 1e4 x points / entered budget.
- `lag{1,2}_*` of exposure, share_bps, starts, major_starts, unweighted_money and
  `rolling_share_bps` = (4 lag1 + 2 lag2 + lag3) / 7, missing filled 0.
- `prior_<component>` = sum(value x n) / (sum n + 25) over seasons with that component published,
  n = rounds x 0.5^(Y-1-season); `evidence_rounds` = sum n; `ranked_seasons` counts every
  earlier season with a total; `age` in years of 365.2425 days on 1 January Y, filled 32 for
  `age_centered` and `age_after_36`; `restricted` from the latest departure known and effective.
- Korn Ferry: `kft_scoring` = relative strokes / (rounds + 20), `kft_top10` = top tens /
  (starts + 3), `kft_finish` the mean of 1 - (finish - 1) / (field - 1), `graduate_strength` =
  clip((31 - class_rank) / 30, 0, 1); then `design`: `established` = ranked_seasons >= 2,
  log1p transforms, and every core and feeder column missing filled 0.

`strict-as-of`: the same rows, columns and formulas, but nothing missing is filled: a value
whose input season or source is unavailable is missing (NaN), and so is anything derived from it.

The fixture is synthetic. Seasons 2020-2023 each have an open (purse 1000, weight 1), THE
PLAYERS (2500, weight 0.6) and a major (2000, weight 0.75): a budget of 4000. Their playoff and
fall events come after the cut; in 2023 one more event does not reconcile and another has a paid
row nobody resolved. `zed` fills every field. Decision time 2023-12-01 (season 2024).
"""

# noqa: I001 until fantasygolf.baseline_features exists, ruff files it under third-party.
from __future__ import annotations  # noqa: I001

import math
import re
from dataclasses import replace
from datetime import date
from pathlib import Path

import json

import pandas as pd
import pytest

from fantasygolf.baseline_features import FeatureBundle, build_features
from fantasygolf.research_inputs import COLUMNS, InputBundle, load_inputs
from test_research_inputs import (
    BRYN,
    JON_NEW,
    KAI_NEW,
    LIOR,
    OLAFUR,
    build_root,
    schedule_entry,
    write_backfill,
    write_json,
    write_paid_total,
)

ROOT = Path(__file__).resolve().parents[1]

DECIDE = "2023-12-01"  # season 2024
LATE = "2023-12-20"  # season 2024, after the December announcements
NEXT = "2024-12-01"  # season 2025
MODES = ("incumbent-v1", "strict-as-of")
KEY = ["year", "player_id"]
LABELS = ["exposure", "share_bps", "starts", "major_starts", "points", "conditional_bps"]
OUTCOMES = {*LABELS, "target_sg", "money"}
LAGGED = ["exposure", "share_bps", "starts", "major_starts", "unweighted_money"]
FEATURES = [
    "known_graduate",
    *(f"lag{lag}_{name}" for lag in (1, 2) for name in LAGGED),
    "rolling_share_bps",
    *(f"prior_{c}" for c in ("ott", "approach", "around_green", "putting", "total")),
    "evidence_rounds",
    "last_sg",
    "sg_observed",
    "ranked_seasons",
    "prior_activity",
    "age",
    "age_missing",
    "age_centered",
    "age_after_36",
    "last_status",
    "restricted",
    "kft_starts",
    "kft_schedule_fraction",
    "kft_rounds",
    "kft_scoring",
    "kft_top10s",
    "kft_top10",
    "kft_finish",
    "previous_kft_scoring",
    "kft_qschool",
    "pga_qschool",
    "q_finish",
    "q_card",
    "graduate_strength",
    "college_strength",
    "recent_feeder",
    "established",
    "cohort",
    "ranked_seasons_capped",
    "recent_share",
    "older_share",
    "recent_rounds",
    "kft_starts_log",
]
# Feature columns whose evidence mask is pinned: zero-filled by the incumbent, unknown when strict.
MASKED = [
    "lag1_share_bps",
    "lag2_share_bps",
    "rolling_share_bps",
    "prior_total",
    "recent_rounds",
    "college_strength",
    "age_centered",
]

# --- synthetic inputs ---------------------------------------------------------------------------

BIRTHS = {
    "ava": "1995-06-15",
    "ben": "1985-01-01",
    "bo": "1994-02-02",
    "cal": "1990-03-01",
    "dan": "2000-05-20",
    "eli": "1998-09-09",
    "fay": None,  # no birth date anywhere
    "gus": "1999-01-01",
    "hal": "2001-02-02",
    "ike": "2000-01-01",
    "ivy": "1997-07-07",
    "kim": "1996-04-04",
    "lou": "2002-08-08",
    "zed": "1980-01-01",
}
SERIES = [  # series, name, start (month-day), purse, FedEx points
    ("001", "Synthetic Open", "01-16", 1000, "500 pts"),
    ("011", "Synthetic Players", "03-12", 2500, "750 pts"),
    ("014", "Synthetic Masters", "04-09", 2000, "750 pts"),
    ("027", "Synthetic Playoff", "08-13", 5000, "2000 pts"),
    ("045", "Synthetic Fall Classic", "10-01", 1000, "500 pts"),
]
EXTRA_2023 = [
    ("003", "Synthetic Classic", "02-05", 1000, "500 pts"),
    ("004", "Synthetic Desert Open", "02-19", 1000, "500 pts"),
]
PAYOUTS = [  # event, player, position, money
    ("R2020001", "zed", "1", 1000),
    ("R2020011", "zed", "1", 2500),
    ("R2020014", "zed", "1", 2000),
    ("R2021001", "ava", "CUT", 0),
    ("R2021001", "cal", "T5", 40),
    ("R2021001", "zed", "1", 960),
    ("R2021011", "zed", "1", 2500),
    ("R2021014", "zed", "1", 2000),
    ("R2022001", "ava", "T20", 14),
    ("R2022001", "ben", "2", 100),
    ("R2022001", "zed", "1", 886),
    ("R2022011", "cal", "T5", 100),
    ("R2022011", "zed", "1", 2400),
    ("R2022014", "zed", "1", 2000),
    ("R2023001", "ava", "T9", 28),
    ("R2023001", "fay", "T3", 120),
    ("R2023001", "eli", "MC", 5),  # a paid missed cut: no KFGL money
    ("R2023001", "zed", "1", 847),
    ("R2023003", "ben", "1", 30),  # 30 of a 1000 purse: the event does not count
    ("R2023004", None, "1", 980),  # paid and unresolved: the event does not count
    ("R2023004", "ben", "T30", 20),
    ("R2023011", "ben", "3", 500),
    ("R2023011", "ivy", "1", 900),  # a debut: no earlier start, skill or announcement
    ("R2023011", "zed", "2", 1100),
    ("R2023014", "ben", "2", 400),
    ("R2023014", "fay", "DNS", 0),  # did not start
    ("R2023014", "zed", "1", 1600),
    ("R2023027", "ben", "1", 3000),  # playoffs: after the cut
    ("R2023027", "zed", "2", 2000),
    ("R2023045", "ben", "1", 500),  # fall: after the cut
    ("R2023045", "zed", "2", 500),
]
LATER_PAYOUTS = [
    ("R2024001", "ava", "1", 500),
    ("R2024001", "zed", "2", 500),
    ("R2024011", "zed", "1", 2500),
    ("R2024014", "zed", "1", 2000),
]
SKILL = [  # player, season, ott, approach, around_green, putting, total, rounds
    ("ben", 2020, 1.0, 1.0, 0.5, 0.5, 3.0, 80),
    ("ben", 2021, 0.2, 0.3, 0.1, 0.4, 1.0, 40),
    ("ben", 2022, 0.8, 0.6, 0.6, None, 2.0, 60),  # putting unpublished
    ("ben", 2023, 0.1, 0.1, 0.1, 0.2, 0.5, 50),
]
LATER_SKILL = [
    ("ben", 2024, 1.0, 1.0, 1.0, 2.0, 5.0, 70),
    ("kim", 2024, 0.2, 0.2, 0.3, 0.3, 1.0, 30),
]
STATUS = [("cal", "2023-01-02", "2023-01-01", "resigned")]  # known a day after 2023 began
LATER_STATUS = [
    ("cal", "2023-12-15", "2024-01-01", "regained_exempt_status"),
    ("ben", "2024-06-01", "2024-06-01", "joined_other_tour"),
]
GRADUATES = [  # season, known_on, player, class rank
    (2024, "2023-10-01", "dan", 6),
    (2023, "2023-01-05", "ike", 10),  # announced after his season began
]
LATER_GRADUATES = [
    (2024, "2023-12-15", "hal", 2),
    (2024, "2024-02-01", "dan", 1),  # the class's final rank, published in-season
    (2025, "2024-10-01", "lou", 3),
]
DEVELOPMENTAL = [  # event, known_on, route, player, finish (of 21), rounds, relative strokes
    ("H2022001", "2022-05-01", "kft", "dan", 5, 4, 2.0),
    ("H2023001", "2023-03-05", "kft", "dan", 1, 4, 8.0),
    ("H2023002", "2023-06-11", "kft", "dan", 11, 2, -2.0),
    ("H2023003", "2023-08-20", "kft", "eli", 21, 2, -6.0),
    ("H2023090", "2023-11-05", "kft_qschool", "eli", 3, 4, 5.0),
]
LATER_DEVELOPMENTAL = [
    ("H2023099", "2023-12-10", "kft", "dan", 2, 4, 10.0),
    ("H2024001", "2024-03-01", "kft", "dan", 1, 4, 9.0),
]
GROUPS = [(1, "ben"), (7, "gus"), (9, None)]  # entry-form candidates; one unresolved


def season(year: int, series=SERIES) -> list[dict]:
    rows = []
    for number, name, start, purse, points in series:
        begin = pd.Timestamp(f"{year}-{start}")
        rows.append(
            {
                "year": year,
                "event_id": f"R{year}{number}",
                "name": name,
                "start_date": begin,
                "end_date": begin + pd.Timedelta(days=3),
                "status": "COMPLETED",
                "purse": float(purse),
                "purse_source": "schedule",
                "fedex_points": points,
                "source": f"raw/analytics-schedules/{year}.json",
            }
        )
    return rows


def frame(rows, table: str, dates=()) -> pd.DataFrame:
    out = pd.DataFrame(list(rows), columns=COLUMNS[table])
    for column in dates:
        out[column] = pd.to_datetime(out[column])
    return out


def name_of(player_id) -> str:
    return f"{player_id.title()} Synthetic" if player_id else "Unknown Pro"


def bundle(*, schedules, payouts, skill, status, graduates, developmental, players, groups):
    paid = frame(
        (
            {
                "year": int(event[1:5]),
                "event_id": event,
                "player_id": player,
                "name": name_of(player),
                "pos": pos,
                "money": float(money),
                "source": "archive",
                "resolution": "source_id" if player else None,
            }
            for event, player, pos, money in payouts
        ),
        "payouts",
    )
    entrants = paid.loc[paid["pos"].ne("DNS")]
    incomplete = set(entrants.loc[entrants["player_id"].isna(), "event_id"])
    features = {
        "schedules": frame(schedules, "schedules", dates=["start_date", "end_date"]),
        "skill": frame(
            (dict(zip(COLUMNS["skill"], r, strict=True)) for r in skill), "skill"
        ).astype({c: float for c in COLUMNS["skill"][2:]}),
        "players": frame(
            (
                {"player_id": p, "full_name": name_of(p), "country": "USA", "birth_date": born}
                for p, born in players.items()
            ),
            "players",
            dates=["birth_date"],
        ),
        "identity": frame([], "identity"),
        "status": frame(
            (
                {
                    "player_id": p,
                    "name": name_of(p),
                    "known_on": known,
                    "effective_on": effective,
                    "event": event,
                    "evidence": "synthetic",
                }
                for p, known, effective, event in status
            ),
            "status",
            dates=["known_on", "effective_on"],
        ),
        "graduates": frame(
            (
                {
                    "season": s,
                    "known_on": known,
                    "player_id": p,
                    "name": name_of(p),
                    "class_rank": rank,
                }
                for s, known, p, rank in graduates
            ),
            "graduates",
            dates=["known_on"],
        ),
        "developmental": frame(
            (
                {
                    "event_id": event,
                    "event_name": f"Synthetic Korn Ferry {event}",
                    "known_on": known,
                    "route": route,
                    "player_id": p,
                    "name": name_of(p),
                    "pos": str(finish),
                    "finish": finish,
                    "rounds": rounds,
                    "relative_strokes": strokes,
                    "field": 21,
                }
                for event, known, route, p, finish, rounds, strokes in developmental
            ),
            "developmental",
            dates=["known_on"],
        ),
    }
    labels = {
        "payouts": paid,
        "fields": entrants.loc[~entrants["event_id"].isin(incomplete), COLUMNS["fields"]],
    }
    return InputBundle(
        features=features,
        labels=labels,
        groups=frame(
            (
                {
                    "group": g,
                    "entry_name": name_of(p) if p else "Nobody Known",
                    "player_id": p,
                    "resolution": "name_match" if p else None,
                }
                for g, p in groups
            ),
            "groups",
        ),
        coverage=frame([], "coverage"),
        inventory=frame([], "inventory"),
    )


def fixture(*, later: bool = False, unavailable=()) -> InputBundle:
    """The synthetic bundle; `later` adds what became known after 2023-12-01, `unavailable`
    drops every payout of those seasons while their schedules stay."""

    def pick(base, extra):
        return [*base, *(extra if later else [])]

    schedules = [row for year in range(2020, 2024) for row in season(year)]
    schedules += season(2023, EXTRA_2023) + (season(2024) if later else [])
    payouts = [p for p in pick(PAYOUTS, LATER_PAYOUTS) if int(p[0][1:5]) not in unavailable]
    return bundle(
        schedules=schedules,
        payouts=payouts,
        skill=pick(SKILL, LATER_SKILL),
        status=pick(STATUS, LATER_STATUS),
        graduates=pick(GRADUATES, LATER_GRADUATES),
        developmental=pick(DEVELOPMENTAL, LATER_DEVELOPMENTAL),
        players=BIRTHS,
        groups=GROUPS,
    )


# --- reading results ------------------------------------------------------------------------------


def build(inputs: InputBundle, decision_at: str = DECIDE, mode: str | None = None):
    if mode is None:
        return build_features(inputs, decision_at=decision_at)
    return build_features(inputs, decision_at=decision_at, mode=mode)


def keyed(result, table: str) -> pd.DataFrame:
    data = getattr(result, table)
    assert isinstance(data, pd.DataFrame), f"{table} is not a DataFrame: {type(data)}"
    assert set(KEY) <= set(data.columns), f"{table} lacks {KEY}: {sorted(data.columns)}"
    data = data.assign(year=data["year"].astype(int)).set_index(KEY).sort_index()
    assert data.index.is_unique, f"{table} repeats a (year, player_id)"
    return data


def row(result, table: str, year: int, player: str) -> pd.Series:
    data = keyed(result, table)
    assert (year, player) in data.index, f"no {table} row for {player} in {year}"
    return data.loc[(year, player)]


def cohort(result, year: int) -> set[str]:
    data = keyed(result, "features")
    return set(data.loc[data.index.get_level_values("year") == year].index.get_level_values(1))


def season_rows(result, table: str, years) -> pd.DataFrame:
    data = keyed(result, table)
    return data.loc[data.index.get_level_values("year").isin(list(years))]


def missing(value) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def check(values: pd.Series, expected: dict, where: str) -> None:
    for column, want in expected.items():
        assert column in values.index, f"{where}: no column {column}"
        got = values[column]
        if want is None:
            assert missing(got), f"{where} {column}: {got!r} should be unknown"
        elif pd.api.types.is_bool(want):
            assert pd.api.types.is_bool(got), f"{where} {column}: expected a boolean, got {got!r}"
            assert bool(got) is bool(want), f"{where} {column}: {got!r} != {want!r}"
        elif isinstance(want, str):
            assert got == want, f"{where} {column}: {got!r} != {want!r}"
        else:
            assert not missing(got), f"{where} {column}: unknown, expected {want!r}"
            assert float(got) == pytest.approx(want), f"{where} {column}: {got!r} != {want!r}"


def same(left: pd.DataFrame, right: pd.DataFrame, what: str) -> None:
    assert left.index.equals(right.index), f"{what}: rows differ"
    pd.testing.assert_frame_equal(left, right, check_dtype=False, check_like=True, obj=what)


def age(born: str, year: int) -> float:
    return (date(year, 1, 1) - date.fromisoformat(born)).days / 365.2425


# --- the public contract ------------------------------------------------------------------------


def test_build_features_returns_separate_keyed_tables():
    result = build(fixture())
    assert isinstance(result, FeatureBundle)
    features, labels, evidence = (keyed(result, t) for t in ("features", "labels", "evidence"))
    assert features.index.equals(labels.index), "labels are not one row per feature row"
    assert features.index.equals(evidence.index), "evidence is not one row per feature row"
    absent = sorted(set(FEATURES) - set(features.columns))
    assert not absent, f"features lack {absent}"
    assert set(LABELS) | {"target_sg"} <= set(labels.columns), sorted(labels.columns)
    assert not OUTCOMES & set(features.columns), "an outcome is a feature"
    assert not set(features.columns) & set(labels.columns), "a column is both feature and label"
    for column in MASKED:
        assert column in evidence.columns, f"no evidence mask for {column}"
        assert pd.api.types.is_bool_dtype(evidence[column]), f"{column} mask is not boolean"
    players = features.index.get_level_values("player_id")
    assert not any(missing(p) for p in players), "a row has no player_id"
    assert features.index.get_level_values("year").max() == 2024

    strict = keyed(build(fixture(), mode="strict-as-of"), "features")
    assert strict.index.equals(features.index), "the modes choose different cohorts"
    assert set(strict.columns) == set(features.columns), "the modes have different features"

    later = keyed(build(fixture(later=True), NEXT), "features")
    assert later.index.get_level_values("year").max() == 2025


@pytest.mark.parametrize("mode", ["incumbent-v0", "latest", ""])
def test_unknown_mode_is_refused(mode):
    with pytest.raises(ValueError):
        build_features(fixture(), decision_at=DECIDE, mode=mode)


# --- incumbent formulas -------------------------------------------------------------------------


def test_rebuild_incumbent_feature_fixture():
    result = build(fixture())
    ben_age = age("1985-01-01", 2024)
    expected = {
        (2024, "ben"): {
            "lag1_exposure": 0.75,
            "lag1_share_bps": 1500,
            "lag1_starts": 2,
            "lag1_major_starts": 1,
            "lag1_unweighted_money": 900,
            "lag2_exposure": 0.25,
            "lag2_share_bps": 250,
            "lag2_starts": 1,
            "lag2_major_starts": 0,
            "lag2_unweighted_money": 100,
            "rolling_share_bps": 6500 / 7,
            # n = 50, 30, 10 for 2023, 2022, 2021; 2020 lies outside the window.
            "prior_total": (0.5 * 50 + 2.0 * 30 + 1.0 * 10) / (90 + 25),
            "prior_ott": (0.1 * 50 + 0.8 * 30 + 0.2 * 10) / (90 + 25),
            # 2022 putting is unpublished: its rounds leave the denominator too.
            "prior_putting": (0.2 * 50 + 0.4 * 10) / (60 + 25),
            "evidence_rounds": 90,
            "last_sg": 0.5,
            "sg_observed": 1,
            "ranked_seasons": 4,
            "ranked_seasons_capped": 4,
            "established": 1,
            "cohort": "established",
            "recent_share": math.log1p(1500),
            "older_share": math.log1p(250),
            "recent_rounds": math.log1p(90),
            "age": ben_age,
            "age_missing": 0,
            "age_centered": ben_age - 32,
            "age_after_36": ben_age - 36,
            "known_graduate": 0,
            "prior_activity": 1,
            "restricted": 0,
        },
        (2023, "ben"): {
            "lag1_share_bps": 250,
            "lag2_share_bps": 0,
            "prior_total": (2.0 * 60 + 1.0 * 20 + 3.0 * 20) / (100 + 25),
            "evidence_rounds": 100,
            "ranked_seasons": 3,
        },
        (2024, "cal"): {
            "lag1_share_bps": 0,
            "lag2_share_bps": 150,
            "rolling_share_bps": (4 * 0 + 2 * 150 + 100) / 7,
            "last_status": "resigned",
            "restricted": 1,
        },
        (2023, "cal"): {
            "lag1_share_bps": 150,
            "lag2_share_bps": 100,
            "rolling_share_bps": (4 * 150 + 2 * 100 + 0) / 7,
            "last_status": None,
            "restricted": 0,
        },
        (2023, "ava"): {"rolling_share_bps": (4 * 35 + 2 * 0 + 0) / 7},
        (2024, "dan"): {
            "kft_starts": 2,
            "kft_schedule_fraction": 2 / 3,
            "kft_rounds": 6,
            "kft_scoring": (8.0 - 2.0) / (6 + 20),
            "kft_top10s": 1,
            "kft_top10": 1 / (2 + 3),
            "kft_finish": (1.0 + 0.5) / 2,
            "previous_kft_scoring": 2.0 / (4 + 20),
            "kft_starts_log": math.log1p(2),
            "kft_qschool": 0,
            "graduate_strength": (31 - 6) / 30,
            "known_graduate": 1,
            "recent_feeder": 1,
            "established": 0,
            "cohort": "limited with feeder",
            "lag1_share_bps": 0,
            "prior_total": 0,
            "college_strength": 0,
            "prior_activity": 0,
        },
        (2024, "eli"): {
            "kft_starts": 1,
            "kft_schedule_fraction": 1 / 3,
            "kft_scoring": -6.0 / (2 + 20),
            "kft_top10": 0,
            "kft_finish": 0.0,
            "previous_kft_scoring": 0,
            "kft_qschool": 1,
            "pga_qschool": 0,
            "q_finish": 1 - (3 - 1) / (21 - 1),
            "q_card": 0,
            "cohort": "limited with feeder",
        },
        (2024, "fay"): {
            "age_missing": 1,
            "age_centered": 0,
            "age_after_36": 0,
            "prior_total": 0,
            "sg_observed": 0,
            "ranked_seasons": 0,
            "cohort": "limited other",
        },
    }
    for (year, player), values in expected.items():
        check(row(result, "features", year, player), values, f"{player} {year}")


def test_incumbent_earnings_count_reconciled_events_before_the_playoffs():
    result = build(fixture())
    expected = {
        # Majors weigh 0.75 and THE PLAYERS 0.6; the unreconciled, unresolved, playoff and
        # fall events count on neither side of the share.
        "ben": {
            "share_bps": 1500,
            "exposure": 0.75,
            "starts": 2,
            "major_starts": 1,
            "points": 600,
            "conditional_bps": 2000,
            "target_sg": 0.5,
        },
        "ava": {
            "share_bps": 70,
            "exposure": 0.25,
            "starts": 1,
            "points": 28,
            "conditional_bps": 280,
            "target_sg": None,
        },
        "zed": {
            "share_bps": 1e4 * (847 + 1100 * 0.6 + 1600 * 0.75) / 4000,
            "exposure": 1.0,
            "starts": 3,
            "major_starts": 1,
        },
    }
    for player, values in expected.items():
        check(row(result, "labels", 2023, player), values, f"{player} 2023 labels")
    lags = {
        "eli": {
            "lag1_share_bps": 0,
            "lag1_unweighted_money": 0,
            "lag1_starts": 1,
            "lag1_exposure": 0.25,
        },
        "fay": {
            "lag1_share_bps": 300,
            "lag1_starts": 1,
            "lag1_major_starts": 0,
            "lag1_exposure": 0.25,
        },
        "ivy": {"lag1_share_bps": 1e4 * 900 * 0.6 / 4000, "lag1_exposure": 0.375},
    }
    for player, values in lags.items():
        check(row(result, "features", 2024, player), values, f"{player} 2024")


def test_verified_repair_counts_under_its_own_audit(tmp_path):
    root = build_root(tmp_path / "data")
    event_id, invalid_id = "R2025010", "R2026011"
    for year, rel in (
        (2025, "raw/analytics-schedules/2025.json"),
        (2026, "raw/pgatour-public/2026/schedule.json"),
    ):
        path = root / rel
        schedule = json.loads(path.read_bytes())
        schedule["data"].append(
            schedule_entry(f"R{year}027", "Synthetic Playoff", year, "Aug 13 - 16", "$8,000,000")
        )
        if year == 2025:
            schedule["data"][0]["standings"]["value"] = "700 pts"
        else:
            schedule["data"].append(
                schedule_entry(invalid_id, "Synthetic April Open", year, "Apr 9 - 12", "$5,000,000")
            )
        write_json(path, schedule)
    write_backfill(
        root,
        event_id,
        [
            (JON_NEW, "Jon Avery", "1", 5_000_000),
            (OLAFUR, "Olafur Brekke", "2", 3_100_000.24),
            (KAI_NEW, "Kai Moreno", "CUT", 0),
            (LIOR, "Lior Okonkwo", "DQ", 0),
        ],
        starters=["90002", "90022", "90012", "90023"],
        display="Mar 6 - 9",
    )
    write_paid_total(
        root,
        event_id,
        start="2025-03-06",
        end="2025-03-09",
        total="8100000.24",
        winner=JON_NEW,
    )
    write_backfill(
        root,
        invalid_id,
        [(BRYN, "Bryn Castellan", "1", 3_000_000), (LIOR, "Lior Okonkwo", "CUT", 0)],
        starters=["90021", "90023"],
        display="Apr 9 - 12",
    )

    result = build(load_inputs(root), decision_at="2026-12-02")

    # The legacy 2026 event still counts. The new 60%-of-purse repair does not qualify.
    check(
        row(result, "labels", 2026, BRYN),
        {"starts": 1, "points": 872_000, "exposure": 1, "share_bps": 1090},
        "2026 legacy event",
    )
    # The independent total qualifies the 2025 board. Both sides of its share are weighted.
    check(
        row(result, "labels", 2025, OLAFUR),
        {
            "starts": 1,
            "points": 3_100_000.24 * 0.6,
            "exposure": 1,
            "share_bps": 10_000 * 3_100_000.24 / 9_000_000,
        },
        "2025 signature repair",
    )


def rolling_bundle(*, future: bool = False) -> InputBundle:
    years = [2021, 2022, 2023, *([2024] if future else [])]
    payouts = [
        ("R2021001", "ava", "CUT", 0),
        ("R2021001", "bo", "T4", 7),
        ("R2021001", "zed", "1", 993),
        ("R2022001", "ava", "T9", 3.5),
        ("R2022001", "bo", "T9", 3.5),
        ("R2022001", "zed", "1", 993),
        ("R2023001", "ava", "T4", 7),
        ("R2023001", "bo", "CUT", 0),
        ("R2023001", "zed", "1", 993),
    ]
    if future:
        payouts += [("R2024001", "ava", "1", 600), ("R2024001", "zed", "2", 400)]
    return bundle(
        schedules=[r for y in years for r in season(y, [SERIES[0], SERIES[3]])],
        payouts=payouts,
        skill=[],
        status=[],
        graduates=[],
        developmental=[],
        players={p: BIRTHS[p] for p in ("ava", "bo", "zed")},
        groups=[],
    )


def test_rolling_earnings_use_four_two_one_weights():
    # Shares in basis points of a 1000 budget: ava 0, 35, 70 and bo 70, 35, 0 in 2021-2023.
    base = build(rolling_bundle())
    check(row(base, "features", 2024, "ava"), {"rolling_share_bps": 50}, "ava 2024")
    check(row(base, "features", 2024, "bo"), {"rolling_share_bps": 20}, "bo 2024")
    check(row(base, "features", 2023, "bo"), {"rolling_share_bps": (4 * 35 + 2 * 70) / 7}, "bo")
    strict = build(rolling_bundle(), mode="strict-as-of")
    check(row(strict, "features", 2024, "ava"), {"rolling_share_bps": 50}, "strict ava 2024")

    # ava's 2024 payout is after the decision: no feature moves.
    future = build(rolling_bundle(future=True))
    same(keyed(future, "features"), keyed(base, "features"), "features with a 2024 payout")
    check(row(future, "features", 2024, "ava"), {"rolling_share_bps": 50}, "ava 2024, later")

    # Control: once 2024 is history, the same payout is her lag and her 2024 outcome.
    after = build(rolling_bundle(future=True), NEXT)
    check(row(after, "labels", 2024, "ava"), {"share_bps": 6000}, "ava 2024 labels")
    check(
        row(after, "features", 2025, "ava"),
        {"lag1_share_bps": 6000, "rolling_share_bps": (4 * 6000 + 2 * 70 + 35) / 7},
        "ava 2025",
    )


# --- cohorts and outcomes -----------------------------------------------------------------------


def test_cohort_is_chosen_before_outcomes():
    full = build(fixture())
    assert cohort(full, 2023) == {"ava", "ben", "cal", "zed"}
    # ivy debuts in 2023 and ike's 2023 card was announced after 2023 began: neither is in 2023;
    # hal's card is announced after the decision; gus is an entry-form candidate.
    assert cohort(full, 2024) == {"ava", "ben", "cal", "dan", "eli", "fay", "gus", "ivy", "zed"}

    # 2023's outcomes are not what puts anyone in 2023's cohort or shapes their features.
    blind = build(fixture(unavailable={2023}))
    for table in ("features", "evidence"):
        same(
            season_rows(blind, table, [2023]),
            season_rows(full, table, [2023]),
            f"2023 {table} without 2023 payouts",
        )


def test_keep_nonreturner_without_zero_filling_missing_coverage():
    for mode in MODES:
        # cal starts nothing in 2023, a season whose every counted event has a complete board.
        full = build(fixture(), mode=mode)
        assert "cal" in cohort(full, 2023), mode
        check(
            row(full, "labels", 2023, "cal"),
            {
                "share_bps": 0,
                "exposure": 0,
                "starts": 0,
                "major_starts": 0,
                "points": 0,
                "conditional_bps": None,
                "target_sg": None,
            },
            f"{mode}: cal 2023, documented absence",
        )
        # 2024 has no outcomes yet: unknown, not zero.
        check(row(full, "labels", 2024, "cal"), {"share_bps": None}, f"{mode}: cal 2024")

        # The same player when 2023's payouts are unavailable: retained, outcome unknown.
        blind = build(fixture(unavailable={2023}), mode=mode)
        assert "cal" in cohort(blind, 2023), mode
        unknown = dict.fromkeys(["share_bps", "exposure", "starts", "points"])
        check(row(blind, "labels", 2023, "cal"), unknown, f"{mode}: cal 2023, no coverage")
        check(row(blind, "labels", 2023, "ben"), unknown, f"{mode}: ben 2023, no coverage")
        check(row(blind, "labels", 2022, "cal"), {"share_bps": 150}, f"{mode}: cal 2022")


# --- complete coverage --------------------------------------------------------------------------


@pytest.fixture
def complete_2023():
    data = fixture()
    gaps = {"R2023003", "R2023004"}
    schedules = data.features["schedules"]
    return replace(
        data,
        features={**data.features, "schedules": schedules.loc[~schedules["event_id"].isin(gaps)]},
        labels={
            key: table.loc[~table["event_id"].isin(gaps)] for key, table in data.labels.items()
        },
    )


def test_event_coverage_reconciles_expected_calendar():
    from fantasygolf.baseline_features import event_coverage

    data = fixture(later=True)
    schedules = data.features["schedules"].replace({"event_id": {"R2021014": "R2021536"}})
    payouts = data.labels["payouts"].replace({"event_id": {"R2021014": "R2021536"}})
    fields = data.labels["fields"].replace({"event_id": {"R2021014": "R2021536"}})
    reviewed = payouts["event_id"].eq("R2023011")
    payouts.loc[reviewed, "source"] = "reviewed board"
    # The Desert Open has no board. The wraparound edition started in 2022.
    wraparound = season(2023, [("046", "Synthetic Wraparound", "02-12", 1200, "500 pts")])[0]
    wraparound.update(start_date=pd.Timestamp("2022-10-13"), end_date=pd.Timestamp("2022-10-16"))
    schedules = pd.concat([schedules, pd.DataFrame([wraparound])], ignore_index=True)
    schedules.loc[schedules["event_id"].eq("R2024001"), "fedex_points"] = "700 pts"
    data = replace(
        data,
        features={**data.features, "schedules": schedules},
        labels={
            "payouts": payouts.loc[payouts["event_id"].ne("R2023004")],
            "fields": fields,
        },
    )

    report = event_coverage(data, season=2023).set_index("event_id", verify_integrity=True)
    expected = {
        "R2023001": (1.0, 1000, "archive", True),
        "R2023003": (0.6, 1000, "archive", False),  # designated, only $30 on a $1,000 purse
        "R2023004": (1.0, 1000, None, False),
        "R2023011": (0.6, 2500, "reviewed board", True),
        "R2023014": (0.75, 2000, "archive", True),
    }
    assert set(report.index) == set(expected)
    for event, (weight, purse, source, complete) in expected.items():
        values = {"year": 2023, "weight": weight, "purse": purse, "payout_complete": complete}
        if source is not None:
            values.update(source=source, reconciled=complete)
        if complete:
            values.update(field_complete=True, eligible=True)
        check(report.loc[event], values, event)
    no_board = report.loc["R2023004"]
    check(no_board, {"field_complete": False}, "no board")
    assert missing(no_board["source"]) or no_board["source"] not in (
        "archive",
        "reviewed board",
        "results",
    )
    reasons = report.loc[["R2023003", "R2023004"], "reason"]
    assert all(isinstance(value, str) and value.strip() for value in reasons)
    assert reasons.nunique() == 2, "a missing board and a short purse need distinct reasons"

    historical = event_coverage(data, season=2021).set_index("event_id", verify_integrity=True)
    check(historical.loc["R2021536"], {"weight": 0.75, "payout_complete": True}, "alias")
    future = event_coverage(data, season=2024).set_index("event_id", verify_integrity=True)
    check(future.loc["R2024001"], {"weight": 0.6, "payout_complete": True}, "700 pts")

    # The caller can request a post-playoff edition and an edition absent from the schedule.
    scope = ["R2023045", "R2023099"]
    explicit = event_coverage(data, season=2023, event_ids=scope).set_index(
        "event_id", verify_integrity=True
    )
    assert set(explicit.index) == set(scope)
    check(explicit.loc["R2023045"], {"payout_complete": True, "eligible": True}, "explicit fall")
    check(
        explicit.loc["R2023099"], {"payout_complete": False, "eligible": False}, "unknown edition"
    )
    assert isinstance(explicit.at["R2023099", "reason"], str) and explicit.at["R2023099", "reason"]


def test_incomplete_season_has_no_exact_labels_or_observed_zero_lags(complete_2023):
    # The Masters is still on the schedule, but its board and field are unavailable.
    partial = replace(
        complete_2023,
        labels={
            key: table.loc[table["event_id"].ne("R2023014")]
            for key, table in complete_2023.labels.items()
        },
    )
    unknown = build(partial, mode="complete-coverage")
    complete = build(complete_2023, mode="complete-coverage")
    lag1 = [f"lag1_{name}" for name in LAGGED]
    dependent = [*lag1, "rolling_share_bps", "recent_share"]
    for player in ("ava", "cal"):
        check(row(unknown, "labels", 2023, player), dict.fromkeys(LABELS), player)
        check(row(unknown, "features", 2024, player), dict.fromkeys(dependent), player)
        marks = row(unknown, "evidence", 2024, player)
        assert not marks[dependent].any(), player
        assert marks["lag2_share_bps"], player
        assert row(complete, "evidence", 2024, player)[dependent].all(), player

    # Ava earned $28 at the Open. Cal kept his cohort row but started no event in 2023.
    check(row(complete, "labels", 2023, "ava"), {"share_bps": 70, "points": 28, "starts": 1}, "ava")
    check(
        row(complete, "features", 2024, "ava"), {"lag1_share_bps": 70, "lag2_share_bps": 35}, "ava"
    )
    zero = dict.fromkeys(LABELS, 0)
    check(row(complete, "labels", 2023, "cal"), {**zero, "conditional_bps": None}, "cal")
    check(row(complete, "features", 2024, "cal"), dict.fromkeys(lag1, 0), "cal")
    check(row(unknown, "labels", 2023, "ben"), {"share_bps": None, "target_sg": 0.5}, "ben")


@pytest.mark.parametrize("payment", [0, 5], ids=["unpaid-entrant", "paid-missed-cut"])
def test_paid_and_unpaid_identity_gaps_have_distinct_coverage(complete_2023, payment):
    from fantasygolf.baseline_features import event_coverage

    payouts = complete_2023.labels["payouts"].copy()
    opened = payouts["event_id"].eq("R2023001")
    eli = opened & payouts["player_id"].eq("eli")
    payouts.loc[eli, ["player_id", "money", "resolution"]] = [None, payment, None]
    # Return any unpaid balance to the winner so both identity cases reconcile to the purse.
    payouts.loc[opened & payouts["player_id"].eq("zed"), "money"] += 5 - payment
    fields = complete_2023.labels["fields"]
    data = replace(
        complete_2023,
        labels={"payouts": payouts, "fields": fields.loc[fields["event_id"].ne("R2023001")]},
    )

    report = event_coverage(data, season=2023).set_index("event_id", verify_integrity=True)
    check(
        report.loc["R2023001"],
        {"reconciled": True, "payout_complete": payment == 0, "field_complete": False},
        "open",
    )
    assert isinstance(report.at["R2023001", "reason"], str) and report.at["R2023001", "reason"]
    check(report.loc["R2023014"], {"payout_complete": True, "field_complete": True}, "major")


@pytest.mark.parametrize(
    "gap",
    [
        "no-playoff",
        "undated",
        "unfinished",
        "canceled",
        "null",
        "negative",
        "duplicate",
        "conflicting",
        "unsupported-board",
    ],
)
def test_unknown_calendar_and_invalid_money_remain_incomplete(complete_2023, gap):
    schedules = complete_2023.features["schedules"].copy()
    payouts = complete_2023.labels["payouts"].copy()
    event = "R2023014"
    edition = schedules["event_id"].eq(event)
    board = payouts["event_id"].eq(event)
    dns = board & payouts["player_id"].eq("fay")
    winner = board & payouts["player_id"].eq("zed")

    if gap == "no-playoff":
        schedules = schedules.loc[schedules["event_id"].ne("R2023027")]
    elif gap == "undated":
        schedules.loc[edition, ["start_date", "end_date"]] = pd.NaT
    elif gap in {"unfinished", "canceled"}:
        schedules.loc[edition, "status"] = "IN_PROGRESS" if gap == "unfinished" else "CANCELED"
        payouts = payouts.loc[~board]
    elif gap == "null":
        payouts.loc[dns, ["pos", "money"]] = ["CUT", float("nan")]
    elif gap == "negative":
        payouts.loc[dns, ["pos", "money"]] = ["CUT", -1]
        payouts.loc[winner, "money"] += 1
    elif gap == "duplicate":
        payouts.loc[dns, "pos"] = "CUT"
        payouts = pd.concat([payouts, payouts.loc[dns]], ignore_index=True)
    elif gap == "conflicting":
        second = payouts.loc[winner].assign(money=700.0)
        payouts.loc[winner, "money"] -= 700
        payouts = pd.concat([payouts, second], ignore_index=True)
    elif gap == "unsupported-board":
        payouts.loc[board, "source"] = "unreviewed"

    data = replace(
        complete_2023,
        features={**complete_2023.features, "schedules": schedules},
        labels={
            "payouts": payouts,
            "fields": payouts.loc[payouts["pos"].ne("DNS"), COLUMNS["fields"]],
        },
    )
    result = build(data, mode="complete-coverage")
    # The known Open pays $28 to Ava. A documented cancellation removes only the major's
    # weighted purse ($1,500) from the $4,000 budget. Every other gap leaves the total unknown.
    if gap == "canceled":
        check(row(result, "labels", 2023, "ava"), {"share_bps": 112, "points": 28}, gap)
        assert row(result, "evidence", 2024, "ava")["lag1_share_bps"]
    else:
        check(row(result, "labels", 2023, "ava"), {"share_bps": None, "points": None}, gap)
        assert not row(result, "evidence", 2024, "ava")["lag1_share_bps"]

    if gap not in {"no-playoff", "undated"}:
        from fantasygolf.baseline_features import event_coverage

        scope = [event] if gap == "canceled" else None
        report = event_coverage(data, season=2023, event_ids=scope).set_index(
            "event_id", verify_integrity=True
        )
        check(report.loc[event], {"payout_complete": False}, gap)
        assert isinstance(report.at[event, "reason"], str) and report.at[event, "reason"]


# --- strict as of and evidence ------------------------------------------------------------------


@pytest.mark.parametrize("table_state", ["absent", "empty"])
@pytest.mark.parametrize("mode", MODES)
def test_build_features_without_strokes_gained_table(tmp_path, table_state, mode):
    from fantasygolf.research_inputs import load_inputs
    from test_research_inputs import BRYN, JON_NEW, build_root

    table = ("main.season_stats",)
    root = build_root(
        tmp_path / "data",
        drop=table if table_state == "absent" else (),
        empty=table if table_state == "empty" else (),
    )
    result = build_features(load_inputs(root), decision_at="2026-12-02", mode=mode)

    features = keyed(result, "features")
    assert set(FEATURES) <= set(features.columns)
    assert {(2027, BRYN), (2027, JON_NEW)} <= set(features.index)
    check(
        features.loc[(2027, JON_NEW)],
        {"age_centered": age("1999-09-14", 2027) - 32},
        "Jon Avery 2027",
    )
    if mode == "strict-as-of":
        assert features["recent_rounds"].isna().all()
    else:
        assert features["recent_rounds"].eq(0).fillna(False).all()
    assert keyed(result, "evidence")["recent_rounds"].eq(False).fillna(False).all()


def test_strict_as_of_leaves_missing_evidence_unknown():
    incumbent, strict = (build(fixture(unavailable={2023}), mode=m) for m in MODES)
    # Without 2023 payouts the incumbent fills ava's 2023 lag with 0 and marks it imputed.
    check(
        row(incumbent, "features", 2024, "ava"),
        {
            "lag1_share_bps": 0,
            "lag1_starts": 0,
            "lag2_share_bps": 35,
            "rolling_share_bps": (4 * 0 + 2 * 35 + 0) / 7,
        },
        "incumbent ava 2024",
    )
    marks = row(incumbent, "evidence", 2024, "ava")
    assert not marks["lag1_share_bps"] and marks["lag2_share_bps"]
    assert not marks["rolling_share_bps"]
    check(
        row(strict, "features", 2024, "ava"),
        {
            "lag1_share_bps": None,
            "lag1_starts": None,
            "lag1_exposure": None,
            "lag2_share_bps": 35,
            "rolling_share_bps": None,
        },
        "strict ava 2024",
    )
    check(
        row(strict, "features", 2024, "ben"),
        {"lag1_share_bps": None, "lag2_share_bps": 250},
        "strict ben 2024",
    )

    # With complete coverage a documented zero stays zero, and only missing sources are unknown.
    incumbent, strict = (build(fixture(), mode=m) for m in MODES)
    check(
        row(strict, "features", 2024, "dan"),
        {"lag1_share_bps": 0, "lag2_share_bps": 0, "prior_total": None, "college_strength": None},
        "strict dan 2024",
    )
    check(row(strict, "features", 2024, "cal"), {"lag1_share_bps": 0}, "strict cal 2024")
    check(
        row(strict, "features", 2024, "ben"),
        {"prior_total": 95 / 115, "rolling_share_bps": 6500 / 7, "recent_rounds": math.log1p(90)},
        "strict ben 2024",
    )
    check(
        row(strict, "features", 2024, "fay"),
        {
            "age_missing": 1,
            "age_centered": None,
            "age_after_36": None,
            "prior_total": None,
            "recent_rounds": None,
        },
        "strict fay 2024",
    )
    check(
        row(incumbent, "features", 2024, "fay"),
        {"age_centered": 0, "prior_total": 0, "college_strength": 0, "recent_rounds": 0},
        "incumbent fay 2024",
    )


@pytest.mark.parametrize("unavailable", [(), (2023,)], ids=["complete", "2023 unavailable"])
def test_evidence_marks_what_strict_mode_leaves_unknown(unavailable):
    incumbent, strict = (build(fixture(unavailable=set(unavailable)), mode=m) for m in MODES)
    filled = keyed(incumbent, "features")
    marks = keyed(incumbent, "evidence")
    known = keyed(strict, "features").reindex(filled.index)
    for column in MASKED:
        assert filled[column].notna().all(), f"incumbent leaves {column} unknown"
        observed = known[column].notna()
        wrong = marks.index[marks[column].astype(bool) != observed].tolist()
        assert not wrong, f"{column}: evidence disagrees with strict mode at {wrong}"
    assert not marks["college_strength"].astype(bool).any(), "no input observes college strength"


# --- nothing later reaches an earlier row -------------------------------------------------------


def test_later_status_and_final_rank_do_not_change_prior_features():
    for mode in MODES:
        before = build(fixture(), mode=mode)
        # Announcements after the decision (cal's reinstatement, hal's card, the class's final
        # ranks), 2024's results, skill and Korn Ferry boards, and a late December board.
        after = build(fixture(later=True), mode=mode)
        for table in ("features", "evidence"):
            same(keyed(after, table), keyed(before, table), f"{mode} {table}")
        same(
            season_rows(after, "labels", range(2000, 2024)),
            season_rows(before, "labels", range(2000, 2024)),
            f"{mode} labels before 2024",
        )

        # Control: decided after the December news, the 2024 row knows it; earlier rows do not
        # move, and the final rank published in 2024 is still unknown.
        late = build(fixture(later=True), LATE, mode=mode)
        check(
            row(late, "features", 2024, "cal"),
            {"restricted": 0, "last_status": "regained_exempt_status"},
            f"{mode}: cal 2024 decided late",
        )
        assert "hal" in cohort(late, 2024), mode
        check(
            row(late, "features", 2024, "dan"),
            {
                "kft_starts": 3,
                "kft_schedule_fraction": 3 / 4,
                "kft_scoring": (8.0 - 2.0 + 10.0) / (10 + 20),
                "graduate_strength": (31 - 6) / 30,
            },
            f"{mode}: dan 2024 decided late",
        )
        for table in ("features", "evidence"):
            same(
                season_rows(late, table, range(2000, 2024)),
                season_rows(before, table, range(2000, 2024)),
                f"{mode} {table} before 2024, decided late",
            )


@pytest.mark.parametrize("mode", MODES)
def test_appending_future_seasons_keeps_earlier_rows(mode):
    before = build(fixture(), mode=mode)
    after = build(fixture(later=True), NEXT, mode=mode)
    earlier = range(2000, 2024)
    for table in ("features", "labels", "evidence"):
        same(
            season_rows(after, table, earlier),
            season_rows(before, table, earlier),
            f"{mode} {table} before 2024 once 2024 is history",
        )
    # Control: the appended season is read. cal stays in 2024 with a documented zero.
    check(row(after, "labels", 2024, "ava"), {"share_bps": 1e4 * 500 / 4000}, "ava 2024")
    assert "cal" in cohort(after, 2024)
    check(row(after, "labels", 2024, "cal"), {"share_bps": 0, "starts": 0}, "cal 2024")


def test_historical_rows_use_what_was_known_at_season_start():
    result = build(fixture(later=True), NEXT)
    # 2024 is history: known by 1 January 2024, entry-form candidates only in the decision season.
    assert "hal" in cohort(result, 2024)
    assert "gus" not in cohort(result, 2024)
    assert {"gus", "lou"} <= cohort(result, 2025)
    check(
        row(result, "features", 2024, "cal"),
        {"restricted": 0, "last_status": "regained_exempt_status"},
        "cal 2024",
    )
    check(
        row(result, "features", 2024, "dan"),
        {"kft_starts": 3, "graduate_strength": (31 - 6) / 30},
        "dan 2024",
    )
    check(
        row(result, "features", 2025, "ben"),
        {"restricted": 1, "last_status": "joined_other_tour"},
        "ben 2025",
    )


# --- documentation ------------------------------------------------------------------------------


def test_docs_describe_baseline_features():
    text = (ROOT / "docs" / "design.md").read_text(encoding="utf-8")
    match = re.search(
        r"^## [^\n]*`fantasygolf\.baseline_features`[^\n]*\n(.*?)(?=^## |\Z)",
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert match, "docs/design.md has no section for fantasygolf.baseline_features"
    section = match.group(1)
    for name in ("build_features", "FeatureBundle", "incumbent-v1", "strict-as-of", "decision_at"):
        assert name in section, f"baseline features section does not name {name}"

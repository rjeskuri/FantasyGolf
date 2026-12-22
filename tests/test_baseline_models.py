"""Frozen benchmark forecasts: `fantasygolf.baseline_models`.

The contract these tests pin (docs/design.md, the `fantasygolf.baseline_models` section):

`forecast(features: FeatureBundle, *, method: str, fit_before: str, seed: int,
inputs: InputBundle, scope: ForecastScope) -> ForecastBundle`

- `features` is `build_features(inputs, ...)`'s bundle; `inputs` the normalized inputs it was built
  from (the event models read past counted events and payouts there).
- `fit_before` is an ISO date. The forecast season is the first season starting on or after it
  (2024 for 2023-12-01 and for 2024-01-01, 2023 for 2023-01-01). Every model fits only rows of
  earlier seasons; nothing labelled in the forecast season or later is read.
- `scope` is what every method shares: `candidates` (player ids, the rows of every output) and
  `events`, the forecast season's events with `event_id`, `start_date`, `purse` (the purse
  assumption) and `weight`. The season budget is sum(purse x weight) over `scope.events`.
- `method` is one of `incumbent-v1`, `event-base-v1`, `earnings-lag1`, `earnings-rolling`,
  `opportunity-capped-v1`; anything else raises `ValueError`.

`ForecastBundle`: `method`, `season` (int), `selected` (incumbent-v1's chosen season model, one of
`shared_core`, `shared_pathways`, `interactions`, `separate`), `players` (one row per candidate:
`player_id`, `expected_points`, `expected_starts`, `reason`), `events` (one row per candidate and
scope event: `player_id`, `event_id`, `purse`, `weight`, `p_start`, `conditional_share`,
`points_if_started`, `expected_points`, `reason`) and `unavailable` (metric -> why this method
does not provide it;
`<table>.<column>` for a value column the method never fills, `draws` for joint draws, which no
benchmark makes). A missing value is never silent: its row's `reason` says why, and a column the
method never fills is listed in `unavailable`.

- `earnings-lag1` / `earnings-rolling`: `lag1_share_bps` / `rolling_share_bps` x budget / 1e4. No
  event values.
- `incumbent-v1`: the reference `pathways.compare` season models (StandardScaler, then
  TweedieRegressor(power=1, alpha=0.35, max_iter=400) on `share_bps`; `separate` fits established
  and limited players apart; deceased -> 0), refit on every season before the one it scores. The
  season model is chosen before the forecast: lowest mean MAE (bps) over the folds 2018 to
  season - 2 and the cohorts `established` and `limited with feeder`. Points = share x budget / 1e4.
  No event values.
- `event-base-v1`: per candidate and event, `p_start`, `conditional_share` (the fraction of the
  purse a starter is expected to earn, the reference's conditional_purse_bps / 1e4),
  `points_if_started` = conditional_share x purse x weight and `expected_points` = p_start x
  points_if_started; a player's points and starts are the sums over the scope. The purse only
  prices points: it changes no probability or share. A deceased candidate starts nothing.
- `opportunity-capped-v1`: event-base-v1's probabilities through `cap_week` (each player's
  probabilities in one Monday-Sunday week scaled down to sum to at most one) times event-base-v1's
  `points_if_started`. They stay marginal probabilities: no joint draws.
- `event_points(p_start, conditional_share, purse, weight)` and `cap_week(rows)` are public.

The fixture is synthetic: seasons 2014-2023, each with an open (purse 1000, weight 1), THE PLAYERS
(2500, 0.6), a major (2000, 0.75) and a classic (1200, 1) before the playoff cut. Ten established
players start most events, eight Korn Ferry graduates join one a season from 2016, six others
start now and then, `p25` is only an entry-form candidate and `ghost` is in no input. `p05`
died in October 2023. Decision 2023-12-01: season 2024, whose scope adds an opposite-field event
in the major's week.
"""

# noqa: I001 until fantasygolf.baseline_models exists, ruff files it under third-party.
from __future__ import annotations  # noqa: I001

import json
import math
import os
import pickle
import subprocess
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import TweedieRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fantasygolf.baseline_features import CORE, FEEDER, VARY, FeatureBundle, build_features
from fantasygolf.baseline_models import (
    ForecastBundle,
    ForecastScope,
    cap_week,
    event_points,
    forecast,
)
from fantasygolf.circuit_transfer import fit_transfer
from fantasygolf.research_inputs import COLUMNS, InputBundle

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

DECIDE = "2023-12-01"  # season 2024, the decision season
BACKTEST = "2023-01-01"  # season 2023, a scored fold
METHODS = [
    "incumbent-v1",
    "event-base-v1",
    "earnings-lag1",
    "earnings-rolling",
    "opportunity-capped-v1",
]
SEASONAL = ["incumbent-v1", "earnings-lag1", "earnings-rolling"]
EVENTAL = ["event-base-v1", "opportunity-capped-v1"]
SUBMODELS = ["shared_core", "shared_pathways", "interactions", "separate"]
KEY = ["year", "player_id"]
PLAYER_VALUES = ["expected_points", "expected_starts"]
EVENT_VALUES = ["p_start", "conditional_share", "points_if_started", "expected_points"]

# --- synthetic inputs ---------------------------------------------------------------------------

SEASONS = range(2014, 2024)
EVENTS = [  # series, name, start (month-day), purse, FedEx points, KFGL weight
    ("001", "Synthetic Open", "01-16", 1000, "500 pts", 1.0),
    ("011", "Synthetic Players", "03-12", 2500, "750 pts", 0.6),
    ("014", "Synthetic Masters", "04-09", 2000, "750 pts", 0.75),
    ("004", "Synthetic Classic", "05-14", 1200, "500 pts", 1.0),
]
PLAYOFF = ("027", "Synthetic Playoff", "08-13", 5000, "2000 pts", 1.0)  # the cut: never counted

ESTABLISHED = [f"p{i:02d}" for i in range(1, 11)]
FEEDERS = {f"p{i:02d}": 2005 + i for i in range(11, 19)}  # graduate -> his first season
OTHERS = [f"p{i:02d}" for i in range(19, 25)]
NEWCOMER = "p25"  # an entry-form candidate with no history
GHOST = "ghost"  # a candidate no input knows
DECEASED = "p05"
ABILITY = {
    **{p: 3.0 - 0.2 * i for i, p in enumerate(ESTABLISHED)},
    # Graduates' first seasons follow their class rank: the Korn Ferry columns carry signal.
    **{p: 2.9 - 0.3 * i for i, p in enumerate(FEEDERS)},
    **{p: 0.5 - 0.1 * i for i, p in enumerate(OTHERS)},
}
GROUPS = ["p01", "p02", DECEASED, "p12", "p18", "p20", NEWCOMER]
CANDIDATES = [*GROUPS, GHOST]  # 2024
BACKTEST_CANDIDATES = ["p01", "p03", DECEASED, "p17", "p18", "p21", GHOST]  # 2023

SCOPE_2024 = [  # event, start, purse assumption, weight
    ("R2024001", "2024-01-18", 1100.0, 1.0),
    ("R2024011", "2024-03-14", 2600.0, 0.6),
    ("R2024014", "2024-04-11", 2100.0, 0.75),
    ("R2024005", "2024-04-11", 400.0, 1.0),  # opposite the major: the same week
    ("R2024004", "2024-05-16", 1300.0, 1.0),
]


def number(player: str) -> int:
    return int(player[1:])


def starts(player: str, year: int, k: int, upset: int | None) -> bool:
    """Whether `player` starts the season's `k`-th counted event."""
    i = number(player)
    if year == upset:  # a season unlike any other
        if player in ESTABLISHED:
            return (i + k) % 2 == 0
        return player in OTHERS or FEEDERS.get(player, 9999) <= year
    if player in ESTABLISHED:
        return (i + year + k) % 5 != 0
    if player in FEEDERS:
        return year >= FEEDERS[player] and (i + year + k) % 3 != 0
    return (i + year + k) % 4 == 0


def schedule_rows() -> list[dict]:
    rows = []
    for year in SEASONS:
        for series, name, start, purse, points, _ in [*EVENTS, PLAYOFF]:
            begin = pd.Timestamp(f"{year}-{start}")
            rows.append(
                {
                    "year": year,
                    "event_id": f"R{year}{series}",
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


def payout_rows(upset: int | None) -> list[dict]:
    """Every counted event pays its whole purse to the better half of its starters."""
    rows = []
    for year in SEASONS:
        rng = np.random.default_rng([2026, year])
        sign = -1.0 if year == upset else 1.0
        for k, (series, _, _, purse, _, _) in enumerate(EVENTS):
            field = [p for p in sorted(ABILITY) if starts(p, year, k, upset)]
            form = {p: sign * ABILITY[p] + rng.normal(0, 0.6) for p in field}
            order = sorted(field, key=lambda p: -form[p])
            made = order[: math.ceil(len(order) / 2)]
            shares = np.array([0.6**r for r in range(len(made))])
            money = dict(zip(made, purse * shares / shares.sum(), strict=True))
            for rank, p in enumerate(order):
                rows.append(
                    {
                        "year": year,
                        "event_id": f"R{year}{series}",
                        "player_id": p,
                        "name": f"{p.upper()} Synthetic",
                        "pos": str(rank + 1) if p in money else "CUT",
                        "money": float(money.get(p, 0.0)),
                        "source": "archive",
                        "resolution": "source_id",
                    }
                )
    return rows


def skill_rows(upset: int | None) -> list[dict]:
    rows = []
    for year in SEASONS:
        rng = np.random.default_rng([7, year])
        sign = -1.0 if year == upset else 1.0
        for p in sorted(ABILITY):
            if p in OTHERS or FEEDERS.get(p, 0) > year:
                continue
            total = sign * ABILITY[p] / 2 + rng.normal(0, 0.3)
            rows.append(
                {
                    "player_id": p,
                    "year": year,
                    **dict.fromkeys(COLUMNS["skill"][2:6], total / 4),
                    "total": total,
                    "rounds": 60.0 if p in ESTABLISHED else 40.0,
                }
            )
    return rows


def frame(rows, table: str, dates=()) -> pd.DataFrame:
    out = pd.DataFrame(list(rows), columns=COLUMNS[table])
    for column in dates:
        out[column] = pd.to_datetime(out[column])
    return out


def make_inputs(*, upset: int | None = None) -> InputBundle:
    """The synthetic bundle; `upset` replaces that season's outcomes (starts, money, skill)."""
    paid = frame(payout_rows(upset), "payouts")
    developmental = [
        {
            "event_id": f"H{season - 1}00{n}",
            "event_name": f"Synthetic Korn Ferry {n}",
            "known_on": f"{season - 1}-0{4 * n}-01",
            "route": "kft",
            "player_id": p,
            "name": f"{p.upper()} Synthetic",
            "pos": str(number(p) - 10 + n),
            "finish": number(p) - 10 + n,
            "rounds": 4,
            "relative_strokes": 12.0 - number(p) + 10 - n,
            "field": 21,
        }
        for p, season in FEEDERS.items()
        for n in (1, 2)
    ]
    features = {
        "schedules": frame(schedule_rows(), "schedules", dates=["start_date", "end_date"]),
        "skill": frame(skill_rows(upset), "skill"),
        "players": frame(
            (
                {
                    "player_id": p,
                    "full_name": f"{p.upper()} Synthetic",
                    "country": "USA",
                    "birth_date": f"{1975 + number(p) % 20}-0{1 + number(p) % 9}-15",
                }
                for p in [*sorted(ABILITY), NEWCOMER]
            ),
            "players",
            dates=["birth_date"],
        ),
        "identity": frame([], "identity"),
        "status": frame(
            [
                {
                    "player_id": DECEASED,
                    "name": "P05 Synthetic",
                    "known_on": "2023-11-01",
                    "effective_on": "2023-10-01",
                    "event": "deceased",
                    "evidence": "synthetic",
                }
            ],
            "status",
            dates=["known_on", "effective_on"],
        ),
        "graduates": frame(
            (
                {
                    "season": season,
                    "known_on": f"{season - 1}-10-01",
                    "player_id": p,
                    "name": f"{p.upper()} Synthetic",
                    "class_rank": number(p) - 10,
                }
                for p, season in FEEDERS.items()
            ),
            "graduates",
            dates=["known_on"],
        ),
        "developmental": frame(developmental, "developmental", dates=["known_on"]),
    }
    labels = {
        "payouts": paid,
        "fields": paid.loc[paid["pos"].ne("DNS"), COLUMNS["fields"]],
    }
    return InputBundle(
        features=features,
        labels=labels,
        groups=frame(
            (
                {
                    "group": g,
                    "entry_name": f"{p.upper()} Synthetic",
                    "player_id": p,
                    "resolution": "source_id",
                }
                for g, p in enumerate(GROUPS, start=1)
            ),
            "groups",
        ),
        coverage=frame([], "coverage"),
        inventory=frame([], "inventory"),
    )


# --- running forecasts --------------------------------------------------------------------------


def events_frame(rows) -> pd.DataFrame:
    out = pd.DataFrame(list(rows), columns=["event_id", "start_date", "purse", "weight"])
    return out.assign(start_date=pd.to_datetime(out["start_date"]))


def budget(events: pd.DataFrame) -> float:
    return float((events["purse"] * events["weight"]).sum())


SCOPES = {
    "decision": (CANDIDATES, SCOPE_2024),
    # The major's purse doubled and the May classic left out of the scope.
    "priced": (
        CANDIDATES,
        [
            (e, start, 2 * purse if e == "R2024014" else purse, weight)
            for e, start, purse, weight in SCOPE_2024
            if e != "R2024004"
        ],
    ),
    "backtest": (
        BACKTEST_CANDIDATES,
        [(f"R2023{s}", f"2023-{start}", float(p), w) for s, _, start, p, _, w in EVENTS],
    ),
}
FIT_BEFORE = {"decision": DECIDE, "priced": DECIDE, "backtest": BACKTEST}


@cache
def inputs(upset: int | None = None) -> InputBundle:
    return make_inputs(upset=upset)


@cache
def features(upset: int | None = None):
    return build_features(inputs(upset), decision_at=DECIDE)


@cache
def run(method: str, scope: str = "decision", upset: int | None = None) -> ForecastBundle:
    candidates, events = SCOPES[scope]
    return forecast(
        features(upset),
        method=method,
        fit_before=FIT_BEFORE[scope],
        seed=11,
        inputs=inputs(upset),
        scope=ForecastScope(candidates=tuple(candidates), events=events_frame(events)),
    )


def by_player(result: ForecastBundle) -> pd.DataFrame:
    players = result.players
    assert isinstance(players, pd.DataFrame), f"players is {type(players)}"
    assert players["player_id"].is_unique, f"{result.method}: a candidate repeats"
    return players.set_index("player_id")


def by_event(result: ForecastBundle) -> pd.DataFrame:
    events = result.events
    assert isinstance(events, pd.DataFrame), f"events is {type(events)}"
    events = events.set_index(["player_id", "event_id"]).sort_index()
    assert events.index.is_unique, f"{result.method}: a candidate and event repeat"
    return events


def has_text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def assert_explained(result: ForecastBundle) -> None:
    """Every missing value says why: its row's `reason`, or `unavailable` for a whole column."""
    unavailable = result.unavailable
    for table, values in (("players", PLAYER_VALUES), ("events", EVENT_VALUES)):
        data = getattr(result, table)
        assert "reason" in data.columns, f"{result.method} {table} has no reason column"
        for column in values:
            assert column in data.columns, f"{result.method} {table} has no {column}"
            gaps = data[column].isna()
            if gaps.all():
                reason = unavailable.get(f"{table}.{column}")
                assert has_text(reason), f"{result.method}: {table}.{column} unexplained"
            else:
                silent = data.loc[gaps & ~data["reason"].map(has_text)]
                assert silent.empty, f"{result.method}: {table}.{column} missing without reason"


# --- the reference season models ----------------------------------------------------------------


def submodel_columns(submodel: str) -> list[str]:
    if submodel == "shared_core":
        return list(CORE)
    columns = [*CORE, *FEEDER]
    return [*columns, *(f"limited_{c}" for c in VARY)] if submodel == "interactions" else columns


def reference_predict(train: pd.DataFrame, test: pd.DataFrame, submodel: str) -> pd.Series:
    """The reference `pathways.compare` fit of one season model, restated."""
    out = pd.Series(np.nan, index=test.index)
    columns = submodel_columns(submodel)
    for subset in (True, False) if submodel == "separate" else (None,):
        tr = train if subset is None else train.loc[train["established"].astype(bool) == subset]
        te = test if subset is None else test.loc[test["established"].astype(bool) == subset]
        if te.empty:
            continue
        model = make_pipeline(StandardScaler(), TweedieRegressor(power=1, alpha=0.35, max_iter=400))
        model.fit(tr[columns], tr["share_bps"])
        out.loc[te.index] = model.predict(te[columns])
    out.loc[test["last_status"].eq("deceased")] = 0.0
    return out


def reference_incumbent(bundle, season: int):
    """The season model the reference would choose for `season` (lowest mean MAE over the folds
    2018 to season - 2, cohorts established and limited with feeder) and its share forecasts."""
    data = bundle.features.merge(bundle.labels[[*KEY, "share_bps"]], on=KEY)
    scores = {submodel: [] for submodel in SUBMODELS}
    for fold in range(2018, season - 1):
        train = data.loc[data["year"].lt(fold) & data["share_bps"].notna()]
        test = data.loc[data["year"].eq(fold)]
        for submodel in SUBMODELS:
            predicted = reference_predict(train, test, submodel)
            for cohort, rows in test.groupby("cohort"):
                if cohort in ("established", "limited with feeder"):
                    error = (predicted.loc[rows.index] - rows["share_bps"]).abs().mean()
                    scores[submodel].append(error)
    means = {submodel: float(np.mean(errors)) for submodel, errors in scores.items()}
    chosen = min(means, key=means.get)
    train = data.loc[data["year"].lt(season) & data["share_bps"].notna()]
    test = data.loc[data["year"].eq(season)]
    shares = reference_predict(train, test, chosen)
    return chosen, means, pd.Series(shares.to_numpy(), index=test["player_id"])


# --- the common forecast contract ---------------------------------------------------------------


def test_public_forecast_returns_common_player_event_keys():
    scope = events_frame(SCOPE_2024)
    pairs = {(p, e) for p in CANDIDATES for e in scope["event_id"]}
    known = [p for p in CANDIDATES if p != GHOST]
    for method in METHODS:
        result = run(method)
        assert isinstance(result, ForecastBundle)
        assert result.method == method
        assert result.season == 2024, f"{method}: fit before {DECIDE} forecasts 2024"
        players, events = by_player(result), by_event(result)
        assert set(players.index) == set(CANDIDATES), f"{method}: not the supplied candidates"
        assert set(events.index) == pairs, f"{method}: not every candidate at every scope event"
        supplied = scope.set_index("event_id")
        for column in ("purse", "weight"):
            got = events[column].to_numpy(dtype=float)
            want = supplied[column].reindex(events.index.get_level_values("event_id"))
            np.testing.assert_allclose(got, want.to_numpy(), err_msg=f"{method} {column}")
        assert_explained(result)
        assert has_text(result.unavailable.get("draws")), f"{method} presents joint draws"
        # A candidate with a feature row is forecast; one without is explained, never zero.
        assert players.loc[known, "expected_points"].notna().all(), method
        assert players.loc[GHOST, PLAYER_VALUES].isna().all(), f"{method}: ghost has values"
        assert has_text(players.loc[GHOST, "reason"]), f"{method}: ghost unexplained"
        assert events.loc[GHOST, EVENT_VALUES].isna().all().all(), f"{method}: ghost events"
        if method in SEASONAL:
            # A season model has no event values: unavailable, not zero.
            assert events[EVENT_VALUES].isna().all().all(), f"{method} invents event values"
            assert players["expected_starts"].isna().all(), f"{method} invents starts"
            assert has_text(result.unavailable.get("events.p_start")), method
        else:
            rows = events.loc[known]
            assert rows["p_start"].between(0, 1).all(), f"{method}: p_start outside [0, 1]"
            sums = rows.groupby(level="player_id")[["expected_points", "p_start"]].sum()
            np.testing.assert_allclose(
                players.loc[known, "expected_points"], sums.loc[known, "expected_points"]
            )
            np.testing.assert_allclose(
                players.loc[known, "expected_starts"], sums.loc[known, "p_start"]
            )


@pytest.mark.parametrize(
    ("method", "fit_before"),
    [
        ("incumbent-v0", DECIDE),
        ("", DECIDE),
        ("earnings-lag2", DECIDE),
        ("incumbent-v1", "2023-13-01"),
        ("incumbent-v1", "December 2023"),
    ],
)
def test_unknown_method_or_cutoff_is_refused(method, fit_before):
    candidates, events = SCOPES["decision"]
    with pytest.raises(ValueError):
        forecast(
            features(),
            method=method,
            fit_before=fit_before,
            seed=11,
            inputs=inputs(),
            scope=ForecastScope(candidates=tuple(candidates), events=events_frame(events)),
        )


def test_every_method_prices_the_supplied_scope():
    before, after = (events_frame(SCOPES[s][1]) for s in ("decision", "priced"))
    ratio = budget(after) / budget(before)  # purse x weight: 6210 / 5935
    assert ratio != pytest.approx(after["purse"].sum() / before["purse"].sum())
    known = [p for p in CANDIDATES if p != GHOST]
    for method in SEASONAL:
        old = by_player(run(method)).loc[known, "expected_points"]
        new = by_player(run(method, "priced")).loc[known, "expected_points"]
        np.testing.assert_allclose(new, old * ratio, rtol=1e-9, err_msg=method)
    for method in EVENTAL:
        old, new = by_event(run(method)), by_event(run(method, "priced"))
        assert set(new.index) == {(p, e) for p in CANDIDATES for e in after["event_id"]}
        old, new = old.loc[known], new.loc[known]
        major = new.index.get_level_values("event_id") == "R2024014"
        kept = new.index[~major]
        np.testing.assert_allclose(new.loc[kept, EVENT_VALUES], old.loc[kept, EVENT_VALUES])
        doubled = new.index[major]
        for column in ("p_start", "conditional_share"):
            np.testing.assert_allclose(
                new.loc[doubled, column], old.loc[doubled, column], err_msg=method
            )
        for column in ("points_if_started", "expected_points"):
            np.testing.assert_allclose(
                new.loc[doubled, column], 2 * old.loc[doubled, column], err_msg=method
            )


def test_event_points_equal_entry_times_conditional_return():
    assert float(event_points(0.5, 0.1, 100, 0.6)) == pytest.approx(3.0)
    table = pd.DataFrame(
        [  # p_start, conditional share, purse, weight, expected points
            (0.5, 0.1, 100.0, 0.6, 3.0),
            (1.0, 0.1, 100.0, 0.6, 6.0),
            (0.5, 0.2, 100.0, 0.6, 6.0),
            (0.5, 0.1, 250.0, 0.6, 7.5),
            (0.5, 0.1, 100.0, 0.75, 3.75),
            (0.0, 0.1, 100.0, 1.0, 0.0),
        ],
        columns=["p_start", "share", "purse", "weight", "points"],
    )
    got = event_points(table["p_start"], table["share"], table["purse"], table["weight"])
    np.testing.assert_allclose(np.asarray(got, dtype=float), table["points"])
    # The event benchmarks report the same product: entry times the return if started.
    for method in EVENTAL:
        rows = by_event(run(method)).drop(index=GHOST, level="player_id")
        assert rows["conditional_share"].ge(0).all(), method
        np.testing.assert_allclose(
            rows["points_if_started"],
            rows["conditional_share"] * rows["purse"] * rows["weight"],
            err_msg=method,
        )
        np.testing.assert_allclose(
            rows["expected_points"], rows["p_start"] * rows["points_if_started"], err_msg=method
        )


def test_capped_week_preserves_single_event_boundary():
    rows = pd.DataFrame(
        [  # player, start, p_start, capped
            ("c", "2025-01-04", 0.5, 0.5),
            ("a", "2025-01-09", 0.4, 0.4),  # alone in the next week
            ("a", "2025-01-02", 0.8, 0.8 / 1.4),  # a Thursday
            ("b", "2025-01-02", 0.4, 0.4),  # another player that week
            ("d", "2025-01-06", 0.6, 0.6),  # a Monday starts the next week
            ("a", "2025-01-03", 0.6, 0.6 / 1.4),  # the Friday of the same week
            ("c", "2025-01-02", 0.3, 0.3),  # together below one: unchanged
            ("d", "2025-01-05", 0.8, 0.8),  # a Sunday ends its week
        ],
        columns=["player_id", "start_date", "p_start", "capped"],
        index=[10, 11, 12, 13, 14, 15, 16, 17],
    )
    rows["start_date"] = pd.to_datetime(rows["start_date"])
    got = cap_week(rows[["player_id", "start_date", "p_start"]])
    got = got.reindex(rows.index) if isinstance(got, pd.Series) else pd.Series(got, rows.index)
    np.testing.assert_allclose(got.to_numpy(dtype=float), rows["capped"])


def test_capped_benchmark_caps_the_base_event_model():
    scope = events_frame(SCOPE_2024).set_index("event_id")
    base = by_event(run("event-base-v1")).drop(index=GHOST, level="player_id")
    capped = by_event(run("opportunity-capped-v1")).drop(index=GHOST, level="player_id")
    assert capped.index.equals(base.index)
    starts = scope["start_date"].reindex(base.index.get_level_values("event_id"))
    week = starts.dt.to_period("W-SUN").to_numpy()
    players = base.index.get_level_values("player_id")
    total = base["p_start"].groupby([players, week]).transform("sum")
    assert total.gt(1).any(), "no candidate is likely to start both events of the major's week"
    np.testing.assert_allclose(capped["p_start"], base["p_start"] / total.clip(lower=1))
    for column in ("conditional_share", "points_if_started"):
        np.testing.assert_allclose(capped[column], base[column], err_msg=column)
    np.testing.assert_allclose(
        capped["expected_points"], capped["p_start"] * capped["points_if_started"]
    )
    assert capped["p_start"].groupby([players, week]).sum().le(1 + 1e-9).all()


def test_event_model_learns_from_past_starts():
    for method in EVENTAL:
        events = by_event(run(method))
        mean = events["p_start"].groupby(level="player_id").mean()
        # p01 started four events in five; p20 one in four.
        assert mean["p01"] > mean["p20"], f"{method} ignores who started before"
        dead = events.loc[DECEASED]
        assert dead["p_start"].eq(0).all(), f"{method}: a deceased golfer may start"
        assert dead["expected_points"].eq(0).all(), method


def test_participation_history_uses_only_complete_fields():
    base = inputs()
    event = "R2023001"
    paid = base.labels["payouts"]
    # Leave the Classic missing in all variants. Adding the Open can improve event history
    # while 2023 remains too incomplete to contribute exact annual earnings in any variant.
    other_boards = paid.loc[~paid["event_id"].isin([event, "R2023004"])]
    board = frame(
        (
            {
                "year": 2023,
                "event_id": event,
                "player_id": player,
                "name": f"{player.upper()} Synthetic",
                "pos": pos,
                "money": money,
                "source": "archive",
                "resolution": "source_id",
            }
            for player, pos, money in [("p01", "1", 1000.0), ("p20", "CUT", 0.0)]
        ),
        "payouts",
    )

    def fitted_starts(editions):
        payouts = pd.concat([other_boards, editions], ignore_index=True)
        unresolved = payouts.loc[payouts["player_id"].isna(), "event_id"]
        fields = payouts.loc[~payouts["event_id"].isin(unresolved), COLUMNS["fields"]]
        data = replace(base, labels={"payouts": payouts, "fields": fields})
        result = forecast(
            build_features(data, decision_at=DECIDE, mode="complete-coverage"),
            method="event-base-v1",
            fit_before=DECIDE,
            seed=11,
            inputs=data,
            scope=ForecastScope(candidates=("p01", "p20"), events=events_frame(SCOPE_2024)),
        )
        rate = by_event(result)["p_start"]
        assert rate.between(0, 1, inclusive="neither").all()
        return rate

    absent = fitted_starts(board.iloc[:0])
    # The purse still reconciles when a zero-dollar starter cannot be identified.
    unresolved = board.copy()
    unresolved.loc[unresolved["pos"].eq("CUT"), ["player_id", "resolution"]] = None
    pd.testing.assert_series_equal(fitted_starts(unresolved), absent, atol=1e-10, rtol=1e-10)
    pd.testing.assert_series_equal(
        fitted_starts(board.assign(source="unreviewed")), absent, atol=1e-10, rtol=1e-10
    )
    complete = fitted_starts(board)
    assert (complete.sub(absent).abs() > 1e-5).any(), "completing the field did not affect the fit"


def test_incomplete_field_does_not_add_a_starter_to_later_training():
    base = inputs()
    event = "R2022001"
    schedules = base.features["schedules"]
    # Keep a single regular 2022 edition so its verified payout is the whole annual label.
    schedules = schedules.loc[
        schedules["year"].ne(2022) | schedules["event_id"].isin([event, "R2022027"])
    ]
    board = frame(
        (
            {
                "year": 2022,
                "event_id": event,
                "player_id": player,
                "name": name,
                "pos": pos,
                "money": money,
                "source": "archive",
                "resolution": "source_id" if player else None,
            }
            for player, name, pos, money in [
                ("p01", "P01 Synthetic", "1", 1000.0),
                (None, "Unresolved Starter", "CUT", 0.0),
                (NEWCOMER, "P25 Synthetic", "CUT", 0.0),
            ]
        ),
        "payouts",
    )
    paid = base.labels["payouts"]
    paid = paid.loc[paid["year"].ne(2022)]
    fields = base.labels["fields"]
    fields = fields.loc[fields["event_id"].isin(paid["event_id"])]

    def fitted_starts(early_board):
        data = replace(
            base,
            features={**base.features, "schedules": schedules},
            labels={
                "payouts": pd.concat([paid, early_board], ignore_index=True),
                "fields": fields,
            },
        )
        built = build_features(data, decision_at=DECIDE, mode="complete-coverage")
        outcome = built.labels.set_index(KEY).loc[(2022, "p01")]
        assert outcome["points"] == 1000.0
        assert pd.isna(outcome["starts"])
        assert built.features.set_index(KEY).at[(2023, "p01"), "lag1_share_bps"] == 10000.0
        result = forecast(
            built,
            method="event-base-v1",
            fit_before=DECIDE,
            seed=11,
            inputs=data,
            scope=ForecastScope(candidates=("p01", "p20"), events=events_frame(SCOPE_2024)),
        )
        rate = by_event(result)["p_start"]
        assert rate.between(0, 1, inclusive="neither").all()
        return rate

    # The unresolved starter keeps both fields incomplete. P25 has no other training evidence.
    # Adding P25 must leave the fit on the later complete 2023 boards unchanged.
    without_newcomer = fitted_starts(board.loc[board["player_id"].ne(NEWCOMER)])
    pd.testing.assert_series_equal(fitted_starts(board), without_newcomer, atol=1e-10, rtol=1e-10)


# --- the benchmarks ------------------------------------------------------------------------------


def test_earnings_benchmarks_price_last_and_rolling_shares():
    rows = features().features
    rows = rows.loc[rows["year"].eq(2024)].set_index("player_id")
    total = budget(events_frame(SCOPE_2024))
    alive = [p for p in GROUPS if p != DECEASED]
    for method, column in (
        ("earnings-lag1", "lag1_share_bps"),
        ("earnings-rolling", "rolling_share_bps"),
    ):
        got = by_player(run(method)).loc[alive, "expected_points"]
        want = rows.loc[alive, column] * total / 1e4
        np.testing.assert_allclose(got, want, rtol=1e-9, err_msg=method)
    lag1, rolling = rows.loc[alive, "lag1_share_bps"], rows.loc[alive, "rolling_share_bps"]
    assert not np.allclose(lag1, rolling), "the fixture cannot tell the two benchmarks apart"


@pytest.mark.parametrize(("scope", "season"), [("decision", 2024), ("backtest", 2023)])
def test_incumbent_reproduces_reference_season_models(scope, season):
    candidates, events = SCOPES[scope]
    result = run("incumbent-v1", scope)
    chosen, means, shares = reference_incumbent(features(), season)
    ranked = sorted(means.values())
    assert ranked[1] - ranked[0] > 0.005 * ranked[0], f"near tie in the reference: {means}"
    assert chosen != SUBMODELS[0], "the fixture's winner should not be the first season model"
    assert result.selected == chosen, f"selected {result.selected!r}, reference {means}"
    known = [p for p in candidates if p in shares.index]
    assert GHOST not in known and len(known) == len(candidates) - 1
    got = by_player(result).loc[known, "expected_points"]
    want = shares.loc[known] * budget(events_frame(events)) / 1e4
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-2)
    if scope == "decision":
        assert got.loc[DECEASED] == 0, "a deceased golfer earns nothing"


def test_fold_fit_and_method_selection_ignore_future_labels():
    labels = {u: features(u).labels.set_index(KEY) for u in (None, 2023)}
    changed = labels[None].loc[2023, "share_bps"] != labels[2023].loc[2023, "share_bps"]
    assert changed.sum() > 5, "the mutation must rewrite 2023's outcomes"
    for method in METHODS:
        base = run(method, "backtest")
        future = run(method, "backtest", upset=2023)
        assert base.season == 2023, f"{method}: fit before {BACKTEST} forecasts 2023"
        assert future.selected == base.selected, f"{method}: 2023 outcomes chose the model"
        pd.testing.assert_frame_equal(
            by_player(future), by_player(base), obj=f"{method} players", check_like=True
        )
        pd.testing.assert_frame_equal(
            by_event(future), by_event(base), obj=f"{method} events", check_like=True
        )
    # Control: outcomes of a training season (2019, which no 2023 feature reads) move the fit.
    for method in ("incumbent-v1", "event-base-v1"):
        base = by_player(run(method, "backtest")).drop(index=GHOST)
        past = by_player(run(method, "backtest", upset=2019)).drop(index=GHOST)
        assert not np.allclose(base["expected_points"], past["expected_points"]), (
            f"{method} does not learn from earlier seasons"
        )


# --- pooled season forecasts --------------------------------------------------------------------


@cache
def complete_features(upset: int | None = None) -> FeatureBundle:
    return build_features(inputs(upset), decision_at=DECIDE, mode="complete-coverage")


def pooled(panel, data, candidates, events, *, cutoff=BACKTEST):
    return forecast(
        panel,
        method="pooled-share-v1",
        fit_before=cutoff,
        seed=11,
        inputs=data,
        scope=ForecastScope(tuple(candidates), events),
    )


def test_pooled_share_forecasts_through_public_contract():
    panel = complete_features()
    original = events_frame(SCOPES["decision"][1])
    repriced = events_frame(SCOPES["priced"][1])
    result = pooled(panel, inputs(), CANDIDATES, original, cutoff=DECIDE)
    replay = pooled(panel, inputs(), CANDIDATES, original, cutoff=DECIDE)

    assert (result.method, result.season, result.selected) == ("pooled-share-v1", 2024, None)
    assert result.players["player_id"].tolist() == CANDIDATES
    assert by_event(result).index.tolist() == sorted(
        (player, event) for player in CANDIDATES for event in original["event_id"]
    )
    pd.testing.assert_frame_equal(replay.players, result.players)
    pd.testing.assert_frame_equal(replay.events, result.events)
    assert replay.unavailable == result.unavailable
    assert_explained(result)
    assert has_text(result.unavailable.get("draws"))
    assert result.players["expected_starts"].isna().all()
    assert result.events[EVENT_VALUES].isna().all().all()

    players = by_player(result)
    assert pd.isna(players.loc[GHOST, "expected_points"])
    assert has_text(players.loc[GHOST, "reason"])
    supported = [p for p in GROUPS if p != NEWCOMER]
    points = players.loc[supported, "expected_points"]
    assert np.isfinite(points).all() and points.ge(0).all()
    assert points.drop(index=DECEASED).nunique() > 1
    # Only the scope changes. The major adds 1,575 weighted dollars and the Classic drops 1,300.
    repriced_players = by_player(pooled(panel, inputs(), CANDIDATES, repriced, cutoff=DECIDE))
    np.testing.assert_allclose(
        repriced_players.loc[supported, "expected_points"], points * 6210 / 5935
    )


def challenger_forecast(method, panel, data, *, scope="decision"):
    candidates, events = SCOPES[scope]
    return forecast(
        panel,
        method=method,
        fit_before=FIT_BEFORE[scope],
        seed=11,
        inputs=data,
        scope=ForecastScope(tuple(candidates), events_frame(events)),
    )


def test_boosted_and_blended_forecast_contract():
    supported = ["p01", "p02", "p12", "p18", "p20"]
    points = {}
    for method in ("pooled-share-v1", "boosted-share-v1", "blend-share-v1"):
        result = challenger_forecast(method, complete_features(), inputs())
        assert (result.method, result.season) == (method, 2024)
        assert result.players["player_id"].tolist() == CANDIDATES
        assert by_event(result).index.tolist() == sorted(
            (player, event[0]) for player in CANDIDATES for event in SCOPE_2024
        )
        assert result.players["expected_starts"].isna().all()
        assert result.events[EVENT_VALUES].isna().all().all()
        assert_explained(result)
        points[method] = by_player(result)["expected_points"]
        assert np.isfinite(points[method].loc[supported]).all()
        assert points[method].dropna().ge(0).all()

    pooled_points, boosted, blend = points.values()
    assert boosted.loc[supported].nunique() > 1
    assert not np.allclose(boosted.loc[supported], pooled_points.loc[supported])
    both = pooled_points.notna() & boosted.notna()
    np.testing.assert_allclose(blend[both], (pooled_points[both] + boosted[both]) / 2, rtol=1e-14)

    # A higher major purse and one fewer event reprice the same shares.
    for method in ("boosted-share-v1", "blend-share-v1"):
        repriced = challenger_forecast(method, complete_features(), inputs(), scope="priced")
        np.testing.assert_allclose(
            by_player(repriced).loc[supported, "expected_points"],
            points[method].loc[supported] * 6210 / 5935,
        )


def test_blend_reports_missing_component():
    data = inputs()
    panel = complete_features()
    assert (2024, NEWCOMER) in panel.features.set_index(KEY).index
    no_payouts = replace(data, labels={name: rows.iloc[:0] for name, rows in data.labels.items()})
    no_labels = build_features(no_payouts, decision_at=DECIDE, mode="complete-coverage")
    for fold, source, missing in (
        (panel, data, [NEWCOMER, GHOST]),
        (no_labels, no_payouts, CANDIDATES),
    ):
        result = challenger_forecast("blend-share-v1", fold, source)
        components = [
            by_player(challenger_forecast(method, fold, source))["expected_points"]
            for method in ("pooled-share-v1", "boosted-share-v1")
        ]
        supported = components[0].notna() & components[1].notna()
        assert not supported.loc[missing].any()
        players = by_player(result)
        pd.testing.assert_series_equal(players["expected_points"].notna(), supported)
        assert all(
            has_text(reason) or has_text(result.unavailable.get("players.expected_points"))
            for reason in players.loc[~supported, "reason"]
        )


def test_boosted_folds_ignore_future_labels_and_scaling():
    base = complete_features()
    later = complete_features(2023)
    original_labels, changed_labels = (p.labels.set_index(KEY) for p in (base, later))
    assert (
        original_labels.loc[(2023, "p18"), "share_bps"]
        != changed_labels.loc[(2023, "p18"), "share_bps"]
    )
    future_features = later.features.copy()
    future_rows = future_features["year"].gt(2023)
    assert future_rows.any()
    future_features.loc[future_rows, ["recent_share", "age_centered"]] = 1e9
    future = replace(later, features=future_features)

    data = inputs()
    partial = replace(
        data,
        labels={
            name: rows.loc[rows["event_id"].ne("R2019004")] for name, rows in data.labels.items()
        },
    )
    incomplete = build_features(partial, decision_at=DECIDE, mode="complete-coverage")
    incomplete_labels = incomplete.labels.loc[incomplete.labels["year"].eq(2019), "share_bps"]
    assert original_labels.loc[2019, "share_bps"].notna().any()
    assert not incomplete_labels.empty and incomplete_labels.isna().all()
    without_2019 = replace(
        incomplete,
        **{
            name: rows.loc[rows["year"].ne(2019)]
            for name, rows in (
                ("features", incomplete.features),
                ("labels", incomplete.labels),
                ("evidence", incomplete.evidence),
            )
        },
    )
    extreme_incomplete = incomplete.features.copy()
    extreme_incomplete.loc[extreme_incomplete["year"].eq(2019), "recent_share"] = 1e9
    incomplete = replace(incomplete, features=extreme_incomplete)

    for method in ("boosted-share-v1", "blend-share-v1"):
        original = challenger_forecast(method, base, data, scope="backtest")
        changed = challenger_forecast(method, future, inputs(2023), scope="backtest")
        assert original.season == changed.season == 2023
        pd.testing.assert_frame_equal(original.players, changed.players, check_exact=True)
        labeled = challenger_forecast(method, without_2019, partial, scope="backtest")
        unlabeled = challenger_forecast(method, incomplete, partial, scope="backtest")
        pd.testing.assert_frame_equal(labeled.players, unlabeled.players, check_exact=True)

        # An earlier audited outcome change must affect the fit.
        revised = challenger_forecast(
            method, complete_features(2019), inputs(2019), scope="backtest"
        )
        assert not np.allclose(
            original.players["expected_points"], revised.players["expected_points"], equal_nan=True
        )


def matched_panel(training, candidates, *, built=None) -> FeatureBundle:
    """Identical baseline inputs isolate pathway and round-skill evidence from earnings lags."""
    if built is None:
        built = complete_features()
    row = built.features.set_index(KEY).loc[(2023, "p18")].to_dict()
    mask = built.evidence.set_index(KEY).loc[(2023, "p18")].to_dict()
    records = [*training, *((2023, p, cohort, np.nan) for p, cohort in candidates.items())]
    return replace(
        built,
        features=pd.DataFrame([dict(row, year=y, player_id=p, cohort=c) for y, p, c, _ in records]),
        labels=pd.DataFrame(
            [{"year": y, "player_id": p, "share_bps": share} for y, p, _, share in records],
            columns=built.labels.columns,
        ),
        evidence=pd.DataFrame([dict(mask, year=y, player_id=p) for y, p, _, _ in records]),
    )


def test_sparse_rookie_pathway_shrinks_toward_shared_fit():
    training = [
        (year, f"{cohort}-{i}", cohort, share)
        for year in range(2019, 2023)
        for cohort, shares in (
            ("established", [30, 70] * 8),
            ("limited with feeder", [130, 170] * 3),
        )
        for i, share in enumerate(shares)
    ]
    training.append((2022, "one-rookie", "limited other", 150))
    candidates = {
        "sparse": "limited other",
        "observed": "limited with feeder",
        "unseen": "unseen pathway",
        "also-unseen": "another unseen pathway",
    }
    panel = matched_panel(training, candidates)
    events = events_frame(SCOPES["backtest"][1])
    points = by_player(pooled(panel, inputs(), candidates, events))["expected_points"]
    assert points["unseen"] == pytest.approx(points["also-unseen"])
    # Both rookie samples average 150 bps against a large 50 bps reference population.
    assert 0 < points["unseen"] < points["sparse"] < points["observed"]
    assert 30 < 1e4 * points["observed"] / budget(events) < 250

    # Reverse the outcome advantage without changing any preseason inputs or sample sizes.
    reversed_labels = panel.labels.assign(share_bps=200 - panel.labels["share_bps"])
    reversed_panel = replace(panel, labels=reversed_labels)
    reversed_points = by_player(pooled(reversed_panel, inputs(), candidates, events))[
        "expected_points"
    ]
    assert reversed_points["observed"] < reversed_points["sparse"] < reversed_points["unseen"]
    assert reversed_points["unseen"] > points["unseen"]


def skill_training():
    # Every pair has identical preseason inputs. Lower round scores predict higher earnings.
    return [
        (year, player, "limited with feeder", share)
        for year in range(2019, 2023)
        for player, share in zip(ESTABLISHED, [40, 160] * 5, strict=True)
    ]


def test_pooled_share_handles_missing_and_uncertain_skill():
    training = skill_training()
    supplied = {
        "precise-good": (68.0, 0.1),
        "precise-poor": (72.0, 0.1),
        "uncertain-good": (68.0, 6.0),
        "uncertain-poor": (72.0, 6.0),
        "observed-zero": (0.0, 0.1),
    }
    candidates = dict.fromkeys([*supplied, "missing"], "limited with feeder")
    panel = matched_panel(training, candidates)
    events = events_frame(SCOPES["backtest"][1])
    without = by_player(pooled(panel, inputs(), candidates, events))["expected_points"]
    assert np.isfinite(without).all() and without.gt(0).all()

    # Optional estimates use the round-skill stroke scale and name the season they forecast.
    dated = pd.DataFrame(
        [
            (p, y, 68.0 if share == 160 else 72.0, 0.1, f"{y - 1}-12-15")
            for y, p, _, share in training
        ]
        + [(p, 2023, mean, sd, "2022-12-15") for p, (mean, sd) in supplied.items()],
        columns=["player_id", "season", "mean", "sd", "evidence_cutoff"],
    )
    data = replace(inputs(), features={**inputs().features, "round_skill": dated})
    points = by_player(pooled(panel, data, candidates, events))["expected_points"]
    assert np.isfinite(points).all() and points.ge(0).all()
    precise = points["precise-good"] - points["precise-poor"]
    uncertain = points["uncertain-good"] - points["uncertain-poor"]
    assert 0 <= uncertain < precise
    assert points["missing"] != pytest.approx(points["observed-zero"])

    # These revisions are available by the final run or later, but after their rows' cutoffs.
    late = dated.loc[dated["season"].ge(2022)].assign(
        mean=90.0, evidence_cutoff=lambda d: d["season"].astype(str) + "-02-01"
    )
    revised = replace(
        data, features={**data.features, "round_skill": pd.concat([dated, late], ignore_index=True)}
    )
    pd.testing.assert_series_equal(
        by_player(pooled(panel, revised, candidates, events))["expected_points"], points
    )


def test_pooled_backtest_caps_dated_skill_on_later_target_panel():
    panel = build_features(
        inputs(),
        decision_at="2023-12-15T12:00:00-05:00",
        mode="complete-coverage",
        target_season=2024,
    )
    events = events_frame(SCOPES["backtest"][1])
    player = "p01"
    dated = pd.DataFrame(
        [
            (p, y, 68.0 if share == 160 else 72.0, 0.1, f"{y - 1}-12-15")
            for y, p, _, share in skill_training()
        ]
        + [(player, 2023, 68.0, 0.1, "2022-12-15")],
        columns=["player_id", "season", "mean", "sd", "evidence_cutoff"],
    )

    def points(estimates):
        data = replace(inputs(), features={**inputs().features, "round_skill": estimates})
        return by_player(pooled(panel, data, [player], events)).loc[player, "expected_points"]

    original = points(dated)
    revision = dated.iloc[[-1]].assign(mean=82.0)
    eligible = pd.concat([dated, revision.assign(evidence_cutoff="2022-12-20")], ignore_index=True)
    late = pd.concat([dated, revision.assign(evidence_cutoff="2023-07-15")], ignore_index=True)
    earlier = points(eligible)
    assert np.isfinite([original, earlier]).all()
    assert earlier != pytest.approx(original)
    assert points(late) == pytest.approx(original)


def pooled_rounds():
    rows = []
    for year in range(2018, 2022):
        for i, player in enumerate(ESTABLISHED):
            ability = 72 - 4 * (i % 2)
            for circuit, offset in (("KFT", 2), ("PGAT", 0)):
                for rnd, noise in enumerate((-0.5, 0.5), start=1):
                    day, score = f"{year}-11-{10 + rnd}", ability + offset + noise
                    rows.append((player, circuit, day, rnd, score, "prior"))
    for player in ("p18", NEWCOMER):
        rows.extend(
            [
                (player, "KFT", "2022-12-15", 1, 71.0, "graduates-2023"),
                (player, "PGAT", BACKTEST, 1, 69.0, "graduates-2023"),
            ]
        )
    return pd.DataFrame(
        rows, columns=["player_id", "circuit", "round_date", "round", "score", "cohort"]
    ).assign(
        event_id=lambda d: d["circuit"] + "-" + d["round_date"].str[:4],
        course="shared synthetic course",
        round_date=lambda d: pd.to_datetime(d["round_date"]),
        resolved=True,
        state="observed",
    )


def test_pooled_share_excludes_future_and_held_out_evidence():
    events = events_frame(SCOPES["backtest"][1])
    panel, future = complete_features(), complete_features(2023)
    orig_labels, later_labels = (p.labels.set_index(KEY)["share_bps"] for p in (panel, future))
    held_out_shares = [labels.loc[(2023, "p18")] for labels in (orig_labels, later_labels)]
    assert np.isfinite(held_out_shares).all() and held_out_shares[0] != held_out_shares[1]
    before = pooled(panel, inputs(), BACKTEST_CANDIDATES, events)
    after = pooled(future, inputs(2023), BACKTEST_CANDIDATES, events)
    pd.testing.assert_frame_equal(before.players, after.players)
    past = pooled(complete_features(2019), inputs(2019), BACKTEST_CANDIDATES, events)
    assert not np.allclose(
        before.players["expected_points"], past.players["expected_points"], equal_nan=True
    ), "changing complete training seasons must move the fit"

    # One missing board makes the entire season ineligible for training. Retaining its
    # unlabeled rows must behave like removing those rows, including during preprocessing.
    base = inputs()
    partial = replace(
        base,
        labels={
            table: rows.loc[rows["event_id"].ne("R2019004")] for table, rows in base.labels.items()
        },
    )
    incomplete = build_features(partial, decision_at=DECIDE, mode="complete-coverage")
    incomplete_year = incomplete.labels.loc[incomplete.labels["year"].eq(2019), "share_bps"]
    assert not incomplete_year.empty and incomplete_year.isna().all()
    without_2019 = replace(
        incomplete,
        **{
            table: rows.loc[rows["year"].ne(2019)]
            for table, rows in (
                ("features", incomplete.features),
                ("labels", incomplete.labels),
                ("evidence", incomplete.evidence),
            )
        },
    )
    pd.testing.assert_frame_equal(
        pooled(incomplete, partial, BACKTEST_CANDIDATES, events).players,
        pooled(without_2019, partial, BACKTEST_CANDIDATES, events).players,
    )

    candidates = dict.fromkeys(["p18", NEWCOMER, "no-rounds"], "limited with feeder")
    matched = matched_panel(skill_training(), candidates)
    rounds = pooled_rounds()

    def points(observations):
        data = replace(inputs(), features={**inputs().features, "rounds": observations})
        return by_player(pooled(matched, data, candidates, events))["expected_points"]

    held = rounds["cohort"].eq("graduates-2023") & rounds["circuit"].eq("PGAT")
    changed = rounds.assign(score=rounds["score"] + 24 * held)
    # The withheld results identify a different circuit adjustment if admitted to the fit.
    admitted = [
        fit_transfer(r, fit_before="2023-01-02").circuits.loc["PGAT", "offset"]
        for r in (rounds, changed)
    ]
    assert abs(admitted[0] - admitted[1]) > 0.5
    original = points(rounds)
    pd.testing.assert_series_equal(points(changed), original)

    # An admitted preseason score must matter, so ignoring normalized rounds cannot pass.
    earlier = rounds["player_id"].eq("p18") & rounds["circuit"].eq("KFT")
    better = rounds.assign(score=rounds["score"] - 5 * earlier)
    assert points(better)["p18"] > original["p18"]

    # These returning players' scores precede the final decision, but follow every training
    # row's January cutoff. They cannot change the earnings fit via a later skill smoother.
    last_training = rounds["round_date"].dt.year.eq(2021)
    late = rounds.loc[last_training].assign(
        round_date=lambda d: d["round_date"] + pd.DateOffset(years=1),
        event_id=lambda d: d["event_id"] + "-late",
        score=lambda d: 140 - d["score"],
    )
    with_late = points(pd.concat([rounds, late], ignore_index=True))
    assert with_late["no-rounds"] == pytest.approx(original["no-rounds"])


def test_pooled_in_season_forecast_excludes_untagged_graduate_round():
    graduate, returning = "p18", "p01"
    tables = inputs().features
    data = replace(
        inputs(),
        features={
            **tables,
            "graduates": tables["graduates"].loc[tables["graduates"]["player_id"].ne(graduate)],
        },
    )
    built = build_features(
        data,
        decision_at="2023-01-17T12:00:00-05:00",
        mode="complete-coverage",
        target_season=2023,
    )
    candidates = {graduate: "limited with feeder", returning: "established"}
    panel = matched_panel(skill_training(), candidates, built=built)
    events = events_frame(SCOPES["backtest"][1])
    rounds = pooled_rounds()
    own_rounds = rounds["player_id"].eq(graduate)
    in_season = own_rounds & rounds["circuit"].eq("PGAT")
    preseason = own_rounds & rounds["circuit"].eq("KFT")
    rounds.loc[in_season, ["cohort", "round_date"]] = [None, pd.Timestamp("2023-01-16")]

    def points(observations):
        observed = replace(data, features={**data.features, "rounds": observations})
        result = pooled(panel, observed, candidates, events)
        return by_player(result)["expected_points"]

    original = points(rounds)
    better_preseason = points(rounds.assign(score=rounds["score"] - 5 * preseason))
    assert np.isfinite(original).all() and np.isfinite(better_preseason[graduate])
    assert better_preseason[graduate] != pytest.approx(original[graduate])
    changed_outcome = points(rounds.assign(score=rounds["score"] + 24 * in_season))
    pd.testing.assert_series_equal(changed_outcome, original)


# --- packaging -----------------------------------------------------------------------------------

CHILD = r"""
import json
import pickle
import sys

with open(sys.argv[1], "rb") as handle:
    features, inputs, events, candidates = pickle.load(handle)
before = sorted(n for n in sys.modules if n == "fantasygolf" or n.startswith("fantasygolf."))

from fantasygolf.baseline_models import ForecastScope, forecast

scope = ForecastScope(candidates=candidates, events=events)
rows = {}
for method in sys.argv[2:]:
    result = forecast(
        features, method=method, fit_before="2023-12-01", seed=3, inputs=inputs, scope=scope
    )
    rows[method] = [len(result.players), len(result.events)]
print(json.dumps({
    "before": before,
    "modules": {
        name: getattr(module, "__file__", None)
        for name, module in sorted(sys.modules.items())
        if name == "fantasygolf" or name.startswith("fantasygolf.")
    },
    "rows": rows,
}))
"""


def test_forecasts_run_from_the_public_package(tmp_path):
    candidates, events = SCOPES["decision"]
    args = tmp_path / "args.pickle"
    args.write_bytes(pickle.dumps((features(), inputs(), events_frame(events), tuple(candidates))))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(elsewhere),
        "PYTHONPATH": str(SRC),
        "PYTHONNOUSERSITE": "1",
    }
    if "TMPDIR" in os.environ:
        env["TMPDIR"] = os.environ["TMPDIR"]
    done = subprocess.run(
        [sys.executable, "-P", "-c", CHILD, str(args), *METHODS],
        capture_output=True,
        text=True,
        cwd=elsewhere,
        env=env,
        timeout=170,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    data = json.loads(done.stdout.strip().splitlines()[-1])
    modules = data["modules"]
    outside = {
        name: file
        for name, file in modules.items()
        if file is None or not Path(file).resolve().is_relative_to(SRC.resolve())
    }
    assert outside == {}, "modules resolved outside this checkout's src/"
    # Beyond what reading the feature and input bundles needs, the benchmarks are one module.
    assert set(modules) - set(data["before"]) == {"fantasygolf.baseline_models"}
    expected = [len(candidates), len(candidates) * len(events)]
    assert data["rows"] == dict.fromkeys(METHODS, expected)

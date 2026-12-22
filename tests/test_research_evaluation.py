"""Paired, season-blocked scoring of frozen forecasts: `fantasygolf.research_evaluation`.

The contract these tests pin (docs/design.md documents it):

`evaluate(forecasts, outcomes, groups, *, protocol: dict) -> EvaluationReport` scores registered
forecasts against realized outcomes on matched comparison sets. It reads only its arguments.
The inputs are pandas DataFrames; other columns are ignored, and an optional column left out is
missing on every row.

`forecasts`: one row per `method`, `timing`, `evidence`, `season`, `event_id` and `player_id`.

- `method` (str); `kind` (optional, missing means `learned`): `learned` or `uniform_rank`.
- `timing`: `preseason` (made at the draft cutoff) or `diagnostic` (conditional on the declared
  field); `evidence`: `real` (the season's actual entry form) or `proxy`. Rows with different
  labels are never pooled: every report table below keys on both.
- `comparison_key` (str): the registered run's key over its events, purse assumptions and
  weights, groups, scoring and availability filters (`research` writes it to `manifest.json` as
  `comparison_key`). The methods of one `timing`, `evidence` and `season` must share it, else
  `ValueError`; keys may differ between seasons.
- A season row has no `event_id` (a missing value, or no column): `expected_points`, the method's
  season forecast, and optionally its interval `points_lo`, `points_hi`.
- An event row has an `event_id` and the probabilities `p_entry`, `p_cut`, `p_win`, `p_top5`,
  `p_top10`. A missing value or column is unsupported and never scored; 0 is a forecast and is.
- `top_k_ties` (optional): the tie definition the method's top-k forecasts target; a value other
  than the protocol's raises `ValueError`, so definitions are never mixed.

`outcomes`: one row per `season`, `event_id` and `player_id`: `entered`, `made_cut` (bool),
`finish` (position; tied players share the tie's best position, e.g. 4, 4, 4 then 7; missing when
he did not finish, which is outside every top k) and `points` (realized KFGL points at the event).
A player's realized season value is the sum of his `points` over the season's events.

`groups`: one row per `season`, `evidence`, `group` and candidate `player_id` (the entry form of
that evidence label). A player listed twice in a group is one candidate. It may be empty when no
method has season rows.

`protocol`: `top_k_ties` is required, `inclusive_position` or `fractional_slot`; anything else
raises `ValueError`. Win is top 1. `inclusive_position`: the top-k label is 1 when finish <= k.
`fractional_slot`: the t players tied at `finish` share the slots of the top k they occupy, label
= min(max(k - finish + 1, 0), t) / t (three tied for 4th: 2/3 each in the top 5).

Rules:

- Uniform rank: the event rows of a `uniform_rank` method declare each event's field. evaluate
  gives each declared entrant p_win = 1/n, p_top5 = min(5, n)/n and p_top10 = min(10, n)/n, n the
  distinct players declared for that season and event. Its p_entry and p_cut are unsupported:
  uniform ranking is conditional on the declared field, not a participation model.
- Common set: in each `timing` and `evidence`, the methods with season rows are compared on the
  group candidates every one of them forecasts (`expected_points` present). A candidate one of
  them lacks is dropped for all of them and recorded with the methods that lack him.
- Decision: per method and group, the kept candidate with the highest `expected_points`, equal
  forecasts to the lower `player_id`. `points` is his realized season value, `best` the highest
  realized value among the kept candidates, `regret` = best - points.
- Season blocks: a method's season total sums its decisions of the season. Means and standard
  errors are over season totals, se = sample standard deviation (ddof 1) / sqrt(seasons), NaN
  with one season. Groups and candidates are never units.

`EvaluationReport` (a dataclass) holds:

- `protocol`: the protocol as registered.
- `scores`: `method`, `kind`, `timing`, `evidence`, `target`, `metric`, `value`, `n`, `status`.
  The targets `p_entry`, `p_cut`, `p_win`, `p_top5`, `p_top10` have the metrics `brier` (mean of
  (p - y)^2) and `log_loss` (mean of -(y ln p + (1 - y) ln(1 - p))) over the scored rows; the
  target `points` has `mae` and `rmse` (season rows against the realized season value) and
  `coverage` (the share of season rows with points_lo <= realized <= points_hi). Its season rows
  are those of the common set's included candidates only, the candidates the decisions use, so
  every method's points metrics and `n` cover the same players. `status` is `scored`, or
  `unsupported` with `value` NaN and `n` 0 when the method gives no value.
- `probabilities`: each scored probability: `method`, `kind`, `timing`, `evidence`, `season`,
  `event_id`, `player_id`, `target`, `forecast`, `label`.
- `decisions`: `method`, `timing`, `evidence`, `season`, `group`, `player_id`, `points`, `best`,
  `regret`, `candidates` (the kept candidates).
- `common_set`: `timing`, `evidence`, `season`, `group`, `player_id`, `included` (bool),
  `reason` (names the methods without a forecast when excluded).
- `summary`: per `method`, `timing` and `evidence`: `seasons`, `points_mean`, `points_se`,
  `regret_mean`, `regret_se`.
- `pairs`: per `timing`, `evidence` and ordered pair `method` != `versus`: `seasons` (their
  common seasons), `points_diff_mean`, `points_diff_se` of the method's season total minus the
  versus method's.

The fixtures are synthetic and in-memory; expected values come from the rules above.
"""

# noqa: I001 until fantasygolf.research_evaluation exists, ruff files it under third-party.
from __future__ import annotations  # noqa: I001

import math
import statistics

import pandas as pd
import pytest

from fantasygolf.research_evaluation import EvaluationReport, evaluate

INCLUSIVE, FRACTIONAL = "inclusive_position", "fractional_slot"
PROTOCOL = {"top_k_ties": INCLUSIVE}
NO_GROUPS = pd.DataFrame(columns=["season", "evidence", "group", "player_id"])


# ---------------------------------------------------------------- builders


def season_rows(method, season, points, *, timing="preseason", evidence="real", key=None, **cols):
    """Season rows of one method: `points` maps player_id -> expected_points; each of `cols`
    maps player_id -> that column's value."""
    return [
        {
            "method": method,
            "timing": timing,
            "evidence": evidence,
            "season": season,
            "comparison_key": key or f"scope-{season}",
            "player_id": player,
            "expected_points": value,
            **{column: values[player] for column, values in cols.items()},
        }
        for player, value in points.items()
    ]


def event_rows(method, season, event_id, players, *, kind="learned", **probabilities):
    """Diagnostic, real event rows: each of `probabilities` is one value for every player or a
    list in `players` order."""
    rows = []
    for i, player in enumerate(players):
        row = {
            "method": method,
            "kind": kind,
            "timing": "diagnostic",
            "evidence": "real",
            "season": season,
            "comparison_key": f"scope-{season}",
            "event_id": event_id,
            "player_id": player,
        }
        for column, value in probabilities.items():
            row[column] = value[i] if isinstance(value, list) else value
        rows.append(row)
    return rows


def group_rows(season, groups, *, evidence="real"):
    return [
        {"season": season, "evidence": evidence, "group": group, "player_id": player}
        for group, players in groups.items()
        for player in players
    ]


def realized(season, values, *, events=("E1",)):
    """Outcome rows: each player's realized season value split evenly over `events`."""
    return [
        {
            "season": season,
            "event_id": f"{season}-{event}",
            "player_id": player,
            "entered": True,
            "made_cut": True,
            "finish": math.nan,
            "points": value / len(events),
        }
        for player, value in values.items()
        for event in events
    ]


def results(season, event_id, finishes):
    """Outcome rows of one event: `finishes` maps player_id -> position, None for a missed cut."""
    return [
        {
            "season": season,
            "event_id": event_id,
            "player_id": player,
            "entered": True,
            "made_cut": position is not None,
            "finish": math.nan if position is None else float(position),
            "points": 0.0,
        }
        for player, position in finishes.items()
    ]


# ---------------------------------------------------------------- readers


def one(frame: pd.DataFrame, **where) -> pd.Series:
    """The single row of `frame` matching every `column=value` in `where`."""
    mask = pd.Series(True, index=frame.index)
    for column, value in where.items():
        mask &= frame[column].astype(type(value)) == value
    hit = frame.loc[mask]
    assert len(hit) == 1, f"{where}: {len(hit)} rows"
    return hit.iloc[0]


def decision(report, method, season, group, *, timing="preseason", evidence="real"):
    return one(
        report.decisions,
        method=method,
        timing=timing,
        evidence=evidence,
        season=season,
        group=group,
    )


def score(report, method, target, metric):
    return one(report.scores, method=method, target=target, metric=metric)


def probabilities(report, method, event_id, target) -> pd.DataFrame:
    p = report.probabilities
    rows = p.loc[p["method"].eq(method) & p["event_id"].eq(event_id) & p["target"].eq(target)]
    assert rows["player_id"].is_unique, f"{method} {event_id} {target}: a player twice"
    return rows.set_index("player_id")


def se(values) -> float:
    """The season-block standard error of the contract, from hand-listed season totals."""
    return statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else math.nan


def same(actual, expected) -> bool:
    if math.isnan(expected):
        return math.isnan(float(actual))
    return float(actual) == pytest.approx(expected)


# ---------------------------------------------------------------- tests


def test_backtest_reports_paired_points_and_regret():
    # Group 1 realizes 10 for its first candidate and 30 for its second; group 2 7, 12 and 5.
    groups = pd.DataFrame(group_rows(2024, {1: ["p:a", "p:b"], 2: ["p:c", "p:d", "p:e"]}))
    outcomes = pd.DataFrame(
        realized(2024, {"p:a": 10.0, "p:b": 30.0, "p:c": 7.0, "p:d": 12.0, "p:e": 5.0})
    )
    forecasts = pd.DataFrame(
        season_rows("incumbent-v1", 2024, {"p:a": 5, "p:b": 3, "p:c": 1, "p:d": 4, "p:e": 2})
        # Equal forecasts in group 1: the lower player_id, the first candidate.
        + season_rows("event-base-v1", 2024, {"p:a": 2, "p:b": 2, "p:c": 9, "p:d": 8, "p:e": 1})
        + season_rows(
            "earnings-rolling", 2024, {"p:a": 100, "p:b": 99, "p:c": 1, "p:d": 2, "p:e": 3}
        )
    )

    report = evaluate(forecasts, outcomes, groups, protocol=PROTOCOL)

    assert isinstance(report, EvaluationReport)
    for method in ("incumbent-v1", "event-base-v1", "earnings-rolling"):
        row = decision(report, method, 2024, 1)
        assert row["player_id"] == "p:a", method
        assert float(row["points"]) == pytest.approx(10.0), method
        assert float(row["best"]) == pytest.approx(30.0), method
        assert float(row["regret"]) == pytest.approx(20.0), method
        assert int(row["candidates"]) == 2, method
    for player in ("p:a", "p:b"):
        assert bool(one(report.common_set, season=2024, group=1, player_id=player)["included"])

    # Group 2: the methods choose apart, against the same best of the same candidates.
    chosen = {"incumbent-v1": ("p:d", 12.0), "event-base-v1": ("p:c", 7.0)}
    chosen["earnings-rolling"] = ("p:e", 5.0)
    for method, (player, points) in chosen.items():
        row = decision(report, method, 2024, 2)
        assert row["player_id"] == player, method
        assert float(row["points"]) == pytest.approx(points), method
        assert float(row["best"]) == pytest.approx(12.0), method
        assert float(row["regret"]) == pytest.approx(12.0 - points), method
        assert int(row["candidates"]) == 3, method
    assert len(report.decisions) == 6

    # One season block: its total is the sum of the season's decisions.
    totals = {"incumbent-v1": (22.0, 20.0), "event-base-v1": (17.0, 25.0)}
    totals["earnings-rolling"] = (15.0, 27.0)
    for method, (points, regret) in totals.items():
        row = one(report.summary, method=method, timing="preseason", evidence="real")
        assert int(row["seasons"]) == 1, method
        assert float(row["points_mean"]) == pytest.approx(points), method
        assert float(row["regret_mean"]) == pytest.approx(regret), method


def test_uniform_rank_baseline_uses_actual_field_size():
    twelve = [f"p:{i:02d}" for i in range(1, 13)]  # tie-free: p:01 wins, p:12 finishes last
    eight = [f"q:{i:02d}" for i in range(1, 9)]
    outcomes = pd.DataFrame(
        results(2024, "E12", {p: i for i, p in enumerate(twelve, 1)})
        + results(2024, "E8", {p: i for i, p in enumerate(eight, 1)})
    )
    forecasts = pd.DataFrame(
        event_rows("uniform-rank", 2024, "E12", twelve, kind="uniform_rank")
        + event_rows("uniform-rank", 2024, "E8", eight, kind="uniform_rank")
        + event_rows("event-base-v1", 2024, "E12", twelve, p_win=0.05, p_top5=0.4, p_top10=0.7)
    )

    report = evaluate(forecasts, outcomes, NO_GROUPS, protocol=PROTOCOL)

    # The declared field sets n: 12 here, 8 there, never a fixed field size.
    for event, field, n in (("E12", twelve, 12), ("E8", eight, 8)):
        for target, k in (("p_win", 1), ("p_top5", 5), ("p_top10", 10)):
            rows = probabilities(report, "uniform-rank", event, target)
            assert set(rows.index) == set(field), (event, target)
            for player in field:
                assert float(rows.loc[player, "forecast"]) == pytest.approx(min(k, n) / n), (
                    event,
                    target,
                    player,
                )
            assert set(rows["kind"]) == {"uniform_rank"}
    labels = probabilities(report, "uniform-rank", "E12", "p_top5")["label"].astype(float)
    assert labels.sum() == pytest.approx(5.0)
    # A learned method's own probabilities are its own.
    learned = probabilities(report, "event-base-v1", "E12", "p_top5")
    assert learned["forecast"].astype(float).tolist() == pytest.approx([0.4] * 12)
    assert set(learned["kind"]) == {"learned"}

    # Pooled over both events' 20 rows: 5 of 12 and 5 of 8 finished in the top 5.
    brier = (5 * (7 / 12) ** 2 + 7 * (5 / 12) ** 2 + 5 * (3 / 8) ** 2 + 3 * (5 / 8) ** 2) / 20
    top5 = score(report, "uniform-rank", "p_top5", "brier")
    assert (top5["status"], int(top5["n"])) == ("scored", 20)
    assert float(top5["value"]) == pytest.approx(brier)
    assert top5["kind"] == "uniform_rank"
    assert score(report, "event-base-v1", "p_top5", "brier")["kind"] == "learned"
    # Uniform ranking conditions on the field: it is no participation or cut model.
    for target in ("p_entry", "p_cut"):
        for metric in ("brier", "log_loss"):
            row = score(report, "uniform-rank", target, metric)
            assert row["status"] == "unsupported", (target, metric)
            assert math.isnan(float(row["value"])), (target, metric)
            assert int(row["n"]) == 0, (target, metric)


# E1: three players tie for 4th across the top-5 boundary; a missed cut. E2: a tie for the win.
TIED = {"p:1": 1, "p:2": 2, "p:3": 3, "p:4a": 4, "p:4b": 4, "p:4c": 4, "p:7": 7, "p:8": 8}
TIED["p:cut"] = None
WIN_TIE = {"q:1a": 1, "q:1b": 1, "q:3": 3, "q:4": 4, "q:5": 5, "q:6": 6}
BOTH = (INCLUSIVE, FRACTIONAL)
# (event, target) -> {rule: labels in field order}
TIE_LABELS = {
    ("E1", "p_top5"): {
        INCLUSIVE: [1, 1, 1, 1, 1, 1, 0, 0, 0],
        FRACTIONAL: [1, 1, 1, 2 / 3, 2 / 3, 2 / 3, 0, 0, 0],
    },
    ("E1", "p_win"): dict.fromkeys(BOTH, [1, 0, 0, 0, 0, 0, 0, 0, 0]),
    ("E1", "p_top10"): dict.fromkeys(BOTH, [1, 1, 1, 1, 1, 1, 1, 1, 0]),
    ("E2", "p_win"): {INCLUSIVE: [1, 1, 0, 0, 0, 0], FRACTIONAL: [0.5, 0.5, 0, 0, 0, 0]},
    ("E2", "p_top5"): dict.fromkeys(BOTH, [1, 1, 1, 1, 1, 0]),
}


def test_top_k_labels_follow_registered_tie_definition():
    fields = {"E1": list(TIED), "E2": list(WIN_TIE)}
    outcomes = pd.DataFrame(results(2024, "E1", TIED) + results(2024, "E2", WIN_TIE))
    probs = {"p_win": 0.1, "p_top5": 0.5, "p_top10": 0.9}
    forecasts = pd.DataFrame(
        [
            row
            for method in ("event-base-v1", "opportunity-capped-v1")
            for event, field in fields.items()
            for row in event_rows(method, 2024, event, field, **probs)
        ]
    )

    for rule in BOTH:
        report = evaluate(forecasts, outcomes, NO_GROUPS, protocol={"top_k_ties": rule})
        assert report.protocol["top_k_ties"] == rule
        for (event, target), by_rule in TIE_LABELS.items():
            rows = probabilities(report, "event-base-v1", event, target)
            labels = [float(rows.loc[player, "label"]) for player in fields[event]]
            assert labels == pytest.approx(by_rule[rule]), (rule, event, target)

    # The registered definition is required and one of the two.
    for protocol in ({}, {"top_k_ties": "nearest"}):
        with pytest.raises(ValueError):
            evaluate(forecasts, outcomes, NO_GROUPS, protocol=protocol)
    # Forecasts targeting another definition are never scored against this one, nor mixed.
    capped = forecasts["method"].eq("opportunity-capped-v1")
    mixed = forecasts.assign(top_k_ties=capped.map({True: FRACTIONAL, False: INCLUSIVE}))
    fractional = forecasts.assign(top_k_ties=FRACTIONAL)
    for declared, rule in ((mixed, INCLUSIVE), (mixed, FRACTIONAL), (fractional, INCLUSIVE)):
        with pytest.raises(ValueError):
            evaluate(declared, outcomes, NO_GROUPS, protocol={"top_k_ties": rule})
    report = evaluate(fractional, outcomes, NO_GROUPS, protocol={"top_k_ties": FRACTIONAL})
    rows = probabilities(report, "opportunity-capped-v1", "E1", "p_top5")
    assert float(rows.loc["p:4b", "label"]) == pytest.approx(2 / 3)


# season -> group -> realized (x, y) of its two candidates p:<season>-<group>x and ...y.
REAL = {
    2022: {1: (10.0, 30.0), 2: (20.0, 5.0)},
    2023: {1: (40.0, 0.0), 2: (8.0, 8.0)},
    2024: {1: (1.0, 4.0), 2: (6.0, 9.0)},
}
# (timing, evidence) -> method -> (season point totals, season regret totals), season order.
SEASON_TOTALS = {
    ("preseason", "real"): {"m1": ([30, 48, 7], [20, 0, 6]), "m2": ([35, 8, 13], [15, 40, 0])},
    ("preseason", "proxy"): {"m1": ([5], [10]), "m2": ([15], [0])},
    ("diagnostic", "real"): {"m1": ([13], [0]), "m2": ([7], [6])},
}


def candidate(season, group, side):
    return f"p:{season}-{group}{side}"


def test_season_blocks_and_scope_labels_are_preserved():
    groups, outcomes, forecasts = [], [], []
    for season, by_group in REAL.items():
        groups += group_rows(season, {g: [candidate(season, g, s) for s in "xy"] for g in by_group})
        values = {
            candidate(season, g, side): value
            for g, pair in by_group.items()
            for side, value in zip("xy", pair, strict=True)
        }
        # Two event rows per player: his season value is their sum, still one season.
        outcomes += realized(season, values, events=("E1", "E2"))
        # Preseason forecasts on the real form: m1 prefers every x, m2 every y.
        forecasts += season_rows("m1", season, {p: 2.0 if p[-1] == "x" else 1.0 for p in values})
        forecasts += season_rows("m2", season, {p: 1.0 if p[-1] == "x" else 2.0 for p in values})
    # The 2022 form lists one candidate twice: one candidate, not another unit.
    groups += group_rows(2022, {1: [candidate(2022, 1, "x")]})
    # 2024 has a proxy form too, pairing the x candidates and the y candidates.
    x1, y1, x2, y2 = (candidate(2024, g, s) for g, s in ((1, "x"), (1, "y"), (2, "x"), (2, "y")))
    groups += group_rows(2024, {1: [x1, x2], 2: [y1, y2]}, evidence="proxy")
    forecasts += season_rows("m1", 2024, {x1: 2.0, x2: 1.0, y1: 2.0, y2: 1.0}, evidence="proxy")
    forecasts += season_rows("m2", 2024, {x1: 1.0, x2: 2.0, y1: 1.0, y2: 2.0}, evidence="proxy")
    # And diagnostic forecasts of 2024 on the real form, the preferences flipped.
    forecasts += season_rows("m1", 2024, {x1: 1.0, y1: 2.0, x2: 1.0, y2: 2.0}, timing="diagnostic")
    forecasts += season_rows("m2", 2024, {x1: 2.0, y1: 1.0, x2: 2.0, y2: 1.0}, timing="diagnostic")

    report = evaluate(
        pd.DataFrame(forecasts), pd.DataFrame(outcomes), pd.DataFrame(groups), protocol=PROTOCOL
    )

    assert int(decision(report, "m1", 2022, 1)["candidates"]) == 2
    slices = report.decisions.groupby(["timing", "evidence"]).size().to_dict()
    assert slices == {
        ("preseason", "real"): 12,
        ("preseason", "proxy"): 4,
        ("diagnostic", "real"): 4,
    }

    keys = {
        (m, t, e) for m, t, e in report.summary[["method", "timing", "evidence"]].itertuples(False)
    }
    assert keys == {(m, t, e) for (t, e), methods in SEASON_TOTALS.items() for m in methods}
    for (timing, evidence), methods in SEASON_TOTALS.items():
        for method, (points, regret) in methods.items():
            row = one(report.summary, method=method, timing=timing, evidence=evidence)
            where = (method, timing, evidence)
            assert int(row["seasons"]) == len(points), where
            assert float(row["points_mean"]) == pytest.approx(statistics.mean(points)), where
            assert float(row["regret_mean"]) == pytest.approx(statistics.mean(regret)), where
            assert same(row["points_se"], se(points)), (where, row["points_se"], se(points))
            assert same(row["regret_se"], se(regret)), (where, row["regret_se"], se(regret))

    # Paired: per-season differences of the season totals, one unit per season.
    for (timing, evidence), methods in SEASON_TOTALS.items():
        for method, versus in (("m1", "m2"), ("m2", "m1")):
            diffs = [a - b for a, b in zip(methods[method][0], methods[versus][0], strict=True)]
            row = one(report.pairs, method=method, versus=versus, timing=timing, evidence=evidence)
            where = (method, versus, timing, evidence)
            assert int(row["seasons"]) == len(diffs), where
            assert float(row["points_diff_mean"]) == pytest.approx(statistics.mean(diffs)), where
            assert same(row["points_diff_se"], se(diffs)), (where, row["points_diff_se"])


def test_methods_are_compared_on_a_common_candidate_set():
    groups = pd.DataFrame(group_rows(2024, {1: ["p:a", "p:b", "p:c"], 2: ["p:d", "p:e"]}))
    outcomes = pd.DataFrame(
        realized(2024, {"p:a": 10.0, "p:b": 30.0, "p:c": 50.0, "p:d": 8.0, "p:e": 2.0})
    )
    forecasts = pd.DataFrame(
        season_rows("earnings-lag1", 2024, {"p:a": 5, "p:b": 3, "p:c": 9, "p:d": 1, "p:e": 2})
        # No forecast of p:c (missing, as for a candidate outside the cohort), no row for p:e.
        + season_rows("event-base-v1", 2024, {"p:a": 4, "p:b": 6, "p:c": math.nan, "p:d": 3})
    )

    report = evaluate(forecasts, outcomes, groups, protocol=PROTOCOL)

    # method, group -> pick, its points, the best kept, kept candidates
    expected = {
        ("earnings-lag1", 1): ("p:a", 10.0, 30.0, 2),
        ("event-base-v1", 1): ("p:b", 30.0, 30.0, 2),
        ("earnings-lag1", 2): ("p:d", 8.0, 8.0, 1),
        ("event-base-v1", 2): ("p:d", 8.0, 8.0, 1),
    }
    for (method, group), (player, points, best, candidates) in expected.items():
        row = decision(report, method, 2024, group)
        where = (method, group)
        assert row["player_id"] == player, where
        assert float(row["points"]) == pytest.approx(points), where
        assert float(row["best"]) == pytest.approx(best), where
        assert float(row["regret"]) == pytest.approx(best - points), where
        assert int(row["candidates"]) == candidates, where

    for player, included in {"p:a": 1, "p:b": 1, "p:c": 0, "p:d": 1, "p:e": 0}.items():
        row = one(report.common_set, timing="preseason", evidence="real", player_id=player)
        assert bool(row["included"]) is bool(included), player
        if not included:
            assert "event-base-v1" in str(row["reason"]), (player, row["reason"])


def test_mismatched_comparison_keys_are_refused():
    groups, outcomes, forecasts = [], [], []
    for season in (2023, 2024):
        a, b = f"p:{season}a", f"p:{season}b"
        groups += group_rows(season, {1: [a, b]})
        outcomes += realized(season, {a: 10.0, b: 30.0})
        forecasts += season_rows("incumbent-v1", season, {a: 2.0, b: 1.0})
        forecasts += season_rows("earnings-rolling", season, {a: 1.0, b: 2.0})
    forecasts, outcomes, groups = map(pd.DataFrame, (forecasts, outcomes, groups))

    # Keys differ between seasons and agree within each: the methods are matched.
    report = evaluate(forecasts, outcomes, groups, protocol=PROTOCOL)
    assert len(report.decisions) == 4

    # One method priced 2024 under another scope (another purse assumption): refused.
    other = forecasts["method"].eq("earnings-rolling") & forecasts["season"].eq(2024)
    mismatched = forecasts.assign(
        comparison_key=forecasts["comparison_key"].mask(other, "scope-2024-other-purse")
    )
    with pytest.raises(ValueError):
        evaluate(mismatched, outcomes, groups, protocol=PROTOCOL)


def test_unsupported_probabilities_are_not_zero_probabilities():
    field = ["p:1", "p:2", "p:3", "p:4"]
    outcomes = pd.DataFrame(results(2024, "E1", {"p:1": 1, "p:2": 2, "p:3": None, "p:4": None}))
    forecasts = pd.DataFrame(
        # A supported zero win probability for three of four, and no cut model at all.
        event_rows("m1", 2024, "E1", field, p_win=[0.5, 0.0, 0.0, 0.0], p_cut=math.nan)
        # No win model, and a supported zero cut probability for the two who missed it.
        + event_rows("m2", 2024, "E1", field, p_win=math.nan, p_cut=[0.75, 0.75, 0.0, 0.0])
    ).drop(columns="kind")

    report = evaluate(forecasts, outcomes, NO_GROUPS, protocol=PROTOCOL)

    win = score(report, "m1", "p_win", "brier")
    assert (win["status"], int(win["n"]), win["kind"]) == ("scored", 4, "learned")
    assert float(win["value"]) == pytest.approx(0.25 / 4)
    loss = score(report, "m1", "p_win", "log_loss")
    assert float(loss["value"]) == pytest.approx(math.log(2) / 4, abs=1e-9)
    cut = score(report, "m2", "p_cut", "brier")
    assert (cut["status"], int(cut["n"])) == ("scored", 4)
    assert float(cut["value"]) == pytest.approx(2 * 0.25**2 / 4)

    for method, target in (("m1", "p_cut"), ("m1", "p_top5"), ("m2", "p_win"), ("m2", "p_entry")):
        row = score(report, method, target, "brier")
        assert row["status"] == "unsupported", (method, target)
        assert math.isnan(float(row["value"])), (method, target)
        assert int(row["n"]) == 0, (method, target)
    p = report.probabilities
    assert not (p["method"].eq("m1") & p["target"].eq("p_cut")).any(), "missing scored as 0"
    assert (p["method"].eq("m1") & p["target"].eq("p_win")).sum() == 4


def test_payout_errors_and_interval_coverage():
    groups = pd.DataFrame(group_rows(2024, {1: ["p:a", "p:b"], 2: ["p:c", "p:d"]}))
    outcomes = pd.DataFrame(realized(2024, {"p:a": 10.0, "p:b": 30.0, "p:c": 0.0, "p:d": 20.0}))
    forecasts = pd.DataFrame(
        # Errors 2, -10, 2, 6; the intervals hold p:a and p:b, not p:c (0) or p:d (20).
        season_rows(
            "incumbent-v1",
            2024,
            {"p:a": 12.0, "p:b": 20.0, "p:c": 2.0, "p:d": 26.0},
            points_lo={"p:a": 5.0, "p:b": 25.0, "p:c": 1.0, "p:d": 21.0},
            points_hi={"p:a": 15.0, "p:b": 35.0, "p:c": 5.0, "p:d": 30.0},
        )
        # Errors 0, 0, 5, 0 and no interval.
        + season_rows("earnings-lag1", 2024, {"p:a": 10.0, "p:b": 30.0, "p:c": 5.0, "p:d": 20.0})
    )

    report = evaluate(forecasts, outcomes, groups, protocol=PROTOCOL)

    expected = {
        ("incumbent-v1", "mae"): 20 / 4,
        ("incumbent-v1", "rmse"): math.sqrt((4 + 100 + 4 + 36) / 4),
        ("incumbent-v1", "coverage"): 2 / 4,
        ("earnings-lag1", "mae"): 5 / 4,
        ("earnings-lag1", "rmse"): math.sqrt(25 / 4),
    }
    for (method, metric), value in expected.items():
        row = score(report, method, "points", metric)
        assert (row["status"], int(row["n"])) == ("scored", 4), (method, metric)
        assert float(row["value"]) == pytest.approx(value), (method, metric)
    no_interval = score(report, "earnings-lag1", "points", "coverage")
    assert no_interval["status"] == "unsupported"
    assert math.isnan(float(no_interval["value"])), "no interval is not zero coverage"
    assert int(no_interval["n"]) == 0


def test_payout_errors_use_the_common_candidate_set():
    groups = pd.DataFrame(
        group_rows(2023, {1: ["p:a", "p:c"]})
        + group_rows(2024, {1: ["p:a", "p:b", "p:c"], 2: ["p:d", "p:e", "p:f"]})
    )
    outcomes = pd.DataFrame(
        realized(2023, {"p:a": 20.0, "p:c": 5.0})
        + realized(2024, {"p:a": 10.0, "p:b": 30.0, "p:c": 50.0, "p:d": 8.0, "p:e": 2.0})
        + realized(2024, {"p:f": 40.0})
    )
    forecasts = pd.DataFrame(
        # 2023: both methods forecast both candidates, p:c included this season.
        season_rows(
            "incumbent-v1",
            2023,
            {"p:a": 24.0, "p:c": 5.0},
            points_lo={"p:a": 20.0, "p:c": 10.0},
            points_hi={"p:a": 30.0, "p:c": 20.0},
        )
        + season_rows(
            "earnings-rolling",
            2023,
            {"p:a": 20.0, "p:c": 1.0},
            points_lo={"p:a": 0.0, "p:c": 0.0},
            points_hi={"p:a": 10.0, "p:c": 10.0},
        )
        # 2024: incumbent forecasts p:c and p:e far off, and has no row for p:f.
        + season_rows(
            "incumbent-v1",
            2024,
            {"p:a": 12.0, "p:b": 26.0, "p:c": 150.0, "p:d": 8.0, "p:e": 62.0},
            points_lo={"p:a": 5.0, "p:b": 31.0, "p:c": 40.0, "p:d": 0.0, "p:e": 0.0},
            points_hi={"p:a": 15.0, "p:b": 40.0, "p:c": 60.0, "p:d": 5.0, "p:e": 5.0},
        )
        # earnings-rolling leaves p:c missing (no recent earnings), has no row for p:e and
        # forecasts p:f far off.
        + season_rows(
            "earnings-rolling",
            2024,
            {"p:a": 7.0, "p:b": 30.0, "p:c": math.nan, "p:d": 14.0, "p:f": 0.0},
            points_lo={"p:a": 0.0, "p:b": 25.0, "p:c": math.nan, "p:d": 10.0, "p:f": 30.0},
            points_hi={"p:a": 20.0, "p:b": 35.0, "p:c": math.nan, "p:d": 20.0, "p:f": 50.0},
        )
    )

    report = evaluate(forecasts, outcomes, groups, protocol=PROTOCOL)

    # (season, player) -> the method without a forecast, None when included.
    lacking = {
        (2023, "p:a"): None,
        (2023, "p:c"): None,
        (2024, "p:a"): None,
        (2024, "p:b"): None,
        (2024, "p:c"): "earnings-rolling",
        (2024, "p:d"): None,
        (2024, "p:e"): "earnings-rolling",
        (2024, "p:f"): "incumbent-v1",
    }
    for (season, player), method in lacking.items():
        row = one(report.common_set, season=season, player_id=player)
        assert bool(row["included"]) is (method is None), (season, player)
        if method is not None:
            assert method in str(row["reason"]), (season, player, row["reason"])

    # Included: 2023 p:a, p:c; 2024 p:a, p:b, p:d. Errors over them only:
    # incumbent-v1 4, 0, 2, -4, 0 (not 100 on p:c or 60 on p:e of 2024), intervals holding
    # 2023 p:a and 2024 p:a; earnings-rolling 0, -4, -3, 0, 6 (not -40 on p:f), intervals
    # holding 2023 p:c, 2024 p:a and p:b.
    expected = {
        ("incumbent-v1", "mae"): 10 / 5,
        ("incumbent-v1", "rmse"): math.sqrt((16 + 0 + 4 + 16 + 0) / 5),
        ("incumbent-v1", "coverage"): 2 / 5,
        ("earnings-rolling", "mae"): 13 / 5,
        ("earnings-rolling", "rmse"): math.sqrt((0 + 16 + 9 + 0 + 36) / 5),
        ("earnings-rolling", "coverage"): 3 / 5,
    }
    for (method, metric), value in expected.items():
        row = score(report, method, "points", metric)
        assert (row["status"], int(row["n"])) == ("scored", 5), (method, metric, int(row["n"]))
        assert float(row["value"]) == pytest.approx(value), (method, metric, row["value"])


def test_rookie_diagnostics_keep_training_defined_groups():
    season = 2024
    pooled, boosted, blend = "pooled-share-v1", "boosted-share-v1", "blend-share-v1"
    groups = pd.DataFrame(group_rows(season, {1: ["p:a", "p:b", "p:c"], 2: ["p:d"]}))
    outcomes = pd.DataFrame(realized(season, {"p:a": 10, "p:b": 30, "p:c": 80, "p:d": 90}))
    forecasts = pd.DataFrame(
        season_rows(pooled, season, {"p:a": 8, "p:b": 34, "p:c": 500, "p:d": 900})
        + season_rows(boosted, season, {"p:a": 16, "p:b": 26, "p:c": math.nan, "p:d": 90})
        + season_rows(blend, season, {"p:a": 12, "p:b": 30, "p:c": math.nan, "p:d": 495})
    )
    # Preseason membership overlaps. The biggest realized earner is outside all three cohorts.
    membership = {
        "limited history": ["p:a", "p:b", "p:c"],
        "extreme input": ["p:a", "p:c"],
        "feeder": ["p:c"],
    }
    block = {"season": season, "timing": "preseason"}
    cohorts = pd.DataFrame(
        [
            dict(block, evidence="real", cohort=cohort, player_id=player)
            for cohort, players in membership.items()
            for player in players
        ]
        + [dict(block, evidence="proxy", cohort="feeder", player_id="p:a")]
    )

    report = evaluate(forecasts, outcomes, groups, protocol=PROTOCOL, cohorts=cohorts)

    excluded = one(report.common_set, season=season, player_id="p:c")
    assert not bool(excluded["included"])
    assert all(method in excluded["reason"] for method in (boosted, blend))
    cohort_scores = report.cohort_scores
    assert cohort_scores is not None
    cohort_scores = cohort_scores.loc[cohort_scores["evidence"].eq("real")]
    # The limited-history errors are (-2, +4), (+6, -4) and (+2, 0) after matching.
    for method, (mae, mse, tail_error) in {
        pooled: (3, 10, 2),
        boosted: (5, 26, 6),
        blend: (1, 2, 2),
    }.items():
        for cohort, metric, n, expected in (
            ("limited history", "mae", 2, mae),
            ("limited history", "rmse", 2, math.sqrt(mse)),
            ("extreme input", "mae", 1, tail_error),
        ):
            row = one(cohort_scores, method=method, cohort=cohort, metric=metric)
            assert (row["status"], int(row["n"])) == ("scored", n)
            assert float(row["value"]) == pytest.approx(expected)
        calibration = score(report, method, "points", "coverage")
        assert (calibration["status"], int(calibration["n"])) == ("unsupported", 0)
        assert pd.isna(calibration["value"])
    assert report.reliability.empty

    # On the common extreme-input cohort only p:a survives. Boosted overshoots and pooled
    # undershoots. The much larger errors of the excluded p:c and nonmember p:d cannot count.
    tail = cohort_scores.loc[
        cohort_scores["cohort"].eq("extreme input")
        & cohort_scores["metric"].str.contains("overpredict", case=False)
    ]
    assert set(tail["method"]) == {pooled, boosted, blend}, "missing tail overprediction by method"
    assert tail["n"].eq(1).all()
    assert tail.loc[tail["method"].eq(pooled), "value"].le(0).all()
    assert tail.loc[tail["method"].isin([boosted, blend]), "value"].gt(0).all()

    feeder = cohort_scores.loc[cohort_scores["cohort"].eq("feeder")]
    assert set(feeder["method"]) == {pooled, boosted, blend}
    assert feeder["status"].eq("unsupported").all()
    assert feeder["n"].eq(0).all() and feeder["value"].isna().all()

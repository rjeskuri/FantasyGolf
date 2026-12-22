"""Synthetic contracts for payout and interval metrics on one registered comparison set."""

import math

import pandas as pd
import pytest

EVENT, PL, ROUND = "event-base-v1", "pl", "round-score-v1"
RANK, MISSING = "rank-only", "missing-run"
EVENT_KEYS = ["event_id", "player_id"]


def forecast_frame(columns, rows, *, timing="preseason"):
    return pd.DataFrame(rows, columns=["method", *columns]).assign(
        season=2026, comparison_key="synthetic-scope", timing=timing, evidence="real"
    )


def outcome_frame(columns, rows):
    return pd.DataFrame(rows, columns=[*EVENT_KEYS, *columns]).assign(season=2026)


def compare(
    forecasts, outcomes, *, level=0.8, players=None, timing="preseason", population="archived"
):
    from fantasygolf.comparison_metrics import evaluate_comparison_metrics

    report = evaluate_comparison_metrics(
        forecasts,
        outcomes,
        interval_level=level,
        timing=timing,
        population=population,
        players=players,
    )
    methods = set(forecasts["method"])
    payout, intervals = report.payout_errors, report.interval_coverage
    assert len(payout) == 2 * len(methods)
    assert set(zip(payout["method"], payout["metric"], strict=True)) == {
        (method, metric) for method in methods for metric in ("mae", "rmse")
    }
    assert len(intervals) == len(methods)
    assert set(intervals["method"]) == methods
    if level is None:
        assert intervals["interval_level"].isna().all()
    else:
        assert intervals["interval_level"].eq(level).all()
    for frame in (payout, intervals):
        assert frame["timing"].eq(timing).all()
        assert frame["population"].eq(population).all()
    return payout.set_index(["method", "metric"]), intervals.set_index("method")


def assert_metric(row, n, value=math.nan):
    assert row["n"] == n
    if n == 0:
        assert row["status"] == "unsupported"
        assert math.isnan(row["value"])
    else:
        assert row["status"] == "scored"
        assert row["value"] == pytest.approx(value)


@pytest.mark.parametrize(
    ("players", "n", "absolute_errors", "squared_errors"),
    [
        (None, 3, (35, 20, 20), (525, 400, 200)),
        ({"ace"}, 2, (30, 20, 10), (500, 400, 100)),
    ],
    ids=["all-players", "eligible-cohort"],
)
def test_official_payout_errors_use_matched_event_player_keys(
    players, n, absolute_errors, squared_errors
):
    # Three matched keys: ace in two events (including a real zero) and a $5 missed-cut payment.
    # The unmatched keys cover absent truth, non-finite truth/forecasts, and a method-only player.
    forecasts = forecast_frame(
        [*EVENT_KEYS, "expected_official_usd"],
        [
            (method, event, player, estimate)
            for event, player, event_dollars, pl_dollars, round_dollars in [
                ("open", "ace", 110, 80, 100),
                ("invitational", "ace", 20, 0, 10),
                ("open", "cut", 0, 5, 15),
                ("open", "absent", 900, 900, 900),
                ("open", "unknown", 900, 900, 900),
                ("open", "nonfinite", 900, 900, 900),
                ("open", "no-estimate", 900, math.nan, 900),
                ("open", "nonfinite-estimate", 900, 900, math.inf),
            ]
            for method, estimate in (
                (EVENT, event_dollars),
                (PL, pl_dollars),
                (ROUND, round_dollars),
            )
        ]
        + [(EVENT, "open", "extra", 900), (PL, "invitational", "extra", 900)],
        timing="diagnostic",
    )
    forecasts = pd.concat(
        [
            forecasts,
            forecast_frame([*EVENT_KEYS, "p_top5"], [(RANK, "open", "ace", 0.6)]).assign(
                timing="diagnostic"
            ),
            pd.DataFrame({"method": [MISSING]}),
        ],
        ignore_index=True,
    ).assign(official_usd=800, bonus_usd=400, eligible_usd=60, expected_points=36)
    outcomes = outcome_frame(
        ["official_usd", "bonus_usd", "eligible_usd", "points"],
        [
            ("open", "ace", 100, 400, 100, 60),
            ("invitational", "ace", 0, 200, 0, 0),
            ("open", "cut", 5, 0, 0, 0),
            ("open", "unknown", math.nan, 10, 100, 60),
            ("open", "nonfinite", math.inf, 0, 50, 30),
            ("open", "no-estimate", 50, 0, 50, 30),
            ("open", "nonfinite-estimate", 50, 0, 50, 30),
            ("open", "extra", 50, 0, 50, 30),
            ("invitational", "extra", 60, 0, 60, 36),
        ],
    )

    payout, intervals = compare(
        forecasts, outcomes, players=players, timing="diagnostic", population="portable"
    )

    for method, absolute, squared in zip(
        (EVENT, PL, ROUND), absolute_errors, squared_errors, strict=True
    ):
        assert_metric(payout.loc[(method, "mae")], n, absolute / n)
        assert_metric(payout.loc[(method, "rmse")], n, math.sqrt(squared / n))
    for method in (RANK, MISSING):
        assert_metric(payout.loc[(method, "mae")], 0)
        assert_metric(payout.loc[(method, "rmse")], 0)
    for _, row in intervals.iterrows():
        assert_metric(row, 0)


@pytest.mark.parametrize("level", [0.8, None], ids=["declared-level", "unknown-level"])
def test_season_coverage_matches_usable_bounds_at_the_declared_level(level):
    # Actual season points: ace 18, rookie 30, no-start 0. The incomplete player's ledger
    # rows establish only a partial total of 5. The eligible cohort excludes extra.
    bounds = [
        ("ace", (18, 25), (10, 18), 0.8),
        ("rookie", (20, 29), (0, 25), 0.8),
        ("no-start", (-5, 0), (1, 5), 0.8),
        ("incomplete", (5, 5), (5, 5), 0.8),
        ("extra", (40, 50), (40, 50), 0.8),
        ("partial", (0, 2), (0, math.nan), 0.8),
        ("no-lower", (0, 2), (math.nan, 2), 0.8),
        ("reversed", (0, 2), (2, 1), 0.8),
        ("unbounded", (0, 2), (0, math.inf), 0.8),
        ("wrong-level", (0, 2), (0, 2), 0.9),
    ]
    forecasts = forecast_frame(
        [*EVENT_KEYS, "points_lo", "points_hi", "interval_level"],
        [(PL, None, player, *legacy, None) for player, legacy, _, _ in bounds]
        + [(EVENT, None, player, *declared, nominal) for player, _, declared, nominal in bounds]
        + [(PL, None, "pl-only", 0, 2, None), (ROUND, None, "ace", 0, 50, 0.9)]
        # Event bounds do not declare a season forecast. Nor do season bounds supply dollar keys.
        + [(EVENT, "open", "pl-only", 0, 2, 0.8)],
    )
    forecasts = pd.concat(
        [
            forecasts,
            forecast_frame([*EVENT_KEYS, "expected_points"], [(RANK, None, "ace", 18)]),
            forecast_frame([*EVENT_KEYS, "expected_official_usd"], [(PL, "open", "ace", 8)]),
            pd.DataFrame({"method": [MISSING]}),
        ],
        ignore_index=True,
    )
    outcomes = outcome_frame(
        ["points", "official_usd"],
        [
            ("open", "ace", 6, 10),
            ("invitational", "ace", 12, 20),
            ("open", "rookie", 30, 50),
            ("open", "incomplete", 5, 5),
            ("invitational", "incomplete", math.nan, 2),
            ("open", "extra", 45, 75),
        ],
    )
    eligible = {player for player, *_ in bounds} | {"pl-only"}
    eligible.remove("extra")

    payout, intervals = compare(forecasts, outcomes, level=level, players=eligible)

    if level is None:
        for method in (PL, EVENT):
            assert_metric(intervals.loc[method], 0)
    else:
        assert_metric(intervals.loc[PL], 3, 2 / 3)
        assert_metric(intervals.loc[EVENT], 3, 1 / 3)
    for method in (ROUND, RANK, MISSING):
        assert_metric(intervals.loc[method], 0)
    for metric in ("mae", "rmse"):
        assert_metric(payout.loc[(PL, metric)], 1, 2)
        for method in (EVENT, ROUND, RANK, MISSING):
            assert_metric(payout.loc[(method, metric)], 0)


@pytest.mark.parametrize("mask", ["none", "cohort", "outcome"])
def test_disjoint_support_never_collapses_to_a_single_method(mask):
    forecasts = forecast_frame(
        [*EVENT_KEYS, "expected_official_usd", "points_lo", "points_hi"],
        [
            (EVENT, "open", "ace", 10, None, None),
            (PL, "open", "rookie", 20, None, None),
            (EVENT, None, "ace", None, 0, 15),
            (PL, None, "rookie", None, 0, 15),
        ],
    )
    outcomes = outcome_frame(
        ["official_usd", "points"],
        [("open", "ace", 15, 9), ("open", "rookie", 20, 12)],
    )
    if mask == "outcome":
        outcomes.loc[outcomes["player_id"].eq("rookie"), ["official_usd", "points"]] = math.nan

    payout, intervals = compare(forecasts, outcomes, players={"ace"} if mask == "cohort" else None)

    for frame in (payout, intervals):
        for _, row in frame.iterrows():
            assert_metric(row, 0)


def test_legacy_bounds_can_score_when_dollar_columns_are_absent():
    forecasts = forecast_frame(
        [*EVENT_KEYS, "points_lo", "points_hi"],
        [(PL, None, "ace", 4, 14), (PL, None, "rookie", 4, 14)],
    )
    outcomes = outcome_frame(["points"], [("open", "ace", 6), ("open", "rookie", 18)])

    payout, intervals = compare(forecasts, outcomes, level=0.9)

    assert_metric(intervals.loc[PL], 2, 0.5)
    for _, row in payout.iterrows():
        assert_metric(row, 0)


def test_pending_scoped_event_leaves_only_event_metrics_when_seasons_are_withheld():
    # The caller has outcomes for open only and therefore withholds all season forecasts.
    forecasts = forecast_frame(
        [*EVENT_KEYS, "expected_official_usd", "expected_points"],
        [(EVENT, "open", "ace", 10, 6), (EVENT, "invitational", "ace", 20, 12)],
    )
    outcomes = outcome_frame(["official_usd", "points"], [("open", "ace", 15, 9)])

    payout, intervals = compare(forecasts, outcomes)

    assert_metric(payout.loc[(EVENT, "mae")], 1, 5)
    assert_metric(payout.loc[(EVENT, "rmse")], 1, 5)
    assert_metric(intervals.loc[EVENT], 0)

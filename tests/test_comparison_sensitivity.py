"""Replay fictional v1 calendar and purse registrations through the standalone API."""

import pandas as pd
import pytest

DRAW_KEY = ["seed", "draw_id", "event_id", "player_id"]
PICK_KEY = ["comparison_set", "scenario", "group"]
SCENARIOS = {"base", "larger_purse", "moved_rival"}
EVENTS = ("open", "rival")
PAYOUTS = {1: 60, 2: 30, 3: 10}
EVENT_WEIGHT = 2


def registration(comparison_set, capacity):
    return {
        "comparison_set": comparison_set,
        "simulator": "plackett-luce-v1",
        "seed": 29,
        "draws": 24,
        "choice_weights": "choice-weights.csv",
        "no_start_weight": 0,
        "strengths": "strengths.csv",
        "events": [
            {
                "event_id": event,
                "week": "2026-02-02",
                "capacity": capacity,
                "purse_usd": 100,
                "rules": {
                    "version": "synthetic",
                    "event_class": "regular",
                    "weights": {"regular": EVENT_WEIGHT},
                },
                "paid_schedule": [
                    {
                        "kind": "position",
                        "position": position,
                        "amount_usd": amount,
                        "evidence": "fixture",
                    }
                    for position, amount in PAYOUTS.items()
                ],
            }
            for event in EVENTS
        ],
        "scenarios": {
            "base": {},
            "larger_purse": {"open": {"purse_usd": 150}},
            "moved_rival": {"rival": {"week": "2026-02-09"}},
        },
    }


def csv_reader(root, spec, weights, strengths):
    tables = {
        spec["choice_weights"]: pd.DataFrame(weights, columns=["player_id", "event_id", "weight"]),
        spec["strengths"]: pd.DataFrame(strengths, columns=["player_id", "strength"]),
    }
    for path, table in tables.items():
        table.to_csv(root / path, index=False)

    def read_csv(path, required=()):
        assert set(tables[str(path)]).issubset(required)
        return pd.read_csv(root / path)

    return read_csv


def replay(spec, read_csv, groups):
    from fantasygolf.comparison_sensitivity import replay_sensitivity

    return replay_sensitivity(spec, read_csv, groups)


@pytest.fixture
def overlapping_schedule(tmp_path):
    players = [f"syn-sim-{i}" for i in range(8)]
    spec = registration("archived-real", len(players))
    read_csv = csv_reader(
        tmp_path,
        spec,
        [(player, event, 1.0) for player in players for event in EVENTS],
        list(zip(players, range(1, 9), strict=True)),
    )
    groups = pd.DataFrame({"group": [1] * len(players), "player_id": players})
    return spec, read_csv, groups


def test_schedule_and_purse_sensitivity_use_aligned_draws(overlapping_schedule):
    spec, _, groups = overlapping_schedule
    draws, _ = replay(*overlapping_schedule)
    assert set(draws["comparison_set"]) == {spec["comparison_set"]}
    assert set(draws["scenario"]) == SCENARIOS
    scenarios = {
        name: frame.set_index(DRAW_KEY, verify_integrity=True).sort_index()
        for name, frame in draws.groupby("scenario")
    }
    base, larger, moved = (scenarios[name] for name in ("base", "larger_purse", "moved_rival"))
    for frame in scenarios.values():
        assert set(frame.index.get_level_values("seed")) == {spec["seed"]}
        assert set(frame.index.get_level_values("draw_id")) == set(range(spec["draws"]))
        assert set(frame.index.get_level_values("event_id")) == set(EVENTS)
        assert set(frame.index.get_level_values("player_id")) == set(groups["player_id"])

    pd.testing.assert_index_equal(base.index, larger.index)
    pd.testing.assert_series_equal(base["position"], larger["position"])
    open_rows = base.index.get_level_values("event_id") == "open"
    assert (base.loc[open_rows, "points"] > 0).any()
    assert (base.loc[~open_rows, "points"] > 0).any()
    base_usd = base["position"].map(PAYOUTS).fillna(0)
    factor = pd.Series(1.0, index=base.index).mask(open_rows, 1.5)
    for column, expected in [("eligible_usd", base_usd), ("points", base_usd * EVENT_WEIGHT)]:
        pd.testing.assert_series_equal(base[column], expected, check_names=False, check_dtype=False)
        pd.testing.assert_series_equal(
            larger[column], expected * factor, check_names=False, check_dtype=False
        )

    # One start per draw and player in the overlapping week, two after the move.
    scenario_player = ["seed", "draw_id", "player_id"]
    base_starts = base.groupby(scenario_player).size()
    moved_starts = moved.groupby(scenario_player).size()
    assert len(base_starts) == spec["draws"] * len(groups)
    assert base_starts.eq(1).all()
    pd.testing.assert_series_equal(moved_starts, 2 * base_starts)
    assert base.index.difference(moved.index).empty


def test_seeded_sensitivity_outputs_are_repeatable(overlapping_schedule):
    first = replay(*overlapping_schedule)
    again = replay(*overlapping_schedule)
    for left, right in zip(first, again, strict=True):
        pd.testing.assert_frame_equal(left, right, check_exact=True)


@pytest.fixture
def solo_starts(tmp_path):
    spec = registration("synthetic-picks", capacity=1)
    spec["events"][1]["rules"]["weights"]["regular"] = 2.5
    spec["scenarios"]["smaller_rival_purse"] = {"rival": {"purse_usd": 60}}
    read_csv = csv_reader(
        tmp_path,
        spec,
        [("syn-open", "open", 1.0), ("syn-rival", "rival", 1.0)],
        [("syn-open", 1.0), ("syn-rival", 1.0)],
    )
    groups = pd.DataFrame(
        [(7, "syn-open"), (7, "syn-rival"), (11, "syn-idle-z"), (11, "syn-idle-a")],
        columns=["group", "player_id"],
    )
    return spec, read_csv, groups


def test_scenario_picks_compare_legal_reselection_with_holding_base(solo_starts):
    spec, _, _ = solo_starts
    _, picks = replay(*solo_starts)
    # Solo winners earn $60 at base. Open pays 2 points per dollar and rival 2.5.
    # A $150 open purse pays its winner $90, enough to overtake the base rival pick.
    # With a $60 rival purse, holding the rival earns $36 * 2.5 = 90 points.
    expected = pd.DataFrame(
        [
            ("base", 7, "syn-rival", 150, "syn-rival", 150, 0, False),
            ("larger_purse", 7, "syn-open", 180, "syn-rival", 150, 30, True),
            ("moved_rival", 7, "syn-rival", 150, "syn-rival", 150, 0, False),
            ("smaller_rival_purse", 7, "syn-open", 120, "syn-rival", 90, 30, True),
            # Neither player in group 11 ever starts. Use lexicographic player_id for the tie.
            *((name, 11, "syn-idle-a", 0, "syn-idle-a", 0, 0, False) for name in spec["scenarios"]),
        ],
        columns=[
            "scenario",
            "group",
            "player_id",
            "expected_points",
            "base_player_id",
            "hold_expected_points",
            "modelled_gain",
            "changed",
        ],
    ).assign(comparison_set=spec["comparison_set"])
    expected = expected.set_index(PICK_KEY).sort_index()
    actual = picks.set_index(PICK_KEY, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)


def test_pick_expectations_include_draws_with_no_starters(solo_starts):
    spec, read_csv, groups = solo_starts
    spec = {**spec, "no_start_weight": 1}
    draws, picks = replay(spec, read_csv, groups)
    base = draws.loc[draws["scenario"].eq("base")]
    # Equal weights for each solo start and rest produce both starts and wholly empty draws.
    assert 0 < base["draw_id"].nunique() < spec["draws"]
    starts = base.groupby("player_id")["draw_id"].nunique()
    assert 0 < starts["syn-open"] < spec["draws"]
    assert 0 < starts["syn-rival"] < spec["draws"]
    totals = {"syn-open": starts["syn-open"] * 120, "syn-rival": starts["syn-rival"] * 150}
    winner = min(totals, key=lambda player: (-totals[player], player))
    pick = picks.set_index(PICK_KEY, verify_integrity=True).loc[(spec["comparison_set"], "base", 7)]
    assert pick["player_id"] == winner
    assert pick["expected_points"] == pytest.approx(totals[winner] / spec["draws"])

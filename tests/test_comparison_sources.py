"""Synthetic tests for the added-round audit of a registered comparison set."""

from io import BytesIO
from math import sqrt

import pandas as pd
import pytest

ROUND_COLUMNS = "player_id,resolved,circuit,event_id,round,round_date,score,state,cohort\n"
BASE = """\
syn-bridge,True,PGAT,home,1,2025-10-01,70,observed,extreme_rookie
syn-veteran,True,PGAT,home,1,2025-10-01,73,observed,extreme_rookie
syn-veteran,True,PGAT,home,2,2025-10-02,99,unavailable,extreme_rookie
syn-rookie,False,PGAT,home,1,2025-10-01,65,observed,veteran
"""
ADDED = """\
syn-bridge,True,SYN,away,1,2025-10-08,76,observed,extreme_rookie
syn-rookie,True,SYN,away,1,2025-10-08,66,observed,veteran
syn-rookie,True,SYN,away,2,2025-10-09,68,observed,veteran
syn-rookie,True,SYN,away,3,2025-10-10,,observed,veteran
syn-rookie,False,SYN,away,4,2025-10-11,90,observed,veteran
syn-rookie,maybe,SYN,another,1,2025-10-12,91,observed,veteran
syn-rookie,,SYN,another,2,2025-10-13,92,observed,veteran
syn-veteran,True,MISSING,missing,1,2025-10-08,,unavailable,extreme_rookie
syn-veteran,False,UNVERIFIED,unverified,1,2025-10-08,89,observed,extreme_rookie
,True,UNVERIFIED,unverified,2,2025-10-09,90,observed,extreme_rookie
,True,PGAT,other-home,1,2025-10-08,60,observed,extreme_rookie
syn-island,True,ISOLATED,island,1,2025-10-08,80,observed,veteran
"""
INSPECTED = {
    "id": "syn-inspected",
    "season": 2026,
    "timing": "preseason",
    "evidence": "real",
    "population": "archived",
    "validation": "inspected",
    "cutoff": "2025-12-01",
}
RESERVED = {
    **INSPECTED,
    "id": "syn-reserved",
    "season": 2031,
    "timing": "diagnostic",
    "evidence": "proxy",
    "population": "portable",
    "validation": "reserved",
    "cutoff": "2030-12-01",
}


def audit(base, added, comparison_set, candidates, cohorts):
    from fantasygolf.comparison_sources import audit_source_ablation

    spec = {"base_rounds": "frozen/base.csv", "added_rounds": "frozen/added.csv"}
    sources = {
        spec["base_rounds"]: (ROUND_COLUMNS + base).encode(),
        spec["added_rounds"]: (ROUND_COLUMNS + added).encode(),
    }

    def read_csv(path, required):
        # The paths are available through the trial reader. Match its identifier conversion.
        ids = {
            name: lambda value: value or None
            for name in ("event_id", "player_id", "circuit", "cohort")
        }
        frame = pd.read_csv(BytesIO(sources[path]), converters=ids)
        if missing := set(required) - set(frame):
            raise ValueError(f"missing CSV columns: {sorted(missing)}")
        return frame

    groups = pd.DataFrame(candidates, columns=["group", "player_id"])
    return audit_source_ablation(spec, read_csv, comparison_set, groups, cohorts)


CANDIDATES = [(1, "syn-rookie"), (1, "syn-extra"), (2, "syn-veteran"), (2, "syn-island")]


def coverage(row, state):
    return tuple(row[f"{variant}_{state}"] for variant in ("base", "added", "gained"))


def test_source_audit_distinguishes_observed_missing_and_unverified_rounds():
    players, cohorts, circuits = audit(BASE, ADDED, INSPECTED, CANDIDATES, {"all": None})
    players = players.set_index("player_id", verify_integrity=True)
    assert set(players.index) == {player_id for _, player_id in CANDIDATES}
    rookie = players.loc["syn-rookie"]
    assert coverage(rookie, "observed") == (0, 2, 2)
    assert coverage(rookie, "missing") == (0, 1, 1)
    assert coverage(rookie, "unverified") == (1, 4, 3)
    assert rookie[["base_score", "base_sd"]].isna().all()
    # The sole bridge has scores 70 and 76. One paired difference shrinks to 1/3
    # under the documented ridge prior, giving a 2-stroke offset and variance 6.
    assert rookie["added_score"] == pytest.approx((66 + 68) / 2 - 2)
    assert rookie["added_sd"] == pytest.approx(sqrt(3**2 / 2 + 6))

    veteran = players.loc["syn-veteran"]
    assert coverage(veteran, "observed") == (1, 1, 0)
    assert coverage(veteran, "missing") == (1, 2, 1)
    assert coverage(veteran, "unverified") == (0, 1, 1)
    assert (veteran["base_score"], veteran["added_score"]) == pytest.approx((73, 73))
    extra = players.loc["syn-extra"]
    assert extra[["base_score", "added_score", "base_sd", "added_sd"]].isna().all()
    for state in ("observed", "missing", "unverified"):
        assert coverage(extra, state) == (0, 0, 0)

    total = cohorts.set_index("cohort", verify_integrity=True).loc["all"]
    assert (total["players"], total["players_gaining"]) == (4, 2)
    assert coverage(total, "observed") == (1, 4, 3)
    assert coverage(total, "missing") == (1, 3, 2)
    assert coverage(total, "unverified") == (1, 5, 4)

    circuits = circuits.set_index("circuit", verify_integrity=True)
    weak = circuits.loc["SYN"]
    assert (weak["shared_players"], weak["overlap_status"]) == (1, "weak")
    assert weak["adjustment_sd"] == pytest.approx(sqrt(6))
    for circuit in ("ISOLATED", "MISSING", "UNVERIFIED"):
        pooled = circuits.loc[circuit]
        assert (pooled["shared_players"], pooled["overlap_status"]) == (0, "disconnected")
        assert pooled["adjustment_sd"] == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("comparison_set", "rookie_gains"), [(INSPECTED, (1, 2)), (RESERVED, (0, 0))]
)
def test_source_audit_uses_season_cohorts_and_tags_each_table(comparison_set, rookie_gains):
    members = {
        "extreme_rookie": pd.DataFrame(
            [(2026, "syn-rookie"), (2031, "syn-veteran"), (2026, "syn-bridge")],
            columns=["season", "player_id"],
        ),
        "watchlist": pd.DataFrame(
            [(comparison_set["season"], player) for player in ("syn-rookie", "syn-island")],
            columns=["season", "player_id"],
        ),
    }
    players, cohorts, circuits = audit(BASE, ADDED, comparison_set, CANDIDATES, members)
    tags = {
        key: comparison_set[key]
        for key in ("season", "timing", "evidence", "population", "validation")
    }
    for table in (players, cohorts, circuits):
        assert not table.empty
        assert set(table["comparison_set"]) == {comparison_set["id"]}
        for key, value in tags.items():
            assert set(table[key]) == {value}

    cohorts = cohorts.set_index("cohort", verify_integrity=True)
    columns = ["players", "players_gaining", "gained_observed"]
    assert tuple(cohorts.loc["all", columns]) == (4, 2, 3)
    assert tuple(cohorts.loc["extreme_rookie", columns]) == (1, *rookie_gains)
    assert tuple(cohorts.loc["watchlist", columns]) == (2, 2, 3)


@pytest.mark.parametrize(
    ("cutoff", "observed", "shared"),
    [("2025-12-01", (0, 1, 1), 1), ("2025-12-03", (2, 5, 3), 2)],
)
def test_source_audit_uses_strict_cutoff_for_gains_and_transfer(cutoff, observed, shared):
    base = """\
syn-bridge,True,PGAT,home,1,2025-10-01,70,observed,veteran
syn-rookie,True,PGAT,late-home,1,2025-12-01,60,observed,veteran
syn-rookie,True,PGAT,late-home,2,2025-12-02,62,observed,veteran
syn-rookie,True,PGAT,late-home,3,,64,observed,veteran
"""
    added = """\
syn-bridge,True,SYN,away,1,2025-10-08,76,observed,veteran
syn-rookie,True,SYN,late-away,1,2025-11-30,68,observed,veteran
syn-rookie,True,SYN,late-away,2,2025-12-01,70,observed,veteran
syn-rookie,True,SYN,late-away,3,2025-12-02,72,observed,veteran
syn-rookie,True,SYN,late-away,4,,74,observed,veteran
"""
    players, _, circuits = audit(
        base, added, {**INSPECTED, "cutoff": cutoff}, [(1, "syn-rookie")], {"all": None}
    )
    rookie = players.set_index("player_id", verify_integrity=True).loc["syn-rookie"]
    assert coverage(rookie, "observed") == observed
    syn = circuits.set_index("circuit", verify_integrity=True).loc["SYN"]
    assert (syn["shared_players"], syn["overlap_status"]) == (shared, "weak")

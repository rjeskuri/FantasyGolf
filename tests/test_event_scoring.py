"""Event settlement, payout reconciliation and as-of purses: `fantasygolf.event_scoring`.

The contract these tests pin (docs/design.md documents it). Every frame is a pandas DataFrame.

`EventRules` holds the versioned league rules and the event's own facts, built by keyword:

    EventRules(
        version="kfgl-2027-1",          # rule version, copied onto every settled row
        event_class="signature",        # regular | signature | major | playoff | ...
        weights={"regular": 1.0, ...},  # KFGL points per eligible dollar, by event class
        format="individual",            # individual | team; anything else is unsupported
        tours=("pga",),                 # sanctioning tours; KFGL scores events that include "pga"
        missed_cut="ineligible",        # eligible | ineligible | None (no documented rule)
    )

`settle_event(finishes, paid_schedule, rules) -> DataFrame`

- `finishes`: `player_id`, `position` (ties share the best position they occupy: two players
  tied for the lead are both 1 and the next is 3; NaN for no finishing position), `status`
  (`finished` | `cut`) and, for a team event, `team_id` (position and status are the team's).
- `paid_schedule`: the documented paid schedule, `kind` (`position` | `missed_cut` | `bonus`),
  `position` (position rows), `player_id` (bonus rows), `amount_usd`, `evidence` (the document
  the amount comes from). For a team event the documented amounts are per partner.
- The result has a row for every finisher (a player may have more than one row, e.g. a bonus
  row next to the position row; tests sum per player), with at least `player_id`,
  `official_usd` (money paid), `eligible_usd` (the KFGL-eligible part), `points`
  (`eligible_usd * weights[event_class]`), `available` (bool), `reason` (why a row is not
  available), `rule_version` and `evidence`.
- Tied players pool the documented amounts of the positions they occupy and split them evenly;
  positions outside the schedule pay 0. Team partners each receive the per-partner amount once.
- Missed-cut payments follow `rules.missed_cut`; with no documented rule (None) a paid missed-cut
  row is left unresolved: `available=False`, NaN `eligible_usd` and `points`, never 0 or the
  payment. Bonus rows keep their paid amount in `official_usd` and earn no eligible dollars.
- An unsupported format or an event class without a weight returns rows for every finisher with
  `available=False`, NaN `points` and a `reason` naming the format or class, never a raise and
  never silent zeros. An event whose tours exclude "pga" (DP World Tour only) earns no points.

`audit_payouts(results, documented_total) -> Audit` with attributes `ok`, `paid_usd` (sum of
`official_usd`), `documented_usd`, `difference_usd` (paid minus documented) and `unexplained`
(player_ids of paid rows without evidence). `ok` needs the paid total to match the documented
total to the cent (no percentage tolerance, no comparison with the advertised purse) and every
paid row to carry evidence.

`purse_as_of(schedule, history, decision_at) -> DataFrame`

- `schedule`: target events, `event_id`, `event_key` (stable across seasons), `event_class`,
  `season`.
- `history`: purse publications, `event_id`, `event_key`, `event_class`, `season`, `purse_usd`,
  `published_at` (ISO 8601 with offset).
- `decision_at`: ISO 8601 with offset; a publication at exactly `decision_at` counts.
- One row per schedule event: `event_id`, `purse_usd` and `source`, the provenance: `published`
  (the latest publication of the target event at or before `decision_at`), `prior_event` (the
  latest earlier season of the same event in the same class), `prior_class_mean` (the mean of the
  event class in the latest earlier season) or `unavailable` (NaN purse). Publications after
  `decision_at` are never used for any value.

Ruling: a tie running past the documented schedule pools the unscheduled positions as 0.
Ruling: settlement output may hold several rows per player; tests compare per-player sums.
Ruling: bonus rows keep the paid amount in `official_usd` and contribute 0 eligible dollars.
Ruling: an undocumented missed-cut rule leaves paid missed-cut rows unavailable (NaN), labelled
by `rule_version`; unpaid missed cuts settle at 0.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from fantasygolf.event_scoring import EventRules, audit_payouts, purse_as_of, settle_event

FIXTURE = Path(__file__).parent / "fixtures" / "scoring" / "payouts.json"
DATA = json.loads(FIXTURE.read_text(encoding="utf-8"))
WEIGHTS = DATA["rules"]["weights"]
VERSION = DATA["rules"]["version"]
RESULT_COLUMNS = {
    "player_id",
    "official_usd",
    "eligible_usd",
    "points",
    "available",
    "reason",
    "rule_version",
    "evidence",
}


def schedule(name: str, extra_rows: list[dict] | None = None) -> pd.DataFrame:
    rows = list(DATA["schedules"][name]["rows"]) + list(extra_rows or [])
    return pd.DataFrame(rows, columns=["kind", "position", "player_id", "amount_usd", "evidence"])


def rules(**overrides) -> EventRules:
    fields = {
        "version": VERSION,
        "event_class": "regular",
        "weights": dict(WEIGHTS),
        "format": "individual",
        "tours": ("pga",),
        "missed_cut": "ineligible",
    }
    fields.update(overrides)
    return EventRules(**fields)


def finishes(rows: list[tuple]) -> pd.DataFrame:
    """rows: (player_id, position, status) or (player_id, position, status, team_id)."""
    columns = ["player_id", "position", "status", "team_id"][: len(rows[0])]
    frame = pd.DataFrame(rows, columns=columns)
    frame["position"] = frame["position"].astype(float)
    return frame


def per_player(results: pd.DataFrame) -> dict[str, dict]:
    """Per-player sums (NaN stays NaN) and whether every row of the player is available."""
    out = {}
    for pid, rows in results.groupby("player_id", sort=False):
        out[pid] = {
            col: rows[col].astype(float).sum(skipna=False)
            for col in ("official_usd", "eligible_usd", "points")
        }
        out[pid]["available"] = bool(rows["available"].all())
    return out


def assert_money(got: dict[str, dict], col: str, expected: dict[str, float]) -> None:
    assert {pid: got[pid][col] for pid in expected} == pytest.approx(expected), col


# --- ties ---------------------------------------------------------------------------------------


def test_tied_positions_share_documented_payments():
    field = finishes(
        [("p1", 1, "finished"), ("p2", 1, "finished"), ("p3", 3, "finished"), ("p4", None, "cut")]
    )
    results = settle_event(field, schedule("sixty_thirty_ten"), rules())

    assert RESULT_COLUMNS <= set(results.columns)
    assert set(results["player_id"]) == {"p1", "p2", "p3", "p4"}
    got = per_player(results)
    expected = {"p1": 45, "p2": 45, "p3": 10, "p4": 0}
    assert_money(got, "official_usd", expected)
    assert_money(got, "eligible_usd", expected)
    assert_money(got, "points", expected)  # regular weight 1.0
    assert all(got[p]["available"] for p in expected)
    assert set(results["rule_version"]) == {VERSION}

    audit = audit_payouts(results, 100)
    assert audit.ok
    assert audit.paid_usd == pytest.approx(100)
    assert audit.difference_usd == pytest.approx(0)
    assert not list(audit.unexplained)


@pytest.mark.parametrize(
    ("positions", "expected"),
    [
        pytest.param([1, 2, 3], [60, 30, 10], id="no-ties"),
        pytest.param([1, 2, 2], [60, 20, 20], id="tie-for-second"),
        pytest.param([1, 1, 1], [100 / 3] * 3, id="three-tied-leaders"),
        # Positions 2, 3 and 4 are occupied; 4 is outside the schedule and pools as 0.
        pytest.param([1, 2, 2, 2], [60, 40 / 3, 40 / 3, 40 / 3], id="tie-past-schedule"),
    ],
)
def test_tie_pooling_table(positions, expected):
    ids = [f"p{i}" for i in range(len(positions))]
    field = finishes([(pid, pos, "finished") for pid, pos in zip(ids, positions, strict=True)])
    results = settle_event(field, schedule("sixty_thirty_ten"), rules(event_class="major"))
    got = per_player(results)
    assert_money(got, "official_usd", dict(zip(ids, expected, strict=True)))
    assert_money(got, "points", {p: 0.75 * v for p, v in zip(ids, expected, strict=True)})
    assert audit_payouts(results, 100).ok


# --- reconciliation -----------------------------------------------------------------------------


def test_paid_total_can_exceed_advertised_purse():
    assert DATA["schedules"]["over_purse"]["advertised_purse_usd"] == 100
    field = finishes(
        [
            ("p1", 1, "finished"),
            ("p2", 2, "finished"),
            ("p3", 3, "finished"),
            ("p4", 4, "finished"),
            ("p5", None, "cut"),
        ]
    )
    results = settle_event(field, schedule("over_purse"), rules())
    assert_money(per_player(results), "eligible_usd", {"p1": 60, "p2": 30, "p3": 10, "p4": 2})

    documented = audit_payouts(results, 102)
    assert documented.ok
    assert documented.paid_usd == pytest.approx(102)
    assert documented.documented_usd == pytest.approx(102)
    assert not list(documented.unexplained)

    # The same payouts against an undocumented total: 2 dollars are unexplained.
    short = audit_payouts(results, 100)
    assert not short.ok
    assert short.difference_usd == pytest.approx(2)

    # An extra 2 paid to a player with no documented evidence fails, whatever total is claimed.
    base = settle_event(field.iloc[:4], schedule("sixty_thirty_ten"), rules())
    extra = base.iloc[[0]].copy()
    extra["player_id"] = "p9"
    extra["official_usd"] = 2.0
    extra["eligible_usd"] = 2.0
    extra["points"] = 2.0
    extra["evidence"] = None
    tampered = pd.concat([base, extra], ignore_index=True)
    assert audit_payouts(base, 100).ok
    for total in (100, 102):
        audit = audit_payouts(tampered, total)
        assert not audit.ok, total
        assert "p9" in list(audit.unexplained), total


@pytest.mark.parametrize("documented_total", [20_000_001, 19_999_999])
def test_reconciliation_has_no_percentage_tolerance(documented_total):
    big = schedule("sixty_thirty_ten").assign(amount_usd=[12_000_000, 6_000_000, 2_000_000])
    field = finishes([("p1", 1, "finished"), ("p2", 2, "finished"), ("p3", 3, "finished")])
    results = settle_event(field, big, rules())
    assert audit_payouts(results, 20_000_000).ok
    audit = audit_payouts(results, documented_total)
    assert not audit.ok
    assert audit.difference_usd == pytest.approx(20_000_000 - documented_total)


# --- teams, missed cuts and bonuses --------------------------------------------------------------

TEAM_FIELD = [
    ("a1", 1, "finished", "A"),
    ("a2", 1, "finished", "A"),
    ("b1", 2, "finished", "B"),
    ("b2", 2, "finished", "B"),
    ("c1", 3, "finished", "C"),
    ("c2", 3, "finished", "C"),
    ("d1", None, "cut", "D"),
    ("d2", None, "cut", "D"),
]


def test_team_cut_and_bonus_rules_remain_separate():
    field = finishes(TEAM_FIELD)
    paid = schedule("team_per_partner")
    settled = {
        mc: settle_event(
            field,
            paid,
            rules(version=f"kfgl-mc-{mc}", event_class="signature", format="team", missed_cut=mc),
        )
        for mc in ("eligible", "ineligible")
    }
    for mc, results in settled.items():
        assert set(results["rule_version"]) == {f"kfgl-mc-{mc}"}
        assert set(results["player_id"]) == {p for p, *_ in TEAM_FIELD}
        got = per_player(results)
        # Partners each keep the documented per-partner amount; the bonus is paid but not eligible.
        assert_money(
            got,
            "official_usd",
            {"a1": 63, "a2": 60, "b1": 30, "b2": 30, "c1": 10, "c2": 10, "d1": 5, "d2": 5},
        )
        assert_money(got, "eligible_usd", {"a1": 60, "a2": 60, "b1": 30, "b2": 30, "c1": 10})
        assert_money(got, "points", {"a1": 36, "a2": 36, "b1": 18, "b2": 18, "c1": 6, "c2": 6})
        assert all(row["available"] for row in got.values())
        assert audit_payouts(results, 213).ok

    eligible = per_player(settled["eligible"])
    ineligible = per_player(settled["ineligible"])
    assert_money(eligible, "eligible_usd", {"d1": 5, "d2": 5})
    assert_money(eligible, "points", {"d1": 3, "d2": 3})
    assert_money(ineligible, "eligible_usd", {"d1": 0, "d2": 0})
    assert_money(ineligible, "points", {"d1": 0, "d2": 0})


def test_tied_teams_pool_positions_per_partner():
    field = finishes(
        [
            ("a1", 1, "finished", "A"),
            ("a2", 1, "finished", "A"),
            ("b1", 1, "finished", "B"),
            ("b2", 1, "finished", "B"),
            ("c1", 3, "finished", "C"),
            ("c2", 3, "finished", "C"),
        ]
    )
    results = settle_event(field, schedule("sixty_thirty_ten"), rules(format="team"))
    assert_money(
        per_player(results),
        "official_usd",
        {"a1": 45, "a2": 45, "b1": 45, "b2": 45, "c1": 10, "c2": 10},
    )
    assert audit_payouts(results, 200).ok


def test_undocumented_missed_cut_rule_stays_unresolved():
    field = finishes(
        [("p1", 1, "finished"), ("p2", 2, "finished"), ("p3", 3, "finished"), ("p4", None, "cut")]
    )
    mc_row = {
        "kind": "missed_cut",
        "position": None,
        "player_id": None,
        "amount_usd": 5,
        "evidence": "synthetic missed-cut payment",
    }
    results = settle_event(
        field,
        schedule("sixty_thirty_ten", [mc_row]),
        rules(version="kfgl-mc-unknown", missed_cut=None),
    )
    got = per_player(results)
    assert set(results["rule_version"]) == {"kfgl-mc-unknown"}
    assert got["p4"]["official_usd"] == pytest.approx(5)
    assert math.isnan(got["p4"]["eligible_usd"])
    assert math.isnan(got["p4"]["points"])
    assert not got["p4"]["available"]
    unresolved = results[(results["player_id"] == "p4") & ~results["available"]]
    assert unresolved["reason"].astype(str).str.strip().ne("").all()
    # Made-cut players are unaffected by the open question.
    assert_money(got, "points", {"p1": 60, "p2": 30, "p3": 10})
    assert all(got[p]["available"] for p in ("p1", "p2", "p3"))

    # Without a missed-cut payment there is nothing to decide: the missed cut settles at 0.
    unpaid = per_player(settle_event(field, schedule("sixty_thirty_ten"), rules(missed_cut=None)))
    assert unpaid["p4"]["available"]
    assert_money(unpaid, "points", {"p1": 60, "p4": 0})


# --- weights and unsupported events --------------------------------------------------------------


@pytest.mark.parametrize(
    ("event_class", "weights", "expected"),
    [
        pytest.param("regular", WEIGHTS, 60.0, id="regular"),
        pytest.param("signature", WEIGHTS, 36.0, id="signature"),
        pytest.param("major", WEIGHTS, 45.0, id="major"),
        pytest.param("playoff", WEIGHTS, 24.0, id="playoff"),
        pytest.param("major", {**WEIGHTS, "major": 0.5}, 30.0, id="major-other-rule-set"),
        pytest.param("playoff", {**WEIGHTS, "playoff": 1.25}, 75.0, id="playoff-other-rule-set"),
    ],
)
def test_event_class_weights_come_from_the_rules(event_class, weights, expected):
    field = finishes([("p1", 1, "finished"), ("p2", 2, "finished")])
    results = settle_event(
        field, schedule("sixty_thirty_ten"), rules(event_class=event_class, weights=weights)
    )
    got = per_player(results)
    assert got["p1"]["eligible_usd"] == pytest.approx(60)
    assert got["p1"]["points"] == pytest.approx(expected)
    assert got["p2"]["points"] == pytest.approx(expected / 2)


@pytest.mark.parametrize(
    ("overrides", "named"),
    [
        pytest.param({"format": "match_play"}, "match_play", id="match-play"),
        pytest.param({"format": "skins"}, "skins", id="unknown-format"),
        pytest.param(
            {"event_class": "playoff", "weights": {"regular": 1.0, "major": 0.75}},
            "playoff",
            id="class-without-weight",
        ),
    ],
)
def test_unsupported_events_return_explained_unavailable(overrides, named):
    field = finishes([("p1", 1, "finished"), ("p2", 2, "finished"), ("p3", None, "cut")])
    results = settle_event(field, schedule("sixty_thirty_ten"), rules(**overrides))
    assert set(results["player_id"]) == {"p1", "p2", "p3"}
    assert not results["available"].astype(bool).any()
    assert results["points"].isna().all()
    assert results["reason"].astype(str).str.contains(named).all()
    assert results[results["available"].astype(bool)].empty


def test_dp_world_tour_only_events_earn_no_points():
    field = finishes([("p1", 1, "finished"), ("p2", 2, "finished")])
    dpwt = settle_event(field, schedule("sixty_thirty_ten"), rules(tours=("dpwt",)))
    assert set(dpwt["player_id"]) == {"p1", "p2"}
    assert (dpwt["points"].fillna(0) == 0).all()
    assert (dpwt["eligible_usd"].fillna(0) == 0).all()

    # Co-sanctioned with the PGA Tour, the same finish scores.
    both = per_player(
        settle_event(field, schedule("sixty_thirty_ten"), rules(tours=("pga", "dpwt")))
    )
    assert_money(both, "points", {"p1": 60, "p2": 30})


# --- purses as of the decision -------------------------------------------------------------------

DECISION_AT = "2027-01-17T12:00:00-05:00"

TARGETS = pd.DataFrame(
    [
        ("R2027003", "003", "regular", 2027),  # published before the decision
        ("R2027005", "005", "regular", 2027),  # published exactly at the decision
        ("R2027010", "010", "regular", 2027),  # unpublished: prior same event
        ("R2027020", "020", "signature", 2027),  # unpublished, newly Signature: prior class mean
        ("R2027040", "040", "major", 2027),  # nothing to fall back on
    ],
    columns=["event_id", "event_key", "event_class", "season"],
)

KNOWN_AT_DECISION = [
    ("R2027003", "003", "regular", 2027, 9_000_000, "2027-01-05T15:00:00+00:00"),
    ("R2026003", "003", "regular", 2026, 8_400_000, "2026-01-04T15:00:00+00:00"),
    ("R2027005", "005", "regular", 2027, 7_700_000, "2027-01-17T17:00:00+00:00"),
    ("R2025010", "010", "regular", 2025, 7_500_000, "2025-01-10T15:00:00+00:00"),
    ("R2026010", "010", "regular", 2026, 8_000_000, "2026-01-10T15:00:00+00:00"),
    ("R2026020", "020", "regular", 2026, 6_000_000, "2026-02-01T15:00:00+00:00"),
    ("R2026030", "030", "signature", 2026, 20_000_000, "2026-01-20T15:00:00+00:00"),
    ("R2026031", "031", "signature", 2026, 25_000_000, "2026-01-20T15:00:00+00:00"),
]

# Published after the decision: revisions and realized target purses.
PUBLISHED_LATER = [
    ("R2027003", "003", "regular", 2027, 9_200_000, "2027-02-01T15:00:00+00:00"),
    ("R2027005", "005", "regular", 2027, 7_900_000, "2027-01-17T17:00:01+00:00"),
    ("R2027010", "010", "regular", 2027, 8_800_000, "2027-03-01T15:00:00+00:00"),
    ("R2027020", "020", "signature", 2027, 20_000_000, "2027-02-10T15:00:00+00:00"),
    ("R2027030", "030", "signature", 2027, 30_000_000, "2027-02-15T15:00:00+00:00"),
    ("R2027040", "040", "major", 2027, 21_000_000, "2027-04-01T15:00:00+00:00"),
]

HISTORY_COLUMNS = ["event_id", "event_key", "event_class", "season", "purse_usd", "published_at"]

EXPECTED_PURSES = {
    "R2027003": (9_000_000, "published"),
    "R2027005": (7_700_000, "published"),
    "R2027010": (8_000_000, "prior_event"),
    "R2027020": (22_500_000, "prior_class_mean"),
    "R2027040": (math.nan, "unavailable"),
}


def _purses(rows) -> dict[str, tuple[float, str]]:
    history = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
    out = purse_as_of(TARGETS.copy(), history, DECISION_AT)
    assert sorted(out["event_id"]) == sorted(TARGETS["event_id"])
    return {
        row["event_id"]: (float(row["purse_usd"]), str(row["source"]))
        for row in out.to_dict("records")
    }


def _assert_purses(got: dict[str, tuple[float, str]]) -> None:
    for event_id, (purse, source) in EXPECTED_PURSES.items():
        got_purse, got_source = got[event_id]
        assert got_source == source, event_id
        if math.isnan(purse):
            assert math.isnan(got_purse), event_id
        else:
            assert got_purse == pytest.approx(purse), event_id


def test_future_purse_cannot_replace_as_of_fallback():
    as_of = _purses(KNOWN_AT_DECISION)
    _assert_purses(as_of)

    # Purses realized or revised after the decision change nothing the decision used.
    with_later = _purses(KNOWN_AT_DECISION + PUBLISHED_LATER)
    _assert_purses(with_later)
    assert with_later.keys() == as_of.keys()

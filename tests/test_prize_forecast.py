"""Prize forecasts gated on league evidence: `fantasygolf.prize_forecast`.

The contract these tests pin (docs/design.md documents it); every id is synthetic.

`evaluate_prizes(policy_results, opponent_rosters, *, prize_rules, tie_rules, coverage)
-> PrizeResult`:

- `policy_results`: name -> `policy_replay.PolicyResult`, alternatives for *our* entry. Each is
  evaluated on its own against the opponent field (the alternatives never compete with each
  other). Our points per draw and phase are the result's `modelled`; every result must carry the
  same `draws` (the league-wide scenarios), else ValueError.
- `opponent_rosters`: the anonymous opponent field, or None: one row per opponent, event and slot,
  `entrant_id`, `phase`, `event_id`, `slot`, `player_id`, the player the opponent held at that
  event's start (so dated opponent actions show as a change of holder). An opponent's points in
  a draw are the draws' points of the players it held, from the same `draws` as ours: two
  entrants holding one player get the identical contribution in every draw.
- `prize_rules`: `phase`, `place`, `amount`, `status` (`official` | `approximate`), or None.
- `tie_rules`: phase -> tie treatment, or None. `split`: n entrants tied at position p occupy
  places p .. p+n-1, pool those places' amounts (a place without a prize pools 0) and split them
  evenly.
- `coverage`: {"field_size": how many opponent entries the league had (None: unknown),
  "basis": "observed" | "hypothetical"}; another basis is a ValueError.

Gate: prize probabilities need, for every phase the policy results model, a complete opponent
field (field_size known and every one of them holding a roster at every modelled event), an
official prize schedule with numeric amounts and a recognized tie treatment. Approximate
(introductory) prize language is not a schedule.

`PrizeResult`:

- `mode`: `supported` (observed, complete evidence), `hypothetical` (complete, but supplied as
  hypothetical: a sensitivity) or `points_only` (evidence missing).
- `reasons`: evidence kind (`opponents`, `prizes`, `ties`) -> why, naming the phase; in
  `points_only` exactly the kinds that are missing.
- `points`: `entrant` (the policy name or the opponent's entrant_id), `draw_id`, `phase`,
  `points`, usable in every mode.
- `prizes`: `policy`, `phase`, `place`, `probability`: our finish distribution, a tie taking the
  best position of the tie (1 + the entrants strictly ahead). None when unavailable.
- `awards`: `policy`, `phase`, `expected_award`, `p_award` (the probability of a positive
  award). None when unavailable.
- Never a realized or historical rank: no frame carries a rank column.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from fantasygolf.roster import RosterRules, start_regular

GROUPS = {g: tuple(f"g{g:02d}p{k}" for k in range(1, 5)) for g in range(1, 21)}
ENTRY = {g: f"g{g:02d}p1" for g in range(1, 21)}
RULES = RosterRules(version="prize-test-1", groups=GROUPS, duplicates="rejected")
SEED = 11
DRAW = ["draw_id", "event_id", "player_id", "points"]
OBSERVATION = ["revealed_at", "kind", "event_id", "player_id", "points"]
OPPONENT = ["entrant_id", "phase", "event_id", "slot", "player_id"]
PRIZE = ["phase", "place", "amount", "status"]
EVENTS = (
    ("R1", "regular", "2027-02-04T00:00:00-05:00"),
    ("P1", "playoff", "2027-08-20T00:00:00-05:00"),
)
RANKS = {"rank", "observed_rank", "realized_rank", "historical_rank", "placing"}


def with_slot(roster: dict, slot: int, player: str) -> dict:
    return {**roster, slot: player}


def calendar(*events) -> pd.DataFrame:
    return pd.DataFrame(list(events), columns=["event_id", "phase", "starts_at"])


def draws_of(points: dict) -> pd.DataFrame:
    """(event_id, player_id) -> points in draws 0, 1, ...; every other player draws 0."""
    rows = [(d, e, p, float(x)) for (e, p), xs in points.items() for d, x in enumerate(xs)]
    frame = pd.DataFrame(rows, columns=DRAW)
    return frame.sort_values(["draw_id", "event_id", "player_id"]).reset_index(drop=True)


@dataclass(frozen=True, eq=False)
class Fixed:
    """A scenario provider whose draws are given: a forecast is the given draws of the events
    starting at or after `decision_at`."""

    events: pd.DataFrame
    frame: pd.DataFrame

    def forecast(self, revealed, *, decision_at, seed):
        starts = pd.to_datetime(self.events["starts_at"], utc=True)
        future = set(self.events.loc[starts.ge(pd.Timestamp(decision_at)), "event_id"])
        return self.frame.loc[self.frame["event_id"].isin(future)].reset_index(drop=True)


def hold(entry: dict, provider: Fixed, observations: pd.DataFrame | None = None):
    from fantasygolf.policy_replay import replay_policy

    observations = pd.DataFrame(columns=OBSERVATION) if observations is None else observations
    state = start_regular(entry, RULES)
    return replay_policy(state, observations, provider, policy="hold", rules=RULES, seed=SEED)


def holdings(entrant: str, rosters: dict) -> list[tuple]:
    """Rows of `opponent_rosters`: `rosters` maps (event_id, phase) -> slot -> player_id."""
    return [
        (entrant, phase, event_id, slot, player)
        for (event_id, phase), roster in rosters.items()
        for slot, player in sorted(roster.items())
    ]


def opponents(*chunks) -> pd.DataFrame:
    return pd.DataFrame([row for chunk in chunks for row in chunk], columns=OPPONENT)


def evaluate(policy_results, opponent_rosters, *, prize_rules, tie_rules, coverage):
    from fantasygolf.prize_forecast import evaluate_prizes  # the module this ticket adds

    return evaluate_prizes(
        policy_results, opponent_rosters, prize_rules=prize_rules, tie_rules=tie_rules,
        coverage=coverage,
    )  # fmt: skip


def points_by(result) -> dict[tuple[str, int, str], float]:
    frame = result.points
    assert not frame.duplicated(["entrant", "draw_id", "phase"]).any()
    return {
        (str(e), int(d), str(ph)): float(x)
        for e, d, ph, x in zip(
            frame["entrant"], frame["draw_id"], frame["phase"], frame["points"], strict=True
        )
    }


def finish(result) -> dict[tuple[str, str, int], float]:
    frame = result.prizes
    out = {
        (str(p), str(ph), int(place)): float(prob)
        for p, ph, place, prob in zip(
            frame["policy"], frame["phase"], frame["place"], frame["probability"], strict=True
        )
        if prob > 0
    }
    sums = frame.groupby(["policy", "phase"])["probability"].sum()
    assert np.allclose(sums.to_numpy(dtype=float), 1.0), "a finish distribution sums to 1"
    return out


def awards(result) -> dict[tuple[str, str], tuple[float, float]]:
    frame = result.awards
    assert not frame.duplicated(["policy", "phase"]).any()
    return {
        (str(p), str(ph)): (float(e), float(q))
        for p, ph, e, q in zip(
            frame["policy"],
            frame["phase"],
            frame["expected_award"],
            frame["p_award"],
            strict=True,
        )  # fmt: skip
    }


def assert_no_rank(result) -> None:
    for frame in (result.points, result.prizes, result.awards):
        if frame is not None:
            assert not RANKS & set(frame.columns), f"a rank column: {set(frame.columns)}"


# ---------------------------------------------------------------- a two-entrant league
#
# Our entry A holds g01p1 in slot 1 (alternative B holds g01p2 there); the one opponent E2 holds
# g01p3 there. Everyone else draws 0. Four draws:
#
#   regular (R1): A 10 5 7 3    B 20 0 0 0    E2 8 5 9 4    prizes 1st 100, 2nd 40
#   playoff (P1): A  4 6 6 2    B  0 0 0 0    E2 5 6 3 2    prizes 1st 60 (no 2nd prize)
#
# Ties split: tied at 1st, both pool 1st + 2nd and halve it (regular 70, playoff 30).
#   A regular: 1st, tie(70), 2nd, 2nd -> P(1st) .5, P(2nd) .5, awards 100 70 40 40: 62.5, p 1
#   A playoff: 2nd(0), tie(30), 1st(60), tie(30) -> P(1st) .75, P(2nd) .25: 30, p .75
#   B regular: 1st, 2nd, 2nd, 2nd -> P(1st) .25, P(2nd) .75, awards 100 40 40 40: 55, p 1
#   B playoff: always 2nd, no 2nd prize -> P(2nd) 1: 0, p 0
# Were A and B (wrongly) one league, A's draw 0 would be 2nd behind B's 20.

TWO = calendar(*EVENTS)
TWO_DRAWS = draws_of(
    {
        ("R1", "g01p1"): [10, 5, 7, 3],
        ("R1", "g01p2"): [20, 0, 0, 0],
        ("R1", "g01p3"): [8, 5, 9, 4],
        ("P1", "g01p1"): [4, 6, 6, 2],
        ("P1", "g01p2"): [0, 0, 0, 0],
        ("P1", "g01p3"): [5, 6, 3, 2],
    }
)
ENTRY_B = with_slot(ENTRY, 1, "g01p2")
OPPONENT_ROSTER = with_slot(ENTRY, 1, "g01p3")
FIELD = opponents(
    holdings("E2", {("R1", "regular"): OPPONENT_ROSTER, ("P1", "playoff"): OPPONENT_ROSTER})
)
PRIZES = pd.DataFrame(
    [
        ("regular", 1, 100.0, "official"),
        ("regular", 2, 40.0, "official"),
        ("playoff", 1, 60.0, "official"),
    ],
    columns=PRIZE,
)
TIES = {"regular": "split", "playoff": "split"}
OBSERVED = {"field_size": 1, "basis": "observed"}
A_POINTS = {(d, "regular"): x for d, x in enumerate([10.0, 5.0, 7.0, 3.0])} | {
    (d, "playoff"): x for d, x in enumerate([4.0, 6.0, 6.0, 2.0])
}
EXACT_FINISH = {
    ("A", "regular", 1): 0.5, ("A", "regular", 2): 0.5,
    ("A", "playoff", 1): 0.75, ("A", "playoff", 2): 0.25,
    ("B", "regular", 1): 0.25, ("B", "regular", 2): 0.75,
    ("B", "playoff", 2): 1.0,
}  # fmt: skip
EXACT_AWARDS = {
    ("A", "regular"): (62.5, 1.0),
    ("A", "playoff"): (30.0, 0.75),
    ("B", "regular"): (55.0, 1.0),
    ("B", "playoff"): (0.0, 0.0),
}


def two_results(observations=None) -> dict:
    provider = Fixed(TWO, TWO_DRAWS)
    return {"A": hold(ENTRY, provider, observations), "B": hold(ENTRY_B, provider, observations)}


def assert_exact(result) -> None:
    assert finish(result) == pytest.approx(EXACT_FINISH)
    got = awards(result)
    assert set(got) == set(EXACT_AWARDS)
    for key, (expected, p_award) in EXACT_AWARDS.items():
        assert got[key][0] == pytest.approx(expected), f"expected award of {key}"
        assert got[key][1] == pytest.approx(p_award), f"p_award of {key}"


def test_complete_small_league_matches_exact_prize_distribution():
    result = evaluate(two_results(), FIELD, prize_rules=PRIZES, tie_rules=TIES, coverage=OBSERVED)

    assert result.mode == "supported"
    assert_exact(result)
    points = points_by(result)
    assert {k: points[("A", *k)] for k in A_POINTS} == A_POINTS
    assert_no_rank(result)


# ---------------------------------------------------------------- the evidence gate

DROP_PLAYOFF_E2 = FIELD.loc[FIELD["event_id"].ne("P1")].reset_index(drop=True)
APPROXIMATE = PRIZES.assign(status="approximate")  # an introductory "roughly" split
NO_AMOUNT = PRIZES.assign(amount=[float("nan"), float("nan"), 60.0])  # a split, no payout table

MISSING = [
    # (case, opponent_rosters, prize_rules, tie_rules, coverage, missing kind, phase named)
    ("no opponents", None, PRIZES, TIES, OBSERVED, "opponents", None),
    ("field size unknown", FIELD, PRIZES, TIES, {"field_size": None, "basis": "observed"},
     "opponents", None),
    ("an opponent missing", FIELD, PRIZES, TIES, {"field_size": 2, "basis": "observed"},
     "opponents", None),
    ("an opponent's playoff roster unknown", DROP_PLAYOFF_E2, PRIZES, TIES, OBSERVED,
     "opponents", "playoff"),
    ("no prize schedule", FIELD, None, TIES, OBSERVED, "prizes", None),
    ("approximate prize language", FIELD, APPROXIMATE, TIES, OBSERVED, "prizes", None),
    ("prize amounts unstated", FIELD, NO_AMOUNT, TIES, OBSERVED, "prizes", "regular"),
    ("no playoff prize schedule", FIELD, PRIZES.loc[PRIZES["phase"].eq("regular")], TIES,
     OBSERVED, "prizes", "playoff"),
    ("no tie rule", FIELD, PRIZES, None, OBSERVED, "ties", None),
    ("no playoff tie rule", FIELD, PRIZES, {"regular": "split"}, OBSERVED, "ties", "playoff"),
    ("an unrecognized tie treatment", FIELD, PRIZES,
     {"regular": "split", "playoff": "at the commissioner's discretion"}, OBSERVED, "ties",
     "playoff"),
]  # fmt: skip


@pytest.mark.parametrize(
    ("case", "field", "prizes", "ties", "coverage", "kind", "phase"),
    MISSING,
    ids=[row[0] for row in MISSING],
)
def test_each_missing_evidence_kind_returns_points_only(
    case, field, prizes, ties, coverage, kind, phase
):
    results = two_results()
    result = evaluate(results, field, prize_rules=prizes, tie_rules=ties, coverage=coverage)

    assert result.mode == "points_only", case
    assert set(result.reasons) == {kind}, f"{case}: {result.reasons}"
    if phase is not None:
        assert phase in result.reasons[kind], f"{case}: the reason names the {phase} phase"
    # unavailable, not 0: no prize probability and no expected award at all
    assert result.prizes is None and result.awards is None, case
    points = points_by(result)
    assert {k: points[("A", *k)] for k in A_POINTS} == A_POINTS, "A's points stay usable"
    b_regular = [points[("B", d, "regular")] for d in range(4)]
    assert b_regular == [20.0, 0.0, 0.0, 0.0]
    assert_no_rank(result)


def test_evidence_is_assessed_for_the_phases_evaluated():
    regular_only = calendar(EVENTS[0])
    provider = Fixed(regular_only, TWO_DRAWS.loc[TWO_DRAWS["event_id"].eq("R1")])
    results = {"A": hold(ENTRY, provider)}
    field = opponents(holdings("E2", {("R1", "regular"): OPPONENT_ROSTER}))
    regular_prizes = PRIZES.loc[PRIZES["phase"].eq("regular")].reset_index(drop=True)

    result = evaluate(
        results, field, prize_rules=regular_prizes, tie_rules={"regular": "split"},
        coverage=OBSERVED,
    )  # fmt: skip

    # no playoff is modelled, so no playoff evidence is needed
    assert result.mode == "supported", result.reasons
    assert finish(result) == pytest.approx({("A", "regular", 1): 0.5, ("A", "regular", 2): 0.5})
    assert awards(result) == {("A", "regular"): pytest.approx((62.5, 1.0))}


# ---------------------------------------------------------------- common league-wide draws


def test_shared_players_have_shared_league_outcomes():
    rng = np.random.default_rng(3)
    n = 50
    players = ("g01p1", "g01p2", "g02p2")
    draws = draws_of(
        {
            (e, p): rng.gamma(0.5, 20.0, size=n).round(3).tolist()
            for e, _, _ in EVENTS
            for p in players
        }
    )
    provider = Fixed(TWO, draws)
    results = {"A": hold(ENTRY, provider)}
    e2 = with_slot(ENTRY, 2, "g02p2")  # shares A's g01p1, adds g02p2
    e3_playoff = with_slot(ENTRY, 1, "g01p2")  # a dated swap: g01p1 out before the playoff
    field = opponents(
        holdings("E2", {("R1", "regular"): e2, ("P1", "playoff"): e2}),
        holdings("E3", {("R1", "regular"): ENTRY, ("P1", "playoff"): e3_playoff}),
    )

    result = evaluate(
        results, field, prize_rules=PRIZES, tie_rules=TIES,
        coverage={"field_size": 2, "basis": "observed"},
    )  # fmt: skip

    x = {(int(d), e, p): float(v) for d, e, p, v in draws[DRAW].itertuples(index=False)}
    points = points_by(result)
    for d in range(n):
        for event, phase, _ in EVENTS:
            mine = points[("A", d, phase)]
            assert mine == pytest.approx(x[(d, event, "g01p1")])
            # the shared player contributes identically: E2 is A plus its own g02p2
            assert points[("E2", d, phase)] - mine == pytest.approx(x[(d, event, "g02p2")])
        assert points[("E3", d, "regular")] == pytest.approx(points[("A", d, "regular")])
        assert points[("E3", d, "playoff")] == pytest.approx(x[(d, "P1", "g01p2")])
    assert result.mode == "supported"


def test_policy_results_must_share_the_league_draws():
    other = TWO_DRAWS.assign(points=TWO_DRAWS["points"] + 1.0)
    results = {
        "A": hold(ENTRY, Fixed(TWO, TWO_DRAWS)),
        "B": hold(ENTRY_B, Fixed(TWO, other)),
    }
    with pytest.raises(ValueError):
        evaluate(results, FIELD, prize_rules=PRIZES, tie_rules=TIES, coverage=OBSERVED)
    with pytest.raises(ValueError):
        evaluate(
            two_results(), FIELD, prize_rules=PRIZES, tie_rules=TIES,
            coverage={"field_size": 1, "basis": "guessed"},
        )  # fmt: skip


# ---------------------------------------------------------------- hypothetical sensitivity


def test_hypothetical_sensitivity_cannot_claim_observed_rank():
    # A's R1 result is in: realized points a historical standing could (wrongly) be read from
    realized = pd.DataFrame(
        [
            ("2027-02-08T00:00:00-05:00", "result", "R1", "g01p1", 50.0),
            ("2027-02-08T00:00:00-05:00", "result", "R1", "g01p3", 10.0),
        ],
        columns=OBSERVATION,
    )
    results = two_results(realized)
    hypothetical = {"field_size": 1, "basis": "hypothetical"}

    result = evaluate(results, FIELD, prize_rules=PRIZES, tie_rules=TIES, coverage=hypothetical)

    assert result.mode == "hypothetical"
    assert any("hypothetical" in reason for reason in result.reasons.values()), result.reasons
    assert_exact(result)  # a runnable sensitivity on the forecast draws, not realized points
    assert_no_rank(result)

    # a sensitivity still supplies every rule it assumes
    unruled = evaluate(results, FIELD, prize_rules=PRIZES, tie_rules=None, coverage=hypothetical)
    assert unruled.mode == "points_only"
    assert set(unruled.reasons) == {"ties"}
    assert unruled.prizes is None and unruled.awards is None

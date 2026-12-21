"""Plackett-Luce full-field challenger: `fantasygolf.pl_forecast` (#46).

The contract these tests pin (docs/design.md documents it). Every frame is a pandas DataFrame.

`EventSetup`, a frozen dataclass built by keyword, one per event:

    EventSetup(
        rules=EventRules(...),          # the shared kernel's rules (event_scoring.EventRules)
        paid_schedule=frame,            # the shared kernel's paid schedule (settle_event's)
        cut=3,                          # top `cut` and ties make the cut; None: a no-cut event
        p_withdraw=0.0,                 # each entrant withdraws independently with this chance
        p_tie=0.0,                      # each adjacent pair of the PL order is declared tied
        mechanism_version="...",        # the version of the withdrawal/cut/tie approximations
    )

`ORDERING_VERSION` (str): the version of the PL ordering itself, never a mechanism version.

`simulate_pl(fields, strengths, event_rules, *, seed: int) -> EventDraws`

- `fields`: the entrants of every draw, `draw_id`, `event_id`, `player_id` (and `week` when it
  comes from `weekly_choice.sample_fields`). An actual-field diagnostic repeats one field in
  every draw. Only these entrants are ever simulated, under their own `draw_id`.
- `strengths`: frozen prior-only PL worths, `player_id`, `strength` (> 0). A player ahead of
  the rest is chosen with probability strength / (sum of the remaining strengths).
- `event_rules`: `event_id` -> `EventSetup`.
- Per draw and event: withdrawals first (a withdrawn entrant has no order and no money), then
  one PL order over the remaining (active) entrants, `order` 1..n_active with no repeats; then
  declared ties merge adjacent orders into blocks that share the block's best order as their
  `position`; then the cut keeps every block whose position is at most `cut` (top `cut` and
  ties), the rest `cut`; then the finishes go through `event_scoring.settle_event` (pooled tie
  payouts, missed-cut payments, weights). No player-level payout is sampled on its own.

`EventDraws.results`: one row per `fields` row: `draw_id`, `event_id`, `player_id`, `status`
(`finished` | `cut` | `withdrawn`), `order`, `position` (finished players' finishing position),
`official_usd` (purse and missed-cut money), `bonus_usd` (bonus payments), `eligible_usd` and
`points` (summed over the kernel's rows for the player),
`available`, `reason`, `rule_version` (the kernel's), `mechanism_version` and
`ordering_version`. A withdrawn entrant earns 0 dollars and 0 points. An event whose
format the kernel does not support keeps a row per entrant with `available` False, NaN money and
points and the kernel's own `reason`, never a fabricated result and never a dropped row.

Ruling: ties are declared over the active PL order before the cut, so a tie across the cut line
makes the cut ("top N and ties").
Ruling: the same seed, fields, strengths and mechanisms give the same results; the paid schedule
consumes no randomness, so a purse change keeps every draw's finishes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fantasygolf.event_scoring import EventRules, settle_event
from fantasygolf.pl_forecast import ORDERING_VERSION, EventDraws, EventSetup, simulate_pl
from fantasygolf.weekly_choice import NO_START, sample_fields

FIXTURE = Path(__file__).parent / "fixtures" / "pl_forecast" / "small_field.json"
DATA = json.loads(FIXTURE.read_text(encoding="utf-8"))
VERSION = DATA["rules"]["version"]
WEIGHTS = DATA["rules"]["weights"]
PLAYERS = DATA["players"]
SCHEDULE = pd.DataFrame(DATA["schedule"])
MECHANISMS = "pl-mechanisms-test-1"
KEY = ["draw_id", "event_id", "player_id"]


@pytest.fixture
def bonus_schedule() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("position", 1, None, 1000, "synthetic first-place purse"),
            ("missed_cut", None, None, 5, "synthetic missed-cut payment"),
            ("bonus", None, "d", 20, "synthetic bonus payment 1"),
            ("bonus", None, "d", 30, "synthetic bonus payment 2"),
        ],
        columns=["kind", "position", "player_id", "amount_usd", "evidence"],
    )


def _rules(event_class="regular", fmt="individual") -> EventRules:
    return EventRules(
        version=VERSION, event_class=event_class, weights=WEIGHTS, format=fmt, missed_cut="eligible"
    )


def _setup(*, cut=None, p_withdraw=0.0, p_tie=0.0, schedule=SCHEDULE, **rules) -> EventSetup:
    return EventSetup(
        rules=_rules(**rules),
        paid_schedule=schedule,
        cut=cut,
        p_withdraw=p_withdraw,
        p_tie=p_tie,
        mechanism_version=MECHANISMS,
    )


def _actual_field(players, draws: int, event_id="E1") -> pd.DataFrame:
    """An actual-field diagnostic: the same entrants in every draw."""
    rows = [(d, event_id, p) for d in range(draws) for p in players]
    return pd.DataFrame(rows, columns=KEY)


def _strengths(values: dict) -> pd.DataFrame:
    return pd.DataFrame({"player_id": list(values), "strength": list(values.values())})


def _results(draws) -> pd.DataFrame:
    assert isinstance(draws, EventDraws)
    return draws.results


def _assert_coherent(out: pd.DataFrame, cut=None) -> None:
    """Per draw and event: one order per active entrant, tie blocks contiguous, the cut rule."""
    for _, g in out.groupby(["draw_id", "event_id"]):
        active = g[g["status"] != "withdrawn"]
        assert g.loc[g["status"] == "withdrawn", "order"].isna().all()
        assert sorted(active["order"].astype(float)) == list(range(1, len(active) + 1))
        done = g[g["status"] == "finished"]
        for position, block in done.groupby("position"):
            # a declared tie of c players at p occupies orders p .. p+c-1; elsewhere no repeats
            occupied = list(range(int(position), int(position) + len(block)))
            assert sorted(block["order"].astype(int)) == occupied
        missed = g[g["status"] == "cut"]
        if cut is None:
            assert missed.empty
        else:
            assert (done["position"] <= cut).all()
            assert active.loc[active["order"] <= cut, "status"].eq("finished").all()
            if len(done) and len(missed):
                assert missed["order"].min() > done["order"].max()


def test_two_player_order_matches_exact_probability():
    draws = 2000
    # P(a first) = s_a / (s_a + s_b); swapping which player is stronger moves it with them
    for s_a, s_b, exact in [(3.0, 1.0, 0.75), (1.0, 4.0, 0.2)]:
        out = _results(
            simulate_pl(
                _actual_field(["a", "b"], draws),
                _strengths({"a": s_a, "b": s_b}),
                {"E1": _setup()},
                seed=11,
            )
        )
        assert len(out) == 2 * draws
        assert set(out["status"]) == {"finished"}
        assert out.groupby("draw_id")["position"].apply(sorted).map(lambda p: p == [1, 2]).all()
        assert (out["order"].astype(float) == out["position"].astype(float)).all()
        first = out.loc[out["player_id"] == "a", "position"].eq(1).mean()
        assert first == pytest.approx(exact, abs=0.04)


def test_three_player_orderings_match_exact_probabilities():
    draws = 2500
    s = {"a": 3.0, "b": 2.0, "c": 1.0}
    out = _results(
        simulate_pl(_actual_field(list(s), draws), _strengths(s), {"E1": _setup()}, seed=5)
    )
    finishes = out.sort_values(["draw_id", "position"]).groupby("draw_id")["player_id"].agg("".join)
    share = finishes.value_counts(normalize=True)
    # PL: 3/6 x 2/3, 3/6 x 1/3, 2/6 x 3/4, 2/6 x 1/4, 1/6 x 3/5, 1/6 x 2/5
    exact = {"abc": 1 / 3, "acb": 1 / 6, "bac": 1 / 4, "bca": 1 / 12, "cab": 1 / 10, "cba": 1 / 15}
    assert set(share.index) <= set(exact)
    for ordering, p in exact.items():
        assert share.get(ordering, 0.0) == pytest.approx(p, abs=0.04), ordering


def test_uniform_field_is_symmetric_and_top_k_coherent():
    draws = 1500
    players = [f"p{i}" for i in range(1, 7)]
    out = _results(
        simulate_pl(
            _actual_field(players, draws),
            _strengths(dict.fromkeys(players, 2.0)),
            {"E1": _setup()},
            seed=3,
        )
    )
    assert len(out) == 6 * draws
    assert set(out["status"]) == {"finished"}
    rank = pd.crosstab(out["player_id"], out["position"], normalize="index")
    assert list(rank.columns) == [1, 2, 3, 4, 5, 6]
    assert np.allclose(rank.to_numpy(), 1 / 6, atol=0.045)
    for k in range(1, 7):
        top_k = out[out["position"] <= k].groupby("draw_id").size().reindex(range(draws))
        assert (top_k == k).all(), f"top {k}"
    _assert_coherent(out)
    # one shared settlement per draw: the positions pay the schedule, nothing sampled per player
    paid = out.groupby("draw_id")["official_usd"].sum()
    assert np.allclose(paid, 100.0)
    by_position = out.groupby("position")["official_usd"].agg(["min", "max"])
    assert by_position["min"].tolist() == by_position["max"].tolist() == [60, 30, 10, 0, 0, 0]
    assert np.allclose(out["points"], out["official_usd"] * WEIGHTS["regular"])


def test_pl_separates_official_payouts_from_bonuses(bonus_schedule):
    out = _results(
        simulate_pl(
            _actual_field(["b", "d"], 1),
            _strengths({"b": 1.0, "d": 1000.0}),
            {"E1": _setup(cut=1, schedule=bonus_schedule, event_class="signature")},
            seed=11,
        )
    ).set_index("player_id")

    assert out.loc["d", "status"] == "finished"
    assert out.loc["d", "position"] == 1
    assert out.loc["d", "official_usd"] == 1000
    assert out.loc["d", "bonus_usd"] == 50
    assert out.loc["d", "eligible_usd"] == 1000
    assert out.loc["d", "points"] == 1000 * WEIGHTS["signature"]

    assert out.loc["b", "status"] == "cut"
    assert out.loc["b", "official_usd"] == 5
    assert out.loc["b", "bonus_usd"] == 0


def test_cut_withdrawal_and_ties_use_shared_settlement(bonus_schedule):
    draws = 200
    s = {"a": 5.0, "b": 4.0, "c": 3.0, "d": 2.0, "e": 1.0}
    weight = WEIGHTS["signature"]

    def run(**mechanisms) -> pd.DataFrame:
        setup = _setup(event_class="signature", **mechanisms)
        fields = _actual_field(PLAYERS, draws)
        return _results(simulate_pl(fields, _strengths(s), {"E1": setup}, seed=21))

    # top 3 make the cut, no ties: 60/30/10 to the finishers, the missed-cut 5 to the other two
    out = run(cut=3)
    _assert_coherent(out, cut=3)
    counts = out.groupby("draw_id")["status"].value_counts().unstack(fill_value=0)
    assert (counts["finished"] == 3).all() and (counts["cut"] == 2).all()
    finished = out[out["status"] == "finished"]
    paid = finished.groupby("position")["official_usd"].agg(["min", "max"])
    assert paid["min"].tolist() == paid["max"].tolist() == [60, 30, 10]
    assert (out.loc[out["status"] == "cut", "official_usd"] == 5).all()
    assert np.allclose(out.groupby("draw_id")["official_usd"].sum(), 110.0)
    assert np.allclose(out["points"], out["official_usd"] * weight)
    assert set(out["mechanism_version"]) == {MECHANISMS}
    assert set(out["ordering_version"]) == {ORDERING_VERSION} != {MECHANISMS}
    assert set(out["rule_version"]) == {VERSION}

    # every adjacent pair tied: one block at position 1 pooling 60+30+10 over five players,
    # each still holding one order; and the tie across the cut line makes the cut
    for cut in (None, 3):
        out = run(cut=cut, p_tie=1.0)
        _assert_coherent(out, cut=cut)
        assert set(out["status"]) == {"finished"}
        assert (out["position"] == 1).all()
        assert np.allclose(out["official_usd"], 20.0)
        assert np.allclose(out["points"], 20.0 * weight)

    # everyone withdraws: rows kept, no order, no money
    out = run(cut=3, p_withdraw=1.0, schedule=bonus_schedule)
    assert len(out) == 5 * draws
    assert set(out["status"]) == {"withdrawn"}
    assert out["order"].isna().all()
    assert (out["official_usd"] == 0).all() and (out["points"] == 0).all()
    assert "bonus_usd" in out
    assert out["bonus_usd"].eq(0).all()

    # all three mechanisms at once: each draw settles exactly as the shared kernel settles it
    out = run(cut=3, p_withdraw=0.2, p_tie=0.3)
    _assert_coherent(out, cut=3)
    assert out["status"].eq("withdrawn").mean() == pytest.approx(0.2, abs=0.06)
    withdrawn = out[out["status"] == "withdrawn"]
    assert (withdrawn["official_usd"] == 0).all() and (withdrawn["points"] == 0).all()
    finished = out[out["status"] == "finished"]
    tied = finished.duplicated(["draw_id", "position"], keep=False).groupby(finished["draw_id"])
    assert 0 < tied.any().mean() < 1
    for _, g in out[out["status"] != "withdrawn"].groupby("draw_id"):
        kernel = settle_event(
            g[["player_id", "position", "status"]], SCHEDULE, _rules(event_class="signature")
        )
        expected = kernel.groupby("player_id")[["official_usd", "points"]].sum()
        got = g.set_index("player_id")[["official_usd", "points"]]
        pd.testing.assert_frame_equal(
            got.sort_index().astype(float), expected.sort_index().astype(float), check_names=False
        )


def _weekly_probabilities() -> pd.DataFrame:
    """Two weeks: W1A (capped) or W1B or no start, then W2 or no start. p8 is excluded from W2;
    p9 has strength but no choice rows at all."""
    rows = []
    for i in range(1, 9):
        player = f"p{i}"
        rows += [
            (player, "2027-01-04", "W1A", 0.45),
            (player, "2027-01-04", "W1B", 0.35),
            (player, "2027-01-04", NO_START, 0.20),
        ]
        excluded = player == "p8"
        rows += [
            (player, "2027-01-11", "W2", 0.0 if excluded else 0.7),
            (player, "2027-01-11", NO_START, 1.0 if excluded else 0.3),
        ]
    return pd.DataFrame(rows, columns=["player_id", "week", "event_id", "probability"])


def test_seeded_preseason_draws_preserve_joint_field_keys():
    capacities = pd.DataFrame({"event_id": ["W1A"], "capacity": [3]})
    fields = sample_fields(_weekly_probabilities(), capacities, seed=13, draws=40)
    s = _strengths({f"p{i}": float(i) for i in range(1, 10)})
    rules = {
        "W1A": _setup(cut=2),
        "W1B": _setup(p_tie=0.5),
        "W2": _setup(cut=3, p_withdraw=0.1),
    }

    first = _results(simulate_pl(fields, s, rules, seed=99))
    again = _results(simulate_pl(fields, s, rules, seed=99))
    pd.testing.assert_frame_equal(first, again)

    # exactly the sampled entrants under their own draw ids: none dropped, none resurrected
    keys = set(map(tuple, fields[KEY].to_numpy()))
    assert len(first) == len(fields)
    assert set(map(tuple, first[KEY].to_numpy())) == keys
    assert "p9" not in set(first["player_id"])
    assert first.loc[first["event_id"] == "W2", "player_id"].ne("p8").all()
    _assert_coherent(first[first["event_id"] == "W1B"])
    _assert_coherent(first[first["event_id"] == "W1A"], cut=2)
    _assert_coherent(first[first["event_id"] == "W2"], cut=3)

    def by_key(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.sort_values(KEY).reset_index(drop=True)

    # another seed: the same keys, other finishes
    other = by_key(_results(simulate_pl(fields, s, rules, seed=100)))
    base = by_key(first)
    pd.testing.assert_frame_equal(other[KEY], base[KEY])
    assert not other["order"].astype(float).equals(base["order"].astype(float))

    # a doubled purse keeps every draw's finishes and doubles the money
    doubled = SCHEDULE.assign(amount_usd=SCHEDULE["amount_usd"] * 2)
    richer_rules = {
        event: _setup(cut=r.cut, p_withdraw=r.p_withdraw, p_tie=r.p_tie, schedule=doubled)
        for event, r in rules.items()
    }
    richer = by_key(_results(simulate_pl(fields, s, richer_rules, seed=99)))
    pd.testing.assert_frame_equal(
        richer[[*KEY, "status", "order", "position"]], base[[*KEY, "status", "order", "position"]]
    )
    assert np.allclose(richer["official_usd"], 2 * base["official_usd"])


def test_unsupported_format_is_reported_like_the_shared_kernel():
    s = _strengths({"a": 3.0, "b": 2.0, "c": 1.0})
    rules = {"E1": _setup(), "E2": _setup(fmt="match_play")}
    kernel = settle_event(
        pd.DataFrame({"player_id": ["a"], "position": [1.0], "status": ["finished"]}),
        SCHEDULE,
        _rules(fmt="match_play"),
    )
    reason = kernel["reason"].iloc[0]
    actual = pd.concat([_actual_field("abc", 5, "E1"), _actual_field("abc", 5, "E2")])
    preseason = pd.DataFrame(
        [(0, "E1", "a"), (0, "E2", "b"), (0, "E2", "c"), (1, "E2", "a"), (1, "E1", "c")],
        columns=KEY,
    )
    for fields in (actual, preseason):
        out = _results(simulate_pl(fields, s, rules, seed=2))
        assert len(out) == len(fields)
        unsupported = out[out["event_id"] == "E2"]
        assert len(unsupported) == (fields["event_id"] == "E2").sum()
        assert not unsupported["available"].any()
        assert unsupported["official_usd"].isna().all() and unsupported["points"].isna().all()
        assert set(unsupported["reason"]) == {reason}
        assert "bonus_usd" in unsupported
        assert unsupported["bonus_usd"].isna().all()
        supported = out[out["event_id"] == "E1"]
        assert supported["available"].all()
        assert supported["official_usd"].notna().all()

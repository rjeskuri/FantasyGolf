"""Regular and playoff roster transitions: `fantasygolf.roster`, a pure state machine, no I/O.

The contract these tests pin (docs/design.md, Roster transitions, documents it). Every input is
built by keyword; player and event ids are synthetic.

`RosterRules(version, groups, duplicates=None)`: the versioned league rules.

- `groups`: entry-form group number (1..20) -> the player_ids eligible in that group. Slot N
  holds the group-N golfer, so slots are the ints 1..20.
- `duplicates`: whether a playoff wildcard may bring in a player already rostered in another
  slot: "allowed", "rejected" or None (no documented rule, so the action is unresolved).
- The allowances the supplied rules settle (two regular same-group swaps; three playoff
  same-group swaps and one playoff wildcard whose outgoing slot is not 19) are the defaults; the
  tests never pass them.

`start_regular(roster, rules) -> RosterState`: the entry, `roster` mapping slot (1..20) ->
player_id, one eligible player per group.

`RosterState` (a new object per transition; inputs are never mutated):

- `phase`: "regular" | "playoff".
- `roster`: Mapping slot -> player_id, the latest roster after every applied action.
- `remaining`: Mapping {"swap": int, "wildcard": int}; regular starts at {2, 0}, playoffs at {3, 1}.
- `earned`: the phase's locked points, records with `.slot`, `.player_id`, `.event_id`, `.points`.
- `actions`: the applied actions, records with `.action` and `.decision_at`.
- `regular`: None in the regular phase; in playoffs, the final regular state, unchanged.

`Action(kind, effective_at, slot=None, incoming=None, event_id=None, points=None)`:

- kind "swap": same-group replacement of `slot`'s player by `incoming`, from `effective_at` on.
- kind "wildcard" (playoffs only): any player, on or off the entry form, into `slot` != 19.
- kind "score": a completed event `event_id` starting at `effective_at`; `points` maps player_id
  -> KFGL points. Each slot earns the points of the player holding it at `effective_at`; points
  of players not holding a slot then are ignored.
- `effective_at` is an ISO 8601 timestamp with offset and is required: None is rejected. A swap
  or wildcard may not take effect at or before an already-scored event (it would rewrite a locked
  interval); a scored event earlier than a pending swap's `effective_at` still credits the
  incumbent.

`apply_action(state, action, *, rules, decision_at) -> RosterState` and
`begin_playoffs(state, rules) -> RosterState` (fresh playoff allowances and points, the final
regular roster carried, the regular state kept as `.regular`). An invalid action raises
`RosterError`; one blocked only by an undocumented rule raises its subclass `UnresolvedRule`.
"""

import pytest

from fantasygolf.roster import (
    Action,
    RosterError,
    RosterRules,
    UnresolvedRule,
    apply_action,
    begin_playoffs,
    start_regular,
)

GROUPS = {g: tuple(f"g{g:02d}p{k}" for k in range(1, 5)) for g in range(1, 21)}
ENTRY = {g: f"g{g:02d}p1" for g in range(1, 21)}
RULES = RosterRules(version="kfgl-test-1", groups=GROUPS)
DECIDED = "2027-01-10T12:00:00-05:00"


def at(day: str) -> str:
    """Midnight Eastern on a 2027 month-day, e.g. at("03-05")."""
    return f"2027-{day}T00:00:00-05:00"


def swap(slot, incoming, day="02-01"):
    return Action(kind="swap", slot=slot, incoming=incoming, effective_at=at(day))


def wildcard(slot, incoming, day="08-10"):
    return Action(kind="wildcard", slot=slot, incoming=incoming, effective_at=at(day))


def score(event_id, day, points):
    return Action(kind="score", event_id=event_id, points=points, effective_at=at(day))


def apply(state, action, rules=RULES):
    return apply_action(state, action, rules=rules, decision_at=DECIDED)


def snap(state):
    """Every observable field as plain values, to compare a state before and after."""
    return (
        state.phase,
        dict(state.roster),
        dict(state.remaining),
        sorted((e.slot, e.player_id, e.event_id, float(e.points)) for e in state.earned),
        len(state.actions),
        None if state.regular is None else snap(state.regular),
    )


def credit(state):
    """Locked points per player_id."""
    out = {}
    for e in state.earned:
        out[e.player_id] = out.get(e.player_id, 0.0) + float(e.points)
    return out


def total(state):
    return sum(float(e.points) for e in state.earned)


def assert_rejected(state, action, rules=RULES, error=RosterError):
    before = snap(state)
    with pytest.raises(error):
        apply(state, action, rules)
    assert snap(state) == before


def test_start_regular_validates_the_entry():
    state = start_regular(ENTRY, RULES)
    assert state.phase == "regular"
    assert dict(state.roster) == ENTRY
    assert dict(state.remaining) == {"swap": 2, "wildcard": 0}
    assert list(state.earned) == [] and list(state.actions) == [] and state.regular is None

    missing = {g: p for g, p in ENTRY.items() if g != 20}
    wrong_group = {**ENTRY, 4: "g05p2"}
    extra_slot = {**ENTRY, 21: "g05p2"}
    for bad in (missing, wrong_group, extra_slot):
        with pytest.raises(RosterError):
            start_regular(bad, RULES)


def test_regular_allowance_and_same_group_boundary():
    start = start_regular(ENTRY, RULES)
    before = snap(start)

    # Illegal on a fresh regular roster: cross-group, off-form, a regular wildcard, no slot 21.
    for bad in (
        swap(3, "g04p2"),
        swap(3, "offform-1"),
        wildcard(5, "g05p2", day="02-01"),
        swap(21, "g05p2"),
    ):
        assert_rejected(start, bad)

    one = apply(start, swap(3, "g03p2"))
    assert snap(start) == before  # the prior state is never mutated
    assert dict(one.roster) == {**ENTRY, 3: "g03p2"}
    assert dict(one.remaining) == {"swap": 1, "wildcard": 0}
    assert one.actions[-1].decision_at == DECIDED
    assert one.actions[-1].action == swap(3, "g03p2")

    # Group 19 takes a normal same-group swap in the regular season.
    two = apply(one, swap(19, "g19p4", day="03-01"))
    assert dict(two.roster) == {**ENTRY, 3: "g03p2", 19: "g19p4"}
    assert dict(two.remaining) == {"swap": 0, "wildcard": 0}

    # A third regular swap is rejected, however legal its group.
    assert_rejected(two, swap(7, "g07p3", day="04-01"))
    assert_rejected(two, swap(3, "g03p3", day="04-01"))


def test_playoff_allowances_and_outgoing_slot_nineteen():
    playoff = begin_playoffs(start_regular(ENTRY, RULES), RULES)
    assert playoff.phase == "playoff"
    assert dict(playoff.remaining) == {"swap": 3, "wildcard": 1}

    # Wildcard out of slot 19 is rejected, whoever comes in; a cross-group swap is still illegal.
    assert_rejected(playoff, wildcard(19, "offform-1"))
    assert_rejected(playoff, wildcard(19, "g19p2"))
    assert_rejected(playoff, swap(2, "g03p2", day="08-10"))

    state = apply(playoff, swap(1, "g01p2", day="08-10"))
    state = apply(state, swap(2, "g02p3", day="08-10"))
    state = apply(state, swap(19, "g19p2", day="08-10"))  # a same-group Group 19 swap is legal
    assert dict(state.remaining) == {"swap": 0, "wildcard": 1}

    # A fourth same-group swap is rejected even with the wildcard unused.
    assert_rejected(state, swap(4, "g04p2", day="08-10"))
    assert_rejected(state, wildcard(19, "offform-1"))

    # The wildcard brings an off-form player into a slot other than 19.
    state = apply(state, wildcard(20, "offform-1"))
    assert dict(state.roster) == {
        **ENTRY,
        1: "g01p2",
        2: "g02p3",
        19: "g19p2",
        20: "offform-1",
    }
    assert dict(state.remaining) == {"swap": 0, "wildcard": 0}

    # Only one wildcard.
    assert_rejected(state, wildcard(6, "offform-2"))


def test_wildcard_ignores_incoming_group_but_not_outgoing_slot():
    playoff = begin_playoffs(start_regular(ENTRY, RULES), RULES)
    # An incoming Group 19 player may fill slot 5 by wildcard; the restriction is on the outgoing.
    state = apply(playoff, wildcard(5, "g19p2"))
    assert state.roster[5] == "g19p2" and state.roster[19] == "g19p1"
    assert dict(state.remaining) == {"swap": 3, "wildcard": 0}


@pytest.mark.parametrize(
    ("duplicates", "error"),
    [("allowed", None), ("rejected", RosterError), (None, UnresolvedRule)],
)
def test_duplicate_wildcard_follows_the_rule_version(duplicates, error):
    rules = RosterRules(version=f"kfgl-test-dup-{duplicates}", groups=GROUPS, duplicates=duplicates)
    playoff = begin_playoffs(start_regular(ENTRY, rules), rules)
    duplicate = wildcard(5, "g07p1")  # g07p1 already holds slot 7

    if error is None:
        state = apply(playoff, duplicate, rules)
        assert state.roster[5] == "g07p1" and state.roster[7] == "g07p1"
    else:
        assert_rejected(playoff, duplicate, rules, error)
        if error is RosterError:
            with pytest.raises(RosterError) as raised:
                apply(playoff, duplicate, rules)
            assert not isinstance(raised.value, UnresolvedRule)

    # A wildcard that duplicates nobody is legal under every version.
    assert apply(playoff, wildcard(5, "g07p2"), rules).roster[5] == "g07p2"


def test_playoff_carries_roster_but_separates_points():
    regular = start_regular(ENTRY, RULES)
    regular = apply(regular, swap(3, "g03p2", day="02-01"))
    regular = apply(regular, score("r1", "02-05", {"g03p1": 999.0, "g03p2": 600.0, "g05p1": 400.0}))
    assert total(regular) == pytest.approx(1000.0)
    before = snap(regular)

    playoff = begin_playoffs(regular, RULES)
    assert snap(regular) == before
    assert playoff.phase == "playoff"
    assert dict(playoff.roster) == {**ENTRY, 3: "g03p2"}  # final regular roster, with its swap
    # The unused regular swap does not add to the playoff allowance.
    assert dict(playoff.remaining) == {"swap": 3, "wildcard": 1}
    assert list(playoff.earned) == []
    assert snap(playoff.regular) == before

    playoff = apply(playoff, score("p1", "08-14", {"g03p2": 50.0, "g05p1": 25.0}))
    assert total(playoff) == pytest.approx(75.0)
    assert credit(playoff) == pytest.approx({"g03p2": 50.0, "g05p1": 25.0})
    assert total(playoff.regular) == pytest.approx(1000.0)
    assert snap(playoff.regular) == before

    with pytest.raises(RosterError):
        begin_playoffs(playoff, RULES)


def test_swap_locks_earned_points_and_obeys_effective_cutoff():
    state = start_regular(ENTRY, RULES)
    state = apply(state, score("e1", "03-05", {"g03p1": 100.0, "g03p2": 70.0}))
    state = apply(state, swap(3, "g03p2", day="03-09"))
    # The outgoing player keeps what he earned in slot 3; the replacement inherits none of it.
    assert credit(state) == pytest.approx({"g03p1": 100.0})
    assert {(e.slot, e.player_id, e.event_id) for e in state.earned} == {(3, "g03p1", "e1")}

    state = apply(state, score("e2", "03-12", {"g03p1": 40.0, "g03p2": 30.0}))
    assert credit(state) == pytest.approx({"g03p1": 100.0, "g03p2": 30.0})

    # A swap decided now but effective later cannot change an earlier event's credit.
    state = apply(state, swap(4, "g04p2", day="04-20"))
    assert state.roster[4] == "g04p2"
    state = apply(state, score("e3", "04-16", {"g04p1": 10.0, "g04p2": 20.0}))
    state = apply(state, score("e4", "04-23", {"g04p1": 5.0, "g04p2": 7.0}))
    assert credit(state) == pytest.approx(
        {"g03p1": 100.0, "g03p2": 30.0, "g04p1": 10.0, "g04p2": 7.0}
    )
    assert {(e.slot, e.player_id, e.event_id) for e in state.earned} == {
        (3, "g03p1", "e1"),
        (3, "g03p2", "e2"),
        (4, "g04p1", "e3"),
        (4, "g04p2", "e4"),
    }


def test_backdated_or_untimed_action_is_rejected():
    state = start_regular(ENTRY, RULES)
    state = apply(state, score("e1", "03-05", {"g06p1": 100.0, "g06p2": 300.0}))

    # Taking effect before an already-scored event would rewrite its locked interval.
    assert_rejected(state, swap(6, "g06p2", day="03-01"))
    # Effective timing must be explicit.
    assert_rejected(state, Action(kind="swap", slot=6, incoming="g06p2", effective_at=None))

    later = apply(state, swap(6, "g06p2", day="03-09"))
    assert later.roster[6] == "g06p2"
    assert credit(later) == pytest.approx({"g06p1": 100.0})

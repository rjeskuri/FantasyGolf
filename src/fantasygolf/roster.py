"""Regular and playoff roster transitions: a pure state machine, no I/O.

`start_regular` validates an entry, `apply_action` applies one swap, wildcard or scored event and
`begin_playoffs` carries the final regular roster into the separate playoff contest. Every call
returns a new `RosterState` and never mutates its inputs. docs/design.md (Roster transitions)
documents the contract.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from types import MappingProxyType

SLOTS = tuple(range(1, 21))
DUPLICATE_RULES = ("allowed", "rejected", None)
KINDS = ("swap", "wildcard", "score")


class RosterError(ValueError):
    """An action, entry or transition the rules do not allow."""


class UnresolvedRule(RosterError):
    """An action blocked only by a rule the supplied rule version leaves undocumented."""


@dataclass(frozen=True)
class RosterRules:
    """The versioned league rules for one season's rosters.

    `groups` maps entry-form group 1..20 to its eligible player_ids; slot N holds the group-N
    golfer. `duplicates` says whether an action may bring in a player already rostered in another
    slot: "allowed", "rejected" or None when no rule is documented. The allowances default to the
    supplied rules: two regular swaps; three playoff swaps and one playoff wildcard whose outgoing
    slot is not `wildcard_barred_slot`.
    """

    version: str
    groups: Mapping[int, tuple[str, ...]]
    duplicates: str | None = None
    regular_swaps: int = 2
    playoff_swaps: int = 3
    playoff_wildcards: int = 1
    wildcard_barred_slot: int = 19

    def __post_init__(self) -> None:
        if self.duplicates not in DUPLICATE_RULES:
            raise ValueError(
                f"duplicates must be one of {DUPLICATE_RULES}, got {self.duplicates!r}"
            )


@dataclass(frozen=True)
class Action:
    """One roster action: a same-group "swap", a playoff "wildcard" or a completed "score" event.

    `effective_at` (ISO 8601 with offset) is when a swap or wildcard takes effect, or when a
    scored event starts. `points` maps player_id to KFGL points for a "score".
    """

    kind: str
    effective_at: str | None
    slot: int | None = None
    incoming: str | None = None
    event_id: str | None = None
    points: Mapping[str, float] | None = None


@dataclass(frozen=True)
class Earned:
    """Points locked to the player who held `slot` when event `event_id` started."""

    slot: int
    player_id: str
    event_id: str
    points: float


@dataclass(frozen=True)
class Applied:
    """An applied action and when it was decided."""

    action: Action
    decision_at: str


@dataclass(frozen=True)
class RosterState:
    """One phase's roster after its applied actions.

    `tenure` keeps, per slot, the (effective from, player_id) changes in time order (None for the
    phase start), so a scored event credits whoever held the slot when it started. `roster` is the
    latest holder per slot, including swaps that take effect later.
    """

    phase: str
    tenure: Mapping[int, tuple[tuple[datetime | None, str], ...]]
    remaining: Mapping[str, int]
    earned: tuple[Earned, ...] = ()
    actions: tuple[Applied, ...] = ()
    regular: RosterState | None = None

    @property
    def roster(self) -> Mapping[int, str]:
        return MappingProxyType({slot: changes[-1][1] for slot, changes in self.tenure.items()})

    def roster_at(self, at: datetime) -> Mapping[int, str]:
        """The effective holder of each slot at `at`."""
        return _frozen({slot: _holder(changes, at) for slot, changes in self.tenure.items()})


def start_regular(roster: Mapping[int, str], rules: RosterRules) -> RosterState:
    """The regular-season state for an entry of one eligible player per group."""
    if set(roster) != set(SLOTS):
        raise RosterError(f"an entry fills exactly slots 1..20, got {sorted(roster)}")
    for slot in SLOTS:
        if roster[slot] not in rules.groups.get(slot, ()):
            raise RosterError(f"{roster[slot]!r} is not eligible in group {slot}")
    for slot in SLOTS:
        incoming = roster[slot]
        others = (other for other, player in roster.items() if other != slot and player == incoming)
        _check_duplicate(others, slot, incoming, rules)
    return RosterState(
        phase="regular",
        tenure=_frozen({slot: ((None, roster[slot]),) for slot in SLOTS}),
        remaining=_frozen({"swap": rules.regular_swaps, "wildcard": 0}),
    )


def apply_action(
    state: RosterState, action: Action, *, rules: RosterRules, decision_at: str
) -> RosterState:
    """The state after `action`; raises `RosterError` (or `UnresolvedRule`) if it is not allowed."""
    _timestamp(decision_at, "decision_at")
    if action.kind not in KINDS:
        raise RosterError(f"unknown action kind {action.kind!r}")
    effective = _timestamp(action.effective_at, "effective_at")
    applied = (*state.actions, Applied(action=action, decision_at=decision_at))
    if action.kind == "score":
        earned = _score(state, action, effective)
        return replace(state, earned=(*state.earned, *earned), actions=applied)

    slot = action.slot
    if slot not in SLOTS:
        raise RosterError(f"slot must be one of 1..20, got {slot!r}")
    if state.remaining[action.kind] < 1:
        raise RosterError(f"no {action.kind} left in the {state.phase} phase")
    if action.kind == "swap":
        if action.incoming not in rules.groups.get(slot, ()):
            raise RosterError(f"{action.incoming!r} is not eligible in group {slot}")
    else:
        if state.phase != "playoff":
            raise RosterError("a wildcard is only allowed in the playoffs")
        if slot == rules.wildcard_barred_slot:
            raise RosterError(f"a wildcard may not replace slot {slot}")
        if not isinstance(action.incoming, str) or not action.incoming:
            raise RosterError("a wildcard needs an incoming player_id")
    if action.incoming == state.roster[slot]:
        raise RosterError(f"{action.incoming!r} already holds slot {slot}")
    _check_timing(state, slot, effective)
    # This change follows the slot's last commitment, so it overlaps all later tenures.
    others = (
        other
        for other, changes in state.tenure.items()
        if other != slot
        and (
            _holder(changes, effective) == action.incoming
            or any(
                start is not None and start > effective and player == action.incoming
                for start, player in changes
            )
        )
    )
    _check_duplicate(others, slot, action.incoming, rules)

    tenure = dict(state.tenure)
    tenure[slot] = (*tenure[slot], (effective, action.incoming))
    remaining = {**state.remaining, action.kind: state.remaining[action.kind] - 1}
    return replace(state, tenure=_frozen(tenure), remaining=_frozen(remaining), actions=applied)


def begin_playoffs(
    state: RosterState, rules: RosterRules, *, starts_at: str | None = None
) -> RosterState:
    """Start the playoffs with fresh allowances. A dated boundary preserves pending tenures."""
    if state.phase != "regular":
        raise RosterError(f"playoffs begin from the regular phase, not {state.phase!r}")
    tenure = {slot: ((None, player),) for slot, player in state.roster.items()}
    if starts_at is not None:
        boundary = _timestamp(starts_at, "starts_at")
        for slot, changes in state.tenure.items():
            earlier = [player for start, player in changes if start is None or start < boundary]
            pending = [
                (start, player)
                for start, player in changes
                if start is not None and start >= boundary
            ]
            tenure[slot] = ((None, earlier[-1]), *pending)
    return RosterState(
        phase="playoff",
        tenure=_frozen(tenure),
        remaining=_frozen({"swap": rules.playoff_swaps, "wildcard": rules.playoff_wildcards}),
        regular=state,
    )


def _score(state: RosterState, action: Action, effective: datetime) -> list[Earned]:
    if not action.event_id:
        raise RosterError("a score needs an event_id")
    if not isinstance(action.points, Mapping):
        raise RosterError("a score needs points by player_id")
    if any(
        a.action.kind == "score" and a.action.event_id == action.event_id for a in state.actions
    ):
        raise RosterError(f"event {action.event_id!r} is already scored in this phase")
    earned = []
    for slot in SLOTS:
        holder = _holder(state.tenure[slot], effective)
        if holder in action.points:
            points = float(action.points[holder])
            earned.append(
                Earned(slot=slot, player_id=holder, event_id=action.event_id, points=points)
            )
    return earned


def _holder(changes: tuple[tuple[datetime | None, str], ...], at: datetime) -> str:
    for start, player in reversed(changes):
        if start is None or start <= at:
            return player
    raise AssertionError("every tenure starts at the phase start")


def _check_timing(state: RosterState, slot: int, effective: datetime) -> None:
    """A change may not take effect at or before a scored event or the slot's latest change."""
    phases = [state] if state.regular is None else [state, state.regular]
    for phase in phases:
        for applied in phase.actions:
            if applied.action.kind != "score":
                continue
            scored = _timestamp(applied.action.effective_at, "effective_at")
            if effective <= scored:
                raise RosterError(
                    f"effective {effective.isoformat()} is not after scored event "
                    f"{applied.action.event_id!r} ({scored.isoformat()})"
                )
    latest = state.tenure[slot][-1][0]
    if latest is not None and effective <= latest:
        raise RosterError(
            f"slot {slot} already changes at {latest.isoformat()}; a later change must follow it"
        )


def _check_duplicate(others: Iterator[int], slot: int, incoming: str, rules: RosterRules) -> None:
    if rules.duplicates == "allowed":
        return
    other = next(others, None)
    if other is None:
        return
    if rules.duplicates == "rejected":
        raise RosterError(f"{incoming!r} already holds slot {other} (rules {rules.version})")
    raise UnresolvedRule(
        f"rules {rules.version} do not document whether {incoming!r}, already in slot "
        f"{other}, may also fill slot {slot}"
    )


def _timestamp(value: object, name: str) -> datetime:
    if not isinstance(value, str):
        raise RosterError(f"{name} must be an ISO 8601 timestamp with offset, got {value!r}")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise RosterError(f"{name} is not an ISO 8601 timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        raise RosterError(f"{name} needs a UTC offset: {value!r}")
    return parsed


def _frozen(mapping: Mapping) -> Mapping:
    return MappingProxyType(dict(mapping))

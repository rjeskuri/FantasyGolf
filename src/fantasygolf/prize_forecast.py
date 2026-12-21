"""Prize forecasts gated on league evidence.

`evaluate_prizes` scores our replayed policy alternatives (`policy_replay.PolicyResult`) and an
anonymous opponent field on the same league-wide draws, and turns them into finish and prize
distributions only when the evidence supports it: a complete opponent field, an official prize
schedule and a recognized tie treatment for every modelled phase. Otherwise it returns the
points alone, with the missing evidence named. Supplied (hypothetical) evidence runs as a
labelled sensitivity. It computes hypothetical awards only and never reads a realized standing.
docs/design.md (Prize forecasts) documents the contract.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fantasygolf.policy_replay import DRAW, PHASES, PolicyResult

SUPPORTED, HYPOTHETICAL, POINTS_ONLY = "supported", "hypothetical", "points_only"
BASES = ("observed", "hypothetical")
TIE_TREATMENTS = ("split",)
OFFICIAL = "official"
OPPONENT = ["entrant_id", "phase", "event_id", "slot", "player_id"]
PRIZE = ["phase", "place", "amount", "status"]
POINTS = ["entrant", "draw_id", "phase", "points"]
PRIZES = ["policy", "phase", "place", "probability"]
AWARDS = ["policy", "phase", "expected_award", "p_award"]
TOLERANCE = 1e-9  # points this close are tied


@dataclass(frozen=True)
class PrizeResult:
    """`mode` (`supported` | `hypothetical` | `points_only`), `reasons` (evidence kind ->
    why), `points` (`entrant`, `draw_id`, `phase`, `points`), and, unless points-only, `prizes`
    (`policy`, `phase`, `place`, `probability`) and `awards` (`policy`, `phase`,
    `expected_award`, `p_award`)."""

    mode: str
    reasons: Mapping[str, str]
    points: pd.DataFrame = field(repr=False)
    prizes: pd.DataFrame | None = field(default=None, repr=False)
    awards: pd.DataFrame | None = field(default=None, repr=False)


def evaluate_prizes(
    policy_results: Mapping[str, PolicyResult],
    opponent_rosters: pd.DataFrame | None,
    *,
    prize_rules: pd.DataFrame | None,
    tie_rules: Mapping[str, str] | None,
    coverage: Mapping,
) -> PrizeResult:
    """Each policy result against the opponent field, on the results' shared draws. ValueError
    on results without common draws, an unknown coverage basis or a malformed field."""
    basis = coverage.get("basis")
    if basis not in BASES:
        raise ValueError(f"coverage basis must be one of {BASES}, got {basis!r}")
    draws = _common_draws(policy_results)
    phases = [
        p for p in PHASES if any(p in set(r.modelled["phase"]) for r in policy_results.values())
    ]
    slots = max(len(r.state.tenure) for r in policy_results.values())
    field_rows = _field(opponent_rosters, policy_results, draws)

    ours = pd.concat(
        [r.modelled.assign(entrant=name)[POINTS] for name, r in policy_results.items()],
        ignore_index=True,
    )
    theirs = _opponent_points(
        field_rows, draws, sparse=all(r.sparse for r in policy_results.values())
    )
    points = pd.concat([ours, theirs], ignore_index=True) if len(theirs) else ours
    points = points.astype({"draw_id": int, "points": float})

    missing = {
        kind: reason
        for kind, reason in (
            (
                "opponents",
                _opponents_gap(field_rows, draws, coverage.get("field_size"), phases, slots),
            ),
            ("prizes", _prizes_gap(prize_rules, phases)),
            ("ties", _ties_gap(tie_rules, phases)),
        )
        if reason
    }
    if unavailable := sorted(set(points.loc[points["points"].isna(), "phase"])):
        missing["forecasts"] = f"unavailable roster forecasts in {', '.join(unavailable)}"
    if missing:
        return PrizeResult(POINTS_ONLY, missing, points)

    tables = {
        phase: dict(
            zip(
                prize_rules.loc[prize_rules["phase"].eq(phase), "place"].astype(int),
                prize_rules.loc[prize_rules["phase"].eq(phase), "amount"].astype(float),
                strict=True,
            )
        )
        for phase in phases
    }
    prizes, awards = _distributions(policy_results, theirs, draws, phases, tables)
    if basis == HYPOTHETICAL:
        note = "hypothetical: supplied for a sensitivity, not observed league evidence"
        reasons = {"opponents": note, "prizes": note, "ties": note}
        return PrizeResult(HYPOTHETICAL, reasons, points, prizes, awards)
    n = field_rows["entrant_id"].nunique()
    reasons = {
        "opponents": f"observed: all {n} opponents hold a roster at every modelled event",
        "prizes": f"observed: an official prize schedule for {', '.join(phases)}",
        "ties": f"observed: {', '.join(f'{p} {tie_rules[p]}' for p in phases)}",
    }
    return PrizeResult(SUPPORTED, reasons, points, prizes, awards)


def _common_draws(policy_results: Mapping[str, PolicyResult]) -> pd.DataFrame:
    if not policy_results:
        raise ValueError("no policy results to evaluate")
    frames = [
        _canonical(r.event_draws if r.event_draws is not None else r.draws)
        for r in policy_results.values()
    ]
    if any(not frames[0].equals(f) for f in frames[1:]):
        raise ValueError("policy results must share the same league-wide draws")
    return frames[0]


def _canonical(draws: pd.DataFrame) -> pd.DataFrame:
    frame = draws[DRAW].astype({"draw_id": int, "event_id": str, "player_id": str})
    frame = frame.astype({"points": float})
    return frame.sort_values(DRAW[:3]).reset_index(drop=True)


def _field(opponents, policy_results, draws: pd.DataFrame) -> pd.DataFrame:
    """The opponent rows at the drawn events, checked for shape."""
    if opponents is None:
        return pd.DataFrame(columns=OPPONENT)
    absent = set(OPPONENT) - set(opponents.columns)
    if absent:
        raise ValueError(f"opponent_rosters lacks columns {sorted(absent)}")
    rows = opponents[OPPONENT].astype({"entrant_id": str, "event_id": str, "player_id": str})
    if rows.duplicated(["entrant_id", "event_id", "slot"]).any():
        raise ValueError("opponent_rosters holds a slot twice at one event")
    if rows.groupby("event_id")["phase"].nunique().gt(1).any():
        raise ValueError("opponent_rosters puts one event in more than one phase")
    clash = set(rows["entrant_id"]) & set(policy_results)
    if clash:
        raise ValueError(f"opponent entrant ids clash with policy names: {sorted(clash)}")
    return rows.loc[rows["event_id"].isin(set(draws["event_id"]))].reset_index(drop=True)


def _opponent_points(rows: pd.DataFrame, draws: pd.DataFrame, *, sparse: bool) -> pd.DataFrame:
    """Per opponent, draw and phase: points from the players it held."""
    if rows.empty:
        return pd.DataFrame(columns=POINTS)
    joined = rows.merge(draws, on=["event_id", "player_id"])
    grouped = joined.groupby(["entrant_id", "draw_id", "phase"])["points"]
    counts = grouped.count()
    pairs = rows[["entrant_id", "phase"]].drop_duplicates()
    index = pd.MultiIndex.from_tuples(
        [
            (entrant, d, phase)
            for entrant, phase in pairs.itertuples(index=False)
            for d in sorted(set(draws["draw_id"]))
        ],
        names=["entrant_id", "draw_id", "phase"],
    )
    if sparse:
        required = grouped.size().reindex(index, fill_value=0)
    else:
        required = rows.groupby(["entrant_id", "phase"]).size().reindex(index.droplevel("draw_id"))
        required.index = index
    summed = grouped.sum().reindex(index, fill_value=0.0)
    frame = summed.where(counts.reindex(index, fill_value=0).eq(required)).reset_index()
    return frame.rename(columns={"entrant_id": "entrant"})[POINTS]


def _opponents_gap(rows: pd.DataFrame, draws: pd.DataFrame, size, phases, slots: int) -> str:
    """A phase's events are those the opponent rows place in it, and every drawn event (the
    events our results score) must be among them."""
    gaps = []
    entrants = sorted(set(rows["entrant_id"]))
    if size is None:
        gaps.append("the league's field size is unknown")
    elif len(entrants) != int(size):
        gaps.append(f"{len(entrants)} of the league's {int(size)} opponents are supplied")
    uncovered = sorted(set(draws["event_id"]) - set(rows["event_id"]))
    if uncovered and not rows.empty:
        gaps.append(f"no opponent roster at the modelled event(s) {', '.join(uncovered)}")
    for phase in phases:
        events = sorted(set(rows.loc[rows["phase"].eq(phase), "event_id"]))
        if not events:
            gaps.append(f"no opponent roster for the {phase} phase")
            continue
        held = rows.loc[rows["phase"].eq(phase)].groupby(["entrant_id", "event_id"])["slot"]
        counts = held.nunique()
        short = [
            f"{entrant} at {event}"
            for entrant in entrants
            for event in events
            if counts.get((entrant, event), 0) < slots
        ]
        if short:
            gaps.append(f"{phase} phase: no full roster of {slots} slots for {', '.join(short)}")
    return "; ".join(gaps)


def _prizes_gap(prize_rules: pd.DataFrame | None, phases: list[str]) -> str:
    if prize_rules is None:
        return "no prize schedule"
    absent = set(PRIZE) - set(prize_rules.columns)
    if absent:
        return f"the prize schedule lacks {sorted(absent)}"
    gaps = []
    for phase in phases:
        rows = prize_rules.loc[prize_rules["phase"].eq(phase)]
        amounts = pd.to_numeric(rows["amount"], errors="coerce")
        places = pd.to_numeric(rows["place"], errors="coerce")
        if rows.empty:
            gaps.append(f"no prize schedule for the {phase} phase")
        elif rows["status"].ne(OFFICIAL).any():
            gaps.append(f"the {phase} prize schedule is not official (approximate language)")
        elif amounts.isna().any():
            gaps.append(f"the {phase} prize amounts are unstated")
        elif places.isna().any() or places.lt(1).any() or places.duplicated().any():
            gaps.append(f"the {phase} prize places are not distinct places from 1")
    return "; ".join(gaps)


def _ties_gap(tie_rules: Mapping[str, str] | None, phases: list[str]) -> str:
    if tie_rules is None:
        return "no tie rule"
    gaps = []
    for phase in phases:
        rule = tie_rules.get(phase)
        if rule is None:
            gaps.append(f"no tie rule for the {phase} phase")
        elif rule not in TIE_TREATMENTS:
            gaps.append(f"the {phase} tie treatment {rule!r} is not one of {TIE_TREATMENTS}")
    return "; ".join(gaps)


def _distributions(policy_results, theirs, draws, phases, tables):
    """Our finish distribution and awards per policy and phase, ties split (`split`)."""
    draw_ids = sorted(set(draws["draw_id"]))
    prizes, awards = [], []
    for phase in phases:
        field_phase = theirs.loc[theirs["phase"].eq(phase)]
        opponents = field_phase.pivot(index="entrant", columns="draw_id", values="points")
        opponents = opponents.reindex(columns=draw_ids).to_numpy(dtype=float)
        table = tables[phase]
        for name, result in policy_results.items():
            modelled = result.modelled.loc[result.modelled["phase"].eq(phase)]
            mine = modelled.set_index("draw_id")["points"].reindex(draw_ids, fill_value=0.0)
            mine = mine.to_numpy(dtype=float)
            ahead = (opponents > mine + TOLERANCE).sum(axis=0)
            tied = (np.abs(opponents - mine) <= TOLERANCE).sum(axis=0)
            position = 1 + ahead
            award = np.array(
                [
                    sum(table.get(place, 0.0) for place in range(p, p + t + 1)) / (t + 1)
                    for p, t in zip(position, tied, strict=True)
                ]
            )
            places = np.arange(1, len(opponents) + 2)
            prizes += [
                (name, phase, int(place), float(np.mean(position == place))) for place in places
            ]
            awards.append((name, phase, float(award.mean()), float(np.mean(award > 0))))
    return pd.DataFrame(prizes, columns=PRIZES), pd.DataFrame(awards, columns=AWARDS)

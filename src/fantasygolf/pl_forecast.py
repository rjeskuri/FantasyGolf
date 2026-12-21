"""Plackett-Luce full-field challenger: seeded finishing orders settled by the shared kernel.

`simulate_pl` draws, for every draw and event of a field frame, withdrawals, one Plackett-Luce
order over the remaining entrants from frozen prior-only strengths, declared ties between adjacent
orders and the cut, then settles each draw's finishes with `event_scoring.settle_event`. The PL
ordering (`ORDERING_VERSION`) and the withdrawal, tie and cut approximations (each event's
`EventSetup.mechanism_version`) are versioned apart. docs/design.md (Plackett-Luce challenger)
documents the contract and how it differs from a round-score simulator.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fantasygolf.event_draws import (
    COVERAGE_COLUMNS,
    KEY,
    MODES,
    UNSUPPORTED,
    EventDraws,
    format_disposition,
)
from fantasygolf.event_draws import (
    RESULT_COLUMNS as COMMON_RESULT_COLUMNS,
)
from fantasygolf.event_scoring import EventRules, settle_event

ORDERING_VERSION = "plackett-luce-v1"
STATUSES = ("finished", "cut", "withdrawn")
MONEY = ["official_usd", "bonus_usd", "eligible_usd", "points"]
RESULT_COLUMNS = [
    *COMMON_RESULT_COLUMNS,
]


@dataclass(frozen=True, kw_only=True, eq=False)
class EventSetup:
    """One event's shared-kernel rules and paid schedule plus the approximations PL needs.

    `cut`: the top `cut` positions and ties make the cut, None for a no-cut event. `p_withdraw`:
    each entrant withdraws independently with this chance. `p_tie`: each adjacent pair of the PL
    order is declared tied with this chance. `mechanism_version` versions those three.
    """

    rules: EventRules
    paid_schedule: pd.DataFrame
    cut: int | None = None
    p_withdraw: float = 0.0
    p_tie: float = 0.0
    mechanism_version: str

    def __post_init__(self) -> None:
        if self.cut is not None and (
            not isinstance(self.cut, int) or isinstance(self.cut, bool) or self.cut < 1
        ):
            raise ValueError(f"cut must be None or a positive integer, got {self.cut!r}")
        for name in ("p_withdraw", "p_tie"):
            value = getattr(self, name)
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be a probability in [0, 1], got {value!r}")
        if not isinstance(self.mechanism_version, str) or not self.mechanism_version:
            raise ValueError("mechanism_version must be a non-empty string")


def simulate_pl(
    fields: pd.DataFrame,
    strengths: pd.DataFrame,
    event_rules: Mapping[str, EventSetup],
    *,
    seed: int,
    mode: str = "preseason",
) -> EventDraws:
    """Seeded PL finishes for every (`draw_id`, `event_id`) of `fields`, settled by the kernel.

    `strengths` holds `player_id`, `strength` (finite, > 0); `event_rules` maps every event_id of
    `fields` to its `EventSetup`. ValueError on a repeated field row, a field player without a
    strength or an event without a setup. Same seed and inputs, same results; the paid schedules
    consume no randomness. `mode` labels the fields as preseason or actual-field diagnostics.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    columns = [*KEY, "week"] if "week" in fields else KEY
    work = fields[columns].reset_index(drop=True)
    if work.duplicated(KEY).any():
        raise ValueError("fields has a repeated draw_id, event_id, player_id row")
    strength = _strengths(strengths)
    missing = sorted(set(work["player_id"]) - set(strength), key=str)
    if missing:
        raise ValueError(f"no strength for field players {missing}")
    unset = sorted(set(work["event_id"]) - set(event_rules), key=str)
    if unset:
        raise ValueError(f"no EventSetup for events {unset}")
    coverage = pd.DataFrame(
        [
            (event, setup.rules.format, *_disposition(setup.rules))
            for event, setup in sorted(event_rules.items())
        ],
        columns=COVERAGE_COLUMNS,
    )
    result_columns = [*columns, *RESULT_COLUMNS[len(KEY) :]]
    if work.empty:
        return EventDraws(pd.DataFrame(columns=result_columns), coverage, mode, seed)

    work["_row"] = np.arange(len(work))
    work = work.sort_values(KEY, kind="stable").reset_index(drop=True)
    setups = work["event_id"].map(event_rules)
    p_withdraw = setups.map(lambda s: float(s.p_withdraw)).to_numpy()
    p_tie = setups.map(lambda s: float(s.p_tie)).to_numpy()
    cut = setups.map(lambda s: math.inf if s.cut is None else float(s.cut)).to_numpy()

    # Every row draws its three numbers whatever the mechanisms, so a mechanism or schedule
    # change keeps the other draws: exponential race times rate `strength` give a PL order.
    rng = np.random.default_rng(seed)
    n = len(work)
    withdrawn = rng.random(n) < p_withdraw
    race = rng.exponential(size=n) / work["player_id"].map(strength).to_numpy(dtype=float)
    tie = rng.random(n) < p_tie
    work["_race"] = np.where(withdrawn, np.inf, race)
    work["_withdrawn"] = withdrawn
    work["_tie"] = tie
    work["_cut"] = cut

    work = work.sort_values(["event_id", "draw_id", "_race"], kind="stable").reset_index(drop=True)
    groups = work.groupby(["event_id", "draw_id"], sort=False)
    order = (groups.cumcount() + 1).astype(float).where(~work["_withdrawn"])
    starts = order.where((order == 1) | ~work["_tie"])  # a declared tie joins the block above
    block = starts.groupby([work["event_id"], work["draw_id"]], sort=False).ffill()
    block = block.where(~work["_withdrawn"])
    made = block <= work["_cut"]
    work["order"] = order
    work["status"] = np.where(work["_withdrawn"], "withdrawn", np.where(made, "finished", "cut"))
    work["position"] = block.where(made)

    settled = _settle(work, event_rules)
    out = work.merge(settled, on=KEY, how="left", validate="one_to_one")
    gone = out["status"] == "withdrawn"
    for col in MONEY:  # a withdrawal earns nothing; unknown (NaN) stays unknown
        out.loc[gone & out[col].notna(), col] = 0.0
    unsupported_events = coverage.loc[coverage["disposition"] == UNSUPPORTED, "event_id"]
    unsupported = out["event_id"].isin(unsupported_events)
    out.loc[unsupported, "status"] = None
    out.loc[unsupported, ["order", "position"]] = math.nan
    out["mechanism_version"] = out["event_id"].map(lambda e: event_rules[e].mechanism_version)
    out["ordering_version"] = ORDERING_VERSION
    out = out.sort_values("_row").reset_index(drop=True)
    return EventDraws(out[result_columns], coverage, mode, seed)


def _disposition(rules: EventRules) -> tuple[str, str]:
    if rules.format == "team":
        return (
            UNSUPPORTED,
            f"{ORDERING_VERSION} orders individuals; format {rules.format!r} unsupported",
        )
    return format_disposition(rules.format, ("individual",))


def _strengths(strengths: pd.DataFrame) -> dict:
    if strengths["player_id"].duplicated().any():
        raise ValueError("strengths has a repeated player_id")
    values = strengths["strength"].astype(float)
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError("every strength must be finite and positive")
    return dict(zip(strengths["player_id"], values, strict=True))


def _settle(work: pd.DataFrame, event_rules: Mapping[str, EventSetup]) -> pd.DataFrame:
    """Each draw's finishes through `settle_event`, summed per player over the kernel's rows.

    A withdrawn entrant goes in as a finisher with no position (the kernel's NaN), so the kernel
    alone decides whether the event is supported, even when every entrant withdrew.
    """
    status = np.where(work["status"] == "cut", "cut", "finished")
    frames, draws, events = [], [], []
    for (event, draw), index in work.groupby(["event_id", "draw_id"], sort=False).indices.items():
        setup = event_rules[event]
        finishes = pd.DataFrame(
            {
                "player_id": work["player_id"].to_numpy()[index],
                "position": work["position"].to_numpy()[index],
                "status": status[index],
            }
        )
        if setup.rules.format == "team":
            kernel = _individual_only(finishes, setup.rules)
        else:
            kernel = settle_event(finishes, setup.paid_schedule, setup.rules)
        frames.append(kernel)
        draws.append(np.repeat(draw, len(kernel)))
        events.append(np.repeat(event, len(kernel)))
    rows = pd.concat(frames, ignore_index=True)
    rows["draw_id"] = np.concatenate(draws)
    rows["event_id"] = np.concatenate(events)

    bonus = rows["kind"] == "bonus"
    # Unsupported formats have no payout kind and unknown amounts in both columns.
    rows["bonus_usd"] = rows["official_usd"].where(bonus | rows["kind"].isna(), 0.0)
    rows["official_usd"] = rows["official_usd"].mask(bonus, 0.0)

    by = rows.groupby(KEY, sort=False)
    out = by[MONEY].sum().mask(rows[MONEY].isna().groupby([rows[k] for k in KEY]).any())
    out["available"] = by["available"].all()
    out["reason"] = (
        rows["reason"]
        .where(rows["reason"] != "")
        .groupby([rows[k] for k in KEY], sort=False)
        .first()
        .reindex(out.index)
        .fillna("")
    )
    out["rule_version"] = by["rule_version"].first()
    out = out.reset_index()
    return out.astype({"draw_id": work["draw_id"].dtype, "event_id": work["event_id"].dtype})


def _individual_only(finishes: pd.DataFrame, rules: EventRules) -> pd.DataFrame:
    """A team event: PL orders individuals, not teams, so nothing is settled."""
    return pd.DataFrame(
        {
            "player_id": finishes["player_id"],
            "kind": None,
            "official_usd": math.nan,
            "eligible_usd": math.nan,
            "points": math.nan,
            "available": False,
            "reason": _disposition(rules)[1],
            "rule_version": rules.version,
        }
    )

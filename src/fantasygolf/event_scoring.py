"""Event settlement, payout reconciliation and as-of purses: pure functions, no I/O.

`settle_event` turns finishes and a documented paid schedule into money and KFGL points under a
versioned rule set, `audit_payouts` reconciles settled money with a documented paid total, and
`purse_as_of` picks each target event's purse from what was published at a decision time.
docs/design.md (Event scoring) documents the contracts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

SUPPORTED_FORMATS = ("individual", "team")
MISSED_CUT_RULES = ("eligible", "ineligible", None)
SCORING_TOUR = "pga"
RESULT_COLUMNS = [
    "player_id",
    "kind",
    "position",
    "official_usd",
    "eligible_usd",
    "points",
    "available",
    "reason",
    "rule_version",
    "evidence",
]
PURSE_COLUMNS = ["event_id", "purse_usd", "source", "basis"]


@dataclass(frozen=True)
class EventRules:
    """The versioned KFGL rules and the event's own facts.

    `weights` are KFGL points per eligible dollar by event class. `missed_cut` is the documented
    treatment of missed-cut payments: "eligible", "ineligible" or None when no rule is documented.
    """

    version: str
    event_class: str
    weights: Mapping[str, float]
    format: str = "individual"
    tours: tuple[str, ...] = (SCORING_TOUR,)
    missed_cut: str | None = None

    def __post_init__(self) -> None:
        if self.missed_cut not in MISSED_CUT_RULES:
            raise ValueError(
                f"missed_cut must be one of {MISSED_CUT_RULES}, got {self.missed_cut!r}"
            )


@dataclass(frozen=True)
class Audit:
    """A paid total reconciled with the documented total, to the cent."""

    ok: bool
    paid_usd: float
    documented_usd: float
    difference_usd: float
    unexplained: tuple[str, ...]  # player_ids of paid rows without evidence
    unsettled: tuple[str, ...]  # player_ids of rows whose payment could not be settled


def _join_evidence(values) -> str | None:
    parts = [str(v) for v in values if isinstance(v, str) and v.strip()]
    return "; ".join(parts) if parts else None


def _schedule_rows(paid_schedule: pd.DataFrame, kind: str) -> pd.DataFrame:
    return paid_schedule[paid_schedule["kind"] == kind]


def _row(pid, kind, position, official, evidence) -> dict:
    return {
        "player_id": pid,
        "kind": kind,
        "position": position,
        "official_usd": float(official),
        "evidence": evidence,
    }


def _position_rows(made: pd.DataFrame, paid_schedule: pd.DataFrame, unit: str) -> list[dict]:
    """Pool the documented amounts of the positions each tie occupies and split them evenly.

    A tie of n units at position p occupies p .. p+n-1; positions outside the schedule pay 0. A
    unit is a player, or a team whose partners each receive the per-partner amount once.
    """
    by_position: dict[int, tuple[float, list]] = {}
    for row in _schedule_rows(paid_schedule, "position").itertuples(index=False):
        amount, evidence = by_position.get(int(row.position), (0.0, []))
        by_position[int(row.position)] = (amount + float(row.amount_usd), [*evidence, row.evidence])

    rows = []
    placed = made[made["position"].notna()]
    for position, group in placed.groupby("position", sort=True):
        start = int(position)
        if start != position:
            raise ValueError(f"position must be a whole number, got {position}")
        units = list(dict.fromkeys(group[unit]))
        occupied = range(start, start + len(units))
        pooled = sum(by_position.get(p, (0.0, []))[0] for p in occupied)
        evidence = _join_evidence(e for p in occupied for e in by_position.get(p, (0.0, []))[1])
        share = pooled / len(units)
        for pid in group["player_id"]:
            rows.append(_row(pid, "position", start, share, evidence if share else None))
    for pid in made.loc[made["position"].isna(), "player_id"]:
        rows.append(_row(pid, "position", math.nan, 0.0, None))
    return rows


def _settle_money(finishes: pd.DataFrame, paid_schedule: pd.DataFrame, rules: EventRules):
    unit = "team_id" if rules.format == "team" else "player_id"
    cut = finishes["status"] == "cut"
    rows = _position_rows(finishes[~cut], paid_schedule, unit)

    missed = _schedule_rows(paid_schedule, "missed_cut")
    mc_amount = float(missed["amount_usd"].sum())
    mc_evidence = _join_evidence(missed["evidence"])
    for pid in finishes.loc[cut, "player_id"]:
        rows.append(
            _row(pid, "missed_cut", math.nan, mc_amount, mc_evidence if mc_amount else None)
        )

    for row in _schedule_rows(paid_schedule, "bonus").itertuples(index=False):
        rows.append(_row(row.player_id, "bonus", math.nan, row.amount_usd, row.evidence))
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def _unavailable(finishes: pd.DataFrame, rules: EventRules, reason: str) -> pd.DataFrame:
    players = list(dict.fromkeys(finishes["player_id"]))
    frame = pd.DataFrame({"player_id": players}, columns=RESULT_COLUMNS)
    frame["kind"] = None
    frame["position"] = (
        finishes.groupby("player_id", sort=False)["position"].first().reindex(players).to_numpy()
    )
    for col in ("official_usd", "eligible_usd", "points"):
        frame[col] = math.nan
    frame["available"] = False
    frame["reason"] = reason
    frame["rule_version"] = rules.version
    frame["evidence"] = None
    return frame


def settle_event(
    finishes: pd.DataFrame, paid_schedule: pd.DataFrame, rules: EventRules
) -> pd.DataFrame:
    """Settle one event: official money, KFGL-eligible money and points, one or more rows a player.

    `finishes` has `player_id`, `position` (ties share the best position, NaN for none), `status`
    (`finished` | `cut`) and `team_id` for a team event. `paid_schedule` has `kind` (`position` |
    `missed_cut` | `bonus`), `position`, `player_id` (bonus rows), `amount_usd` (per partner for
    a team event) and `evidence`. Rows that cannot be scored come back `available=False` with a
    `reason`; an unknown value is NaN, never 0.
    """
    if rules.format not in SUPPORTED_FORMATS:
        return _unavailable(finishes, rules, f"unsupported format {rules.format!r}")

    frame = _settle_money(finishes, paid_schedule, rules)
    frame["available"] = True
    frame["reason"] = ""
    frame["rule_version"] = rules.version
    frame["eligible_usd"] = frame["official_usd"]
    frame.loc[frame["kind"] == "bonus", "eligible_usd"] = 0.0

    missed = frame["kind"] == "missed_cut"
    if rules.missed_cut == "ineligible":
        frame.loc[missed, "eligible_usd"] = 0.0
    elif rules.missed_cut is None:
        open_question = missed & (frame["official_usd"] != 0)
        frame.loc[open_question, "eligible_usd"] = math.nan
        frame.loc[open_question, "available"] = False
        frame.loc[open_question, "reason"] = (
            f"missed-cut payment with no documented rule in {rules.version}"
        )

    if SCORING_TOUR not in rules.tours:
        frame["eligible_usd"] = 0.0
        frame["points"] = 0.0
        frame["available"] = False
        frame["reason"] = f"tours {tuple(rules.tours)} exclude {SCORING_TOUR!r}: no KFGL points"
        return frame
    if rules.event_class not in rules.weights:
        frame["points"] = math.nan
        frame["available"] = False
        frame["reason"] = f"no weight for event class {rules.event_class!r} in {rules.version}"
        return frame
    frame["points"] = frame["eligible_usd"] * float(rules.weights[rules.event_class])
    return frame


def audit_payouts(results: pd.DataFrame, documented_total: float) -> Audit:
    """Reconcile settled money with the documented paid total: exact to the cent, all evidenced.

    No percentage tolerance and no comparison with the advertised purse: a paid total above the
    advertised purse is fine when documented. A row with unknown official money fails the audit.
    """
    official = results["official_usd"].astype(float)
    paid = float(official.sum())
    documented = float(documented_total)
    evidence = results["evidence"]
    has_evidence = evidence.map(lambda v: isinstance(v, str) and bool(v.strip()))
    unexplained = tuple(
        dict.fromkeys(results.loc[(official != 0) & official.notna() & ~has_evidence, "player_id"])
    )
    unsettled = tuple(dict.fromkeys(results.loc[official.isna(), "player_id"]))
    matches = round(paid * 100) == round(documented * 100)
    return Audit(
        ok=matches and not unexplained and not unsettled,
        paid_usd=paid,
        documented_usd=documented,
        difference_usd=paid - documented,
        unexplained=unexplained,
        unsettled=unsettled,
    )


def _utc(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError(f"timestamp needs a UTC offset, got {value!r}")
    return stamp.tz_convert("UTC")


def purse_as_of(schedule: pd.DataFrame, history: pd.DataFrame, decision_at) -> pd.DataFrame:
    """Each target event's purse as known at `decision_at`, with its provenance in `source`.

    In order: `published` (the target's latest publication at or before `decision_at`),
    `prior_event` (the same event_key and class in the latest earlier season), `prior_class_mean`
    (the mean over the class's events in the latest earlier season with any) or `unavailable`
    (NaN). Publications after `decision_at` are dropped before anything else. `basis` lists the
    event_ids the value came from.
    """
    cutoff = _utc(decision_at)
    published = history["published_at"].map(_utc)
    known = history[(published <= cutoff) & history["purse_usd"].notna()].assign(
        _published=published
    )
    latest = known.sort_values("_published", kind="stable").groupby("event_id").tail(1)

    rows = []
    for target in schedule.itertuples(index=False):
        earlier = latest[
            (latest["event_class"] == target.event_class) & (latest["season"] < target.season)
        ]
        same_event = earlier[earlier["event_key"] == target.event_key]
        own = latest[latest["event_id"] == target.event_id]
        if not own.empty:
            pick, source = own, "published"
        elif not same_event.empty:
            pick = same_event[same_event["season"] == same_event["season"].max()].tail(1)
            source = "prior_event"
        elif not earlier.empty:
            pick, source = earlier[earlier["season"] == earlier["season"].max()], "prior_class_mean"
        else:
            rows.append((target.event_id, math.nan, "unavailable", ""))
            continue
        basis = ",".join(str(e) for e in pick["event_id"])
        rows.append((target.event_id, float(pick["purse_usd"].mean()), source, basis))
    return pd.DataFrame(rows, columns=PURSE_COLUMNS)

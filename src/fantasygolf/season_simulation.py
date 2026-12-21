"""Season simulation: shared season trajectories and event payouts, pure functions, no I/O.

`simulate_season` plays every sampled start (`weekly_choice.sample_fields`) at its player's
skill-path value (`round_skill.draw_skill_paths`) with course, form and round noise, derives cuts,
ties and withdrawals from the simulated strokes with `finish_event`, and settles the money through
`event_scoring.settle_event`. docs/design.md (Season simulation) documents the draw schemas, the
shared randomness and the simulator's limits.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fantasygolf.event_draws import (
    COVERAGE_COLUMNS,
    KEY,
    MODES,
    EventDraws,
    format_disposition,
)
from fantasygolf.event_draws import (
    RESULT_COLUMNS as COMMON_RESULT_COLUMNS,
)
from fantasygolf.event_scoring import SUPPORTED_FORMATS, EventRules, settle_event

ORDERING_VERSION = "round-score-v1"
MECHANISM_VERSION = "round-score-mechanisms-v1"
KERNEL_COLUMNS = [
    "player_id", "status", "order", "position", "rounds_played", "strokes", "cut_strokes",
    "official_usd", "bonus_usd", "eligible_usd", "points", "available", "reason",
]  # fmt: skip
START_COLUMNS = ["draw_id", "week", "event_id", "player_id", "team_id"]
RESULT_COLUMNS = [
    *KEY, "week", *COMMON_RESULT_COLUMNS[len(KEY):],
    "team_id", "skill", "rounds_played", "strokes", "cut_strokes", "bonus_usd", "format_version",
]  # fmt: skip
PATH_KEY = ["draw_id", "player_id", "date"]


@dataclass(frozen=True)
class Cut:
    """After `after_round` rounds, the `top` lowest totals and every tie with the `top`-th."""

    after_round: int
    top: int

    def __post_init__(self) -> None:
        if self.after_round < 1 or self.top < 1:
            raise ValueError(f"a cut needs after_round >= 1 and top >= 1, got {self}")


@dataclass(frozen=True, eq=False, kw_only=True)
class EventSpec:
    """One calendar event's explicit inputs; docs/design.md (Season simulation) lists them."""

    event_id: str
    date: str
    rules: EventRules
    paid_schedule: pd.DataFrame
    purse_usd: float
    rounds: int
    cut: Cut | None
    course_effect: float
    course_sd: float
    event_sd: float
    round_sd: float
    withdrawal_rate: float
    format_version: str

    def __post_init__(self) -> None:
        if self.rounds < 1:
            raise ValueError(f"{self.event_id}: rounds must be >= 1, got {self.rounds}")
        if self.cut is not None and self.cut.after_round >= self.rounds:
            raise ValueError(f"{self.event_id}: a cut comes before the last round, got {self.cut}")
        if not 0.0 <= self.withdrawal_rate <= 1.0:
            raise ValueError(f"{self.event_id}: withdrawal_rate must be in [0, 1]")
        if min(self.course_sd, self.event_sd, self.round_sd) < 0:
            raise ValueError(f"{self.event_id}: a noise sd must be >= 0")


def finish_event(scores: pd.DataFrame, event: EventSpec) -> pd.DataFrame:
    """One row per entrant of `scores` (`player_id`, `round`, `strokes`, plus `team_id` at a team
    event): cut, ties, withdrawals and money from exact round scores (`KERNEL_COLUMNS`)."""
    if scores.duplicated(["player_id", "round"]).any():
        raise ValueError(f"{event.event_id}: two scores for one player and round")
    if not scores["round"].between(1, event.rounds).all():
        raise ValueError(f"{event.event_id}: a round outside 1..{event.rounds}")
    if scores.empty:
        return pd.DataFrame(columns=KERNEL_COLUMNS)
    players = np.array(list(dict.fromkeys(scores["player_id"])), dtype=object)
    strokes = scores.pivot(index="player_id", columns="round", values="strokes")
    strokes = strokes.reindex(index=players, columns=range(1, event.rounds + 1))
    teams = None
    if event.rules.format == "team":
        if "team_id" not in scores or scores["team_id"].isna().any():
            raise ValueError(f"{event.event_id}: a team event needs a team_id on every score")
        teams = scores.groupby("player_id", sort=False)["team_id"].first().reindex(players)
        teams = teams.to_numpy(dtype=object)
    return _finish(players, teams, strokes.to_numpy(dtype=float), event)


def simulate_season(
    fields: pd.DataFrame,
    skill_paths: pd.DataFrame,
    event_rules: Sequence[EventSpec],
    *,
    seed: int,
    mode: str = "preseason",
) -> EventDraws:
    """Every start of `fields` played and settled once per draw; docs/design.md (Season
    simulation) documents the inputs, the shared randomness and the output frames."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    specs: dict[str, EventSpec] = {}
    for spec in event_rules:
        if spec.event_id in specs:
            raise ValueError(f"two specs for event {spec.event_id!r}")
        specs[spec.event_id] = spec
    starts = fields.reset_index(drop=True)
    if "team_id" not in starts:
        starts = starts.assign(team_id=np.nan)
    unknown = sorted(set(starts["event_id"]) - set(specs))
    if unknown:
        raise ValueError(f"starts at events without a spec: {unknown}")
    twice = starts.duplicated(["draw_id", "week", "player_id"])
    if twice.any():
        row = starts.loc[twice].iloc[0]
        raise ValueError(f"player {row['player_id']} starts twice in week {row['week']}")
    if starts.duplicated(KEY).any():
        raise ValueError("fields has a repeated draw_id, event_id, player_id row")
    starts = _with_skill(starts[START_COLUMNS], skill_paths, specs)

    parts = [
        _simulate_event(rows, specs[event_id], seed)
        for event_id, rows in starts.groupby("event_id", sort=True)
    ]
    template = pd.DataFrame(columns=RESULT_COLUMNS)
    results = pd.concat(parts) if parts else template
    results = results.sort_index()[RESULT_COLUMNS].reset_index(drop=True)
    results["rounds_played"] = results["rounds_played"].astype(float)

    coverage = pd.DataFrame(
        [
            (event_id, spec.rules.format, *format_disposition(spec.rules.format, SUPPORTED_FORMATS))
            for event_id, spec in sorted(specs.items())
        ],
        columns=COVERAGE_COLUMNS,
    )
    return EventDraws(results=results, coverage=coverage, mode=mode, seed=seed)


def _dates(values: pd.Series) -> pd.Series:
    dates = pd.to_datetime(values)
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert("UTC").dt.tz_localize(None)
    return dates.astype("datetime64[ns]")


def _with_skill(starts: pd.DataFrame, skill_paths: pd.DataFrame, specs: dict) -> pd.DataFrame:
    """`starts` with `skill`: the player's path value in the draw at the event's date."""
    paths = skill_paths[[*PATH_KEY, "skill"]].assign(date=_dates(skill_paths["date"]))
    paths = paths.drop_duplicates()
    if paths.duplicated(PATH_KEY).any():
        raise ValueError("a skill path has two values for one draw, player and date")
    event_dates = {event_id: spec.date for event_id, spec in specs.items()}
    dated = starts.assign(date=_dates(starts["event_id"].map(event_dates)))
    merged = dated.merge(paths, on=PATH_KEY, how="left", validate="m:1")
    merged.index = starts.index
    missing = merged["skill"].isna()
    if missing.any():
        row = merged.loc[missing].iloc[0]
        raise ValueError(
            f"no skill-path value for {row['player_id']} in draw {row['draw_id']} at "
            f"{row['date'].date()} ({row['event_id']})"
        )
    return merged.drop(columns="date")


def _simulate_event(rows: pd.DataFrame, spec: EventSpec, seed: int) -> pd.DataFrame:
    """One event's starts of every draw with `finish_event`'s columns, on `rows`' index."""
    if spec.rules.format not in SUPPORTED_FORMATS:
        out = _unsupported(rows["player_id"].to_numpy(dtype=object), spec.rules)
        out.index = rows.index
    else:
        team = spec.rules.format == "team"
        if team and rows["team_id"].isna().any():
            raise ValueError(f"{spec.event_id}: a team event start without a team_id")
        strokes = _strokes(rows, spec, seed)
        players = rows["player_id"].to_numpy(dtype=object)
        teams = rows["team_id"].to_numpy(dtype=object)
        frames = []
        for at in rows.groupby("draw_id", sort=True).indices.values():
            out = _finish(players[at], teams[at] if team else None, strokes[at], spec)
            out.index = rows.index[at]
            frames.append(out)
        out = pd.concat(frames)
    out = out.drop(columns="player_id")
    return pd.concat([rows, out], axis=1).assign(
        rule_version=spec.rules.version,
        mechanism_version=MECHANISM_VERSION,
        ordering_version=ORDERING_VERSION,
        format_version=spec.format_version,
    )


def _rng(seed: int, *key) -> np.random.Generator:
    """A generator keyed by identity (never by row order): the seed and the hashed key parts."""
    words = [
        int.from_bytes(hashlib.blake2b(str(part).encode(), digest_size=8).digest(), "little")
        for part in key
    ]
    return np.random.default_rng([seed, *words])


def _strokes(rows: pd.DataFrame, spec: EventSpec, seed: int) -> np.ndarray:
    """Whole round strokes, one row per start; NaN for the rounds a withdrawal never plays."""
    n, rounds = len(rows), spec.rounds
    normal, uniform = np.empty((n, 1 + rounds)), np.empty((n, 2))
    for k, (draw, player) in enumerate(zip(rows["draw_id"], rows["player_id"], strict=True)):
        rng = _rng(seed, "player", draw, spec.event_id, player)
        normal[k] = rng.standard_normal(1 + rounds)  # form shock, then one per round
        uniform[k] = rng.random(2)  # withdraws?, then the rounds he completes
    course = {
        draw: _rng(seed, "course", draw, spec.event_id).standard_normal()
        for draw in rows["draw_id"].unique()
    }
    level = (
        rows["skill"].to_numpy(dtype=float)
        + spec.course_effect
        + spec.course_sd * rows["draw_id"].map(course).to_numpy(dtype=float)
        + spec.event_sd * normal[:, 0]
    )
    strokes = np.floor(level[:, None] + spec.round_sd * normal[:, 1:] + 0.5)
    completed = np.where(
        uniform[:, 0] < spec.withdrawal_rate, np.floor(uniform[:, 1] * rounds), rounds
    )
    strokes[np.arange(rounds) >= completed[:, None]] = np.nan
    return strokes


def _unsupported(players: np.ndarray, rules: EventRules) -> pd.DataFrame:
    """No fabricated result: the entrants kept, unavailable, with a reason naming the format."""
    out = pd.DataFrame(math.nan, index=range(len(players)), columns=KERNEL_COLUMNS)
    return out.assign(
        player_id=players,
        status=None,
        available=False,
        reason=format_disposition(rules.format, SUPPORTED_FORMATS)[1],
    )


def _finish(players: np.ndarray, teams, strokes: np.ndarray, event: EventSpec) -> pd.DataFrame:
    """The kernel: `strokes` (entrant x round, NaN when not played) to `KERNEL_COLUMNS`."""
    if event.rules.format not in SUPPORTED_FORMATS:
        return _unsupported(players, event.rules)
    played = np.cumprod(~np.isnan(strokes), axis=1).sum(axis=1)  # rounds from 1 to the first gap
    if teams is None:
        unit = np.arange(len(players))
        unit_ids = players
        unit_played, unit_strokes = played, strokes
    else:  # partners post one best-ball score, through the rounds every partner completed
        unit, unit_ids = pd.factorize(teams)
        unit_played = np.full(unit.max() + 1, event.rounds)
        np.minimum.at(unit_played, unit, played)
        unit_strokes = np.full((unit.max() + 1, event.rounds), np.inf)
        np.fmin.at(unit_strokes, unit, strokes)
    status, order, position, unit_played, total, cut_strokes = _rank(
        unit_strokes, unit_played, unit_ids, event
    )

    finishes = pd.DataFrame(
        {"player_id": players, "position": position[unit], "status": status[unit]}
    )
    if teams is not None:
        finishes["team_id"] = teams
    settled = settle_event(finishes, event.paid_schedule, event.rules)
    bonus = settled["kind"] == "bonus"
    purse = settled[~bonus].set_index("player_id").reindex(players)
    paid_bonus = settled[bonus].groupby("player_id")["official_usd"].sum()
    return pd.DataFrame(
        {
            "player_id": players,
            "status": status[unit],
            "order": order[unit],
            "position": position[unit],
            "rounds_played": unit_played[unit],
            "strokes": total[unit],
            "cut_strokes": cut_strokes[unit],
            "official_usd": purse["official_usd"].to_numpy(dtype=float),
            "bonus_usd": paid_bonus.reindex(players, fill_value=0.0).to_numpy(dtype=float),
            "eligible_usd": purse["eligible_usd"].to_numpy(dtype=float),
            "points": purse["points"].to_numpy(dtype=float),
            "available": purse["available"].to_numpy(dtype=bool),
            "reason": purse["reason"].to_numpy(dtype=object),
        },
        columns=KERNEL_COLUMNS,
    )


def _rank(strokes: np.ndarray, played: np.ndarray, unit_ids: np.ndarray, event: EventSpec):
    """Per unit: status, order, tied-best position, rounds played, total and cut strokes."""
    rounds, cut = event.rounds, event.cut
    live = np.where(np.arange(rounds) < played[:, None], strokes, 0.0)
    missed = np.zeros(len(played), dtype=bool)
    cut_strokes = np.full(len(played), math.nan)
    if cut is not None:
        done = played >= cut.after_round  # a withdrawal before the cut round is not counted
        cut_strokes[done] = live[done, : cut.after_round].sum(axis=1)
        if done.any():
            line = np.sort(cut_strokes[done])[min(cut.top, int(done.sum())) - 1]
            missed = done & (cut_strokes > line)
        played = np.where(missed, cut.after_round, played)  # a cut entrant plays on no further
    finished = ~missed & (played == rounds)
    kept = np.where(np.arange(rounds) < played[:, None], strokes, 0.0).sum(axis=1)
    total = np.where(played > 0, kept, math.nan)
    ahead = np.searchsorted(np.sort(total[finished]), total, side="left")
    position = np.where(finished, 1.0 + ahead, math.nan)
    # Finishers come first, then missed cuts. Break equal scores by ID for the ordinal only.
    ranked = np.flatnonzero(finished | missed)
    scores = np.where(missed, cut_strokes, total)
    sort_keys = (unit_ids[ranked].astype(str), scores[ranked], missed[ranked])
    ranked = ranked[np.lexsort(sort_keys)]
    order = np.full(len(played), math.nan)
    order[ranked] = np.arange(1, len(ranked) + 1)
    status = np.where(missed, "cut", np.where(finished, "finished", "withdrawn")).astype(object)
    return status, order, position, played, total, cut_strokes

"""Mutually exclusive weekly starts and legal fields.

`fit_choice` fits a weekly categorical choice over a player's possible events plus no start: a
multinomial logit whose player effects are partially pooled toward the population, with event
class and dated access status effects. `predict_choices` turns it into one probability vector per
player and week; only a documented exclusion zeroes an event. `sample_fields` draws joint fields
from those vectors with one event per player and week, field capacities and conditional
qualification routes. `compare_participation` scores the base, capped and learned participation
variants under one conditional performance forecast with `research_evaluation.evaluate`.
docs/design.md (Weekly choice) documents the model, the sampler and the comparison.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fantasygolf.baseline_models import cap_week
from fantasygolf.research_evaluation import EvaluationReport, evaluate

NO_START = "NO_START"
CLASSES = ("major", "signature", "regular")
STATUSES = ("listed", "alternate", "possible")  # any other status is unknown access
EXCLUDED = "excluded"
# Prior sds on the logit scale: the intercept is nearly free, the rest shrink toward 0.
PRIOR_SD = {"intercept": 10.0, "class": 1.0, "status": 1.0, "player": 1.0}
MAX_ITER = 100
TOL = 1e-10
VARIANTS = ("base", "capped", "learned")
PROTOCOL = {"top_k_ties": "inclusive_position"}
TIMING = "preseason"


@dataclass(frozen=True)
class ChoiceModel:
    """A fitted choice model: utilities on the logit scale against no start at 0."""

    fit_before: str
    intercept: float
    classes: dict  # event_class -> effect
    statuses: dict  # status -> effect; unknown access is 0
    players: pd.Series  # player_id -> pooled effect; a player without history is 0
    player_weeks: int


@dataclass(frozen=True)
class ParticipationReport:
    """`forecasts`, `count_calibration` and the evaluator's report of the three variants."""

    forecasts: pd.DataFrame
    count_calibration: pd.DataFrame
    evaluation: EvaluationReport


def fit_choice(history: pd.DataFrame, *, fit_before: str) -> ChoiceModel:
    """Fit the weekly choice on `history` rows whose `week` is strictly before `fit_before`.
    ValueError on an unknown event class or a player-week with more than one start."""
    rows = history.loc[pd.to_datetime(history["week"]) < pd.Timestamp(fit_before)].copy()
    rows["status"] = rows["status"] if "status" in rows else np.nan
    rows["started"] = rows["started"].astype(bool)
    rows = rows.loc[rows["status"].ne(EXCLUDED) | rows["started"]]  # an exclusion is no choice
    rows = rows.sort_values(["player_id", "week", "event_id"], kind="stable")
    week = rows.groupby(["player_id", "week"], sort=True).ngroup().to_numpy()
    if (np.bincount(week, rows["started"].to_numpy(dtype=float)) > 1).any():
        raise ValueError("a player started more than one event in one week")
    players = np.array(sorted(set(rows["player_id"])), dtype=object)
    player = np.searchsorted(players, rows["player_id"].to_numpy(dtype=object))
    design = _design(rows["event_class"], rows["status"])
    beta, effects = _newton(design, player, week, rows["started"].to_numpy(dtype=float))
    return ChoiceModel(
        fit_before=fit_before,
        intercept=float(beta[0]),
        classes=dict(zip(CLASSES, map(float, beta[1 : 1 + len(CLASSES)]), strict=True)),
        statuses=dict(zip(STATUSES, map(float, beta[1 + len(CLASSES) :]), strict=True)),
        players=pd.Series(effects, index=players, dtype=float),
        player_weeks=int(week.max() + 1) if len(week) else 0,
    )


def predict_choices(
    model: ChoiceModel, candidates: pd.DataFrame, evidence: pd.DataFrame
) -> pd.DataFrame:
    """One probability per candidate row plus a `NO_START` row per player and week, each
    player-week summing to one. Only an `excluded` evidence row zeroes its player's event."""
    access = evidence[["player_id", "event_id", "status"]].drop_duplicates()
    c = candidates[["player_id", "week", "event_id", "event_class"]].merge(
        access, on=["player_id", "event_id"], how="left", validate="m:1"
    )
    design = _design(c["event_class"], c["status"])
    beta = np.array([model.intercept, *model.classes.values(), *model.statuses.values()])
    player = c["player_id"].map(model.players).fillna(0.0).to_numpy(dtype=float)
    weight = np.where(c["status"].eq(EXCLUDED), 0.0, np.exp(design @ beta + player))
    total = 1.0 + pd.Series(weight).groupby([c["player_id"], c["week"]]).transform("sum")
    chosen = c[["player_id", "week", "event_id"]].assign(probability=weight / total.to_numpy())
    rest = chosen.assign(probability=1.0 / total.to_numpy(), event_id=NO_START)
    rest = rest.drop_duplicates(["player_id", "week"])
    frame = pd.concat([chosen, rest], ignore_index=True)
    return frame.sort_values(["player_id", "week"], kind="stable").reset_index(drop=True)


def sample_fields(
    probabilities: pd.DataFrame, capacities: pd.DataFrame, *, seed: int, draws: int
) -> pd.DataFrame:
    """`draws` joint fields from `probabilities` (`predict_choices`' frame, optionally with
    `route_event` and `p_route`): the starts `draw_id`, `week`, `event_id`, `player_id`, at most
    one per player-week and at most `capacity` per event. Same seed, same frame."""
    p = probabilities.copy()
    p["route_event"] = p["route_event"] if "route_event" in p else None
    p["p_route"] = p["p_route"].fillna(1.0) if "p_route" in p else 1.0
    p["date"] = pd.to_datetime(p["week"])
    events = p.loc[p["event_id"].ne(NO_START)].sort_values(["date", "player_id", "event_id"])
    stated = p.loc[p["event_id"].eq(NO_START)].groupby(["player_id", "date"])["probability"].sum()
    cap = dict(zip(capacities["event_id"], capacities["capacity"], strict=True))
    routed = events.loc[events["route_event"].notna()]
    pairs = sorted(set(zip(routed["player_id"], routed["route_event"], strict=True)))
    pair_of = {pair: k for k, pair in enumerate(pairs)}
    rng = np.random.default_rng(seed)
    result = rng.random((draws, len(pairs)))  # one simulated result per route start
    earned_at = np.full((draws, len(pairs)), np.inf)  # week index of the start at the route
    frames = []
    for k, (_, week) in enumerate(events.groupby("date", sort=True)):
        players, group = np.unique(week["player_id"].to_numpy(dtype=object), return_inverse=True)
        weight = np.tile(week["probability"].to_numpy(dtype=float), (draws, 1))
        for r, (player, route, p_route) in enumerate(
            zip(week["player_id"], week["route_event"], week["p_route"], strict=True)
        ):
            if pd.notna(route):
                q = pair_of[(player, route)]
                weight[:, r] *= (earned_at[:, q] < k) & (result[:, q] < p_route)
        given = week.groupby("player_id")["probability"].sum().to_numpy()
        date = week["date"].iloc[0]
        rest = np.array([stated.get((player, date), np.nan) for player in players])
        rest = np.where(np.isnan(rest), np.clip(1.0 - given, 0.0, None), rest)
        pick = _seat(weight, rest, group, week["event_id"].to_numpy(dtype=object), cap, rng)
        for r, (player, event) in enumerate(zip(week["player_id"], week["event_id"], strict=True)):
            if (q := pair_of.get((player, event))) is not None:
                earned_at[:, q] = np.where(pick[:, group[r]] == r, k, earned_at[:, q])
        d, g = np.nonzero(pick >= 0)
        rows = week.iloc[pick[d, g]]
        frames.append(
            pd.DataFrame(
                {
                    "draw_id": d,
                    "week": rows["week"].to_numpy(),
                    "event_id": rows["event_id"].to_numpy(),
                    "player_id": rows["player_id"].to_numpy(),
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=["draw_id", "week", "event_id", "player_id"])
    fields = pd.concat(frames, ignore_index=True)
    return fields.sort_values("draw_id", kind="stable").reset_index(drop=True)


def compare_participation(
    base: pd.DataFrame,
    learned: pd.DataFrame,
    performance: pd.DataFrame,
    outcomes: pd.DataFrame,
    groups: pd.DataFrame,
    cohorts: pd.DataFrame,
    *,
    season: int,
) -> ParticipationReport:
    """Score `base`, `capped` (base through `cap_week`) and `learned` participation under one
    conditional performance. ValueError on a participation row without performance."""
    key = ["player_id", "week", "event_id"]
    base = base[[*key, "p_start"]]
    capped = base.assign(p_start=cap_week(base.assign(start_date=base["week"])))
    chosen = learned.loc[learned["event_id"].ne(NO_START)]
    variants = {
        "base": base,
        "capped": capped,
        "learned": chosen[key].assign(p_start=chosen["probability"]),
    }
    starts = pd.concat([v.assign(method=m) for m, v in variants.items()], ignore_index=True)
    payout = performance[["player_id", "event_id", "points_if_started"]]
    f = starts.merge(payout, on=["player_id", "event_id"], how="left", validate="m:1")
    if f["points_if_started"].isna().any():
        raise ValueError("every participation row needs its conditional performance")
    form = groups.loc[groups["season"].eq(season)].dropna(subset=["player_id"])
    f = f.assign(
        season=season,
        expected_points=f["p_start"] * f["points_if_started"],
        comparison_key=_comparison_key(season, payout, form),
    )
    forecasts = f[
        ["method", "season", *key, "p_start", "points_if_started", "expected_points"]
        + ["comparison_key"]
    ]
    head = ["method", "season", "player_id", "comparison_key"]
    rows = pd.concat(
        [
            forecasts.groupby(head, as_index=False)["expected_points"].sum(),
            forecasts[[*head, "event_id", "p_start"]].rename(columns={"p_start": "p_entry"}),
        ],
        ignore_index=True,
    )
    labels = pd.DataFrame({"evidence": sorted(set(form["evidence"])) or ["real"]})
    rows = rows.assign(timing=TIMING).merge(labels, how="cross")
    return ParticipationReport(
        forecasts=forecasts,
        count_calibration=_count_calibration(forecasts, outcomes, cohorts, season),
        evaluation=evaluate(rows, outcomes, groups, protocol=PROTOCOL),
    )


def _design(event_class: pd.Series, status: pd.Series) -> np.ndarray:
    """Per event row: intercept, class one-hot, known status one-hot (unknown access 0)."""
    if unknown := set(event_class) - set(CLASSES):
        raise ValueError(f"event_class must be one of {CLASSES}, got {sorted(unknown)}")
    kind = event_class.to_numpy(dtype=object)
    access = status.to_numpy(dtype=object)
    columns = [np.ones(len(kind))]
    columns += [(kind == c).astype(float) for c in CLASSES]
    columns += [(access == s).astype(float) for s in STATUSES]
    return np.column_stack(columns)


def _newton(design: np.ndarray, player: np.ndarray, week: np.ndarray, y: np.ndarray):
    """MAP of the pooled multinomial logit by Newton's method with step halving. The player
    block of the Hessian is diagonal (a week has one player), so each step solves the small
    global block through its Schur complement."""
    n_players = int(player.max()) + 1 if len(player) else 0
    n_weeks = int(week.max()) + 1 if len(week) else 0
    owner = np.zeros(n_weeks, dtype=int)
    owner[week] = player
    sd = PRIOR_SD
    scales = [sd["intercept"]] + [sd["class"]] * len(CLASSES) + [sd["status"]] * len(STATUSES)
    prior = np.array(scales) ** -2.0
    prior_a = sd["player"] ** -2.0
    beta, a = np.zeros(design.shape[1]), np.zeros(n_players)

    def posterior(beta, a):
        u = design @ beta + a[player]
        total = 1.0 + np.bincount(week, np.exp(u), minlength=n_weeks)
        return y @ u - np.log(total).sum() - 0.5 * (prior @ beta**2 + prior_a * a @ a)

    current = posterior(beta, a)
    for _ in range(MAX_ITER):
        e = np.exp(design @ beta + a[player])
        total = 1.0 + np.bincount(week, e, minlength=n_weeks)
        p = e / total[week]
        start = 1.0 - 1.0 / total
        grad_b = design.T @ (y - p) - prior * beta
        grad_a = np.bincount(player, y - p, minlength=n_players) - prior_a * a
        weighted = p[:, None] * design
        mean = _sum_by(week, weighted, n_weeks)  # expected design row per week
        h_bb = design.T @ weighted - mean.T @ mean + np.diag(prior)
        by_player = _sum_by(player, weighted, n_players)
        h_ba = (by_player - _sum_by(owner, mean * start[:, None], n_players)).T
        h_aa = np.bincount(owner, start - start**2, minlength=n_players) + prior_a
        scaled = h_ba / h_aa
        step_b = np.linalg.solve(h_bb - scaled @ h_ba.T, grad_b - scaled @ grad_a)
        step_a = (grad_a - h_ba.T @ step_b) / h_aa
        size = 1.0
        while size > 1e-8 and (new := posterior(beta + size * step_b, a + size * step_a)) < current:
            size /= 2
        beta, a, current = beta + size * step_b, a + size * step_a, new
        if max(np.abs(step_b).max(), np.abs(step_a).max(initial=0.0)) * size < TOL:
            break
    return beta, a


def _sum_by(index: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    columns = [np.bincount(index, values[:, k], minlength=n) for k in range(values.shape[1])]
    return np.column_stack(columns) if columns else np.zeros((n, 0))


def _seat(weight, rest, group, event, capacity: dict, rng) -> np.ndarray:
    """Every draw's row per player-week (-1 is no start). Players choose from their open rows;
    an oversubscribed event seats a random subset of its new choosers up to its remaining room
    and is then full, and the rest choose again from their other open options."""
    draws, n = weight.shape[0], len(rest)
    capped = sorted({e for e in event if e in capacity}, key=str)
    rows = {e: np.flatnonzero(event == e) for e in capped}
    room = {e: np.full(draws, float(capacity[e])) for e in capped}
    pick = np.full((draws, n), -1)
    pending = np.ones((draws, n), dtype=bool)
    while pending.any():
        open_ = weight.copy()
        for e in capped:
            open_[:, rows[e]] *= (room[e] > 0)[:, None]
        choice = np.where(pending, _choose(open_, rest, group, rng.random((draws, n))), -1)
        chose = choice[:, group] == np.arange(len(group))
        bumped = np.zeros_like(chose)
        for e in capped:
            mine = chose[:, rows[e]]
            keep = mine
            if (mine.sum(axis=1) > room[e]).any():  # a random priority among the new choosers
                order = np.where(mine, rng.random(mine.shape), np.inf).argsort(axis=1)
                keep = mine & (order.argsort(axis=1) < room[e][:, None])
            bumped[:, rows[e]] = mine & ~keep
            room[e] = room[e] - keep.sum(axis=1)
        pick = np.where(pending, choice, pick)
        again = np.zeros((draws, n), dtype=bool)
        d, r = np.nonzero(bumped)
        again[d, group[r]] = True
        pick[again] = -1
        pending = again
    return pick


def _choose(weight, rest, group, u) -> np.ndarray:
    """Inverse-CDF pick per draw and group of rows (sorted by group): a row index, or -1 when
    `u` falls in the group's no-start weight `rest`."""
    draws, n = weight.shape[0], len(rest)
    cum = np.cumsum(weight, axis=1)
    before = np.hstack([np.zeros((draws, 1)), cum[:, :-1]])
    first = np.searchsorted(group, np.arange(n))
    last = np.searchsorted(group, np.arange(n), side="right") - 1
    within, before = cum - before[:, first][:, group], before - before[:, first][:, group]
    threshold = u * (within[:, last] + rest)
    hit = (before <= threshold[:, group]) & (threshold[:, group] < within)
    pick = np.full((draws, n), -1)
    d, r = np.nonzero(hit)
    pick[d, group[r]] = r
    return pick


def _comparison_key(season: int, performance: pd.DataFrame, form: pd.DataFrame) -> str:
    """What every variant must share: season, events, entry-form groups and the conditional
    performance. The participation frames are never in it."""
    comparison = {
        "season": int(season),
        "events": sorted(set(map(str, performance["event_id"]))),
        "groups": sorted(
            {tuple(map(str, row)) for row in form[["evidence", "group", "player_id"]].to_numpy()}
        ),
        "performance": sorted(
            (str(p), str(e), float(x)) for p, e, x in performance.itertuples(index=False, name=None)
        ),
    }
    text = json.dumps(comparison, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _count_calibration(forecasts, outcomes, cohorts, season) -> pd.DataFrame:
    """Per method and cohort: forecast members, their summed `p_start` and realized starts."""
    entered = outcomes.loc[outcomes["season"].eq(season) & outcomes["entered"].eq(True)]
    realized = entered.groupby("player_id").size()
    members = forecasts.merge(cohorts[["player_id", "cohort"]].drop_duplicates(), on="player_id")
    counts = members.groupby(["method", "cohort"], as_index=False).agg(
        players=("player_id", "nunique"), expected_starts=("p_start", "sum")
    )
    people = members[["method", "cohort", "player_id"]].drop_duplicates()
    people = people.assign(realized_starts=people["player_id"].map(realized).fillna(0).astype(int))
    done = people.groupby(["method", "cohort"], as_index=False)["realized_starts"].sum()
    return counts.merge(done, on=["method", "cohort"])

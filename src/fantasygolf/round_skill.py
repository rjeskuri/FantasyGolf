"""Round skill: partially pooled, time-varying player skill on the circuit transfer's scale.

`fit_round_skill` fits `adjusted score = skill(player, date) + course effect + circuit error +
noise` on the training rows before `fit_before`: each player's skill is a random walk started
from a population prior, the course effects are fixed effects centered within each course group
(the courses linked by the circuits that play them), so a circuit's level is only the transfer's,
and the circuit error is a per-player persistent draw from the transfer's adjustment
uncertainty. Hyperparameters come from the training rows by expectation-maximization (a
Kalman/RTS smoother per player in the E-step). `draw_skill_paths` simulates persistent skill
paths forward from the fit. docs/design.md ("Round skill") describes the model, its defaults
and its interfaces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fantasygolf.circuit_transfer import (
    TransferModel,
    _circuit_terms,
    _components,
    _observed,
    _prepare,
    _resolved,
)

MODEL_VERSION = "round-skill-1"
# `config` keys. The three sds are the hyperparameters of a sparse fit and the starting point of
# an estimated one; the rest decide when the rows are enough to estimate them, and when to stop.
DEFAULTS = {
    "round_sd": 3.0,  # strokes per round
    "drift_sd": 1.0,  # strokes per sqrt(year) of the skill random walk
    "population_sd": 3.0,  # strokes: spread of a player's skill when first seen
    "min_rounds": 200,
    "min_players": 10,  # players observed on at least two dates
    "max_iter": 1000,
    "tol": 1e-6,  # strokes: largest parameter change that counts as converged
}
EMPTY, SPARSE, OK, NOT_CONVERGED = "empty", "sparse", "ok", "not_converged"
DAYS_PER_YEAR = 365.25
_MIN_VAR = 1e-8


@dataclass(frozen=True, eq=False)
class SkillFit:
    """A fitted round-skill model; docs/design.md ("Round skill") lists the fields."""

    fit_before: str
    skills: pd.DataFrame
    course_effects: pd.DataFrame
    hyperparameters: dict
    diagnostics: dict


@dataclass(frozen=True, eq=False)
class _Panel:
    """Training rows sorted by player and time, laid out for a vectorized smoother."""

    y: np.ndarray  # adjusted score
    course: np.ndarray  # course code, -1 for none
    loading: np.ndarray  # (n, d): 1 on skill, 1 on the round's circuit-error slot
    dt: np.ndarray  # years since the player's previous row (0 on the first)
    starts: np.ndarray  # first row of each player
    prior: np.ndarray  # (players, d, d) circuit-error prior; [0, 0] is set to the population var
    ranks: list  # ranks[k]: the k-th row of every player with more than k rows


def _panel(train: pd.DataFrame, transfer: TransferModel, courses: list) -> _Panel:
    players = train["player_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, players[1:] != players[:-1]])
    counts = np.diff(np.r_[starts, len(train)])
    # Circuit-error slots: per player, the circuits with uncertain adjustment it was seen on.
    uncertain = train["adj_var"].to_numpy() > _MIN_VAR
    slots = (
        train.loc[uncertain, ["player_id", "circuit_key"]]
        .drop_duplicates()
        .sort_values(["player_id", "circuit_key"])
    )
    slots["slot"] = slots.groupby("player_id").cumcount()
    width = int(slots["slot"].max()) + 1 if len(slots) else 0
    slot = train.merge(slots, on=["player_id", "circuit_key"], how="left")["slot"]
    slot = np.where(uncertain, slot.fillna(-1).to_numpy(), -1).astype(int)
    loading = np.zeros((len(train), 1 + width))
    loading[:, 0] = 1.0
    loading[np.flatnonzero(slot >= 0), 1 + slot[slot >= 0]] = 1.0

    prior = np.tile(np.eye(1 + width), (len(starts), 1, 1))
    position = {pid: j for j, pid in enumerate(players[starts])}
    var = train.groupby("circuit_key")["adj_var"].first()
    cov = transfer.covariance
    for pid, group in slots.groupby("player_id"):
        keys = list(group["circuit_key"])
        for a, ka in enumerate(keys):
            for b, kb in enumerate(keys):
                linked = ka in cov.index and kb in cov.index
                value = cov.loc[ka, kb] if linked else (var[ka] if a == b else 0.0)
                prior[position[pid], 1 + a, 1 + b] = value

    days = train["round_date"].to_numpy().astype("datetime64[ns]").astype(np.int64) / 864e11
    dt = np.r_[0.0, np.diff(days)] / DAYS_PER_YEAR
    dt[starts] = 0.0
    order = np.argsort(-counts, kind="stable")
    by_rank = starts[order]
    ranks = [by_rank[: int((counts[order] > k).sum())] + k for k in range(int(counts.max()))]
    code = {c: i for i, c in enumerate(courses)}
    course = train["course"].map(code).fillna(-1).astype(int).to_numpy()
    return _Panel(train["y"].to_numpy(float), course, loading, dt, starts, prior[order], ranks)


def _smooth(panel: _Panel, resid, noise_var, drift_var, mean, pop_var):
    """Kalman filter and RTS smoother over every player at once, rank by rank."""
    n, d = panel.loading.shape
    mp, mf = np.empty((n, d)), np.empty((n, d))
    pp, pf = np.empty((n, d, d)), np.empty((n, d, d))
    loglik = 0.0
    for k, idx in enumerate(panel.ranks):
        if k == 0:
            m = np.zeros((len(idx), d))
            m[:, 0] = mean
            p = panel.prior.copy()
            p[:, 0, 0] = pop_var
        else:
            m, p = mf[idx - 1], pf[idx - 1].copy()
            p[:, 0, 0] += drift_var * panel.dt[idx]
        mp[idx], pp[idx] = m, p
        h = panel.loading[idx]
        ph = np.einsum("nij,nj->ni", p, h)
        f = np.einsum("ni,ni->n", h, ph) + noise_var[idx]
        v = resid[idx] - np.einsum("ni,ni->n", h, m)
        mf[idx] = m + ph * (v / f)[:, None]
        pf[idx] = p - ph[:, :, None] * ph[:, None, :] / f[:, None, None]
        loglik -= 0.5 * float(np.sum(np.log(2 * np.pi * f) + v * v / f))
    ms, ps, cross = mf.copy(), pf.copy(), np.zeros(n)
    for k in range(len(panel.ranks) - 2, -1, -1):
        nxt = panel.ranks[k + 1]
        idx = nxt - 1
        gain = np.linalg.solve(pp[nxt], pf[idx]).transpose(0, 2, 1)  # pf @ inv(pp)
        ms[idx] = mf[idx] + np.einsum("nij,nj->ni", gain, ms[nxt] - mp[nxt])
        ps[idx] = pf[idx] + gain @ (ps[nxt] - pp[nxt]) @ gain.transpose(0, 2, 1)
        cross[nxt] = np.einsum("nj,nj->n", ps[nxt][:, 0, :], gain[:, 0, :])  # cov(s_next, s)
    return ms, ps, cross, loglik


def _course_groups(train: pd.DataFrame, courses: list) -> np.ndarray:
    """Group of each course: the connected components of the training course-circuit graph.

    A circuit is its transfer node (a co-sanctioned event's `A+B` is its own), so a group's
    level is set by its circuits' offsets alone and never by another group's courses.
    """
    edges = train.loc[train["course"].notna(), ["circuit_key", "course"]].drop_duplicates()
    label = _components(edges.astype(str))  # course -> component, circuits on the player side
    return np.unique([label[c] for c in courses], return_inverse=True)[1].astype(int)


def _course_sd(panel: _Panel, group: np.ndarray, noise_var: float, player_var: np.ndarray):
    """Sd of the group-centered course effects, each player's skill as one random effect."""
    n_courses = len(group)
    # Effects sum to zero over each group's training rounds: a group's last course is minus the
    # weighted sum of its others, so the free parameters are the intercept and those others.
    ref = np.array([np.flatnonzero(group == g)[-1] for g in np.unique(group)], dtype=int)
    free = np.setdiff1d(np.arange(n_courses), ref)
    if not len(free):  # no course, or each alone in its group: every effect is 0 by definition
        return np.zeros(n_courses)
    player = np.repeat(np.arange(len(panel.starts)), np.diff(np.r_[panel.starts, len(panel.y)]))
    known = panel.course >= 0
    counts = np.zeros((len(panel.starts), n_courses))
    np.add.at(counts, (player[known], panel.course[known]), 1.0)
    rows = np.bincount(player, minlength=len(panel.starts)).astype(float)
    design = np.column_stack([rows, counts])  # per player: rounds, rounds per course
    total = counts.sum(axis=0)
    info = np.diag(np.r_[rows.sum(), total])
    info[0, 1:] = info[1:, 0] = total
    pool = player_var / (noise_var + rows * player_var)
    info = (info - (design * pool[:, None]).T @ design) / noise_var
    basis = np.zeros((n_courses + 1, 1 + len(free)))
    basis[0, 0] = 1.0
    cols = np.arange(1, 1 + len(free))
    anchor = ref[group[free]]
    basis[1 + free, cols] = 1.0
    basis[1 + anchor, cols] = -total[free] / total[anchor]
    cov = basis @ np.linalg.solve(basis.T @ info @ basis, basis.T)
    return np.sqrt(np.clip(np.diag(cov)[1:], 0.0, None))


def _empty_fit(fit_before: str, config: dict) -> SkillFit:
    skills = pd.DataFrame(columns=["player_id", "date", "mean", "sd"])
    effects = pd.DataFrame(columns=["effect", "sd", "rounds"], index=pd.Index([], name="course"))
    params = {
        "population_mean": None,
        "population_sd": config["population_sd"],
        "drift_sd": config["drift_sd"],
        "round_sd": config["round_sd"],
    }
    diagnostics = {
        "model_version": MODEL_VERSION,
        "status": EMPTY,
        "observed_rounds": 0,
        "players": 0,
        "courses": 0,
        "iterations": 0,
        "log_likelihood": None,
    }
    return SkillFit(fit_before, skills, effects, params, diagnostics)


def fit_round_skill(
    rounds: pd.DataFrame, transfer: TransferModel, *, fit_before: str, config: dict
) -> SkillFit:
    """Fit time-varying, partially pooled skills from the training rows before `fit_before`."""
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown round-skill config keys: {sorted(unknown)}")
    cfg = {**DEFAULTS, **config}
    if pd.Timestamp(transfer.fit_before) > pd.Timestamp(fit_before):
        raise ValueError(
            f"transfer fit before {transfer.fit_before} sees rounds after {fit_before}"
        )
    frame = _prepare(rounds)
    use = _resolved(frame) & _observed(frame) & (frame["round_date"] < pd.Timestamp(fit_before))
    train = frame.loc[use].copy()
    if train.empty:
        return _empty_fit(fit_before, cfg)
    terms = _circuit_terms(train["circuit"], transfer)
    train["y"] = train["score"].astype(float) - terms["offset"].astype(float)
    train["adj_var"] = terms["adjustment_sd"].astype(float) ** 2
    train["player_id"] = train["player_id"].astype(str)
    train["circuit_key"] = train["circuit"].astype(str)
    train["date"] = train["round_date"].dt.normalize()
    train = train.sort_values(["player_id", "round_date"], kind="stable").reset_index(drop=True)
    courses = sorted(train["course"].dropna().astype(str).unique())
    train["course"] = train["course"].astype("string")
    panel = _panel(train, transfer, courses)

    n_courses = len(courses)
    rounds_per_course = np.bincount(panel.course[panel.course >= 0], minlength=n_courses)
    group = _course_groups(train, courses)
    group_rounds = np.bincount(group, rounds_per_course, minlength=n_courses)
    multi_date = int((train.groupby("player_id")["date"].nunique() > 1).sum())
    estimate = len(train) >= cfg["min_rounds"] and multi_date >= max(cfg["min_players"], 1)
    # Variances: round noise, population (a player's skill when first seen), drift per year.
    var = {k: cfg[f"{k}_sd"] ** 2 for k in ("round", "population", "drift")}
    mean, effects = float(panel.y.mean()), np.zeros(n_courses)
    first, known = panel.starts, panel.course >= 0
    steps = np.flatnonzero(panel.dt > 0)
    iterations, converged, loglik = 0, False, None
    while iterations < int(cfg["max_iter"]) and not converged:
        iterations += 1
        resid = panel.y - np.r_[effects, 0.0][panel.course]
        noise_var = np.full(len(panel.y), var["round"])
        ms, ps, cross, loglik = _smooth(
            panel, resid, noise_var, var["drift"], mean, var["population"]
        )
        # M-step: course effects centered within each group (round-weighted), population mean
        # and, with enough rows, the variances.
        fitted = np.einsum("ni,ni->n", panel.loading, ms)
        new_effects = np.bincount(
            panel.course[known], panel.y[known] - fitted[known], minlength=n_courses
        ) / np.maximum(rounds_per_course, 1)
        level = np.bincount(group, new_effects * rounds_per_course, minlength=n_courses)
        new_effects -= (level / np.maximum(group_rounds, 1))[group]
        new_mean = float(ms[first, 0].mean())
        new_var = dict(var)
        if estimate:
            err = panel.y - np.r_[new_effects, 0.0][panel.course] - fitted
            spread = np.einsum("ni,nij,nj->n", panel.loading, ps, panel.loading)
            new_var["round"] = float(np.mean(err**2 + spread))
            dev = ms[first, 0] - new_mean
            new_var["population"] = float(np.mean(ps[first, 0, 0] + dev**2))
            jump = (ms[steps, 0] - ms[steps - 1, 0]) ** 2
            jump += ps[steps, 0, 0] + ps[steps - 1, 0, 0] - 2 * cross[steps]
            new_var["drift"] = float(np.mean(jump / panel.dt[steps]))
            new_var = {k: max(v, _MIN_VAR) for k, v in new_var.items()}
        change = max(
            abs(new_mean - mean),
            float(np.abs(new_effects - effects).max(initial=0.0)),
            *(abs(np.sqrt(new_var[k]) - np.sqrt(var[k])) for k in var),
        )
        mean, effects, var = new_mean, new_effects, new_var
        converged = change < cfg["tol"]

    # Final pass: the course effects' own uncertainty joins each round's noise.
    player_var = (
        var["population"] + train.groupby("player_id", sort=True)["adj_var"].mean().to_numpy()
    )
    effect_sd = _course_sd(panel, group, var["round"], player_var)
    noise_var = var["round"] + np.r_[effect_sd**2, 0.0][panel.course]
    resid = panel.y - np.r_[effects, 0.0][panel.course]
    ms, ps, _, _ = _smooth(panel, resid, noise_var, var["drift"], mean, var["population"])
    last = np.r_[
        (train["player_id"].to_numpy()[1:] != train["player_id"].to_numpy()[:-1])
        | (train["date"].to_numpy()[1:] != train["date"].to_numpy()[:-1]),
        True,
    ]
    skills = pd.DataFrame(
        {
            "player_id": train["player_id"].to_numpy()[last],
            "date": train["date"].to_numpy()[last],
            "mean": ms[last, 0],
            "sd": np.sqrt(ps[last, 0, 0]),
        }
    )
    course_effects = pd.DataFrame(
        {"effect": effects, "sd": effect_sd, "rounds": rounds_per_course},
        index=pd.Index(courses, name="course"),
    )
    status = (OK if converged else NOT_CONVERGED) if estimate else SPARSE
    params = {
        "population_mean": mean,
        "population_sd": float(np.sqrt(var["population"])),
        "drift_sd": float(np.sqrt(var["drift"])),
        "round_sd": float(np.sqrt(var["round"])),
    }
    diagnostics = {
        "model_version": MODEL_VERSION,
        "status": status,
        "observed_rounds": len(train),
        "players": len(panel.starts),
        "courses": n_courses,
        "iterations": iterations,
        "log_likelihood": loglik,
    }
    return SkillFit(fit_before, skills, course_effects, params, diagnostics)


def draw_skill_paths(
    fit: SkillFit, calendar: pd.DataFrame, *, seed: int, draws: int
) -> pd.DataFrame:
    """Per draw, one persistent skill path per calendar player over the calendar's dates."""
    params = fit.hyperparameters
    if params["population_mean"] is None:
        raise ValueError("an empty fit has no population prior to draw skill paths from")
    cal = calendar.reset_index(drop=True)
    dates = pd.to_datetime(cal["date"])
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert("UTC").dt.tz_localize(None)
    keys = pd.DataFrame({"player_id": cal["player_id"].astype(str), "date": dates})
    nodes = keys.drop_duplicates().sort_values(["player_id", "date"], kind="stable")
    nodes = nodes.reset_index(drop=True)
    state = fit.skills.sort_values(["player_id", "date"]).groupby("player_id").tail(1)
    state = state.set_index("player_id")
    player = nodes["player_id"]
    # A player with a fitted state walks on from it; any other starts at the population prior
    # on its first calendar date.
    start_mean = player.map(state["mean"]).fillna(params["population_mean"]).to_numpy(float)
    start_var = player.map(state["sd"] ** 2).fillna(params["population_sd"] ** 2)
    previous = nodes.groupby("player_id")["date"].shift()
    opening = previous.isna().to_numpy()
    since = previous.fillna(player.map(state["date"])).fillna(nodes["date"])
    years = np.maximum((nodes["date"] - since).dt.days.to_numpy(float), 0.0) / DAYS_PER_YEAR
    step_var = params["drift_sd"] ** 2 * years + np.where(opening, start_var.to_numpy(float), 0.0)
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.standard_normal((draws, len(nodes))) * np.sqrt(step_var), axis=1)
    before = np.hstack([np.zeros((draws, 1)), walk])[
        :, np.maximum.accumulate(np.where(opening, np.arange(len(nodes)), 0))
    ]
    skill = start_mean + walk - before
    row = keys.merge(nodes.reset_index(), on=["player_id", "date"], how="left")["index"]
    out = cal.iloc[np.tile(np.arange(len(cal)), draws)].reset_index(drop=True)
    out.insert(0, "draw_id", np.repeat(np.arange(draws), len(cal)))
    out["skill"] = skill[:, row.to_numpy()].ravel()
    return out

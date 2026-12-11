"""Partially pooled, time-varying round skill: `fantasygolf.round_skill` (#41).

The contract these tests pin (docs/design.md, "Round skill", describes it):

Input rounds use the Circuit transfer round schema (`player_id`, `resolved`, `circuit`,
`event_id`, `round`, `round_date`, `score`, `state`, `cohort`) plus one column:

| column | meaning |
|---|---|
| `course` | the course the round was played on (str), as the normalized cohort round's `course` |

`fit_round_skill(rounds, transfer, *, fit_before: str, config: dict) -> SkillFit`

- `transfer` is a `fantasygolf.circuit_transfer.TransferModel`: a round's score on the common
  scale is `score - offset` of its circuit, and the circuit's `adjustment_sd` is uncertainty the
  fit carries into the player's skill (a `disconnected` circuit's pooled fallback is never a
  precise scale).
- Training rows, as in the transfer: `resolved` with a `player_id`, `state` `observed` with a
  score, `round_date` strictly before `fit_before` (`YYYY-MM-DD`). Nothing on or after the cutoff
  (rows, players, courses) touches the fit, its hyperparameters or its preprocessing. A row that
  is `unavailable` is a missing observation, never a zero, whatever its `score` holds.
- The model: adjusted score = skill(player, date) + course effect + round noise. Skill evolves
  through time per player and is partially pooled toward a population prior estimated from the
  training rows, so a sparse history is pulled toward it and stays uncertain.
- A circuit's level on the common scale is the transfer's (its offset, give or take its
  adjustment uncertainty). When a circuit plays on courses no other circuit uses, as cohort and
  feeder rows do, its courses cannot set that level: the anchor's skills and course effects
  are what they are without that circuit, and no course effect is more precise than its error.
- `config={}` means the documented defaults; the tests pass nothing else.

`SkillFit` attributes:

- `skills`: a DataFrame with columns `player_id`, `date`, `mean`, `sd`: one row per player per
  date with an observed training round. `mean` is the posterior mean of the player's skill on
  that date given every training row: strokes per round on the transfer's common scale on an
  average course (lower is better). `sd` is its posterior sd, transfer uncertainty included.
- `course_effects`: a DataFrame indexed by `course` with `effect` (strokes the course plays
  harder than the average course) and `sd`. Effects are centered: they average to zero over the
  training rounds, so a constant shift in every score moves every skill and no course effect.
- `diagnostics`: a dict with at least `status` (`"ok"` when the training rows are enough to
  choose the hyperparameters from data; any other string names why not, e.g. `"empty"`,
  `"sparse"`), `observed_rounds` (training rounds used) and `players` (players with at least one).
  A sparse or empty fit returns these; it neither raises nor emits NaN skills.

`draw_skill_paths(fit, calendar, *, seed: int, draws: int) -> DataFrame`

- `calendar`: a DataFrame with `player_id` and `date` (one row per player per future event;
  other columns may be present).
- Returns one row per draw per calendar row with `draw_id` (`draws` distinct values),
  `player_id`, `date` and `skill`. Within one draw a player's skills at successive dates are one
  persistent path evolving from the fitted state; a player with no observed training round draws
  from the population prior. The same seed returns the same frame.

The data is synthetic (`syn-` ids), generated here from a seeded generator with known course
effects and known drifting players: the "synthetic skill fixture".
"""

# noqa: I001 until fantasygolf.round_skill exists, ruff files it under third-party imports.
from __future__ import annotations  # noqa: I001

import functools
import math

import numpy as np
import pandas as pd
import pytest

from fantasygolf.circuit_transfer import TransferModel
from fantasygolf.round_skill import draw_skill_paths, fit_round_skill

FIT_BEFORE = "2025-01-01"
START = pd.Timestamp("2023-01-05")
EVENT_GAP_DAYS = 20
N_EVENTS = 36  # 2023-01-05 to 2024-12-05: 19 events in 2023, 17 in 2024
EVENT_DATES = tuple(START + pd.Timedelta(days=EVENT_GAP_DAYS * k) for k in range(N_EVENTS))
LAST_DAY = EVENT_DATES[-1] + pd.Timedelta(days=3)
YEAR_TWO = pd.Timestamp("2024-01-01")
COURSES = ("C1", "C2", "C3", "C4", "C5", "C6")  # event k is played on COURSES[k % 6]
FIELD = 20  # players per event round, so every course hosts the same number of rounds
N_POP = 30
POP_SD = 1.5  # spread of the population's starting skill around 70
POP_DRIFT = 1.5  # random-walk sd of a population player's skill, strokes per sqrt(year)
ROUND_SD = 2.0
# Key players' round noise: zero mean within every event, so their paths carry no noise drift.
NOISE = (1.5, -1.5, -1.0, 1.0)
KFT_OFFSET = 2.0
TWIN_SKILL = 69.0
CALENDAR_DATES = tuple(pd.date_range("2025-01-09", periods=6, freq="7D"))
DRAWS = 2000

# Course effects sum to zero. The improver plays the three easiest courses in 2023 and the three
# hardest in 2024, the decliner the reverse: raw scores hide (or reverse) their drift, so only
# a fit that adjusts for course recovers it.
SCENARIOS = {
    "A": {
        "seed": 41,
        "courses": {"C1": -2.0, "C2": -1.5, "C3": -1.0, "C4": 1.0, "C5": 1.5, "C6": 2.0},
        "improver": (72.0, 68.0),
        "decliner": (68.0, 71.0),
    },
    "B": {
        "seed": 7,
        "courses": {"C1": 1.2, "C2": -2.4, "C3": 0.6, "C4": -0.8, "C5": 2.2, "C6": -0.8},
        "improver": (73.0, 70.0),
        "decliner": (67.5, 71.5),
    },
}
STABLE = (70.0, 70.0)
LONG = (66.0, 66.0)  # a long history of 66s: the sparse players' comparison
COLUMNS = [
    "player_id",
    "resolved",
    "circuit",
    "event_id",
    "round",
    "round_date",
    "course",
    "score",
    "state",
    "cohort",
]


def make_transfer(circuits, fit_before=FIT_BEFORE):
    """A TransferModel as `fit_transfer` returns it: {circuit: (offset, adjustment_sd, status)}."""
    table = pd.DataFrame(
        [
            (c, offset, sd, status, 0 if status == "disconnected" else 12)
            for c, (offset, sd, status) in circuits.items()
        ],
        columns=["circuit", "offset", "adjustment_sd", "overlap_status", "shared_players"],
    ).set_index("circuit")
    linked = [c for c, (_, _, status) in circuits.items() if status != "disconnected"]
    covariance = pd.DataFrame(
        np.diag([circuits[c][1] ** 2 for c in linked]), index=linked, columns=linked
    )
    return TransferModel(fit_before, (), "PGAT", table, covariance, ROUND_SD)


# PGAT is the anchor; KFT is connected with a known but uncertain offset; ASIA has no
# shared-player path, so it carries the pooled fallback (offset 0, sd PRIOR_SD = 3).
CIRCUITS = {
    "PGAT": (0.0, 0.0, "connected"),
    "KFT": (KFT_OFFSET, 0.6, "connected"),
    "ASIA": (0.0, 3.0, "disconnected"),
}
TRANSFER = make_transfer(CIRCUITS)


def _row(pid, event_id, rnd, start, course, score, *, circuit="PGAT", state="observed", **kw):
    return {
        "player_id": pid,
        "resolved": kw.get("resolved", True),
        "circuit": circuit,
        "event_id": event_id,
        "round": rnd,
        "round_date": pd.Timestamp(start) + pd.Timedelta(days=rnd - 1),
        "course": course,
        "score": score,
        "state": state,
        "cohort": None,
    }


def true_skill(path, date):
    """A key player's true skill: linear from path[0] on START to path[1] on LAST_DAY."""
    a0, a1 = path
    return a0 + (a1 - a0) * ((date - START) / (LAST_DAY - START))


@functools.cache
def _build(name, twins):
    sc = SCENARIOS[name]
    effects = sc["courses"]
    easy = set(sorted(effects, key=effects.get)[:3])
    rng = np.random.default_rng(sc["seed"])
    pop = rng.normal(70.0, POP_SD, N_POP)
    rows = []
    for k, start in enumerate(EVENT_DATES):
        if k:
            pop = pop + rng.normal(0.0, POP_DRIFT * math.sqrt(EVENT_GAP_DAYS / 365.25), N_POP)
        course = COURSES[k % len(COURSES)]
        event_id = f"PGAT:E{k:02d}"
        mover = "improver" if (course in easy) == (start < YEAR_TWO) else "decliner"
        # (player, circuit, strokes the circuit adds to the raw score, true skill path)
        entrants = [
            ("syn-stable", "PGAT", 0.0, STABLE),
            ("syn-long", "PGAT", 0.0, LONG),
            (f"syn-{mover}", "PGAT", 0.0, sc[mover]),
        ]
        if twins:
            # Same skill, same fields and rounds; only the circuit (and so the transfer) differs.
            twin = (TWIN_SKILL, TWIN_SKILL)
            entrants.append(("syn-twin-asia-long", "ASIA", 0.0, twin))
            if k >= N_EVENTS - 8:
                entrants += [
                    ("syn-twin-pgat", "PGAT", 0.0, twin),
                    ("syn-twin-kft", "KFT", KFT_OFFSET, twin),
                    ("syn-twin-asia", "ASIA", 0.0, twin),
                ]
        field = rng.choice(N_POP, FIELD - 3, replace=False)
        for rnd in (1, 2, 3, 4):
            day = start + pd.Timedelta(days=rnd - 1)
            for pid, circuit, shift, path in entrants:
                score = true_skill(path, day) + effects[course] + shift + NOISE[rnd - 1]
                rows.append(_row(pid, event_id, rnd, start, course, score, circuit=circuit))
            for i in field:
                score = pop[i] + effects[course] + rng.normal(0.0, ROUND_SD)
                rows.append(_row(f"syn-p{i:02d}", event_id, rnd, start, course, score))
    # Two players seen once, in round 1 of the last event: a 66 and a 74 on the common scale.
    k = N_EVENTS - 1
    start, course = EVENT_DATES[k], COURSES[k % len(COURSES)]
    for pid, skill in (("syn-sparse-good", 66.0), ("syn-sparse-bad", 74.0)):
        rows.append(_row(pid, f"PGAT:E{k:02d}", 1, start, course, skill + effects[course]))
    return pd.DataFrame(rows, columns=COLUMNS)


def rounds_for(name="A", twins=False):
    return _build(name, twins).copy()


@functools.cache
def fitted(name="A", twins=False):
    return fit_round_skill(rounds_for(name, twins), TRANSFER, fit_before=FIT_BEFORE, config={})


def fit(rounds, fit_before=FIT_BEFORE, transfer=TRANSFER):
    return fit_round_skill(rounds, transfer, fit_before=fit_before, config={})


def skills_of(skill_fit, pid):
    frame = skill_fit.skills
    frame = frame[frame["player_id"] == pid].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values("date").reset_index(drop=True)


def latest(skill_fit, pid):
    """(mean, sd) of the player's latest fitted skill."""
    frame = skills_of(skill_fit, pid)
    assert len(frame), f"no fitted skill for {pid}"
    return float(frame["mean"].iloc[-1]), float(frame["sd"].iloc[-1])


def year_change(dates, values):
    """Mean over the player's 2024 dates minus mean over their 2023 dates."""
    by_year = pd.Series(np.asarray(values, dtype=float)).groupby(dates.dt.year.to_numpy()).mean()
    return float(by_year[2024] - by_year[2023])


def calendar(players):
    return pd.DataFrame(
        [
            {"player_id": pid, "date": date, "event_id": f"PGAT:F{i:02d}"}
            for pid in players
            for i, date in enumerate(CALENDAR_DATES)
        ]
    )


def wide(paths, pid):
    """Draws x dates of one player's skill."""
    frame = paths[paths["player_id"] == pid].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.pivot(index="draw_id", columns="date", values="skill").sort_index(axis=1)


def sorted_skills(skill_fit):
    frame = skill_fit.skills.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values(["player_id", "date"]).reset_index(drop=True)


def sorted_paths(paths):
    return paths.sort_values(["draw_id", "player_id", "date"]).reset_index(drop=True)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_recovers_synthetic_skill_drift_and_course_effect(name):
    sc = SCENARIOS[name]
    rounds = rounds_for(name)
    result = fitted(name)

    assert result.diagnostics["status"] == "ok"
    assert result.diagnostics["observed_rounds"] == len(rounds)  # every row is a training row
    assert result.diagnostics["players"] == rounds["player_id"].nunique()
    skills = result.skills
    assert {"player_id", "date", "mean", "sd"} <= set(skills.columns)
    assert np.isfinite(skills["mean"]).all()
    assert (np.isfinite(skills["sd"]) & (skills["sd"] > 0)).all()

    # Course effects: every course recovered within a quarter-stroke or so of the truth.
    effects = result.course_effects
    assert set(effects.index) == set(COURSES)
    for course, truth in sc["courses"].items():
        assert effects.loc[course, "effect"] == pytest.approx(truth, abs=0.3), course
        sd = effects.loc[course, "sd"]
        assert math.isfinite(sd) and 0 < sd < 1.0, course

    # Drift: the right direction, most of the magnitude, no overshoot.
    for pid, path in (("syn-improver", sc["improver"]), ("syn-decliner", sc["decliner"])):
        own = skills_of(result, pid)
        assert len(own) == len(rounds[rounds["player_id"] == pid]), pid
        truth = year_change(own["date"], true_skill(path, own["date"]))
        got = year_change(own["date"], own["mean"])
        assert abs(truth) > 1.0, pid  # the fixture drifts
        assert np.sign(got) == np.sign(truth), (pid, got, truth)
        assert 0.6 * abs(truth) <= abs(got) <= 1.3 * abs(truth), (pid, got, truth)
        # The latest estimate sits on the drift's side of the earliest one.
        moved = (own["mean"].iloc[-1] - own["mean"].iloc[0]) * np.sign(path[1] - path[0])
        assert moved > 0.4 * abs(path[1] - path[0]), (pid, moved)

    # A player who does not drift is not given drift, and sits at his level on an average course.
    stable = skills_of(result, "syn-stable")
    assert abs(year_change(stable["date"], stable["mean"])) < 0.4
    assert (stable["mean"] - STABLE[0]).abs().max() < 0.8


def test_sparse_player_is_pooled_with_wider_uncertainty():
    result = fitted("A")
    long_mean, long_sd = latest(result, "syn-long")
    good_mean, good_sd = latest(result, "syn-sparse-good")
    bad_mean, bad_sd = latest(result, "syn-sparse-bad")
    assert len(skills_of(result, "syn-sparse-good")) == 1  # one observed date, one row

    # A long history of 66s is believed; a single 66 is pulled toward the population (~70).
    assert long_mean == pytest.approx(LONG[0], abs=0.5)
    assert LONG[0] + 0.75 < good_mean < 70.5
    assert (good_mean - LONG[0]) - (long_mean - LONG[0]) > 0.6
    # Pooling works from either side: a single 74 is pulled down, not past the population.
    assert 69.5 < bad_mean < 74.0 - 0.75
    for sd in (good_sd, bad_sd):
        assert math.isfinite(sd) and sd > 1.5 * long_sd

    # The simulator sees the same: the sparse player's draws are wider.
    paths = draw_skill_paths(result, calendar(["syn-long", "syn-sparse-good"]), seed=3, draws=1000)
    long_first = wide(paths, "syn-long").iloc[:, 0]
    sparse_first = wide(paths, "syn-sparse-good").iloc[:, 0]
    assert sparse_first.std() > 1.5 * long_first.std()
    assert sparse_first.mean() == pytest.approx(good_mean, abs=0.5)


def test_future_rounds_cannot_change_prior_fit():
    rounds = rounds_for("A")
    base = fitted("A")

    def extra(day_zero):
        # Rounds that would move the fit if it saw them: a collapse, a breakthrough, a brand-new
        # player on a brand-new course, a listed round without a score.
        day_zero = pd.Timestamp(day_zero)
        rows = []
        for rnd in (1, 2, 3, 4):
            rows.append(_row("syn-improver", "PGAT:X1", rnd, day_zero, "C1", 60.0))
            rows.append(_row("syn-stable", "PGAT:X1", rnd, day_zero, "C1", 80.0))
            rows.append(_row("syn-sparse-good", "PGAT:X1", rnd, day_zero, "C1", 60.0))
            rows.append(_row("syn-late", "PGAT:X2", rnd, day_zero, "C9", 64.0))
        rows.append(_row("syn-long", "PGAT:X1", 1, day_zero, "C1", np.nan, state="unavailable"))
        return pd.DataFrame(rows, columns=COLUMNS)

    # On the cutoff day itself and later: not training rows.
    refit = fit(pd.concat([rounds, extra(FIT_BEFORE), extra("2025-03-01")], ignore_index=True))

    pd.testing.assert_frame_equal(
        sorted_skills(refit), sorted_skills(base), check_exact=False, rtol=0, atol=1e-9
    )
    assert "syn-late" not in set(refit.skills["player_id"])
    assert "C9" not in set(refit.course_effects.index)
    pd.testing.assert_frame_equal(
        refit.course_effects.sort_index(),
        base.course_effects.sort_index(),
        check_exact=False,
        rtol=0,
        atol=1e-9,
    )
    for key in ("status", "observed_rounds", "players"):
        assert refit.diagnostics[key] == base.diagnostics[key], key

    # Seeded predictions from the fit are unchanged, the post-cutoff newcomer included.
    cal = calendar(["syn-improver", "syn-sparse-good", "syn-late"])
    pd.testing.assert_frame_equal(
        sorted_paths(draw_skill_paths(refit, cal, seed=5, draws=200)),
        sorted_paths(draw_skill_paths(base, cal, seed=5, draws=200)),
        check_exact=False,
        rtol=0,
        atol=1e-9,
    )

    # Control: the same rounds three weeks before the cutoff are training rows and move the fit.
    early = fit(pd.concat([rounds, extra("2024-12-10")], ignore_index=True))
    assert latest(early, "syn-improver")[0] < latest(base, "syn-improver")[0] - 0.3
    assert latest(early, "syn-stable")[0] > latest(base, "syn-stable")[0] + 0.3
    assert early.diagnostics["observed_rounds"] == base.diagnostics["observed_rounds"] + 16


def test_player_paths_share_persistent_ability():
    result = fitted("A")
    players = ["syn-stable", "syn-long", "syn-sparse-good"]
    cal = calendar(players)
    paths = draw_skill_paths(result, cal, seed=11, draws=DRAWS)

    assert {"draw_id", "player_id", "date", "skill"} <= set(paths.columns)
    assert len(paths) == DRAWS * len(cal)
    assert paths["draw_id"].nunique() == DRAWS
    assert not paths.duplicated(["draw_id", "player_id", "date"]).any()
    assert np.isfinite(paths["skill"]).all()

    for pid in players:
        x = wide(paths, pid)
        assert list(x.columns) == list(CALENDAR_DATES), pid
        x = x.to_numpy()
        # One path per draw: next week's ability is this week's, give or take a little.
        assert np.corrcoef(x[:, 0], x[:, 1])[0, 1] > 0.5, pid
        # So a season average keeps most of one event's uncertainty (unrelated draws keep 1/6).
        assert x.mean(axis=1).var() > 0.6 * x.var(axis=0).mean(), pid
        # The path evolves: the last week is not a copy of the first.
        assert (x[:, -1] - x[:, 0]).std() > 1e-3, pid
        # And uncertainty does not shrink with the horizon.
        assert x[:, -1].std() >= 0.97 * x[:, 0].std(), pid

    # Each player has his own path: two well-measured players are not drawn together.
    a = wide(paths, "syn-stable").iloc[:, 0].to_numpy()
    b = wide(paths, "syn-long").iloc[:, 0].to_numpy()
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.3
    # Paths start from the fitted state.
    assert a.mean() == pytest.approx(latest(result, "syn-stable")[0], abs=0.3)
    assert b.mean() < a.mean() - 2.0  # the 66 player stays ahead of the 70 player

    # The same seed reproduces the draws; another seed does not.
    again = draw_skill_paths(result, cal, seed=11, draws=DRAWS)
    pd.testing.assert_frame_equal(sorted_paths(again), sorted_paths(paths))
    other = sorted_paths(draw_skill_paths(result, cal, seed=12, draws=DRAWS))
    assert not np.allclose(other["skill"].to_numpy(), sorted_paths(paths)["skill"].to_numpy())


def test_constant_score_shift_moves_skills_not_course_effects():
    rounds = rounds_for("A")
    base = fitted("A")
    shifted = fit(rounds.assign(score=rounds["score"] + 5.0))

    # Centered course effects: they average to zero (every course hosts the same rounds here,
    # give or take the two sparse rounds), so the shift cannot hide in them.
    effects = base.course_effects.sort_index()
    assert abs(effects["effect"].mean()) < 0.05
    moved = shifted.course_effects.sort_index()
    assert list(moved.index) == list(effects.index)
    np.testing.assert_allclose(moved["effect"], effects["effect"], atol=0.02)
    np.testing.assert_allclose(moved["sd"], effects["sd"], atol=0.02)

    # Every skill, sparse ones included, moves by exactly the shift: the population prior comes
    # from the training rows, not a fixed level.
    a, b = sorted_skills(base), sorted_skills(shifted)
    assert list(a["player_id"]) == list(b["player_id"])
    np.testing.assert_allclose(b["mean"] - a["mean"], 5.0, atol=0.02)
    np.testing.assert_allclose(b["sd"], a["sd"], atol=0.02)


def test_missing_rounds_are_not_zero_performance():
    rounds = rounds_for("A")
    base = fitted("A")
    day = "2024-06-20"
    nan = float("nan")
    extras = pd.DataFrame(
        [
            # Listed without a usable score: NaN, or a zero placeholder, but never observed.
            _row("syn-long", "PGAT:M1", 1, day, "C1", nan, state="unavailable"),
            _row("syn-improver", "PGAT:M1", 1, day, "C1", nan, state="unavailable"),
            _row("syn-stable", "PGAT:M1", 1, day, "C1", 0.0, state="unavailable"),
            _row("syn-listed-only", "PGAT:M1", 1, day, "C1", nan, state="unavailable"),
            _row("syn-listed-only", "PGAT:M1", 2, day, "C1", 0.0, state="unavailable"),
            # Not a resolved player: no skill to fit, whatever the score.
            _row(None, "PGAT:M1", 1, day, "C1", 60.0, resolved=False),
            _row("syn-cand-1", "PGAT:M1", 1, day, "C1", 55.0, resolved=False),
        ],
        columns=COLUMNS,
    )
    noisy = fit(pd.concat([rounds, extras], ignore_index=True))

    pd.testing.assert_frame_equal(
        sorted_skills(noisy), sorted_skills(base), check_exact=False, rtol=0, atol=1e-9
    )
    pd.testing.assert_frame_equal(
        noisy.course_effects.sort_index(),
        base.course_effects.sort_index(),
        check_exact=False,
        rtol=0,
        atol=1e-9,
    )
    assert noisy.diagnostics["observed_rounds"] == base.diagnostics["observed_rounds"]
    assert noisy.diagnostics["players"] == base.diagnostics["players"]
    assert not {"syn-listed-only", "syn-cand-1"} & set(noisy.skills["player_id"])

    # A player listed but never observed draws from the population prior: not a zero, not a
    # precise score.
    paths = draw_skill_paths(noisy, calendar(["syn-listed-only", "syn-long"]), seed=2, draws=1000)
    listed = wide(paths, "syn-listed-only").iloc[:, 0]
    known = wide(paths, "syn-long").iloc[:, 0]
    assert 68.0 < listed.mean() < 72.0
    assert listed.std() > 1.5 * known.std()


def test_transfer_uncertainty_widens_skill_and_disconnected_rounds_stay_uncertain():
    result = fitted("A", twins=True)
    assert result.diagnostics["status"] == "ok"
    pgat_mean, pgat_sd = latest(result, "syn-twin-pgat")
    kft_mean, kft_sd = latest(result, "syn-twin-kft")
    asia_mean, asia_sd = latest(result, "syn-twin-asia")
    _, asia_long_sd = latest(result, "syn-twin-asia-long")

    # The KFT twin scores 2 strokes higher on a circuit that plays 2 strokes harder: same skill.
    assert pgat_mean == pytest.approx(TWIN_SKILL, abs=0.5)
    assert kft_mean == pytest.approx(pgat_mean, abs=0.3)
    # The KFT adjustment's own uncertainty reaches the skill.
    assert kft_sd > pgat_sd + 0.1
    # A disconnected circuit is not a precise scale, however many rounds it holds: the long
    # ASIA history (four times the rounds) is still far less certain than the PGAT twin.
    assert asia_sd > kft_sd
    assert asia_sd > 2.0 * pgat_sd
    assert asia_long_sd > 2.0 * pgat_sd
    assert math.isfinite(asia_mean)

    paths = draw_skill_paths(
        result, calendar(["syn-twin-pgat", "syn-twin-asia-long"]), seed=4, draws=1000
    )
    pgat_first = wide(paths, "syn-twin-pgat").iloc[:, 0]
    asia_first = wide(paths, "syn-twin-asia-long").iloc[:, 0]
    assert asia_first.std() > 2.0 * pgat_first.std()


def test_empty_and_sparse_fits_return_diagnostics():
    rounds = rounds_for("A")

    # Nothing before the cutoff: an explicit empty fit, not an exception or NaN skills.
    early = "2022-01-01"
    empty = fit(rounds, fit_before=early, transfer=make_transfer(CIRCUITS, fit_before=early))
    assert empty.diagnostics["status"] != "ok"
    assert empty.diagnostics["observed_rounds"] == 0
    assert empty.diagnostics["players"] == 0
    assert {"player_id", "date", "mean", "sd"} <= set(empty.skills.columns)
    assert len(empty.skills) == 0
    assert len(empty.course_effects) == 0

    # One player, one round: too little to choose hyperparameters from data. Flagged, finite,
    # and wide.
    one = rounds[rounds["player_id"] == "syn-sparse-good"].reset_index(drop=True)
    tiny = fit(one)
    assert tiny.diagnostics["status"] != "ok"
    assert tiny.diagnostics["observed_rounds"] == 1
    assert tiny.diagnostics["players"] == 1
    row = skills_of(tiny, "syn-sparse-good")
    assert len(row) == 1
    mean, sd = float(row["mean"].iloc[0]), float(row["sd"].iloc[0])
    assert math.isfinite(mean) and math.isfinite(sd)
    assert sd > latest(fitted("A"), "syn-long")[1]


# Courses nested in circuits, the shape of cohort and feeder rows: the other circuit plays its own
# event ten days after each PGAT event, on courses no other circuit uses. Its course effects
# average zero over its own rounds and its scores carry exactly its transfer offset, so its level
# on the common scale is the transfer's; only shared players tie its courses to PGAT's.
NESTED = {
    # Disconnected (pooled fallback: offset 0, sd 3); its players are 3.5 strokes worse.
    "ASIA": {
        "seed": 73,
        "courses": {"A1": -0.5, "A2": 0.0, "A3": 0.5},
        "offset": 0.0,
        "level": 73.5,
        "shared": (),
    },
    # Weakly linked: three players also play every PGAT event; its players are 2.5 strokes worse.
    "KFT": {
        "seed": 29,
        "courses": {"K1": 0.8, "K2": -0.3, "K3": -0.5},
        "offset": KFT_OFFSET,
        "level": 72.5,
        "shared": (69.0, 70.5, 71.5),
    },
}
NESTED_TRANSFER = make_transfer(
    {
        "PGAT": (0.0, 0.0, "connected"),
        "KFT": (KFT_OFFSET, 0.6, "weak"),
        "ASIA": (0.0, 3.0, "disconnected"),
    }
)


@functools.cache
def _build_nested(circuit):
    """Scenario A's PGAT rows plus `circuit`'s own events on its own courses."""
    spec = NESTED[circuit]
    tag = circuit.lower()
    rng = np.random.default_rng(spec["seed"])
    pop = rng.normal(spec["level"], POP_SD, N_POP)
    shared = [(f"syn-shared-{i}", skill) for i, skill in enumerate(spec["shared"])]
    names = list(spec["courses"])
    rows = []
    for k, pgat_start in enumerate(EVENT_DATES):
        if k:
            pop = pop + rng.normal(0.0, POP_DRIFT * math.sqrt(EVENT_GAP_DAYS / 365.25), N_POP)
        start, course = pgat_start + pd.Timedelta(days=10), names[k % len(names)]
        level = spec["courses"][course] + spec["offset"]
        entrants = [(f"syn-{tag}-stable", spec["level"]), *shared]
        field = rng.choice(N_POP, FIELD - len(entrants), replace=False)
        pgat_course = COURSES[k % len(COURSES)]
        for rnd in (1, 2, 3, 4):
            for pid, skill in entrants:
                score = skill + level + NOISE[rnd - 1]
                rows.append(
                    _row(pid, f"{circuit}:E{k:02d}", rnd, start, course, score, circuit=circuit)
                )
            for i in field:
                score = pop[i] + level + rng.normal(0.0, ROUND_SD)
                pid = f"syn-{tag}-p{i:02d}"
                rows.append(
                    _row(pid, f"{circuit}:E{k:02d}", rnd, start, course, score, circuit=circuit)
                )
            # The shared players also play the PGAT event, on its PGAT course.
            for pid, skill in shared:
                score = skill + SCENARIOS["A"]["courses"][pgat_course] + NOISE[rnd - 1]
                rows.append(_row(pid, f"PGAT:E{k:02d}", rnd, pgat_start, pgat_course, score))
    other = pd.DataFrame(rows, columns=COLUMNS)
    return pd.concat([_build("A", False), other], ignore_index=True)


@functools.cache
def fitted_nested(circuit):
    return fit_round_skill(
        _build_nested(circuit).copy(), NESTED_TRANSFER, fit_before=FIT_BEFORE, config={}
    )


def assert_anchor_unmoved(result, base, players):
    """PGAT skills and course effects as the PGAT rows alone give them (`base`)."""
    for pid in players:
        assert latest(result, pid)[0] == pytest.approx(latest(base, pid)[0], abs=0.15), pid
    assert latest(result, "syn-stable")[0] == pytest.approx(STABLE[1], abs=0.5)
    for course in COURSES:
        effect = result.course_effects.loc[course, "effect"]
        assert effect == pytest.approx(base.course_effects.loc[course, "effect"], abs=0.1), course


def assert_course_effects_honest(result, circuit):
    """Every course effect sits as close to its true value as its own sd says, or closer."""
    truth = {**SCENARIOS["A"]["courses"], **NESTED[circuit]["courses"]}
    effects = result.course_effects
    assert set(effects.index) == set(truth)
    for course, value in truth.items():
        effect, sd = float(effects.loc[course, "effect"]), float(effects.loc[course, "sd"])
        assert math.isfinite(sd) and sd > 0, course
        assert abs(effect - value) <= 3.0 * sd + 0.1, (course, effect, value, sd)


def test_disconnected_circuit_on_its_own_courses_leaves_anchor_and_stays_uncertain():
    base = fitted("A")  # the same PGAT rows without ASIA
    result = fitted_nested("ASIA")

    # ASIA's courses and players move no PGAT skill and no PGAT course effect: comparing the two
    # circuits' raw means through the population prior would shift both by the ASIA gap.
    assert_anchor_unmoved(result, base, ["syn-stable", "syn-long", "syn-improver", "syn-decliner"])
    # ASIA's own courses take none of that gap with a precise-looking sd.
    assert_course_effects_honest(result, "ASIA")

    # ASIA's players gain no precision from their own courses: far wider than a PGAT player with
    # the same rounds, and the truth within two sds of the estimate.
    _, pgat_sd = latest(result, "syn-stable")
    asia_mean, asia_sd = latest(result, "syn-asia-stable")
    assert asia_sd > 2.0 * pgat_sd
    assert abs(asia_mean - NESTED["ASIA"]["level"]) <= 2.0 * asia_sd, (asia_mean, asia_sd)

    assert result.diagnostics["status"] == "ok"


def test_weakly_linked_circuit_on_its_own_courses_keeps_its_transfer_gap():
    base = fitted("A")  # the same PGAT rows without KFT or the shared players
    result = fitted_nested("KFT")

    assert_anchor_unmoved(result, base, ["syn-stable", "syn-long"])
    # The three shared players sit at their own level, whichever circuit their rounds are on.
    for i, skill in enumerate(NESTED["KFT"]["shared"]):
        assert latest(result, f"syn-shared-{i}")[0] == pytest.approx(skill, abs=0.3), i

    # The KFT-PGAT gap comes through the transfer, not shrunk toward a population average by
    # KFT's own courses absorbing it.
    pgat_mean, pgat_sd = latest(result, "syn-stable")
    kft_mean, kft_sd = latest(result, "syn-kft-stable")
    gap = NESTED["KFT"]["level"] - STABLE[1]
    assert 0.75 * gap <= kft_mean - pgat_mean <= 1.2 * gap, (kft_mean, pgat_mean)
    assert kft_sd > pgat_sd  # the adjustment's uncertainty still reaches the skill
    assert abs(kft_mean - NESTED["KFT"]["level"]) <= 2.0 * kft_sd
    # KFT's courses are not reported more precisely than they are known.
    assert_course_effects_honest(result, "KFT")

    assert result.diagnostics["status"] == "ok"

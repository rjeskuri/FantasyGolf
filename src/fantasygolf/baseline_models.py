"""Frozen benchmark forecasts: the incumbent season models, the base event model and simple
earnings benchmarks behind one forecast interface.

`forecast` fits one benchmark on the seasons before a cutoff and forecasts the next season for
the supplied candidates and events: `incumbent-v1` (the reference `pathways.compare` season
models with the `career_analysis` selection), `event-base-v1` (the reference
`event_forecast.run_events`), `opportunity-capped-v1` (its probabilities through the reference
`opportunity.simultaneous_events` cap), `earnings-lag1` and `earnings-rolling`. docs/design.md
(Baseline models) documents the models, the fit cutoffs and the input and output contracts.

`weekly-choice-v1` shares the event model's conditional payout and uses weekly start choices.
The pooled, boosted and blended seasonal challengers load their implementation on demand.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, TweedieRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fantasygolf.baseline_features import (
    COMPLETE,
    CORE,
    FEEDER,
    HISTORICAL_SERIES,
    KEY,
    MAJORS,
    MISSED_CUT,
    SIGNATURE_WEIGHT,
    VARY,
    FeatureBundle,
    _counted_events,
    _historical_coverage,
)
from fantasygolf.research_inputs import ARCHIVED, InputBundle

INCUMBENT = "incumbent-v1"
EVENT_BASE = "event-base-v1"
CAPPED = "opportunity-capped-v1"
POOLED = "pooled-share-v1"
BOOSTED = "boosted-share-v1"
BLEND = "blend-share-v1"
SHARE_METHODS = (POOLED, BOOSTED, BLEND)
WEEKLY = "weekly-choice-v1"
EARNINGS = {"earnings-lag1": "lag1_share_bps", "earnings-rolling": "rolling_share_bps"}
METHODS = (INCUMBENT, EVENT_BASE, *EARNINGS, CAPPED, *SHARE_METHODS, WEEKLY)
SEASONAL = (INCUMBENT, *EARNINGS, *SHARE_METHODS)

# incumbent-v1, frozen from the reference `pathways.compare` and `career_analysis.run`.
SUBMODELS = ("shared_core", "shared_pathways", "interactions", "separate")
FIRST_FOLD = 2018
SELECTION_COHORTS = ("established", "limited with feeder")

# event-base-v1, frozen from the reference `event_forecast.event_frames` and `run_events`.
EVENT_CLASSES = ("major", "signature_or_players", "additional", "regular")
EVENT_FEATURES = [
    "previous_class_rate",
    "previous_field_size",
    "previous_event",
    "event_history_available",
    "major",
    "signature",
    "additional",
    "access_evidence",
    "restricted_major",
    "graduate_regular",
    "experienced_signature",
]
START_COLUMNS = [*CORE, *FEEDER, *EVENT_FEATURES]
# Once in the field, the payout model reads the historical access proxy, not listed access.
PAYOUT_COLUMNS = [c for c in START_COLUMNS if c != "access_evidence"] + ["history_access_proxy"]
HISTORY = 3  # seasons of entries every event feature reads
TYPICAL_FIELD = 120  # field size of a class never seen
TOP_FINISH = 5
WINS = {"1", "T1"}

PLAYER_VALUES = ["expected_points", "expected_starts"]
EVENT_VALUES = ["p_start", "conditional_share", "points_if_started", "expected_points"]


@dataclass(frozen=True)
class ForecastScope:
    """What every method shares: `candidates` (player ids, the rows of every output) and
    `events`, the forecast season's events with `event_id`, `start_date`, `purse` (the purse
    assumption), `weight` and an optional decision-time `event_class`."""

    candidates: tuple[str, ...]
    events: pd.DataFrame


@dataclass(frozen=True)
class ForecastBundle:
    """One method's forecast of `season`. `players` has one row per candidate (`player_id`,
    `expected_points`, `expected_starts`, `reason`), `events` one per candidate and scope event
    (`player_id`, `event_id`, `purse`, `weight`, `p_start`, `conditional_share`,
    `points_if_started`, `expected_points`, `reason`). `unavailable` maps `<table>.<column>` for
    every value column the method never fills, and `draws`, to why; a row's `reason` explains its
    other missing values. `selected` is incumbent-v1's season model, None for other methods.
    `diagnostics` carries the share fits' evidence, and `weekly_choices` carries the weekly
    model's player-week probabilities when available."""

    method: str
    season: int
    selected: str | None
    players: pd.DataFrame
    events: pd.DataFrame
    unavailable: dict[str, str]
    diagnostics: dict | None = None
    weekly_choices: pd.DataFrame | None = None


def event_points(p_start, conditional_share, purse, weight):
    """Expected KFGL points at an event: the start probability times the points if started,
    conditional share x purse x weight. Scalars or aligned Series."""
    return p_start * (conditional_share * purse * weight)


def cap_week(rows: pd.DataFrame) -> pd.Series:
    """`p_start` with each player's probabilities in one Monday-Sunday week divided by
    max(1, their sum), aligned to `rows.index`. The results stay marginal probabilities."""
    week = pd.to_datetime(rows["start_date"]).dt.to_period("W-SUN")
    total = rows["p_start"].groupby([rows["player_id"], week]).transform("sum")
    return rows["p_start"] / total.clip(lower=1)


def forecast(
    features: FeatureBundle,
    *,
    method: str,
    fit_before: str,
    seed: int,
    inputs: InputBundle,
    scope: ForecastScope,
    season_estimator: str | None = None,
    access: pd.DataFrame | None = None,
) -> ForecastBundle:
    """Forecast the first season starting on or after `fit_before` (an ISO date) with `method`,
    fitted only on earlier seasons. `features` is `build_features(inputs, ...)`'s bundle; `seed`
    seeds the boosted fit. `access` holds any frozen player/event statuses.
    `season_estimator` can fix the archived incumbent's fit for reproduction."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    cutoff = date.fromisoformat(fit_before)
    complete = features.mode == COMPLETE
    archived = inputs.input_profile == ARCHIVED
    season = cutoff.year if (cutoff.month, cutoff.day) == (1, 1) else cutoff.year + 1
    data = features.features.merge(features.labels[[*KEY, "share_bps"]], on=KEY, validate="1:1")
    data = data.loc[data["year"].le(season)].reset_index(drop=True)
    if archived and method not in SHARE_METHODS:
        # The archive's estimators filled structural feature gaps, keeping label gaps masked.
        columns = _columns("interactions")
        data[columns] = data[columns].fillna(0)
    current = data.loc[data["year"].eq(season)].set_index("player_id")
    event_columns = ["event_id", "start_date", "purse", "weight"]
    if "event_class" in scope.events:
        event_columns.append("event_class")
    scope_events = scope.events[event_columns].assign(
        start_date=lambda e: pd.to_datetime(e["start_date"]),
        purse=lambda e: e["purse"].astype(float),
    )
    players = pd.DataFrame({"player_id": list(scope.candidates)})
    events = players.merge(scope_events, how="cross")
    known = players["player_id"].isin(current.index)
    absent = f"no season-{season} feature row: not in that season's cohort"
    players["reason"] = np.where(known, "", absent)
    events["reason"] = np.where(events["player_id"].isin(current.index), "", absent)
    budget = (scope_events["purse"] * scope_events["weight"]).sum(min_count=len(scope_events))
    selected = None
    diagnostics = None
    choices = None
    if method in SEASONAL:
        if method == INCUMBENT:
            fit_options = {"complete": complete, "archived": archived}
            selected = season_estimator or _select(data, season, **fit_options)
            share = (
                _season_shares(data, season, selected, **fit_options)
                if selected
                else pd.Series(np.nan, index=current.index)
            )
            players.loc[known & players["player_id"].map(share).isna(), "reason"] = (
                "insufficient complete seasons to fit the season model"
            )
            players["expected_points"] = players["player_id"].map(share) * budget / 1e4
        elif method in SHARE_METHODS:
            points, diagnostics = _share_points(
                data, features, inputs, season, cutoff, players, budget, method=method, seed=seed
            )
            players["expected_points"] = points
        else:
            column = EARNINGS[method]
            share = current[column].mask(current["last_status"].eq("deceased"), 0.0)
            gap = players["player_id"].map(share).isna() & known
            players.loc[gap, "reason"] = f"no {column}"
            players["expected_points"] = players["player_id"].map(share) * budget / 1e4
        players["expected_starts"] = np.nan
        events[EVENT_VALUES] = np.nan
        unavailable = dict.fromkeys(
            (f"events.{c}" for c in EVENT_VALUES),
            f"{method} is a season model: it forecasts no event values",
        )
        unavailable["players.expected_starts"] = f"{method} forecasts no starts"
    else:
        pool = current.loc[current.index.intersection(players["player_id"])].reset_index()
        decision = (
            features.decision_at if features.decision_at is not None else pd.Timestamp(cutoff)
        )
        rates = _event_model(
            data,
            inputs,
            season,
            pool,
            scope_events,
            cutoff=decision.tz_localize(None) if complete else None,
            explicit=features.decision_at is not None,
        )
        events = events.merge(rates, on=["player_id", "event_id"], how="left", validate="1:1")
        if method == WEEKLY:
            from fantasygolf.weekly_choice import NO_START

            choices = _weekly_choices(data, inputs, season, decision, events, access)
            key = ["player_id", "event_id"]
            starts = choices.loc[choices["event_id"].ne(NO_START)].set_index(key)
            pairs = pd.MultiIndex.from_frame(events[key])
            events["p_start"] = starts["probability"].reindex(pairs).to_numpy()
        elif method == CAPPED:
            capped = cap_week(events.loc[events["p_start"].notna()])
            events["p_start"] = capped.reindex(events.index)
        events["points_if_started"] = (
            events["conditional_share"] * events["purse"] * events["weight"]
        )
        events["expected_points"] = event_points(
            events["p_start"], events["conditional_share"], events["purse"], events["weight"]
        )
        totals = events.groupby("player_id")
        needed = len(scope_events) if access is not None else 1
        players["expected_points"] = players["player_id"].map(
            totals["expected_points"].sum(min_count=needed)
        )
        players["expected_starts"] = players["player_id"].map(totals["p_start"].sum(min_count=1))
        if complete:
            reason = "insufficient complete event history to fit the event model"
            players.loc[known & players["expected_points"].isna(), "reason"] = reason
            events.loc[events["reason"].eq("") & events["expected_points"].isna(), "reason"] = (
                reason
            )
        unavailable = {}
    if scope_events["purse"].isna().any():
        events.loc[events["purse"].isna(), "reason"] = "purse unavailable"
        players.loc[known, "reason"] = "incomplete scope points"
    unavailable["draws"] = (
        "no benchmark draws joint outcomes: its event probabilities are marginal, "
        "and the capped benchmark only caps them per week"
    )
    if method in SHARE_METHODS:
        unavailable["draws"] = f"{method} forecasts only season expectations"
    return ForecastBundle(
        method=method,
        season=season,
        selected=selected,
        players=players[["player_id", *PLAYER_VALUES, "reason"]],
        events=events[["player_id", "event_id", "purse", "weight", *EVENT_VALUES, "reason"]],
        unavailable=unavailable,
        diagnostics=diagnostics,
        weekly_choices=choices,
    )


def _share_points(data, features, inputs, season, cutoff, players, budget, *, method, seed):
    from fantasygolf.pooled_share import fit_shares

    components = (POOLED, BOOSTED) if method == BLEND else (method,)
    shares, diagnostics = fit_shares(
        data,
        features,
        inputs,
        season,
        cutoff,
        players["player_id"],
        components=components,
        seed=seed,
    )
    fits = diagnostics.pop("components")
    priced = pd.DataFrame(
        {name: players["player_id"].map(share) * budget / 1e4 for name, share in shares.items()}
    )
    if method != BLEND:
        gap = players["reason"].eq("") & players["player_id"].map(shares[method]).isna()
        players.loc[gap, "reason"] = fits[method]["unavailable"] or "no preseason evidence"
        return priced[method], {**diagnostics, **fits[method]}

    priced = priced.where(np.isfinite(priced))
    known = players["reason"].eq("")
    for name in components:
        gap = known & priced[name].isna()
        reason = fits[name]["unavailable"] or "no supported preseason expectation"
        players.loc[gap, "reason"] += f"{name} has {reason}. "
    players["reason"] = players["reason"].str.rstrip()
    diagnostics.update(components=fits, weights=dict.fromkeys(components, 0.5))
    return priced.mean(axis=1, skipna=False), diagnostics


# --- incumbent-v1 -------------------------------------------------------------------------------


def _columns(submodel: str) -> list[str]:
    if submodel == "shared_core":
        return list(CORE)
    columns = [*CORE, *FEEDER]
    return [*columns, *(f"limited_{c}" for c in VARY)] if submodel == "interactions" else columns


def _preprocessing(complete: bool) -> tuple:
    scaler = (StandardScaler(),)
    if complete:
        return (
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            *scaler,
        )
    return scaler


def _fit_season(train, test, submodel: str, *, complete=False, archived=False) -> pd.Series:
    """Share forecasts (bps) of one season model for `test`, fitted on `train` as the reference
    `pathways.compare` fits it; `separate` fits established and limited players apart."""
    out = pd.Series(np.nan, index=test.index)
    columns = _columns(submodel)
    for subset in (1, 0) if submodel == "separate" else (None,):
        tr = train if subset is None else train.loc[train["established"].eq(subset)]
        te = test if subset is None else test.loc[test["established"].eq(subset)]
        if te.empty or (complete and tr.empty):
            continue
        model = make_pipeline(
            *_preprocessing(complete and not archived),
            TweedieRegressor(power=1, alpha=0.35, max_iter=400),
        )
        model.fit(tr[columns], tr["share_bps"])
        out.loc[te.index] = model.predict(te[columns])
    return out.mask(test["last_status"].eq("deceased"), 0.0)


def _select(data: pd.DataFrame, season: int, *, complete=False, archived=False) -> str | None:
    """The season model with the lowest mean MAE (bps) over the folds 2018 to `season - 2` and
    the selection cohorts, each fold fitted on every earlier season with known labels."""
    known = data.loc[data["share_bps"].notna()]
    errors = {submodel: [] for submodel in SUBMODELS}
    for fold in range(FIRST_FOLD, season - 1):
        train = known.loc[known["year"].lt(fold)]
        test = known.loc[known["year"].eq(fold) & known["cohort"].isin(SELECTION_COHORTS)]
        if train.empty or test.empty:
            continue
        for submodel in SUBMODELS:
            predicted = _fit_season(train, test, submodel, complete=complete, archived=archived)
            for _, rows in test.groupby("cohort"):
                error = (predicted.loc[rows.index] - rows["share_bps"]).abs().mean()
                errors[submodel].append(
                    float(error) if predicted.loc[rows.index].notna().all() else np.inf
                )
    if not errors[SUBMODELS[0]]:
        if complete:
            return None
        raise ValueError(
            f"{INCUMBENT} selects its season model over the folds {FIRST_FOLD} to {season - 2}: "
            f"no fold before season {season} has labels and training rows"
        )
    means = {submodel: np.mean(scores) for submodel, scores in errors.items()}
    return min(SUBMODELS, key=means.__getitem__)


def _season_shares(
    data, season: int, submodel: str, *, complete=False, archived=False
) -> pd.Series:
    """`submodel`'s share forecasts (bps) of `season`'s rows, by `player_id`."""
    train = data.loc[data["year"].lt(season) & data["share_bps"].notna()]
    test = data.loc[data["year"].eq(season)]
    shares = _fit_season(train, test, submodel, complete=complete, archived=archived)
    return pd.Series(shares.to_numpy(), index=test["player_id"])


# --- event-base-v1 ------------------------------------------------------------------------------


def _kinds(series: pd.Series, weight: pd.Series, fedex: pd.Series, name: pd.Series) -> np.ndarray:
    """The reference event class: a major by series, a signature event (THE PLAYERS included) by
    its KFGL weight, an additional event by its 300 points or its name, else regular."""
    additional = fedex.fillna("").astype(str).eq("300 pts") | name.fillna("").astype(
        str
    ).str.contains("Additional Event", regex=False)
    return np.select(
        [series.isin(MAJORS), weight.eq(SIGNATURE_WEIGHT), additional],
        ["major", "signature_or_players", "additional"],
        default="regular",
    )


def _describe(events: pd.DataFrame, schedules: pd.DataFrame, *, prior_season=None) -> pd.DataFrame:
    """Add `series` and `kind`, honoring any class declared in the supplied events."""
    series = events["event_id"].map(_series)
    listed = schedules.drop_duplicates("event_id").set_index("event_id")
    keys = events["event_id"]
    if prior_season is not None:
        listed = listed.loc[listed["year"].lt(prior_season)].sort_values("year", kind="stable")
        listed = listed.groupby(listed.index.map(_series)).tail(1)
        listed.index = listed.index.map(_series)
        keys = series
    kind = _kinds(
        series,
        events["weight"],
        keys.map(listed["fedex_points"]),
        keys.map(listed["name"]),
    )
    if "event_class" in events:
        declared = events["event_class"]
        kind = declared.where(declared.notna(), kind)
    return events.assign(series=series, kind=kind)


def _series(event_id):
    return HISTORICAL_SERIES.get(event_id, str(event_id)[-3:])


def _weekly_choices(data, inputs, season, decision, events, access):
    # Imported here because weekly_choice uses the benchmark's cap_week for diagnostics.
    from fantasygolf.weekly_choice import fit_choice, predict_choices

    def week(dates):
        return dates.dt.to_period("W-SUN").dt.start_time

    def choice_class(kind):
        return kind.replace({"signature_or_players": "signature", "additional": "regular"})

    schedules = inputs.features["schedules"]
    cutoff = decision.tz_localize(None).normalize()
    audit = _historical_coverage(inputs, cutoff)
    prior = audit.loc[audit["year"].lt(season) & audit["start_date"].notna()]
    prior = prior.assign(week=week(pd.to_datetime(prior["start_date"])))
    complete = prior["eligible"] & prior["field_complete"] & prior["end_date"].lt(cutoff)
    held = _describe(prior.loc[complete.groupby(prior["week"]).transform("all")], schedules)
    members = data.loc[data["year"].lt(season), ["year", "player_id"]]
    history = members.merge(held[["year", "week", "event_id", "kind"]], on="year")
    fields = inputs.labels["fields"]
    starts = pd.MultiIndex.from_frame(fields[["player_id", "event_id"]])
    history["started"] = pd.MultiIndex.from_frame(history[["player_id", "event_id"]]).isin(starts)
    single = history.groupby(["player_id", "week"])["started"].transform("sum").le(1)
    history["event_class"] = choice_class(history["kind"])
    model = fit_choice(history.loc[single], fit_before=cutoff.date().isoformat())

    prior_season = None if inputs.input_profile == ARCHIVED else season
    target = _describe(events, schedules, prior_season=prior_season)
    candidates = target.assign(
        week=week(target["start_date"]).dt.strftime("%Y-%m-%d"),
        event_class=choice_class(target["kind"]),
    )
    if access is None:
        access = pd.DataFrame(columns=["player_id", "event_id", "status"])
    return predict_choices(model, candidates, access)


def _history(inputs: InputBundle, season: int, cutoff=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The counted events of the seasons before `season` whose entrants are all identified
    (`year`, `event_id`, `purse`, `weight`, `series`, `kind`), and their entries (`event_id`,
    `player_id`, `pos`, `money` in KFGL dollars: a missed cut earns 0, a `DNS` is no entry)."""
    schedules = inputs.features["schedules"]
    schedules = schedules.loc[schedules["year"].lt(season)]
    payouts = inputs.labels["payouts"]
    payouts = payouts.loc[payouts["year"].lt(season)]
    if cutoff is None:
        counted = _counted_events(schedules, payouts, inputs.verified_archive_editions)
        counted = counted.assign(purse=counted["weighted_purse"] / counted["weight"])
    else:
        coverage = _historical_coverage(inputs, cutoff)
        counted = coverage.loc[
            coverage["year"].lt(season) & coverage["eligible"] & coverage["field_complete"]
        ]
        payouts = payouts.assign(
            pos=payouts["pos"].str.strip().str.upper(),
            money=pd.to_numeric(payouts["money"], errors="coerce"),
        )
    entries = payouts.loc[payouts["event_id"].isin(counted["event_id"]) & payouts["pos"].ne("DNS")]
    unidentified = entries.loc[entries["player_id"].isna(), "event_id"]
    entries = entries.loc[~entries["event_id"].isin(unidentified)]
    missed = entries["pos"].astype(str).str.strip().str.upper().isin(MISSED_CUT)
    entries = entries.assign(money=entries["money"].mask(missed, 0.0))
    events = counted.loc[counted["event_id"].isin(entries["event_id"])]
    events = _describe(events[["year", "event_id", "purse", "weight"]], schedules)
    return events, entries[["event_id", "player_id", "pos", "money"]]


def _event_rows(
    pool: pd.DataFrame, events: pd.DataFrame, history: pd.DataFrame, entries: pd.DataFrame, year
) -> pd.DataFrame:
    """The reference `event_frames` rows of season `year`: every `pool` member at every event,
    with the event features read from the entries of the three seasons before."""
    past = history.loc[history["year"].between(year - HISTORY, year - 1)]
    previous = entries.merge(past[["year", "event_id", "series", "kind"]], on="event_id")
    sizes = previous.groupby(["year", "series", "kind"]).size().rename("size").reset_index()
    # The reference keeps the first row after an ascending sort: the earliest edition.
    first = sizes.sort_values("year", kind="stable").drop_duplicates("series").set_index("series")
    typical = sizes.groupby("kind")["size"].median()
    same = events["series"].map(first["kind"]).eq(events["kind"])
    fallback = events["kind"].map(typical).fillna(TYPICAL_FIELD)
    e = events.assign(
        previous_field_size=events["series"].map(first["size"]).where(same, fallback),
        event_history_available=events["series"].isin(past["series"]),
        major=events["kind"].eq("major"),
        signature=events["kind"].eq("signature_or_players"),
        additional=events["kind"].eq("additional"),
        attempts=events["kind"].map(past.groupby("kind").size()).fillna(0),
    )
    p = pool[["player_id", "cohort", "last_status", *CORE, *FEEDER]].merge(e, how="cross")
    starts = previous.groupby(["kind", "player_id"]).size().rename("class_starts").reset_index()
    p = p.merge(starts, on=["kind", "player_id"], how="left")
    p["previous_class_rate"] = p["class_starts"].fillna(0) / p["attempts"].clip(lower=1)
    pair = pd.MultiIndex.from_frame(p[["series", "player_id"]])
    p["previous_event"] = pair.isin(pd.MultiIndex.from_frame(previous[["series", "player_id"]]))
    # Recent major winners and last season's top five in this same major proxy known access.
    winners = previous.loc[previous["kind"].eq("major") & previous["pos"].isin(WINS), "player_id"]
    last = previous.loc[previous["year"].eq(year - 1)]
    place = last["pos"].astype(str).str.extract(r"^T?(\d+)$")[0].astype(float)
    top = pd.MultiIndex.from_frame(last.loc[place.le(TOP_FINISH), ["series", "player_id"]])
    proxy = p["player_id"].isin(winners) | pair.isin(top)
    p["access_evidence"] = p["major"] & proxy
    p["history_access_proxy"] = p["access_evidence"]
    p["restricted_major"] = p["restricted"] * p["major"]
    regular = ~(p["signature"] | p["major"])
    p["graduate_regular"] = (p["known_graduate"] + p["q_card"]).clip(upper=1) * regular
    p["experienced_signature"] = p["sg_observed"] * p["signature"]
    return p


def _event_model(
    data: pd.DataFrame,
    inputs: InputBundle,
    season: int,
    pool: pd.DataFrame,
    events: pd.DataFrame,
    *,
    cutoff: pd.Timestamp | None = None,
    explicit: bool = False,
) -> pd.DataFrame:
    """event-base-v1 for `pool` at `events` (`player_id`, `event_id`, `p_start`,
    `conditional_share`), fitted on the counted events of every earlier season."""
    empty = pd.DataFrame(columns=["player_id", "event_id", "p_start", "conditional_share"])
    empty = empty.astype({"p_start": float, "conditional_share": float})
    if pool.empty or events.empty:
        return empty
    history, entries = _history(inputs, season, cutoff)
    archived = inputs.input_profile == ARCHIVED
    frames = []
    for year, members in data.loc[data["year"].lt(season)].groupby("year"):
        held = history.loc[history["year"].eq(year)]
        if held.empty:
            continue
        if cutoff is not None and not archived:
            past = history.loc[history["year"].between(year - HISTORY, year - 1), "event_id"]
            starters = entries.loc[entries["event_id"].isin(past), "player_id"]
            # The earnings cohort can include players known only from incomplete fields.
            # Skill seasons contribute evidence_rounds even when their round counts are absent.
            members = members.loc[
                members["player_id"].isin(starters)
                | members["evidence_rounds"].notna()
                | members["known_graduate"].eq(1)
            ]
            if members.empty:
                continue
        rows = _event_rows(members, held, history, entries, year)
        merged = rows.merge(
            entries[["event_id", "player_id", "money"]],
            on=["event_id", "player_id"],
            how="left",
            indicator="entry",
        )
        frames.append(merged)
    if not frames:
        if cutoff is not None:
            return empty
        raise ValueError(f"{EVENT_BASE} has no counted event before season {season} to fit on")
    train = pd.concat(frames, ignore_index=True)
    train["started"] = train["entry"].eq("both")
    if cutoff is not None and train["started"].nunique() < 2:
        return empty
    train["purse_share_bps"] = train["money"] * 1e4 / train["purse"]
    # Portable explicit targets hold out the target edition's class. The archived diagnostic
    # calendar supplies the edition's observed class, including its additional-event status.
    prior_season = season if explicit and not archived else None
    scoped = _describe(events, inputs.features["schedules"], prior_season=prior_season)
    test = _event_rows(pool, scoped, history, entries, season)
    impute = cutoff is not None and not archived
    start = make_pipeline(*_preprocessing(impute), LogisticRegression(max_iter=250, C=0.5))
    start.fit(train[START_COLUMNS].astype(float), train["started"].astype(int))
    entered = train.loc[train["started"]]
    payout = make_pipeline(
        *_preprocessing(impute), TweedieRegressor(power=1, alpha=0.5, max_iter=400)
    )
    payout.fit(entered[PAYOUT_COLUMNS].astype(float), entered["purse_share_bps"])
    p_start = start.predict_proba(test[START_COLUMNS].astype(float))[:, 1]
    return test[["player_id", "event_id"]].assign(
        p_start=np.where(test["last_status"].eq("deceased"), 0.0, p_start),
        conditional_share=payout.predict(test[PAYOUT_COLUMNS].astype(float)) / 1e4,
    )

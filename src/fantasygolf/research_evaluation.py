"""Paired, season-blocked scoring of frozen forecasts on matched comparison sets.

`evaluate` scores registered forecasts against realized outcomes: the event probabilities a
method supports (Brier score, log loss and a reliability table), its season points on the common
candidate set (MAE, RMSE and interval coverage) and its pick in every entry-form group (realized
points and regret), with
means and standard errors over season blocks. It reads only its arguments. docs/design.md
(Backtest evaluation) documents the inputs, the protocol and the report.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd

TIES = ("inclusive_position", "fractional_slot")
KINDS = ("learned", "uniform_rank")
TOP_K = {"p_win": 1, "p_top5": 5, "p_top10": 10}
TARGETS = ("p_entry", "p_cut", *TOP_K)
LABELS = ["timing", "evidence"]
METHOD = ["method", "kind", *LABELS]
SCOPE = ["method", *LABELS, "season"]
OPTIONAL = ("event_id", "expected_points", "points_lo", "points_hi", *TARGETS, "top_k_ties")
BINS = 10  # reliability: forecasts binned by tenths, 1.0 in the top bin


@dataclass(frozen=True)
class EvaluationReport:
    """The tables of one evaluation; docs/design.md (Backtest evaluation) has their columns."""

    protocol: dict
    scores: pd.DataFrame
    probabilities: pd.DataFrame
    reliability: pd.DataFrame
    decisions: pd.DataFrame
    common_set: pd.DataFrame
    summary: pd.DataFrame
    pairs: pd.DataFrame
    cohort_scores: pd.DataFrame | None = None


def evaluate(
    forecasts: pd.DataFrame,
    outcomes: pd.DataFrame,
    groups: pd.DataFrame,
    *,
    protocol: dict,
    cohorts: pd.DataFrame | None = None,
) -> EvaluationReport:
    """Score `forecasts` against `outcomes` and their picks among `groups` under `protocol`.
    ValueError on an unknown tie rule, kind or probability, a forecast targeting another tie
    rule, or methods of one timing, evidence and season under different comparison keys."""
    return _evaluate(forecasts, outcomes, groups, protocol, cohorts, _probabilities)


def evaluate_registered_fold(
    forecasts: pd.DataFrame,
    outcomes: pd.DataFrame,
    groups: pd.DataFrame,
    *,
    protocol: dict,
    players: set[str] | None = None,
) -> EvaluationReport:
    """Match event targets across supporting methods before restricting rows to `players`."""
    matched_probabilities = partial(_event_probabilities, paired=True, players=players)
    return _evaluate(forecasts, outcomes, groups, protocol, None, matched_probabilities)


def _evaluate(
    forecasts: pd.DataFrame,
    outcomes: pd.DataFrame,
    groups: pd.DataFrame,
    protocol: dict,
    cohorts: pd.DataFrame | None,
    _probabilities: Callable[[pd.DataFrame, pd.DataFrame, str], pd.DataFrame],
) -> EvaluationReport:
    rule = protocol.get("top_k_ties")
    if rule not in TIES:
        raise ValueError(f"protocol top_k_ties must be one of {TIES}, got {rule!r}")
    f = forecasts.copy()
    for column in OPTIONAL:
        if column not in f:
            f[column] = np.nan
    f["kind"] = f["kind"].fillna("learned") if "kind" in f else "learned"
    if unknown := set(f["kind"]) - set(KINDS):
        raise ValueError(f"kind must be one of {KINDS}, got {sorted(unknown)}")
    if declared := set(f["top_k_ties"].dropna()) - {rule}:
        raise ValueError(f"forecasts target top_k_ties {sorted(declared)}, the protocol {rule}")
    if "comparison_key" not in f or f["comparison_key"].isna().any():
        raise ValueError("every forecast row needs its run's comparison_key")
    keys = f.groupby([*LABELS, "season"])["comparison_key"].nunique()
    if (keys > 1).any():
        raise ValueError(f"methods differ in comparison_key in {list(keys.index[keys > 1])}")

    known = set(outcomes["season"])
    realized = outcomes.groupby(["season", "player_id"], as_index=False)["points"].sum()
    season_rows = f.loc[f["event_id"].isna() & f["season"].isin(known)]
    seasons = season_rows.loc[np.isfinite(season_rows["expected_points"].astype(float))]
    seasons = seasons[[*METHOD, "season", "player_id", "expected_points", "points_lo", "points_hi"]]
    seasons = seasons.merge(realized.rename(columns={"points": "realized"}), how="left")
    seasons = seasons.astype({"realized": float}).fillna({"realized": 0.0})
    probabilities = _probabilities(f.loc[f["event_id"].notna()], outcomes, rule)
    common_set, decisions = _decisions(seasons, groups, season_rows[SCOPE].drop_duplicates())
    included = common_set.loc[common_set["included"], [*LABELS, "season", "player_id"]]
    paired = seasons.merge(included.drop_duplicates())  # payout errors on the common set only
    totals = decisions.groupby(SCOPE, as_index=False)[["points", "regret"]].sum()
    return EvaluationReport(
        protocol=dict(protocol),
        scores=_scores(f[METHOD].drop_duplicates(), probabilities, paired),
        probabilities=probabilities,
        reliability=_reliability(probabilities),
        decisions=decisions,
        common_set=common_set,
        summary=_summary(totals),
        pairs=_pairs(totals),
        cohort_scores=_cohort_scores(paired, cohorts, season_rows) if cohorts is not None else None,
    )


def _cohort_scores(
    paired: pd.DataFrame, cohorts: pd.DataFrame, season_rows: pd.DataFrame
) -> pd.DataFrame:
    """Season-point errors for declared cohorts, including those with no paired candidates."""
    block = [*LABELS, "season"]
    candidate = [*block, "player_id"]
    keys = [*METHOD, "cohort"]
    methods = season_rows[[*METHOD, "season"]].drop_duplicates()
    declared = methods.merge(cohorts[[*block, "cohort"]].drop_duplicates(), on=block)
    members = paired.merge(cohorts.dropna(subset=["player_id"]).drop_duplicates(), on=candidate)
    members["error"] = members["expected_points"] - members["realized"]
    by_cohort = dict(list(members.groupby(keys)["error"]))
    rows = []
    order = declared[keys].drop_duplicates().sort_values(keys)
    for *key, cohort in order.itertuples(index=False, name=None):
        error = by_cohort.get((*key, cohort), pd.Series(dtype=float))
        rows.append(dict(cohort=cohort, **_metric(key, "points", "mae", error.abs())))
        rows.append(dict(cohort=cohort, **_metric(key, "points", "rmse", error**2, np.sqrt)))
        if cohort == "extreme input":
            excess = error.clip(lower=0)
            rows.append(dict(cohort=cohort, **_metric(key, "points", "overprediction", excess)))
    columns = [*METHOD, "cohort", "target", "metric", "value", "n", "status"]
    return pd.DataFrame(rows, columns=columns)


def _probabilities(events: pd.DataFrame, outcomes: pd.DataFrame, rule: str) -> pd.DataFrame:
    return _event_probabilities(events, outcomes, rule)


def _event_probabilities(
    events: pd.DataFrame,
    outcomes: pd.DataFrame,
    rule: str,
    *,
    paired: bool = False,
    players: set[str] | None = None,
) -> pd.DataFrame:
    """Every supported probability of an event with outcomes, with its realized label."""
    events = events[[*METHOD, "season", "event_id", "player_id", *TARGETS]]
    uniform = events["kind"].eq("uniform_rank")
    if uniform.any():  # conditional on the declared field: no entry or cut model
        field = events.loc[uniform].drop_duplicates([*SCOPE, "event_id", "player_id"])
        n = field.groupby([*SCOPE, "event_id"])["player_id"].transform("nunique")
        top = {target: np.minimum(k, n) / n for target, k in TOP_K.items()}
        field = field.assign(p_entry=np.nan, p_cut=np.nan, **top)
        events = pd.concat([events.loc[~uniform], field], ignore_index=True)
    o = outcomes[["season", "event_id", "player_id", "entered", "made_cut", "finish"]]
    o = o.assign(tied=o.groupby(["season", "event_id", "finish"])["player_id"].transform("size"))
    rows = events.merge(o[["season", "event_id"]].drop_duplicates(), on=["season", "event_id"])
    rows = rows.merge(o, on=["season", "event_id", "player_id"], how="left")
    finish, tied = rows["finish"].astype(float), rows["tied"].astype(float)
    labels = {"p_entry": rows["entered"].eq(True), "p_cut": rows["made_cut"].eq(True)}
    for target, k in TOP_K.items():
        if rule == "inclusive_position":
            labels[target] = finish.le(k)
        else:  # the tied players share the slots of the top k they occupy
            labels[target] = ((k - finish + 1).clip(lower=0).clip(upper=tied) / tied).fillna(0.0)
    head = [*METHOD, "season", "event_id", "player_id"]
    frames = []
    for t in TARGETS:
        given = rows[t].notna()  # a missing value is unsupported, never a zero
        if paired:
            if not events[t].dropna().astype(float).between(0, 1).all():
                raise ValueError("probabilities must lie in [0, 1]")
            n = events.loc[events[t].notna(), "method"].nunique()
            hit = rows.loc[given]
            counts = hit.groupby([*LABELS, "season", "event_id", "player_id"])["method"]
            given = counts.transform("nunique").eq(n).reindex(rows.index, fill_value=False)
        forecast, label = rows.loc[given, t].astype(float), labels[t][given].astype(float)
        frames.append(rows.loc[given, head].assign(target=t, forecast=forecast, label=label))
    probabilities = pd.concat(frames, ignore_index=True)
    if not probabilities["forecast"].between(0, 1).all():
        raise ValueError("probabilities must lie in [0, 1]")
    if players is not None:
        probabilities = probabilities.loc[probabilities["player_id"].isin(players)]
    return probabilities


def _reliability(probabilities: pd.DataFrame) -> pd.DataFrame:
    """Per method and target, the forecasts binned by tenths: rows, mean forecast, mean label."""
    low = np.minimum(np.floor(probabilities["forecast"] * BINS), BINS - 1) / BINS
    return (
        probabilities.assign(bin_low=low)
        .groupby([*METHOD, "target", "bin_low"], as_index=False)
        .agg(n=("label", "size"), forecast_mean=("forecast", "mean"), label_mean=("label", "mean"))
    )


def _scores(methods: pd.DataFrame, probabilities: pd.DataFrame, seasons: pd.DataFrame):
    """One row per method, target and metric; a method without values is `unsupported`."""
    by_method = {
        "probabilities": dict(list(probabilities.groupby(METHOD))),
        "seasons": dict(list(seasons.groupby(METHOD))),
    }
    rows = []
    for key in methods.itertuples(index=False, name=None):
        mine = by_method["probabilities"].get(key, probabilities.iloc[:0])
        for target in TARGETS:
            hit = mine.loc[mine["target"].eq(target)]
            p, y = hit["forecast"], hit["label"]
            with np.errstate(divide="ignore", invalid="ignore"):
                loss = -(
                    np.where(y > 0, y * np.log(p), 0.0)
                    + np.where(y < 1, (1 - y) * np.log(1 - p), 0)
                )
            rows += [
                _metric(key, target, "brier", (p - y) ** 2),
                _metric(key, target, "log_loss", loss),
            ]
        season = by_method["seasons"].get(key, seasons.iloc[:0])
        error = season["expected_points"] - season["realized"]
        interval = season.dropna(subset=["points_lo", "points_hi"])
        covered = interval["points_lo"].le(interval["realized"]) & interval["realized"].le(
            interval["points_hi"]
        )
        rows += [
            _metric(key, "points", "mae", error.abs()),
            _metric(key, "points", "rmse", error**2, np.sqrt),
            _metric(key, "points", "coverage", covered),
        ]
    columns = [*METHOD, "target", "metric", "value", "n", "status"]
    return pd.DataFrame(rows, columns=columns)


def _metric(key: tuple, target: str, metric: str, values, finish=float) -> dict:
    values = np.asarray(values, dtype=float)
    n = len(values)
    return {
        **dict(zip(METHOD, key, strict=True)),
        "target": target,
        "metric": metric,
        "value": float(finish(values.mean())) if n else np.nan,
        "n": n,
        "status": "scored" if n else "unsupported",
    }


def _decisions(seasons: pd.DataFrame, groups: pd.DataFrame, scopes: pd.DataFrame):
    """The common candidate set of every timing, evidence and season, and every method's pick
    among each group's kept candidates."""
    form = groups.dropna(subset=["player_id"])[["season", "evidence", "group", "player_id"]]
    candidates = scopes.merge(form.drop_duplicates(), on=["season", "evidence"]).merge(
        seasons[[*SCOPE, "player_id", "expected_points", "realized"]], how="left"
    )
    where = [*LABELS, "season", "group", "player_id"]
    lacking = candidates.loc[candidates["expected_points"].isna(), [*where, "method"]]
    lacking = lacking.groupby(where, as_index=False).agg(lacking=("method", _names))
    common = candidates[where].drop_duplicates().merge(lacking, how="left")
    common = common.assign(
        included=common["lacking"].isna(),
        reason=("no forecast from " + common["lacking"]).fillna(""),
    ).drop(columns="lacking")
    kept = candidates.merge(common.loc[common["included"], where])
    kept = kept.sort_values(
        [*SCOPE, "group", "expected_points", "player_id"], ascending=[True] * 5 + [False, True]
    )
    by = kept.groupby([*SCOPE, "group"])
    decisions = by.head(1).assign(
        best=by["realized"].transform("max"), candidates=by["player_id"].transform("size")
    )
    decisions = decisions.rename(columns={"realized": "points"})
    decisions = decisions.assign(regret=decisions["best"] - decisions["points"])
    columns = [*SCOPE, "group", "player_id", "points", "best", "regret", "candidates"]
    return common.reset_index(drop=True), decisions[columns].reset_index(drop=True)


def _names(methods: pd.Series) -> str:
    return ", ".join(sorted(methods))


def _se(values: pd.Series) -> float:
    """The season-block standard error: sample standard deviation / sqrt(seasons)."""
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan


def _summary(totals: pd.DataFrame) -> pd.DataFrame:
    return totals.groupby(["method", *LABELS], as_index=False).agg(
        seasons=("season", "size"),
        points_mean=("points", "mean"),
        points_se=("points", _se),
        regret_mean=("regret", "mean"),
        regret_se=("regret", _se),
    )


def _pairs(totals: pd.DataFrame) -> pd.DataFrame:
    """Per ordered pair of methods, the season-total differences over their common seasons."""
    pairs = totals.merge(totals, on=[*LABELS, "season"], suffixes=("", "_versus"))
    pairs = pairs.loc[pairs["method"].ne(pairs["method_versus"])]
    pairs = pairs.assign(
        points_diff=pairs["points"] - pairs["points_versus"],
        regret_diff=pairs["regret"] - pairs["regret_versus"],
    )
    return (
        pairs.rename(columns={"method_versus": "versus"})
        .groupby(["method", "versus", *LABELS], as_index=False)
        .agg(
            seasons=("season", "size"),
            points_diff_mean=("points_diff", "mean"),
            points_diff_se=("points_diff", _se),
            regret_diff_mean=("regret_diff", "mean"),
            regret_diff_se=("regret_diff", _se),
        )
    )

"""Official payout errors and season interval coverage for one comparison set."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd

SEASON_KEY = ["season", "player_id"]
EVENT_KEY = ["season", "event_id", "player_id"]
FORECAST_VALUES = ["expected_official_usd", "points_lo", "points_hi", "interval_level"]


@dataclass(frozen=True)
class ComparisonMetricsReport:
    payout_errors: pd.DataFrame
    interval_coverage: pd.DataFrame


def evaluate_comparison_metrics(
    forecasts: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    interval_level: float | None,
    timing: str,
    population: str,
    players: set[str] | None = None,
) -> ComparisonMetricsReport:
    """Score one comparison set and cohort. The caller withholds incomplete season forecasts."""
    if interval_level is not None and (
        not isinstance(interval_level, Real) or not 0 < interval_level < 1
    ):
        raise ValueError("interval_level must be a fraction between 0 and 1 or None")
    _validate_scope(forecasts, outcomes)

    forecasts = forecasts.reindex(columns=["method", *EVENT_KEY, *FORECAST_VALUES])
    if forecasts["method"].isna().any():
        raise ValueError("every forecast row needs a method")
    methods = sorted(forecasts["method"].unique())
    forecasts = forecasts.dropna(subset=SEASON_KEY, ignore_index=True)
    if forecasts.duplicated(["method", *EVENT_KEY]).any():
        raise ValueError("duplicate forecast key")

    has_points = "points" in outcomes
    ledger = outcomes.reindex(columns=[*EVENT_KEY, "official_usd", "points"])
    if ledger[EVENT_KEY].isna().any().any() or ledger.duplicated(EVENT_KEY).any():
        raise ValueError("missing or duplicate outcome key")
    ledger = ledger.sort_values(EVENT_KEY)

    event = forecasts.loc[forecasts["event_id"].notna()].copy()
    event["expected_official_usd"] = _finite(event["expected_official_usd"])
    event = event.dropna(subset=["expected_official_usd"])
    matched, support, empty_reason = _match(event, EVENT_KEY, players)
    dollars = _finite(ledger.set_index(EVENT_KEY)["official_usd"])
    realized = dollars.reindex(pd.MultiIndex.from_frame(matched[EVENT_KEY])).to_numpy()
    errors = (matched["expected_official_usd"] - realized).abs()
    payout = _report_rows(
        methods,
        support,
        matched,
        errors,
        {"mae": np.mean, "rmse": _rmse},
        "no_official_forecast",
        empty_reason,
    )

    season = forecasts.loc[forecasts["event_id"].isna()].copy()
    missing_reason = "unknown_interval_level"
    if interval_level is None:
        season = season.iloc[:0]
    else:
        declared = season["interval_level"]
        level_matches = declared.isna() | _finite(declared).eq(interval_level)
        season["points_lo"] = _finite(season["points_lo"])
        season["points_hi"] = _finite(season["points_hi"])
        season = season.loc[level_matches & season["points_lo"].le(season["points_hi"])]
        missing_reason = "no_usable_bounds_at_level"
    matched, support, empty_reason = _match(season, SEASON_KEY, players)
    actual = _season_actuals(ledger, matched, has_points)
    covered = actual.between(matched["points_lo"], matched["points_hi"]).where(actual.notna())
    intervals = _report_rows(
        methods,
        support,
        matched,
        covered,
        {"coverage": np.mean},
        missing_reason,
        empty_reason,
    ).drop(columns="metric")
    return ComparisonMetricsReport(
        payout_errors=payout.assign(timing=timing, population=population),
        interval_coverage=intervals.assign(
            interval_level=interval_level, timing=timing, population=population
        ),
    )


def _validate_scope(forecasts: pd.DataFrame, outcomes: pd.DataFrame) -> None:
    for label in ("season", "comparison_key", "comparison_set"):
        forecast_labels = forecasts.get(label, pd.Series(dtype=object)).dropna().unique()
        outcome_labels = outcomes.get(label, pd.Series(dtype=object)).dropna().unique()
        if len(set(forecast_labels).union(outcome_labels)) > 1:
            raise ValueError(f"comparison metrics require a single {label}")
    for label in ("timing", "evidence", "population", "validation"):
        if label in forecasts and forecasts[label].nunique() > 1:
            raise ValueError(f"comparison metrics require a single {label}")


def _finite(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    return numeric.where(np.isfinite(numeric))


def _match(
    forecasts: pd.DataFrame, keys: list[str], players: set[str] | None
) -> tuple[pd.DataFrame, pd.Series, str]:
    # At this point each method has at most one row per key. Count support before either mask.
    support = forecasts.groupby("method", observed=True).size()
    key_support = forecasts.groupby(keys, observed=True)["method"].transform("size")
    common = forecasts.loc[key_support.eq(len(support))]
    if common.empty:
        return common, support, "no_common_forecast_keys"
    if players is not None:
        common = common.loc[common["player_id"].isin(players)]
    reason = "no_eligible_common_keys" if common.empty else "no_usable_outcomes"
    return common.sort_values(["method", *keys]), support, reason


def _season_actuals(ledger: pd.DataFrame, matched: pd.DataFrame, has_points: bool) -> pd.Series:
    if ledger.empty or not has_points:
        return pd.Series(np.nan, index=matched.index, dtype=float)
    points = ledger.assign(points=_finite(ledger["points"]))
    by_player = points.groupby(SEASON_KEY, observed=True)["points"]
    totals = by_player.sum().where(by_player.count().eq(by_player.size()))
    candidates = pd.MultiIndex.from_frame(matched[SEASON_KEY])
    actual = totals.reindex(candidates, fill_value=0.0)
    return _finite(pd.Series(actual.to_numpy(), index=matched.index))


def _rmse(errors: pd.Series) -> float:
    return float(np.sqrt(np.mean(errors**2)))


def _report_rows(methods, support, matched, values, metrics, missing_reason, empty_reason):
    by_method = (
        matched.assign(value=values).dropna(subset=["value"]).groupby("method", observed=True)
    )
    scored = dict(iter(by_method["value"]))
    rows = []
    for method in methods:
        support_n = int(support.get(method, 0))
        scores = scored.get(method)
        n = len(scores) if scores is not None else 0
        for metric, summarize in metrics.items():
            rows.append(
                dict(
                    method=method,
                    metric=metric,
                    support_n=support_n,
                    n=n,
                    value=float(summarize(scores)) if n else np.nan,
                    status="scored" if n else "unsupported",
                    reason="" if n else (empty_reason if support_n else missing_reason),
                )
            )
    return pd.DataFrame(
        rows, columns=["method", "metric", "support_n", "n", "value", "status", "reason"]
    )

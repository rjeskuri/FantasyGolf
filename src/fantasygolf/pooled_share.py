"""Preseason earnings shares from pooled ridge and shallow Poisson boosting."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fantasygolf.baseline_features import COMPLETE, CORE, FEEDER, KEY
from fantasygolf.baseline_models import BOOSTED, POOLED
from fantasygolf.circuit_transfer import fit_transfer
from fantasygolf.round_skill import DAYS_PER_YEAR, fit_round_skill

RIDGE = 20.0
PATHWAY_PRIOR_ROWS = 20.0
SKILL_SCALE = 2.0  # strokes
BOOSTING = {
    "loss": "poisson",
    "learning_rate": 0.05,
    "max_iter": 100,
    "max_depth": 2,
    "max_leaf_nodes": 4,
    "min_samples_leaf": 15,
    "l2_regularization": 10.0,
    "max_bins": 64,
    "early_stopping": False,
}


def _dates(values, zone):
    def local(value):
        if pd.isna(value):
            return pd.NaT
        stamp = pd.Timestamp(value)
        return stamp.tz_localize(zone) if stamp.tzinfo is None else stamp.tz_convert(zone)

    return pd.to_datetime(values.map(local), utc=True).dt.tz_convert(zone)


def _available(rows, cutoff, zone):
    keep = pd.Series(True, index=rows.index)
    for column in ("available_at", "published_at", "known_on"):
        if column in rows:
            keep &= rows[column].isna() | _dates(rows[column], zone).le(cutoff)
    return rows.loc[keep]


def _round_estimates(rounds, fold, *, cutoff, preseason):
    rounds = _available(rounds, cutoff, cutoff.tz).copy()
    rounds["round_date"] = _dates(rounds["round_date"], cutoff.tz).dt.tz_localize(None)
    before = cutoff.normalize().tz_localize(None)
    rounds = rounds.loc[rounds["round_date"].lt(before)]
    graduates = set(fold.loc[fold["known_graduate"].eq(1), "player_id"])
    if "cohort" in rounds:
        tagged = rounds["cohort"].eq(f"graduates-{preseason.year}")
        graduates.update(rounds.loc[tagged, "player_id"].dropna())
    # When an explicit decision falls in-season, keep the class's earlier rounds eligible.
    outcomes = rounds["player_id"].isin(graduates) & rounds["round_date"].ge(
        preseason.tz_localize(None)
    )
    rounds = rounds.loc[~outcomes]
    transfer = fit_transfer(rounds, fit_before=before.isoformat())
    fit = fit_round_skill(rounds, transfer, fit_before=before.isoformat(), config={})
    skills = fit.skills.drop_duplicates("player_id", keep="last").set_index("player_id").copy()
    if not skills.empty:
        elapsed = (cutoff.tz_localize(None) - skills["date"]).dt.total_seconds() / 86400
        skills["sd"] = np.sqrt(
            skills["sd"] ** 2 + fit.hyperparameters["drift_sd"] ** 2 * elapsed / DAYS_PER_YEAR
        )
    return skills[["mean", "sd"]]


def _as_of_skill(rows, inputs, season, decision, explicit):
    """Each player-season gets the last usable estimate from its own decision-time fit."""
    dated = inputs.features.get("round_skill", pd.DataFrame())
    rounds = inputs.features.get("rounds", pd.DataFrame())
    result = pd.DataFrame(np.nan, index=rows.index, columns=["mean", "sd"])
    if dated.empty and rounds.empty:
        return result
    for year, fold in rows.groupby("year"):
        preseason = pd.Timestamp(int(year), 1, 1, tz=decision.tz)
        cutoff = decision if explicit and year == season else min(decision, preseason)
        estimates = result.iloc[:0]
        if not rounds.empty:
            estimates = _round_estimates(rounds, fold, cutoff=cutoff, preseason=preseason)
        if not dated.empty:
            supplied = dated.loc[
                dated["season"].eq(year) & dated["player_id"].isin(fold["player_id"])
            ]
            supplied = _available(supplied, cutoff, decision.tz).assign(
                evidence_cutoff=lambda d: _dates(d["evidence_cutoff"], decision.tz),
                mean=lambda d: pd.to_numeric(d["mean"], errors="coerce"),
                sd=lambda d: pd.to_numeric(d["sd"], errors="coerce"),
            )
            usable = supplied.loc[
                supplied["evidence_cutoff"].le(cutoff)
                & np.isfinite(supplied["mean"])
                & np.isfinite(supplied["sd"])
                & supplied["sd"].ge(0)
            ]
            latest = usable.sort_values("evidence_cutoff", kind="stable").drop_duplicates(
                "player_id", keep="last"
            )
            estimates = latest.set_index("player_id")[["mean", "sd"]].combine_first(estimates)
        result.loc[fold.index] = estimates.reindex(fold["player_id"]).to_numpy()
    return result


def _evaluation_cohorts(test):
    # Use fixed thresholds on observable inputs, shared across methods and seasons.
    groups = {
        "limited history": test["established"].eq(0),
        "feeder": test["recent_feeder"].eq(1),
        "extreme input": test["lag1_share_bps"].ge(500) | test["age"].lt(20) | test["age"].ge(50),
    }
    return {group: sorted(test.loc[mask, "player_id"]) for group, mask in groups.items()}


def fit_shares(data, features, inputs, season, cutoff, candidates, *, components, seed):
    """Fit the requested components on one cutoff-scoped design."""
    test = data.loc[data["year"].eq(season)]
    train = data.loc[
        data["year"].lt(season) & data["share_bps"].ge(0) & np.isfinite(data["share_bps"])
    ]
    cohorts = _evaluation_cohorts(test.loc[test["player_id"].isin(candidates)])
    fits = {name: {"unavailable": None} for name in components}
    if BOOSTED in fits:
        fits[BOOSTED]["configuration"] = {**BOOSTING, "random_state": seed % 2**32}
    diagnostics = {"evaluation_cohorts": cohorts, "components": fits}
    if features.mode != COMPLETE or train.empty:
        for name, fit in fits.items():
            fit["unavailable"] = f"no complete earlier-season earnings to fit {name}"
        return {name: pd.Series(np.nan, index=test["player_id"]) for name in fits}, diagnostics

    rows = pd.concat([train, test])
    decision = pd.Timestamp(features.decision_at or cutoff)
    decision = decision.tz_localize("UTC") if decision.tzinfo is None else decision
    target = features.target_season
    if target is None and features.decision_at is not None:
        # Older manually constructed bundles may carry a decision without a declared target.
        target = features.features["year"].max()
    explicit = features.decision_at is not None and season == target
    if not explicit:
        decision = min(decision, pd.Timestamp(cutoff, tz=decision.tz))
    skill = _as_of_skill(rows, inputs, season, decision, explicit)
    columns = [*CORE, *FEEDER]
    evidence = features.evidence.set_index(KEY)[columns].reindex(
        pd.MultiIndex.from_frame(rows[KEY])
    )
    design = rows[columns].where(evidence.fillna(False).to_numpy(dtype=bool))
    reliability = 1 / (1 + (skill["sd"] / SKILL_SCALE) ** 2)
    training_weight = reliability.loc[train.index].sum()
    skill_center = (skill["mean"] * reliability).loc[train.index].sum() / (training_weight or 1)
    design["round_skill"] = ((skill_center - skill["mean"]) * reliability).fillna(0.0)
    design["round_skill_observed"] = skill["mean"].notna().astype(float)
    supported = (
        test["prior_activity"].eq(1)
        | test["recent_feeder"].eq(1)
        | skill.loc[test.index, "mean"].notna()
    )
    shares = {}
    for name, fit in fits.items():
        fit.update(
            training_rows=len(train),
            training_seasons=sorted(train["year"].unique().tolist()),
            skill_rows=int(design.loc[train.index, "round_skill_observed"].sum()),
        )
        if name == POOLED:
            share = _pooled_fit(design, train, test, fit)
        else:
            share = _boosted_fit(design, train, test, fit)
        share = share.where(supported).mask(test["last_status"].eq("deceased"), 0.0)
        shares[name] = share.set_axis(test["player_id"])
    return shares, diagnostics


def _pooled_fit(design, train, test, diagnostics):
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    scaler = StandardScaler()
    x = scaler.fit_transform(imputer.fit_transform(design.loc[train.index]))
    fit = Ridge(alpha=RIDGE).fit(x, train["share_bps"])
    residuals = (train["share_bps"] - fit.predict(x)).groupby(train["cohort"]).agg(["size", "sum"])
    residuals["weight"] = residuals["size"] / (residuals["size"] + PATHWAY_PRIOR_ROWS)
    residuals["deviation_bps"] = residuals["sum"] / (residuals["size"] + PATHWAY_PRIOR_ROWS)
    diagnostics.update(
        shared_intercept_bps=float(fit.intercept_),
        shared_coefficients=dict(zip(imputer.get_feature_names_out(), fit.coef_, strict=True)),
        pathways=residuals.drop(columns="sum").to_dict(orient="index"),
    )
    if test.empty:
        return pd.Series(np.nan, index=test.index)
    shared = fit.predict(scaler.transform(imputer.transform(design.loc[test.index])))
    deviation = test["cohort"].map(residuals["deviation_bps"]).fillna(0)
    return (shared + deviation).clip(lower=0)


def _boosted_fit(design, train, test, diagnostics):
    if not train["share_bps"].gt(0).any():
        diagnostics["fit"] = "constant zero from all-zero training shares"
        return pd.Series(0.0, index=test.index)
    observed = design.loc[train.index].dropna(axis=1, how="all")
    diagnostics["features"] = observed.columns.tolist()
    model = HistGradientBoostingRegressor(**diagnostics["configuration"])
    model.fit(observed, train["share_bps"])
    if test.empty:
        return pd.Series(np.nan, index=test.index)
    return pd.Series(model.predict(design.loc[test.index, observed.columns]), index=test.index)

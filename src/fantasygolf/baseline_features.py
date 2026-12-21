"""Incumbent preseason features: the frozen baseline panel rebuilt from normalized inputs.

`build_features` rebuilds the reference checkout's preseason panel (`analytics.make_panel`, with
`annual_outcomes`, `schedules` and `payout_audit`) and its pathway design
(`pathways.pathway_features` and `design`) from an `InputBundle`, as of a decision date. Features,
labels and evidence masks come back as separate tables keyed by `year` and `player_id`.
docs/design.md (Baseline features) documents the formulas, coverage and compatibility modes.

This module imports nothing local beyond `fantasygolf.research_inputs`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from fantasygolf.research_inputs import (
    ARCHIVED,
    BACKFILL_SOURCE,
    RECONCILED,
    UNPOINTED,
    InputBundle,
    _additional_event_exemption,
    _schedule_conflicts,
)

INCUMBENT = "incumbent-v1"
STRICT = "strict-as-of"
COMPLETE = "complete-coverage"
MODES = (INCUMBENT, STRICT, COMPLETE)
KEY = ["year", "player_id"]

# incumbent-v1 event rules, frozen from the reference `schedules` and `payout_audit`.
MAJORS = {"014", "026", "033", "100"}
THE_PLAYERS = "011"
DESIGNATED_2023 = {"003", "007", "009", "012", "016", "023", "034", "470", "480"}
# The TOUR assigned separate edition ids to the second staging in its 2020-21 season.
HISTORICAL_SERIES = {"R2021535": "026", "R2021536": "014", "R2021534": "522"}
PLAYOFF = "027"  # the season's first event of this series ends its counted events
MAJOR_WEIGHT, SIGNATURE_WEIGHT = 0.75, 0.6
UNAUDITED_SEASON = 2026  # the reference counted this season's boards without the purse check
VERIFIED_SOURCE = "reviewed board"  # reconciled to the cent against its edition on loading
BOARD_SOURCES = {"archive", "results", VERIFIED_SOURCE, BACKFILL_SOURCE}
CANCELED = {"CANCELED", "CANCELLED"}
MISSED_CUT = {"CUT", "MC", "MISSED CUT"}

# incumbent-v1 panel and pathway constants, frozen from `make_panel` and `pathway_features`.
PRIOR_ROUNDS = 25  # rounds of field-average strokes gained every skill prior starts from
AGE_CENTER, AGE_KNEE = 32, 36
RESTRICTED = {
    "suspended",
    "resigned",
    "removed_from_eligibility_list",
    "joined_other_tour",
    "retired",
    "left_full_time_touring",
    "deceased",
}
QSCHOOL = ("kft_qschool", "pga_qschool")
# From 2025 only five cards; for 2026 the fifth went to the T5 who won the playoff.
FIFTH_CARD = (2026, "pgatour:54783")

LAGGED = ["exposure", "share_bps", "starts", "major_starts", "unweighted_money"]
COMPONENTS = ["ott", "approach", "around_green", "putting", "total"]
OUTCOMES = ["exposure", "share_bps", "starts", "major_starts", "points", "conditional_bps"]
FIELD_OUTCOMES = {"exposure", "starts", "major_starts", "conditional_bps"}
LABELS = [*OUTCOMES, "target_sg"]
LAGS = [f"lag{lag}_{name}" for lag in (1, 2) for name in LAGGED]
# The reference `design` fills these with 0; every other missing value it leaves missing.
CORE = [
    "age_centered",
    "age_after_36",
    "ranked_seasons_capped",
    "recent_rounds",
    "prior_total",
    "sg_observed",
    "lag1_exposure",
    "lag2_exposure",
    "recent_share",
    "older_share",
    "restricted",
    "known_graduate",
    "q_card",
    "established",
]
FEEDER = [
    "kft_starts_log",
    "kft_schedule_fraction",
    "kft_scoring",
    "kft_top10",
    "kft_finish",
    "previous_kft_scoring",
    "pga_qschool",
    "kft_qschool",
    "q_finish",
    "college_strength",
    "graduate_strength",
]
VARY = [
    "recent_share",
    "recent_rounds",
    "prior_total",
    "kft_scoring",
    "kft_finish",
    "kft_starts_log",
    "college_strength",
    "age_centered",
    "q_finish",
]
# No input in the bundle observes these: no college table and no PGA TOUR Q-school route.
UNSOURCED = ["college_strength", "pga_qschool", "q_card"]
FEATURES = [
    "known_graduate",
    *LAGS,
    "rolling_share_bps",
    *(f"prior_{c}" for c in COMPONENTS),
    "evidence_rounds",
    "last_sg",
    "sg_observed",
    "ranked_seasons",
    "prior_activity",
    "age",
    "age_missing",
    "age_centered",
    "age_after_36",
    "last_status",
    "restricted",
    "kft_starts",
    "kft_schedule_fraction",
    "kft_rounds",
    "kft_scoring",
    "kft_top10s",
    "kft_top10",
    "kft_finish",
    "previous_kft_scoring",
    "kft_qschool",
    "pga_qschool",
    "q_finish",
    "q_card",
    "graduate_strength",
    "college_strength",
    "recent_feeder",
    "established",
    "cohort",
    "ranked_seasons_capped",
    "recent_share",
    "older_share",
    "recent_rounds",
    "kft_starts_log",
    *(f"limited_{c}" for c in VARY),
]


@dataclass(frozen=True)
class FeatureBundle:
    """Three tables with the same rows, one per cohort member and season, keyed by `year` (the
    season forecast) and `player_id`: preseason `features`, realized `labels`, and `evidence`
    (True where a feature rests on observed inputs, a documented zero included)."""

    features: pd.DataFrame
    labels: pd.DataFrame
    evidence: pd.DataFrame
    mode: str = INCUMBENT
    decision_at: pd.Timestamp | None = None  # explicit target only
    target_season: int | None = None


def build_features(
    bundle: InputBundle,
    *,
    decision_at: str,
    mode: str = INCUMBENT,
    target_season: int | None = None,
) -> FeatureBundle:
    """Preseason rows through `target_season`, or the year after a legacy ISO decision date.

    With an explicit target, its dated evidence is read through the offset-aware `decision_at`.
    Earlier folds retain their January 1 limit. Annual features read only earlier seasons.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    archived = bundle.input_profile == ARCHIVED
    if archived:
        mode = COMPLETE
    cutoff = _decision_cutoff(decision_at, target_season)
    inputs = _Inputs.from_bundle(bundle, mode, cutoff)
    decided = cutoff.tz_localize(None)
    last = decided.year + 1 if target_season is None else target_season
    first = last if inputs.first is None else min(inputs.first, last)
    if archived:
        first = min(2014, last)
    frames = [
        _season(inputs, year, decided, decision=year == last, explicit=year == target_season)
        for year in range(first, last + 1)
    ]
    base = pd.concat([f for f in frames if len(f)] or frames[-1:], ignore_index=True)
    observed = _design(base, impute=False, archived=archived)
    features = _design(base, impute=True) if mode == INCUMBENT else observed
    evidence = pd.concat([base[KEY], observed[FEATURES].notna()], axis=1)
    return FeatureBundle(
        features=features,
        labels=base[[*KEY, *LABELS]],
        evidence=evidence,
        mode=mode,
        decision_at=cutoff if target_season is not None else None,
        target_season=target_season,
    )


def _decision_cutoff(text: str, target_season: int | None) -> pd.Timestamp:
    if not isinstance(text, str):
        raise ValueError("cutoff must be an ISO date or timestamp")
    if target_season is None:
        return pd.Timestamp(date.fromisoformat(text))
    if type(target_season) is not int or not 1 <= target_season <= 9999:
        raise ValueError("target_season must be an integer calendar year")
    cutoff = pd.to_datetime(text, format="ISO8601")
    if cutoff.tzinfo is None:
        raise ValueError("cutoff with target_season must be an ISO timestamp with a UTC offset")
    return cutoff


def _event_rules(schedules: pd.DataFrame) -> pd.DataFrame:
    s = schedules.assign(
        series=[HISTORICAL_SERIES.get(e, str(e)[-3:]) for e in schedules["event_id"]],
        fedex=schedules["fedex_points"].fillna("").astype(str),
    )
    pointed = s["fedex"].ne("") | s["series"].isin(UNPOINTED) | _additional_event_exemption(s)
    signature = (
        s["series"].eq(THE_PLAYERS)
        | (s["year"].eq(2023) & s["series"].isin(DESIGNATED_2023))
        | (s["year"].ge(2024) & s["fedex"].eq("700 pts"))
    )
    return s.assign(
        pointed=pointed,
        weight=np.select(
            [s["series"].isin(MAJORS), signature], [MAJOR_WEIGHT, SIGNATURE_WEIGHT], default=1.0
        ),
    )


def _counted_events(
    schedules: pd.DataFrame,
    payouts: pd.DataFrame,
    verified_archive_editions: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """The events incumbent-v1 counts, with `year`, `event_id`, `series`, `weight` and
    `weighted_purse`: completed, before the season's first playoff event, and reconciled."""
    s = _event_rules(schedules)
    s = s.loc[s["status"].eq("COMPLETED") & s["start_date"].dt.year.eq(s["year"]) & s["pointed"]]
    # A season without a playoff event has no cut, so none of its events count.
    playoff = s["start_date"].where(s["series"].eq(PLAYOFF)).groupby(s["year"]).transform("min")
    s = s.loc[s["start_date"] < playoff]
    paid = payouts.assign(
        unmapped=payouts["player_id"].isna() & payouts["money"].gt(0),
        unpaid=payouts["money"].isna(),
        duplicate=payouts["player_id"].notna()
        & payouts.duplicated(["event_id", "player_id"], keep=False),
        verified=payouts["source"].isin([VERIFIED_SOURCE, BACKFILL_SOURCE])
        | (payouts["source"].eq("archive") & payouts["event_id"].isin(verified_archive_editions)),
        backfill=payouts["source"].eq(BACKFILL_SOURCE),
    )
    audit = paid.groupby("event_id").agg(
        paid=("money", "sum"),
        unmapped=("unmapped", "sum"),
        unpaid=("unpaid", "sum"),
        duplicate=("duplicate", "sum"),
        verified=("verified", "all"),
        backfill=("backfill", "any"),
    )
    s = s.join(audit, on="event_id")
    reconciled = (
        s["verified"].eq(True)
        | (s["year"].eq(UNAUDITED_SEASON) & s["backfill"].eq(False))
        | (s["paid"] / s["purse"]).between(*RECONCILED)
    )
    clean = s[["unmapped", "unpaid", "duplicate"]].eq(0).all(axis=1)
    s = s.loc[reconciled & clean & s["purse"].gt(0)]
    s = s.assign(weighted_purse=s["purse"] * s["weight"])
    return s[["year", "event_id", "series", "weight", "weighted_purse"]].reset_index(drop=True)


def event_coverage(bundle: InputBundle, *, season: int, event_ids=None) -> pd.DataFrame:
    """One audit row per expected regular edition, or per explicitly requested edition."""
    schedules = bundle.features["schedules"]
    s = _event_rules(schedules.loc[schedules["year"].eq(season)])
    conflicts = set(_schedule_conflicts(schedules))
    conflicts.update(bundle.coverage.loc[bundle.coverage["kind"].eq("schedule conflict"), "source"])
    supported = s["source"].isin(
        [f"raw/analytics-schedules/{season}.json", f"raw/pgatour-public/{season}/schedule.json"]
    ) & ~s["event_id"].isin(conflicts)
    dated = s["start_date"].le(s["end_date"])
    s = s.assign(supported=supported, dated=dated).drop_duplicates("event_id").set_index("event_id")
    if event_ids is None:
        in_year = s["start_date"].dt.year.eq(season)
        playoff = s.loc[s["series"].eq(PLAYOFF) & (in_year | ~s["dated"] | ~s["supported"])]
        boundary = playoff["start_date"].min()
        first = playoff.loc[playoff["start_date"].eq(boundary)]
        if not (playoff["supported"] & playoff["dated"]).all() or not (
            first["status"].eq("COMPLETED").fillna(False).all()
        ):
            boundary = pd.NaT
        excluded = (
            ~s["pointed"]
            | (s["dated"] & ~in_year)
            | s["status"].isin(CANCELED)
            | (s["dated"] & s["start_date"].ge(boundary))
        )
        s = s.loc[~(s["supported"] & excluded) & ~s["series"].eq(PLAYOFF)]
    else:
        s = s.reindex(pd.Index(event_ids, name="event_id").drop_duplicates())
        boundary = None

    payouts, fields = (
        dict(tuple(table.loc[table["event_id"].isin(s.index)].groupby("event_id")))
        for table in (bundle.labels["payouts"], bundle.labels["fields"])
    )
    verified_archive_editions = bundle.verified_archive_editions
    coverage = bundle.coverage
    backfill_conflicts = set(
        coverage.loc[
            coverage["kind"].eq("payout_backfill") & coverage["status"].eq("conflict"), "source"
        ]
    )
    rows = []
    for e in s.itertuples():
        event = e.Index
        reason = ""
        if pd.isna(e.year):
            reason = "edition missing from schedule"
        elif not e.supported:
            reason = "unsupported or conflicting calendar"
        elif e.status in CANCELED:
            reason = "canceled"
        elif not e.dated:
            reason = "unknown event dates"
        elif pd.isna(e.status) or e.status != "COMPLETED":
            reason = "event unfinished"
        board_reason, source, paid, basis, reconciled, field_complete = _audit_board(
            payouts.get(event),
            fields.get(event),
            season,
            e.purse,
            event in verified_archive_editions,
        )
        if f"raw/payout-backfill/{event}.json" in backfill_conflicts:
            board_reason = "verified backfill conflicts with retained payout board"
        payout_complete = not (reason or board_reason)
        field_complete = payout_complete and field_complete
        eligible = payout_complete and (boundary is None or pd.notna(boundary))
        if payout_complete and not eligible:
            reason = "unknown playoff boundary"
        rows.append(
            (
                season,
                event,
                e.series,
                e.start_date,
                e.end_date,
                e.source,
                e.weight,
                e.purse,
                e.purse_source,
                source,
                paid,
                basis,
                reconciled,
                payout_complete,
                field_complete,
                eligible,
                reason or board_reason or ("" if field_complete else "incomplete entrants"),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "year",
            "event_id",
            "series",
            "start_date",
            "end_date",
            "calendar_source",
            "weight",
            "purse",
            "purse_source",
            "source",
            "paid_total",
            "reconciliation_basis",
            "reconciled",
            "payout_complete",
            "field_complete",
            "eligible",
            "reason",
        ],
    )


def _audit_board(board, field, season, purse, verified_archive):
    if board is None:
        return "missing payout board", None, np.nan, None, False, False
    sources = sorted(set(board["source"].dropna().astype(str)))
    source = ", ".join(sources) or None
    money = pd.to_numeric(board["money"], errors="coerce")
    paid = money.sum(min_count=1)
    purse = pd.to_numeric(purse, errors="coerce")
    has_purse = bool(np.isfinite(purse) and purse > 0)
    basis = "purse" if has_purse else None
    if board["source"].notna().all():
        if source == VERIFIED_SOURCE:
            basis = "reviewed total"
        elif source == BACKFILL_SOURCE:
            basis = "backfill audit"
        elif source in {"archive", "results"} and verified_archive:
            basis = "verified total"
    reconciled = basis in {"reviewed total", "backfill audit", "verified total"} or (
        has_purse and pd.notna(paid) and RECONCILED[0] <= paid / purse <= RECONCILED[1]
    )
    known = board["player_id"].fillna("").astype(str).str.strip().ne("")
    pos = board["pos"].fillna("").astype(str).str.strip().str.upper()
    if (
        source not in BOARD_SOURCES
        or board["source"].isna().any()
        or not board["year"].eq(season).fillna(False).all()
    ):
        reason = "unsupported or conflicting payout board"
    elif board.duplicated().any() or board.loc[known, "player_id"].duplicated().any():
        reason = "duplicate or conflicting player payouts"
    elif (
        not (np.isfinite(money) & money.ge(0)).all() or (money.gt(0) & pos.isin(["", "DNS"])).any()
    ):
        reason = "missing or invalid payout"
    elif (money.gt(0) & ~known).any():
        reason = "unresolved paid identity"
    elif not has_purse:
        reason = "missing or invalid purse"
    else:
        reason = "" if reconciled else "payout total does not reconcile"
    starters = pos.ne("DNS")
    columns = ["player_id", "pos"]
    complete = bool(
        field is not None
        and starters.any()
        and (known & pos.ne(""))[starters].all()
        and len(field) == starters.sum()
        and set(field[columns].itertuples(index=False, name=None))
        == set(board.loc[starters, columns].itertuples(index=False, name=None))
    )
    return reason, source, paid, basis, bool(reconciled), complete


def _historical_coverage(bundle: InputBundle, cutoff: pd.Timestamp) -> pd.DataFrame:
    years = set(bundle.features["schedules"]["year"].dropna()) | {cutoff.year}
    reports = [event_coverage(bundle, season=int(y)) for y in sorted(years) if y <= cutoff.year]
    nonempty = [report for report in reports if not report.empty]
    coverage = pd.concat(nonempty or reports[:1], ignore_index=True)
    if bundle.input_profile == ARCHIVED:
        excluded = bundle.coverage.loc[bundle.coverage["kind"].eq("archive scope"), "source"]
        coverage = coverage.loc[~coverage["event_id"].isin(excluded)]
    return coverage.assign(eligible=coverage["eligible"] & coverage["end_date"].le(cutoff))


def _annual_outcomes(payouts: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Per season and player over the counted events: `points`, `started_purse`, `starts`,
    `major_starts`, `unweighted_money`, `exposure`, `share_bps` and `conditional_bps`."""
    data = payouts.drop(columns="year").merge(events, on="event_id")
    missed = data["pos"].astype(str).str.strip().str.upper().isin(MISSED_CUT)
    data = data.assign(kfgl=data["money"].mask(missed, 0))
    data = data.assign(points=data["kfgl"] * data["weight"])
    data = data.loc[data["pos"].ne("DNS") & data["player_id"].notna()]
    data = data.assign(major_start=data["series"].isin(MAJORS).astype(int))
    totals = data.groupby(["year", "player_id"], as_index=False).agg(
        points=("points", "sum"),
        started_purse=("weighted_purse", "sum"),
        starts=("event_id", "nunique"),
        major_starts=("major_start", "sum"),
        unweighted_money=("kfgl", "sum"),
    )
    budget = totals["year"].map(events.groupby("year")["weighted_purse"].sum())
    annual = totals.assign(
        exposure=totals["started_purse"] / budget,
        share_bps=1e4 * totals["points"] / budget,
        conditional_bps=1e4 * totals["points"] / totals["started_purse"],
    )
    # Empty sources can aggregate to object columns. Their lags still need numeric NaNs.
    if annual.empty:
        annual = annual.astype({name: float for name in annual.columns if name not in KEY})
    return annual


@dataclass(frozen=True)
class _Inputs:
    annual: pd.DataFrame
    covered: frozenset
    fields_covered: frozenset
    complete: bool
    skill: pd.DataFrame
    births: pd.Series
    status: pd.DataFrame
    graduates: pd.DataFrame
    developmental: pd.DataFrame
    candidates: frozenset
    first: int | None  # the earliest season any input names
    college: pd.DataFrame | None = None

    @classmethod
    def from_bundle(cls, bundle: InputBundle, mode: str, cutoff: pd.Timestamp) -> _Inputs:
        zone = cutoff.tzinfo or "UTC"

        def known(table: pd.DataFrame) -> pd.DataFrame:
            return table.loc[table["player_id"].notna()]

        def dated(table: str, *columns: str) -> pd.DataFrame:
            def local(value):
                stamp = pd.Timestamp(value)
                if stamp.tzinfo is not None:
                    return stamp.tz_convert(zone).tz_localize(None)
                return stamp

            rows = known(bundle.features[table])
            return rows.assign(**{col: pd.to_datetime(rows[col].map(local)) for col in columns})

        features, payouts = bundle.features, bundle.labels["payouts"]
        if mode == COMPLETE:
            coverage = _historical_coverage(bundle, cutoff.tz_localize(None))
            events = coverage.loc[coverage["eligible"]]
            events = events.assign(weighted_purse=events["purse"] * events["weight"])
            if bundle.input_profile == ARCHIVED:
                scoped = bundle.coverage["kind"].eq("archive entrants")
                scoped = bundle.coverage.loc[scoped, "source"]
                coverage["field_complete"] |= coverage["event_id"].isin(scoped)
            years = coverage.groupby("year")[["eligible", "field_complete"]].all()
            covered = frozenset(years.index[years["eligible"]])
            fields_covered = frozenset(years.index[years["eligible"] & years["field_complete"]])
            payouts = payouts.assign(
                money=pd.to_numeric(payouts["money"], errors="coerce"),
                pos=payouts["pos"].str.strip().str.upper(),
            )
        else:
            events = _counted_events(
                features["schedules"], payouts, bundle.verified_archive_editions
            )
            covered = fields_covered = frozenset(events["year"])
        skill = known(features["skill"]).astype({"year": int})
        if skill.empty:
            skill = skill.astype(dict.fromkeys([*COMPONENTS, "rounds"], float))
        players = known(features["players"]).drop_duplicates("player_id")
        graduates = dated("graduates", "known_on")
        results = dated("developmental", "known_on")
        # A scored finisher without a numeric place (a missed cut) is at the bottom.
        percentile = 1 - (results["finish"] - 1) / (results["field"] - 1)
        seasons = (features["schedules"]["year"], payouts["year"], skill["year"])
        years = [int(y) for s in (*seasons, graduates["season"]) for y in s.dropna()]
        return cls(
            annual=_annual_outcomes(payouts, events),
            covered=covered,
            fields_covered=fields_covered,
            complete=mode == COMPLETE,
            skill=skill,
            births=pd.to_datetime(players.set_index("player_id")["birth_date"]),
            status=dated("status", "known_on", "effective_on"),
            graduates=graduates,
            developmental=results.assign(
                percentile=percentile.where(results["finish"].notna(), 0.0)
            ),
            candidates=frozenset(bundle.groups["player_id"].dropna()),
            first=min(years, default=None),
            college=dated("college", "known_on") if "college" in features else None,
        )


def _season(
    inputs: _Inputs, year: int, decided: pd.Timestamp, *, decision: bool, explicit: bool
) -> pd.DataFrame:
    """Season `year`'s cohort with its unfilled features (lags of a season with counted events
    hold documented zeros), the third lag's share and the season's labels."""
    start = pd.Timestamp(year, 1, 1)
    known_by = decided if explicit else min(start, decided)
    effective_by = decided if explicit else start
    annual, skill = inputs.annual, inputs.skill
    past = annual.loc[annual["year"].between(year - 3, year - 1)]
    sg = skill.loc[skill["year"].between(year - 3, year - 1)]
    graduates = inputs.graduates
    promoted = (
        graduates.loc[graduates["season"].eq(year) & graduates["known_on"].le(known_by)]
        .sort_values("known_on", kind="stable")
        .drop_duplicates("player_id", keep="last")
        .set_index("player_id")
    )
    players = set(past["player_id"]) | set(sg["player_id"]) | set(promoted.index)
    feeder = _feeder(inputs.developmental, year, known_by)
    if inputs.college is not None:
        players.update(feeder.index)
    if decision:
        players |= inputs.candidates
    # Every column is reindexed to the cohort: pandas would give an empty frame the index of the
    # first Series assigned to it, letting an outcome choose a cohort member.
    cohort = pd.Index(sorted(players), name="player_id")
    d = pd.DataFrame(index=cohort)
    d["known_graduate"] = d.index.isin(promoted.index).astype(int)
    for lag in (1, 2, 3):
        last = annual.loc[annual["year"].eq(year - lag)].set_index("player_id")
        for name in LAGGED if lag < 3 else ["share_bps"]:
            values = last[name].reindex(d.index)
            covered = inputs.fields_covered if name in FIELD_OUTCOMES else inputs.covered
            if year - lag in covered:
                values = values.fillna(0)
            elif inputs.complete:
                values = pd.Series(np.nan, index=d.index)
            d[f"lag{lag}_{name}"] = values
    # Round-weighted evidence, with a one-season half-life and 25 prior rounds at field average.
    sg = sg.assign(n=sg["rounds"].fillna(0) * 0.5 ** (year - 1 - sg["year"]))
    for component in COMPONENTS:
        valid = sg.dropna(subset=[component])
        weighted = (valid[component] * valid["n"]).groupby(valid["player_id"]).sum()
        prior = weighted / (valid.groupby("player_id")["n"].sum() + PRIOR_ROUNDS)
        d[f"prior_{component}"] = prior.reindex(cohort)
    d["evidence_rounds"] = sg.groupby("player_id")["n"].sum().reindex(cohort)
    d["last_sg"] = sg.loc[sg["year"].eq(year - 1)].set_index("player_id")["total"].reindex(cohort)
    d["sg_observed"] = d["last_sg"].notna().astype(int)
    ranked = skill.loc[skill["year"].lt(year) & skill["total"].notna()]
    d["ranked_seasons"] = ranked.groupby("player_id")["year"].nunique().reindex(d.index).fillna(0)
    d["prior_activity"] = d.index.isin(set(past["player_id"]) | set(sg["player_id"])).astype(int)
    d["age"] = (start - inputs.births.reindex(d.index)).dt.days / 365.2425
    d["age_missing"] = d["age"].isna().astype(int)
    status = inputs.status
    dated = (
        status.loc[status["known_on"].le(known_by) & status["effective_on"].le(effective_by)]
        .sort_values(["effective_on", "known_on"], kind="stable")
        .drop_duplicates("player_id", keep="last")
        .set_index("player_id")
    )
    d["last_status"] = dated["event"].reindex(d.index)
    d["restricted"] = d["last_status"].isin(RESTRICTED).astype(int)
    d = d.join(feeder)
    d["graduate_strength"] = ((31 - promoted["class_rank"]) / 30).clip(0, 1).reindex(cohort)
    d["college_strength"] = np.nan
    if inputs.college is not None:
        classes = inputs.college
        ranked = (
            classes.loc[classes["class_year"].lt(year) & classes["known_on"].le(known_by)]
            .sort_values(["class_year", "known_on"], kind="stable")
            .drop_duplicates("player_id", keep="last")
            .set_index("player_id")
        )
        d["college_strength"] = (
            (26 - ranked["rank"]) / 25 * 0.65 ** (year - 1 - ranked["class_year"])
        )
    d["recent_feeder"] = (d.index.isin(feeder.index) | d.index.isin(promoted.index)).astype(int)
    target = skill.loc[skill["year"].eq(year)].set_index("player_id")["total"]
    d["target_sg"] = target.reindex(cohort)
    actual = annual.loc[annual["year"].eq(year)].set_index("player_id")
    for name in OUTCOMES:
        values = actual[name].reindex(d.index)
        covered = inputs.fields_covered if name in FIELD_OUTCOMES else inputs.covered
        if not decision and year in covered and name != "conditional_bps":
            values = values.fillna(0)
        elif inputs.complete and year not in covered:
            values = pd.Series(np.nan, index=d.index)
        d[name] = values
    d.insert(0, "year", year)
    return d.reset_index()


def _feeder(results: pd.DataFrame, year: int, known_by: pd.Timestamp) -> pd.DataFrame:
    """Korn Ferry and Q-school features of the players with a result in `year - 1`."""
    closed = "closed_on" if "closed_on" in results else "known_on"
    history = results.loc[
        results[closed].lt(pd.Timestamp(year, 1, 1)) & results["known_on"].le(known_by)
    ]
    last = history.loc[history[closed].ge(pd.Timestamp(year - 1, 1, 1))]
    current = last.loc[last["route"].eq("kft")]
    by = current.groupby("player_id")
    f = pd.DataFrame(index=pd.Index(last["player_id"].unique(), name="player_id"))
    f["kft_starts"] = by.size()
    f["kft_schedule_fraction"] = f["kft_starts"] / max(1, current["event_id"].nunique())
    f["kft_rounds"] = by["rounds"].sum()
    # Positive is strokes better than the golfers playing the same round.
    f["kft_scoring"] = by["relative_strokes"].sum() / (f["kft_rounds"] + 20)
    f["kft_top10s"] = current["finish"].le(10).groupby(current["player_id"]).sum()
    f["kft_top10"] = f["kft_top10s"] / (f["kft_starts"] + 3)
    f["kft_finish"] = by["percentile"].mean()
    two_back = history[closed].between(
        pd.Timestamp(year - 2, 1, 1), pd.Timestamp(year - 1, 1, 1), inclusive="left"
    )
    older = history.loc[history["route"].eq("kft") & two_back].groupby("player_id")
    previous = older["relative_strokes"].sum() / (older["rounds"].sum() + 20)
    f["previous_kft_scoring"] = previous.reindex(f.index)  # not the index of an empty frame
    q = (
        last.loc[last["route"].isin(QSCHOOL)]
        .sort_values("known_on", kind="stable")
        .drop_duplicates("player_id", keep="last")
        .set_index("player_id")
    )
    for route in QSCHOOL:
        f[route] = q["route"].eq(route).astype(float)
    f["q_finish"] = q["percentile"]
    fifth = q["finish"].eq(5) & ((year != FIFTH_CARD[0]) | (q.index == FIFTH_CARD[1]))
    f["q_card"] = (q["route"].eq("pga_qschool") & (q["finish"].lt(5) | fifth)).astype(float)
    return f


def _design(base: pd.DataFrame, *, impute: bool, archived: bool = False) -> pd.DataFrame:
    """The derived columns of the reference `design`; `impute` applies its fills."""
    d = base.copy()
    if impute:
        lagged = [*LAGS, "lag3_share_bps"]
        d[lagged] = d[lagged].fillna(0)
    d["rolling_share_bps"] = (
        4 * d["lag1_share_bps"] + 2 * d["lag2_share_bps"] + d["lag3_share_bps"]
    ) / 7
    age = d["age"].fillna(AGE_CENTER) if impute else d["age"]
    d["age_centered"] = age - AGE_CENTER
    d["age_after_36"] = (age - AGE_KNEE).clip(lower=0)
    d["established"] = d["ranked_seasons"].ge(2).astype(int)
    d["cohort"] = np.select(
        [d["established"].eq(1), d["recent_feeder"].eq(1)],
        ["established", "limited with feeder"],
        default="limited other",
    )
    d["ranked_seasons_capped"] = d["ranked_seasons"].clip(upper=8)
    d["recent_share"] = np.log1p(d["lag1_share_bps"])
    d["older_share"] = np.log1p(d["lag2_share_bps"])
    d["recent_rounds"] = np.log1p(d["evidence_rounds"])
    d["kft_starts_log"] = np.log1p(d["kft_starts"])
    if impute:
        d[CORE + FEEDER] = d[CORE + FEEDER].fillna(0)
    elif not archived:
        d[UNSOURCED] = np.nan
    for name in VARY:
        d[f"limited_{name}"] = d[name] * (1 - d["established"])
    return d[[*KEY, *FEATURES]]

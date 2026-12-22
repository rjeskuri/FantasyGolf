"""Score immutable run artifacts against a separately supplied outcome ledger."""

import json
from dataclasses import dataclass, field
from datetime import date
from io import BytesIO
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from fantasygolf import research
from fantasygolf.baseline_features import _decision_cutoff
from fantasygolf.comparison_metrics import evaluate_comparison_metrics
from fantasygolf.comparison_sensitivity import replay_sensitivity
from fantasygolf.comparison_sources import audit_source_ablation
from fantasygolf.research_evaluation import TIES, EvaluationReport, _se, evaluate_registered_fold

ANALYSIS = "model_comparison"
STRATA = ["timing", "evidence", "population", "validation"]
EVENT_KEY = ["event_id", "player_id"]


@dataclass(frozen=True, kw_only=True)
class ComparisonReport(EvaluationReport):
    adoption: dict
    event_coverage: pd.DataFrame
    payout_errors: pd.DataFrame = field(default_factory=pd.DataFrame)
    interval_coverage: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_players: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_cohorts: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_circuits: pd.DataFrame = field(default_factory=pd.DataFrame)
    sensitivity_draws: pd.DataFrame = field(default_factory=pd.DataFrame)
    sensitivity_picks: pd.DataFrame = field(default_factory=pd.DataFrame)


class TrialInputs:
    """Record and use the same bytes, without opening a run's original input root."""

    def __init__(self, base: Path):
        self.base = base
        self.hashes = {}
        self.registrations = set()

    def read(self, path, expected=None):
        path = (self.base / path).resolve()
        data = path.read_bytes()
        digest = research._sha(data)
        key = str(path.relative_to(self.base)) if path.is_relative_to(self.base) else str(path)
        registered = self.hashes.setdefault(key, digest)
        if digest != registered or (expected is not None and digest != expected):
            raise ValueError(f"frozen input hash mismatch for {path.name}")
        return data

    def csv(self, path, required=(), expected=None):
        return _csv(self.read(path, expected), required)


def _identifier(value):
    return value or None


def _csv(data, required):
    ids = {key: _identifier for key in EVENT_KEY + ["circuit", "cohort"]}
    frame = pd.read_csv(BytesIO(data), converters=ids)
    if missing := set(required) - set(frame):
        raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")
    return frame


def _load_set(item, inputs, variants, *, cutoff_dates=None):
    season = item["season"]
    labels = {key: item[key] for key in STRATA}
    runs = item["runs"]
    if (
        set(runs) - set(variants)
        or labels["timing"] not in research.LABELS["timing"]
        or labels["evidence"] not in research.LABELS["evidence"]
        or labels["validation"] not in ("inspected", "reserved")
    ):
        raise ValueError("unknown run variant or comparison label")
    groups = inputs.csv(item["groups"], ("group", "player_id"))
    groups = groups.assign(season=season, evidence=labels["evidence"])
    tables, identity, events = [], None, {}
    for method, location in runs.items():
        if location is None:
            continue
        directory = (inputs.base / location).resolve()
        inputs.registrations.add(directory)
        run = json.loads(inputs.read(directory / research.MANIFEST))
        if any(
            run[key] != value
            for key, value in {
                "method": method,
                "season": season,
                "timing": labels["timing"],
                "evidence": labels["evidence"],
            }.items()
        ):
            raise ValueError(f"registered labels differ in {item['id']}")
        events = {event["event_id"]: event for event in run["scope"]["events"]}
        cutoff = _decision_cutoff(run["cutoff"], run.get("spec", {}).get("target_season"))
        key = run["comparison_key"]
        if not key or not events or len(events) != len(run["scope"]["events"]):
            raise ValueError("a registration needs a comparison key and distinct scope events")
        if identity is not None and (
            identity != (key, cutoff, events)
            or (cutoff_dates is not None and cutoff.date() != identity[1].date())
        ):
            raise ValueError(f"registered keys, cutoffs or scopes differ in {item['id']}")
        identity = (key, cutoff, events)
        if labels["validation"] == "reserved" and (
            run["status"] != "prospective"
            or cutoff.date()
            >= min(date.fromisoformat(event["start_date"]) for event in events.values())
        ):
            raise ValueError("reserved forecasts must be prospective and predate their scope")
        for name, digest in run["outputs"].items():
            if Path(name).name != name or not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("invalid registered output name or hash")
            if name not in (research.FORECASTS, "event_forecasts.csv"):
                inputs.read(directory / name, digest)
                continue
            keys = EVENT_KEY if name == "event_forecasts.csv" else ["player_id"]
            frame = inputs.csv(directory / name, keys, digest)
            if frame[keys].isna().any().any() or frame.duplicated(keys).any():
                raise ValueError(f"missing or duplicate forecast key in {name}")
            if name == research.FORECASTS:
                frame = frame.assign(event_id=None)
            elif not frame["event_id"].isin(events).all():
                raise ValueError("event forecasts must belong to the registered scope")
            elif "p_entry" not in frame and "p_start" in frame:
                frame = frame.rename(columns={"p_start": "p_entry"})
            tables.append(
                frame.assign(
                    method=method,
                    season=season,
                    comparison_key=key,
                    timing=labels["timing"],
                    evidence=labels["evidence"],
                )
            )
    if not tables:
        raise ValueError(f"{item['id']} needs at least one registered forecast artifact")
    if cutoff_dates is not None:
        cutoff_dates[item["id"]] = identity[1].date().isoformat()
    return pd.concat(tables, ignore_index=True), groups, events, identity[0]


def _evaluate(item, loaded, outcomes, cohorts, protocol, variants):
    forecasts, groups, events, key = loaded
    season = item["season"]
    outcomes = outcomes.loc[outcomes["season"].eq(season) & outcomes["event_id"].isin(events)]
    scored = set(outcomes["event_id"])
    labels = {label: item[label] for label in STRATA}
    tags = dict(comparison_set=item["id"], season=season, **labels, comparison_key=key)
    yield (
        "event_coverage",
        pd.DataFrame(
            [
                dict(event_id=event, outcome_status="scored" if event in scored else "pending")
                for event in events
            ]
        ).assign(**tags),
    )
    if scored != set(events):
        forecasts = forecasts.loc[forecasts["event_id"].notna()]
    missing = sorted(set(variants) - set(forecasts["method"]))
    if missing:
        # Unavailable variants need metric rows without declaring any season candidates.
        unsupported = pd.DataFrame({"method": missing}).assign(**labels, comparison_key=key)
        forecasts = pd.concat([forecasts, unsupported], ignore_index=True)
    form_players = groups["player_id"].dropna()
    metric_rows = forecasts["event_id"].notna() | forecasts["player_id"].isin(form_players)
    metric_forecasts = forecasts.loc[metric_rows]
    # Keep method declarations when filtering removes every usable row for a method.
    declarations = forecasts.loc[
        ~forecasts["method"].isin(metric_forecasts["method"]), ["method"]
    ].drop_duplicates()
    metric_forecasts = pd.concat([metric_forecasts, declarations], ignore_index=True)
    for cohort, members in cohorts.items():
        players = (
            None if members is None else set(members.loc[members["season"].eq(season), "player_id"])
        )
        form = groups if players is None else groups.loc[groups["player_id"].isin(players)]
        result = evaluate_registered_fold(
            forecasts, outcomes, form, protocol=protocol, players=players
        )
        for name in ("scores", "probabilities", "reliability", "common_set"):
            yield name, getattr(result, name).assign(**tags, cohort=cohort)
        yield (
            "decisions",
            result.decisions.assign(**tags, cohort=cohort, form_groups=form["group"].nunique()),
        )
        metrics = evaluate_comparison_metrics(
            metric_forecasts,
            outcomes,
            interval_level=protocol.get("interval_level"),
            timing=labels["timing"],
            population=labels["population"],
            players=players,
        )
        for name in ("payout_errors", "interval_coverage"):
            table = getattr(metrics, name)
            if name == "interval_coverage":
                table = table.astype({"interval_level": float})
            yield (
                name,
                table.assign(reason=table["reason"].replace("", None), **tags, cohort=cohort),
            )


def _paired_seasons(decisions):
    strata = [*STRATA, "cohort"]
    keys = [*strata, "season", "comparison_set"]
    totals = decisions.groupby([*keys, "method"], as_index=False).agg(
        points=("points", "sum"),
        regret=("regret", "sum"),
        picked=("group", "size"),
        form_groups=("form_groups", "first"),
    )
    complete = totals["picked"].eq(totals["form_groups"])
    totals = totals.loc[complete, [*keys, "method", "points", "regret"]]
    summary = totals.groupby([*strata, "method"], as_index=False).agg(
        seasons=("season", "size"),
        points_mean=("points", "mean"),
        points_se=("points", _se),
        regret_mean=("regret", "mean"),
        regret_se=("regret", _se),
    )
    paired = totals.merge(totals, on=keys, suffixes=("", "_versus")).rename(
        columns={"method_versus": "versus"}
    )
    paired = paired.loc[paired["method"].ne(paired["versus"])]
    for metric in ("points", "regret"):
        paired[f"{metric}_diff"] = paired[metric] - paired[f"{metric}_versus"]
    pairs = paired.groupby([*strata, "method", "versus"], as_index=False).agg(
        seasons=("season", "size"),
        points_diff_mean=("points_diff", "mean"),
        points_diff_se=("points_diff", _se),
        regret_diff_mean=("regret_diff", "mean"),
        regret_diff_se=("regret_diff", _se),
    )
    return paired, summary, pairs


def _adoption(criteria, pairs, totals):
    keys = ["timing", "evidence", "population"]
    match = dict(
        cohort="all",
        method=criteria["challenger"],
        versus=criteria["incumbent"],
        **{key: criteria[key] for key in keys},
    )
    target = pd.Series(match)
    rows = pairs.loc[pairs[target.index].eq(target).all(axis=1)]
    eligible = totals.loc[totals[target.index].eq(target).all(axis=1)]
    seasons = {}
    for label in ("inspected", "reserved"):
        seasons[label] = sorted(set(eligible.loc[eligible["validation"].eq(label), "season"]))
    reserved = rows.loc[rows["validation"].eq("reserved"), "points_diff_mean"]
    gain = None if reserved.empty else float(reserved.iloc[0])
    return dict(
        criteria=criteria,
        production_default=criteria["incumbent"],
        inspected_seasons=seasons["inspected"],
        reserved_seasons=seasons["reserved"],
        reserved_points_gain=gain,
        eligible=(
            len(seasons["reserved"]) >= criteria["min_reserved_seasons"]
            and gain is not None
            and gain >= criteria["min_points_gain"]
        ),
    )


def compare_registered_runs(manifest: Path, *, output_root: Path) -> ComparisonReport:
    """Verify and score an offline version 1 comparison trial."""
    try:
        return _compare(Path(manifest).resolve(), Path(output_root).resolve())
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"invalid comparison input: {exc}") from exc


def _compare(manifest, output):
    inputs = TrialInputs(manifest.parent)
    spec = json.loads(inputs.read(manifest))
    if spec["analysis"] != ANALYSIS or spec["version"] != 1:
        raise ValueError("expected a version 1 model_comparison manifest")
    protocol, variants, items = spec["protocol"], spec["variants"], spec["comparison_sets"]
    if not items or len(set(variants)) != len(variants) or protocol["top_k_ties"] not in TIES:
        raise ValueError("a trial needs comparison sets, distinct variants and a known tie rule")
    criteria = spec["adoption"]
    methods = {criteria["incumbent"], criteria["challenger"]}
    if (
        len(methods) != 2
        or methods - set(variants)
        or (
            type(criteria["min_reserved_seasons"]) is not int
            or criteria["min_reserved_seasons"] < 1
            or not isfinite(criteria["min_points_gain"])
        )
    ):
        raise ValueError("adoption needs distinct variants and valid season and points thresholds")
    if len({item["id"] for item in items}) != len(items) or len(
        {tuple(item[key] for key in ["season", *STRATA]) for item in items}
    ) != len(items):
        raise ValueError("comparison sets need distinct IDs and season/stratum keys")
    reserved = {item["season"] for item in items if item["validation"] == "reserved"}
    inspected = set(spec["inspected_seasons"]) | {
        item["season"] for item in items if item["validation"] == "inspected"
    }
    if reserved & inspected:
        raise ValueError("an inspected season cannot be reserved")
    ablations = spec.get("source_ablations", {})
    if not isinstance(ablations, dict) or ablations.keys() - {item["id"] for item in items}:
        raise ValueError("source_ablations must be keyed by known comparison set IDs")
    cutoff_dates = {}
    loaded = {
        item["id"]: _load_set(
            item, inputs, variants, cutoff_dates=cutoff_dates if item["id"] in ablations else None
        )
        for item in items
    }
    cohorts = {}
    for name, path in spec["cohorts"].items():
        if name == "all":
            raise ValueError("the all cohort is implicit")
        cohorts[name] = inputs.csv(path, ("season", "player_id"))
    tables = {}
    for item in items:
        set_id = item["id"]
        if set_id in ablations:
            _, groups, _, _ = loaded[set_id]
            source_audit = audit_source_ablation(
                ablations[set_id],
                inputs.csv,
                dict(item, cutoff=cutoff_dates[set_id]),
                groups,
                cohorts,
            )
            for name, table in zip(
                ("source_players", "source_cohorts", "source_circuits"), source_audit, strict=True
            ):
                tables.setdefault(name, []).append(table)
    if "sensitivity" in spec:
        sensitivity = spec["sensitivity"]
        comparison_set = sensitivity["comparison_set"]
        if comparison_set not in loaded:
            raise ValueError(f"unknown sensitivity comparison set: {comparison_set!r}")
        _, groups, _, _ = loaded[comparison_set]
        draws, picks = replay_sensitivity(sensitivity, inputs.csv, groups)
        tables.update(sensitivity_draws=[draws], sensitivity_picks=[picks])
    outcome_path = (manifest.parent / spec["outcomes"]).resolve()
    protected = [outcome_path, *(manifest.parent / name for name in inputs.hashes)]
    directories = inputs.registrations | {
        path.parent for path in protected if path.parent != manifest.parent
    }
    if any(path.is_relative_to(output) for path in protected) or any(
        output.is_relative_to(path) for path in directories
    ):
        raise ValueError("the report directory must be separate from frozen inputs and runs")
    frozen = dict(trial_id=spec["trial_id"], definition=spec, hashes=inputs.hashes)
    trial = output / "trial.json"
    prior = trial.exists()
    if prior and json.loads(trial.read_bytes()) != frozen:
        raise ValueError("trial definition or registered inputs changed")
    required = ("season", *EVENT_KEY, "outcome_date", "entered", "made_cut", "finish", "points")
    outcomes = _csv(outcome_path.read_bytes(), required).dropna(subset=["outcome_date"])
    if outcomes.empty:
        # A header-only ledger needs a numeric season key for the evaluator's joins.
        outcomes = outcomes.astype({"season": "int64"})
    outcomes["outcome_date"].map(date.fromisoformat)
    keys = ["season", *EVENT_KEY]
    if outcomes[keys + ["points"]].isna().any().any() or outcomes.duplicated(keys).any():
        raise ValueError("dated outcomes need distinct keys and realized points")
    if not prior and reserved.intersection(outcomes["season"]):
        raise ValueError("reserve the trial before supplying dated outcomes of a reserved season")
    evaluation_cohorts = {"all": None, **cohorts}
    for item in items:
        for name, table in _evaluate(
            item, loaded[item["id"]], outcomes, evaluation_cohorts, protocol, variants
        ):
            tables.setdefault(name, []).append(table)
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in tables.items()}
    totals, summary, pairs = _paired_seasons(tables["decisions"])
    adoption = _adoption(criteria, pairs, totals)

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        staged = Path(directory)
        for name, frame in dict(tables, summary=summary, pairs=pairs).items():
            frame.to_csv(staged / f"{name}.csv", index=False)
        (staged / "adoption.json").write_text(research._json(adoption), encoding="utf-8")
        destinations = [output / file.name for file in staged.iterdir()]
        if any(path.is_dir() for path in destinations) or (
            not prior and any(path.exists() or path.is_symlink() for path in destinations)
        ):
            raise ValueError("report destinations overlap existing outputs")
        if not prior:
            record = staged / "registration.json"
            record.write_text(research._json(frozen), encoding="utf-8")
            trial.hardlink_to(record)
            record.unlink()
        for file in staged.iterdir():
            file.replace(output / file.name)
    return ComparisonReport(protocol, **tables, summary=summary, pairs=pairs, adoption=adoption)
